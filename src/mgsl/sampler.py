"""The MGSL sampler: start, advance and finalise localisation paths."""

from __future__ import annotations

import functools
import logging
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from . import _tree
from ._output import _create_output_dir, _write_samples
from .diagnostics import Failures, FitDiagnostics, FitStats, MGSLDiagnostics
from .likelihood import Likelihood
from .mgvi import (
    HashableStruct,
    MGVIResult,
    _key,
    _Precond,
    draw_residuals,
    local_fit,
    make_problem,
    split_options,
)
from .options import MGVIOptions, Schedule, _as_float, _as_int
from .state import SLState

__all__ = ["Report", "Result", "advance", "finalize", "init", "sample"]

logger = logging.getLogger("mgsl")

_START, _FIT, _TRANSITION, _TERMINAL = 0, 1, 2, 3


def _path_key(key_data, impl, purpose, path, step):
    key = jax.random.wrap_key_data(key_data, impl=impl)
    return jax.random.fold_in(jax.random.fold_in(jax.random.fold_in(key, purpose), path), step)


def _map(fn, args, vectorize):
    """Apply ``fn`` to each path: batched with vmap, or one path after another."""
    return jax.vmap(fn)(args) if vectorize else jax.lax.map(fn, args)


def _start_keys(key_data, impl, path):
    return jax.random.split(_path_key(key_data, impl, _START, path, 0))


def _initial_observation(draw, noise_key, tau):
    xi = jax.random.normal(noise_key, draw.shape, draw.dtype)
    return tau * draw + jnp.sqrt(tau) * xi


# --------------------------------------------------------------------------------------------
# Kernels: one call handles one batch of paths for one stage (start, one step, terminal fit).
# Arguments: replicated ones first, then the per-path ones (path indices, then arrays).


def _init_kernel(lik, pre, rt, key_data, tau0, mu, paths, *, impl, st, hstruct, vectorize):
    prob = make_problem(lik, pre, hstruct)
    zero_tau = jnp.zeros((), mu.dtype)

    def one(p):
        ka, kb = _start_keys(key_data, impl, p)
        deltas, _, solves, _ = draw_residuals(prob, ka, mu, zero_tau, 1, st, rt)
        return _initial_observation(mu + deltas[0], kb, tau0), solves

    return _map(one, paths, vectorize)


def _init_from_samples_kernel(key_data, tau0, paths, *leaves, impl, vectorize):
    def one(args):
        p, *draw_leaves = args
        flat = [leaf.ravel() for leaf in draw_leaves]
        draw = jnp.concatenate(flat) if flat else jnp.empty(0, tau0.dtype)
        _, noise_key = _start_keys(key_data, impl, p)
        return _initial_observation(draw, noise_key, tau0), jnp.all(jnp.isfinite(draw))

    return _map(one, (paths, *leaves), vectorize)


def _step_kernel(
    lik, pre, rt, key_data, tau, dtau, step, paths, y, xbar, *, impl, st, hstruct, vectorize
):
    prob = make_problem(lik, pre, hstruct)

    def one(args):
        p, y, xbar = args
        kf = _path_key(key_data, impl, _FIT, p, step)
        kt = _path_key(key_data, impl, _TRANSITION, p, step)
        xbar, deltas, _, stats = local_fit(prob, kf, xbar, tau, y, st, rt)
        xi = jax.random.normal(kt, y.shape, y.dtype)
        # over the step the unknown is drawn from the local Gaussian: X = xbar + delta
        y = y + dtau * (xbar + deltas[0]) + jnp.sqrt(dtau) * xi
        return y, xbar, stats

    return _map(one, (paths, y, xbar), vectorize)


def _terminal_kernel(
    lik, pre, rt, key_data, tau, step, paths, y, xbar, *, impl, st, hstruct, vectorize
):
    prob = make_problem(lik, pre, hstruct)

    def one(args):
        p, y, xbar = args
        k = _path_key(key_data, impl, _TERMINAL, p, step)
        xbar, deltas, _, stats = local_fit(prob, k, xbar, tau, y, st, rt)
        return xbar + deltas[0], stats

    return _map(one, (paths, y, xbar), vectorize)


_N_REPLICATED = {
    _init_kernel: 6,
    _init_from_samples_kernel: 2,
    _step_kernel: 7,
    _terminal_kernel: 6,
}
_STATIC = ("impl", "st", "hstruct", "vectorize")
_JITTED = {
    k: jax.jit(k, static_argnames=_STATIC) for k in (_init_kernel, _step_kernel, _terminal_kernel)
}
_JITTED[_init_from_samples_kernel] = jax.jit(
    _init_from_samples_kernel, static_argnames=("impl", "vectorize")
)


@functools.lru_cache(maxsize=16)
def _sharded(kernel, devices: tuple, n_per_path: int, **static):
    mesh = Mesh(np.asarray(devices), ("paths",))
    n_rep = _N_REPLICATED[kernel]
    in_specs = (P(),) * n_rep + (P("paths"),) * (1 + n_per_path)
    fn = jax.shard_map(
        functools.partial(kernel, **static),
        mesh=mesh,
        in_specs=in_specs,
        out_specs=P("paths"),
        check_vma=False,
    )
    return jax.jit(fn), NamedSharding(mesh, P("paths"))


class _Batches:
    """Runs a kernel over all paths, in batches of ``batch_size`` (the last one padded).

    With one batch and no devices, per-path arrays stay on the device between calls."""

    def __init__(
        self, n_paths, batch_size, devices, vectorize, path_ids: np.ndarray | None = None
    ):
        if devices is not None and not isinstance(devices, Sequence):
            raise TypeError("devices must be None or a sequence of jax devices")
        self.devices = None if devices is None else tuple(devices)
        if self.devices is not None and len(self.devices) == 0:
            raise ValueError("devices must be None or a non-empty sequence of devices")
        n_dev = 1 if self.devices is None else len(self.devices)
        if batch_size is None:
            bs = -(-n_paths // n_dev) * n_dev  # all paths, padded to a multiple of the devices
        else:
            bs = _as_int("batch_size", batch_size, 1)
            if bs % n_dev:
                raise ValueError(
                    f"batch_size ({bs}) must be a multiple of the number of devices ({n_dev})"
                )
            bs = min(bs, -(-n_paths // n_dev) * n_dev)
        self.n_paths, self.bs, self.vectorize = n_paths, bs, bool(vectorize)
        self.path_ids = path_ids
        self.n_batches = -(-n_paths // bs)
        self.resident = self.n_batches == 1 and self.devices is None and bs == n_paths

    def run(self, kernel, replicated, per_path, *, on_batch=None, **static):
        """``per_path``: arrays with leading axis n_paths (host or device). Returns outputs with
        leading axis n_paths: device arrays if ``resident``, else host arrays."""
        # JAX's RBG generators use the first key across a vmapped batch.
        vectorize = self.vectorize and static["impl"] not in ("rbg", "unsafe_rbg")
        static = dict(static, vectorize=vectorize)
        if self.resident:
            paths = (
                jnp.arange(self.n_paths, dtype=jnp.int32)
                if self.path_ids is None
                else jnp.asarray(self.path_ids, dtype=jnp.int32)
            )
            result = _JITTED[kernel](*replicated, paths, *per_path, **static)
            if on_batch is not None:
                result = jax.device_get(result)
                on_batch(slice(0, self.n_paths), result)
            return result
        if self.devices is None:
            fn, sharding = functools.partial(_JITTED[kernel], **static), None
        else:
            fn, sharding = _sharded(kernel, self.devices, len(per_path), **static)
        out = None
        for b in range(self.n_batches):
            idx = np.arange(b * self.bs, min((b + 1) * self.bs, self.n_paths))
            padded = np.concatenate([idx, np.full(self.bs - idx.size, idx[-1])])
            paths = padded if self.path_ids is None else self.path_ids[padded]
            args = [paths.astype(np.int32)] + [
                jnp.take(a, padded, axis=0) if isinstance(a, jax.Array) else a[padded]
                for a in per_path
            ]
            args = [jax.device_put(a, sharding) if sharding is not None else a for a in args]
            res = jax.device_get(fn(*replicated, *args))
            if on_batch is not None:
                rows = slice(int(idx[0]), int(idx[-1]) + 1)
                on_batch(rows, jax.tree_util.tree_map(lambda a, n=idx.size: a[:n], res))
            if out is None:
                out = jax.tree_util.tree_map(
                    lambda a: np.empty((self.n_paths, *a.shape[1:]), a.dtype), res
                )
            jax.tree_util.tree_map(
                lambda o, r, n=idx.size, i=idx: o.__setitem__(i, r[:n]), out, res
            )
        assert out is not None
        return out


# --------------------------------------------------------------------------------------------
# Validation helpers


def _check_lik(lik):
    if not isinstance(lik, Likelihood):
        raise TypeError(
            f"expected an mgsl.Likelihood, got {type(lik).__name__} (for NIFTy.re likelihoods "
            "use mgsl.nifty.from_likelihood)"
        )


def _check_lik_accepts(lik, struct):
    """Trace the log-likelihood on the latent's structure, for a clear error on a mismatch."""
    try:
        out = jax.eval_shape(lik.log_likelihood, struct)
    except Exception as e:
        raise ValueError(
            "the likelihood does not accept a latent of the run's structure "
            f"{jax.tree_util.tree_structure(struct)} (shapes "
            f"{[s.shape for s in jax.tree_util.tree_leaves(struct)]}): {e}"
        ) from e
    if getattr(out, "shape", None) != ():
        raise ValueError(f"log_likelihood must return a scalar, got {out}")


def _check_options(options):
    if not isinstance(options, MGVIOptions):
        raise TypeError(f"expected MGVIOptions, got {type(options).__name__}")


def _check_centre(mu):
    if isinstance(mu, SLState):
        raise TypeError("got an SLState as the centre: to continue a state, use mgsl.advance")
    if isinstance(mu, MGVIResult):
        raise TypeError("got an MGVIResult as the centre: pass its .mean")
    if type(mu).__name__ == "Samples" and type(mu).__module__.startswith("nifty"):
        raise TypeError("got NIFTy.re Samples as the centre: pass samples.pos")
    if isinstance(mu, Result):
        raise TypeError("got an mgsl Result as the centre")
    return _tree.latent_struct(mu)


def _check_initial_samples(samples, struct, n_paths: int):
    leaves, treedef = jax.tree_util.tree_flatten_with_path(samples)
    centres, expected = jax.tree_util.tree_flatten(struct)
    if treedef != expected:
        raise ValueError(
            f"initial_samples must have the same pytree structure as mu, got {treedef}, "
            f"expected {expected}"
        )
    for (path, draw), centre in zip(leaves, centres):
        name = f"initial_samples{jax.tree_util.keystr(path)}"
        if not _tree.is_array(draw):
            raise TypeError(f"{name} must be an array of draws, got {type(draw).__name__}")
        shape = (n_paths, *centre.shape)
        if np.shape(draw) != shape:
            raise ValueError(f"{name} must have shape {shape}, got {np.shape(draw)}")
        dtype = centre.dtype
        if jax.dtypes.canonicalize_dtype(draw.dtype) != dtype:
            raise TypeError(f"{name} must have dtype {dtype}, got {draw.dtype}")
    return tuple(draw for _, draw in leaves)


def _check_state(state):
    if not isinstance(state, SLState):
        raise TypeError(f"expected an SLState, got {type(state).__name__}")


def _precond(options):
    return None if options.preconditioner is None else _Precond(options.preconditioner)


class _Progress:
    """One line per step on stderr (and on the "mgsl" logger)."""

    def __init__(self, enabled, n_steps, n_paths, path_label):
        self.enabled, self.n_steps, self.n_paths = enabled, n_steps, n_paths
        self.path_label = path_label
        self.t = time.perf_counter()

    def line(self, label, tau, stats, failures_total):
        now = time.perf_counter()
        dt, self.t = now - self.t, now
        msg = f"mgsl  {self.path_label}{label}  tau=10^{np.log10(tau):.2f}  {dt:.2f} s"
        ess = np.asarray(stats.ess)
        if np.any(np.isfinite(ess)):
            msg += f"  ESS fraction median {np.nanmedian(ess):.2f}, min {np.nanmin(ess):.2f}"
        msg += f"  failures {failures_total}"
        logger.info(msg)
        if self.enabled:
            print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------------------------
# Public API


class Report(NamedTuple):
    """What a call recorded besides its main output.

    Attributes
    ----------
    diagnostics : MGSLDiagnostics or FitDiagnostics or None
        :class:`MGSLDiagnostics` from :func:`advance`, :class:`FitDiagnostics` (the terminal
        fit) from :func:`finalize`; None if ``calculate_diagnostics=False``.
    failures : Failures
        Always present.
    """

    diagnostics: Any
    failures: Failures


def init(
    key,
    lik: Likelihood,
    mu,
    *,
    n_paths: int,
    tau_start: float,
    options: MGVIOptions,
    initial_samples: Any = None,
    batch_size: int | None = None,
    devices: Sequence | None = None,
    vectorize: bool = False,
) -> SLState:
    """Start ``n_paths`` localisation paths at ``tau_start``.

    Each path starts from ``y = tau_start (mu + delta) + sqrt(tau_start) z``, with ``z``
    standard normal and ``delta ~ N(0, Lambda^{-1})`` a draw from the Gaussian approximation at
    ``mu``, whose precision metric is ``Lambda = I + J^T F J`` at ``mu`` (see :func:`advance`). Each
    path's first local fit is warm-started at ``mu``. If ``N(mu, Lambda^{-1})`` were the exact
    posterior, ``y`` would follow the exact localisation process at ``tau_start``. Solver
    failures of these draws are reported by a warning. When ``initial_samples`` is supplied,
    each draw replaces ``mu + delta`` in the initial observation, skipping the residual solve.
    The observation noise and the warm start at ``mu`` follow the default initialization.

    Parameters
    ----------
    key : jax.Array
        Random key of the run (typed or legacy). All later random numbers derive from it.
    lik : Likelihood
    mu : pytree
        Centre the paths start from, e.g. ``mgvi_fit(...).mean``.
    n_paths : int
    tau_start : float
        Localisation time to start at (> 0).
    options : MGVIOptions
        ``draw_cg`` and the preconditioner configure the default residual solve.
    initial_samples : pytree, optional
        Absolute latent draws, with the same structure and effective JAX leaf dtypes as ``mu``.
        Each leaf has shape ``(n_paths, *mu_leaf.shape)`` and contains finite values.
    batch_size, devices, vectorize
        See :func:`sample`.

    Returns
    -------
    SLState
    """
    state, failures = _init(
        key,
        lik,
        mu,
        n_paths,
        tau_start,
        options,
        batch_size,
        devices,
        vectorize,
        initial_samples=initial_samples,
    )
    failures.warn("init")
    return state


def _prepare_init(lik, mu, options):
    _check_lik(lik)
    _check_options(options)
    struct = _check_centre(mu)
    _check_lik_accepts(lik, struct)
    return struct, ravel_pytree(mu)[0]


def _init(
    key,
    lik,
    mu,
    n_paths,
    tau_start,
    options,
    batch_size,
    devices,
    vectorize,
    *,
    initial_samples=None,
    path_ids: np.ndarray | None = None,
    prepared=None,
):
    struct, mu_flat = _prepare_init(lik, mu, options) if prepared is None else prepared
    n_paths = _as_int("n_paths", n_paths, 1)
    tau_start = _as_float("tau_start", tau_start)
    if tau_start <= 0:
        raise ValueError(f"tau_start must be positive, got {tau_start}")
    d, dtype = mu_flat.size, mu_flat.dtype
    key = _key(key)
    impl = str(jax.random.key_impl(key))
    key_data = jax.random.key_data(key)
    batches = _Batches(n_paths, batch_size, devices, vectorize, path_ids)
    zeros = np.zeros(n_paths, np.int32)
    tau0 = jnp.asarray(tau_start, dtype)
    if initial_samples is None:
        st, rt = split_options(options, d, dtype, diagnostics=False)
        y, solves = batches.run(
            _init_kernel,
            (lik, _precond(options), rt, key_data, tau0, mu_flat),
            (),
            impl=impl,
            st=st,
            hstruct=HashableStruct(struct),
        )
        capped, breakdown = np.asarray(solves.capped), np.asarray(solves.breakdown)
    else:
        leaves = _check_initial_samples(initial_samples, struct, n_paths)
        y, finite = batches.run(_init_from_samples_kernel, (key_data, tau0), leaves, impl=impl)
        bad_paths = np.flatnonzero(~np.asarray(finite))
        if bad_paths.size:
            row = bad_paths[0]
            path = row if path_ids is None else path_ids[row]
            raise ValueError(
                f"initial_samples must be finite, got a non-finite draw at path {path}"
            )
        capped = breakdown = zeros
    failures = Failures(
        draw_cg_capped=capped,
        newton_cg_capped=zeros,
        cg_breakdowns=breakdown,
        sd_fallbacks=zeros,
        line_search_failures=zeros,
        nonfinite=zeros,
    )
    state = SLState(
        y=np.asarray(y),
        xbar=np.broadcast_to(np.asarray(mu_flat), (n_paths, d)).copy(),
        tau=tau_start,
        step=0,
        key_data=np.asarray(key_data),
        key_impl=impl,
        struct=struct,
        path_ids=path_ids,
    )
    return state, failures


def advance(
    lik: Likelihood,
    state: SLState,
    taus,
    options: MGVIOptions,
    *,
    calculate_diagnostics: bool = True,
    batch_size: int | None = None,
    devices: Sequence | None = None,
    vectorize: bool = False,
    progress: bool = True,
    _warn: bool = True,
    _path_label: str = "",
    _validated: bool = False,
) -> tuple[SLState, Report]:
    """Advance every path of ``state`` along the grid ``taus``.

    At each grid point ``tau`` the path's localising distribution is fitted by MGVI, warm-started
    from the previous centre. The fit is a Gaussian ``N(xbar, Lambda^{-1})`` with precision
    ``Lambda = (1 + tau) I + J^T F J`` at ``xbar`` (``J`` the Jacobian of the forward model,
    ``F`` the Fisher metric of the noise model). The observation then moves to the next grid point,
    ``dtau`` later, as if the unknown were a draw from that Gaussian:
    ``y += dtau (xbar + delta) + sqrt(dtau) z``, with ``delta ~ N(0, Lambda^{-1})`` and
    ``z ~ N(0, I)`` fresh for every step and path.

    Each step is one compiled call (for all paths, or per batch), so the grid's length and
    values do not cause recompilation.

    Parameters
    ----------
    lik : Likelihood
    state : SLState
    taus : array
        Increasing grid; ``taus[0]`` must equal ``state.tau`` (relative tolerance 1e-12). Use
        ``mgsl.grid(state.tau, tau_final, n)`` for a geometric continuation.
    options : MGVIOptions
    calculate_diagnostics, batch_size, devices, vectorize, progress
        See :func:`sample`.

    Returns
    -------
    state : SLState
        At ``taus[-1]``.
    report : Report
        With :class:`MGSLDiagnostics` (or None) and :class:`Failures`.
    """
    _check_lik(lik)
    _check_state(state)
    _check_options(options)
    if not _validated:
        _check_lik_accepts(lik, state.struct)
    taus = np.asarray(taus, np.float64)
    if taus.ndim != 1 or taus.size < 2:
        raise ValueError("taus must be a 1D array of at least 2 points")
    if not np.all(np.isfinite(taus)) or np.any(np.diff(taus) <= 0):
        raise ValueError("taus must be finite and strictly increasing")
    if not np.isclose(taus[0], state.tau, rtol=1e-12, atol=0):
        raise ValueError(
            f"taus[0] ({taus[0]!r}) must equal state.tau ({state.tau!r}); build the grid with "
            "mgsl.grid(state.tau, tau_final, n)"
        )
    dtype = state.y.dtype
    st, rt = split_options(options, state.d, dtype, calculate_diagnostics)
    batches = _Batches(state.n_paths, batch_size, devices, vectorize, state.path_ids)
    pre, key_data = _precond(options), jnp.asarray(state.key_data)
    static = {"impl": state.key_impl, "st": st, "hstruct": HashableStruct(state.struct)}
    y, xbar = state.y, state.xbar
    if batches.resident:
        y, xbar = jnp.asarray(y), jnp.asarray(xbar)
    n_steps = taus.size - 1
    bar = _Progress(progress, n_steps, state.n_paths, _path_label)
    per_step, failures_total = [], 0
    for k in range(n_steps):
        step = state.step + k
        y, xbar, stats = batches.run(
            _step_kernel,
            (
                lik,
                pre,
                rt,
                key_data,
                jnp.asarray(taus[k], dtype),
                jnp.asarray(taus[k + 1] - taus[k], dtype),
                jnp.asarray(step, jnp.int32),
            ),
            (y, xbar),
            **static,
        )
        stats = jax.device_get(stats)
        per_step.append(stats)
        failures_total += sum(Failures.from_stats(_with_step_axis(stats)).totals().values())
        bar.line(f"step {k + 1}/{n_steps}", taus[k], stats, failures_total)
    stats = jax.tree_util.tree_map(lambda *a: np.stack(a, axis=1), *per_step)
    new = replace(
        state,
        y=np.asarray(y),
        xbar=np.asarray(xbar),
        tau=float(taus[-1]),
        step=state.step + n_steps,
    )
    failures = Failures.from_stats(stats)
    if _warn:
        failures.warn("advance")
    diag = (
        MGSLDiagnostics.from_steps(taus[:-1], taus[-1], stats) if calculate_diagnostics else None
    )
    return new, Report(diag, failures)


def _with_step_axis(stats: FitStats) -> FitStats:
    return jax.tree_util.tree_map(lambda a: np.asarray(a)[:, None], stats)


def finalize(
    lik: Likelihood,
    state: SLState,
    options: MGVIOptions,
    *,
    calculate_diagnostics: bool = True,
    batch_size: int | None = None,
    devices: Sequence | None = None,
    vectorize: bool = False,
    progress: bool = True,
    _warn: bool = True,
    _path_label: str = "",
    _validated: bool = False,
    _on_batch=None,
    _prior_failures: Failures | None = None,
) -> tuple[Any, Report]:
    """Draw one sample per path from ``state``.

    Fits each path's localising distribution at ``state.tau`` and returns ``xbar + delta``, with
    ``xbar`` the fit's centre and ``delta ~ N(0, Lambda^{-1})`` a draw from it (see
    :func:`advance`). The state is not changed, so it can still be advanced further and
    finalised again. Samples of paths whose fit hit a non-finite log-likelihood are NaN.

    Parameters
    ----------
    lik : Likelihood
    state : SLState
    options : MGVIOptions
    calculate_diagnostics, batch_size, devices, vectorize, progress
        See :func:`sample`.

    Returns
    -------
    samples : pytree
        Structured like the latent, with leading axis ``n_paths``; NumPy arrays on the host.
    report : Report
        With the terminal :class:`FitDiagnostics` (or None) and :class:`Failures`.
    """
    _check_lik(lik)
    _check_state(state)
    _check_options(options)
    if not _validated:
        _check_lik_accepts(lik, state.struct)
    dtype = state.y.dtype
    st, rt = split_options(options, state.d, dtype, calculate_diagnostics)
    batches = _Batches(state.n_paths, batch_size, devices, vectorize, state.path_ids)
    bar = _Progress(progress, 1, state.n_paths, _path_label)

    def finish(rows, flat, failures):
        if _prior_failures is not None:
            failures = jax.tree_util.tree_map(lambda a: a[rows], _prior_failures) + failures
        return _tree.unravel_batch(_nan_frozen(flat, failures.nonfinite), state.struct), failures

    def completed(rows, terminal):
        flat, stats = terminal
        failures = Failures.from_stats(_with_step_axis(stats))
        _on_batch(rows, *finish(rows, flat, failures))

    flat, stats = batches.run(
        _terminal_kernel,
        (
            lik,
            _precond(options),
            rt,
            jnp.asarray(state.key_data),
            jnp.asarray(state.tau, dtype),
            jnp.asarray(state.step, jnp.int32),
        ),
        (state.y, state.xbar),
        on_batch=completed if _on_batch is not None else None,
        impl=state.key_impl,
        st=st,
        hstruct=HashableStruct(state.struct),
    )
    flat, stats = np.asarray(flat), jax.device_get(stats)
    failures = Failures.from_stats(_with_step_axis(stats))
    bar.line("terminal fit", state.tau, stats, sum(failures.totals().values()))
    samples, failures = finish(slice(None), flat, failures)
    if _warn:
        failures.warn("finalize")
    diag = FitDiagnostics.from_stats(stats) if calculate_diagnostics else None
    return samples, Report(diag, failures)


def _nan_frozen(flat, nonfinite):
    frozen = np.asarray(nonfinite) > 0
    if frozen.any():
        flat = flat.copy()
        flat[frozen] = np.nan
    return flat


@dataclass(frozen=True)
class Result:
    """Output of :func:`sample`.

    Attributes
    ----------
    samples : pytree
        Structured like the latent, with leading axis ``n_paths``; NumPy arrays on the host.
        NaN for paths that hit a non-finite log-likelihood (see ``failures.nonfinite``).
    state : SLState
        The paths' state at ``tau_final``; continue it with :func:`advance`.
    schedule : Schedule
    diagnostics : MGSLDiagnostics or None
        None if ``calculate_diagnostics=False``.
    failures : Failures
        Solver failure counts of the whole run (start, steps and terminal fit); always
        present.
    """

    samples: Any
    state: SLState
    schedule: Schedule
    diagnostics: MGSLDiagnostics | None
    failures: Failures


def sample(
    key,
    lik: Likelihood,
    mu,
    schedule: Schedule,
    options: MGVIOptions,
    *,
    initial_samples: Any = None,
    calculate_diagnostics: bool = True,
    batch_size: int | None = None,
    devices: Sequence | None = None,
    vectorize: bool = False,
    progress: bool = True,
    sequential: bool = False,
    output_dir: str | os.PathLike[str] | None = None,
) -> Result:
    """Draw ``schedule.n_paths`` posterior samples with MGSL.

    Chains :func:`init` (at ``schedule.tau_start`` from centre ``mu``), :func:`advance` (over
    ``schedule.taus``) and :func:`finalize`. The samples are approximate: each step replaces
    the localising distribution by a local Gaussian fit. For a linear model with Gaussian noise and
    converged solves they are exact when the initial draws follow the target posterior.

    The run uses the dtype of ``mu`` (float64 needs ``jax_enable_x64``; float32 works, with
    looser attainable solver tolerances).

    Parameters
    ----------
    key : jax.Array
        Random key (typed or legacy).
    lik : Likelihood
    mu : pytree
        Centre the paths start from, e.g. ``mgvi_fit(...).mean``. Its structure, shapes and
        dtypes define the latent.
    schedule : Schedule
    options : MGVIOptions
    initial_samples : pytree, optional
        Absolute draws for the initial observation (see :func:`init`). Each leaf has the
        effective JAX dtype of its counterpart in ``mu`` and shape ``(schedule.n_paths, *mu_leaf.shape)``.
    calculate_diagnostics : bool
        Record the local ESS and the CG and Newton statistics. Costs ``2 n_samples_mgvi + 1``
        log-likelihood evaluations per fit. Failure counts are recorded either way.
    batch_size : int, optional
        Paths per compiled call; batches run one after another and the last one is padded.
        Default: all paths in one call, kept on the device between steps. Smaller batches
        bound device memory.
    devices : sequence of jax devices, optional
        Shard each batch over exactly these devices (``batch_size`` must be a multiple of their
        number; by default all paths, padded to a multiple). Default: no sharding, whatever
        devices exist.
    vectorize : bool
        False (default): within a call, paths run one after another, each with as many solver
        iterations as it needs. True: paths are batched with ``jax.vmap``, which is faster for
        cheap models or on accelerators, but every solver loop then runs as long as its slowest
        path. RBG keys use per-path execution to preserve random streams.
    progress : bool
        Print one line per step to stderr (time, local ESS fraction, failure count). The same
        lines go to the ``"mgsl"`` logger at INFO level.
    sequential : bool
        If True, initialise, advance and finalise one group of paths before starting the next.
        Groups have up to ``batch_size`` paths or one path per selected device when omitted.
        With neither argument, groups contain one path.
        Each path uses the same random keys as in the default mode. Results may differ
        by floating-point rounding across compiled batch shapes.
    output_dir : str or path-like, optional
        New or existing directory for this run. Its parent must exist. Writes each finished
        path's sample, state and failure counts together in a separate subdirectory.
        Raises FileExistsError if any of those path names already exist. Each batch is saved
        as it finishes. With ``sequential=True``, each group is saved before the next starts.
        Use :func:`mgsl.load_sample` to read a sample. Completed outputs remain available
        if a later batch fails. None skips writing.

    Returns
    -------
    Result
    """
    if not isinstance(schedule, Schedule):
        raise TypeError(f"expected a Schedule, got {type(schedule).__name__}")
    batches = _Batches(schedule.n_paths, batch_size, devices, vectorize)
    prepared = _prepare_init(lik, mu, options)
    if initial_samples is not None:
        _check_initial_samples(initial_samples, prepared[0], schedule.n_paths)
    kw = {
        "run_dir": _create_output_dir(output_dir, schedule.n_paths)
        if output_dir is not None
        else None,
        "batch_size": batch_size,
        "devices": batches.devices,
        "vectorize": vectorize,
        "calculate_diagnostics": calculate_diagnostics,
        "progress": progress,
        "prepared": prepared,
    }
    if sequential:
        width = batches.bs if batch_size is not None else len(batches.devices or (None,))
        result = None
        for start in range(0, schedule.n_paths, width):
            stop = min(start + width, schedule.n_paths)
            group = _sample_group(
                key,
                lik,
                mu,
                replace(schedule, n_paths=stop - start),
                options,
                initial_samples=jax.tree_util.tree_map(
                    lambda leaf, start=start, stop=stop: (
                        jax.lax.dynamic_slice_in_dim(leaf, np.int32(start), stop - start)
                        if isinstance(leaf, jax.Array)
                        else leaf[start:stop]
                    ),
                    initial_samples,
                ),
                path_ids=np.arange(start, stop, dtype=np.int32),
                path_label=(
                    f"path {stop}/{schedule.n_paths}  "
                    if width == 1
                    else f"paths {start + 1}-{stop}/{schedule.n_paths}  "
                ),
                **kw,
            )
            result = _store_group(result, group, schedule, slice(start, stop))
            del group
        assert result is not None
    else:
        result = _sample_group(
            key, lik, mu, schedule, options, initial_samples=initial_samples, **kw
        )
    result.failures.warn("sample")
    return result


def _sample_group(
    key,
    lik: Likelihood,
    mu,
    schedule: Schedule,
    options: MGVIOptions,
    *,
    calculate_diagnostics: bool,
    progress: bool,
    run_dir: Path | None,
    initial_samples: Any,
    prepared,
    path_ids: np.ndarray | None = None,
    path_label: str = "",
    **batch_kw,
) -> Result:
    """Run one group to completion with the given global IDs, without warning."""
    state, ifail = _init(
        key,
        lik,
        mu,
        schedule.n_paths,
        schedule.tau_start,
        options,
        initial_samples=initial_samples,
        path_ids=path_ids,
        prepared=prepared,
        **batch_kw,
    )
    state, rep = advance(
        lik,
        state,
        schedule.taus,
        options,
        calculate_diagnostics=calculate_diagnostics,
        progress=progress,
        _warn=False,
        _path_label=path_label,
        _validated=True,
        **batch_kw,
    )

    def save_batch(rows, samples, failures):
        _write_samples(run_dir, samples, state, failures, rows)

    samples, frep = finalize(
        lik,
        state,
        options,
        calculate_diagnostics=calculate_diagnostics,
        progress=progress,
        _warn=False,
        _path_label=path_label,
        _validated=True,
        _on_batch=save_batch if run_dir is not None else None,
        _prior_failures=ifail + rep.failures,
        **batch_kw,
    )
    diag = rep.diagnostics.with_terminal(frep.diagnostics) if calculate_diagnostics else None
    return Result(samples, state, schedule, diag, frep.failures)


def _store_group(result: Result | None, group: Result, schedule: Schedule, rows: slice) -> Result:
    if group.state.n_paths == schedule.n_paths:
        return replace(group, schedule=schedule)

    def store(target, source):
        def write(out, values):
            if out is None:
                out = np.empty((schedule.n_paths, *values.shape[1:]), dtype=values.dtype)
            out[rows] = values
            return out

        if target is None:
            return jax.tree_util.tree_map(lambda a: write(None, a), source)
        return jax.tree_util.tree_map(write, target, source)

    source = group.state
    dest = result.state if result is not None else None
    state = replace(
        source,
        y=store(dest.y if dest else None, source.y),
        xbar=store(dest.xbar if dest else None, source.xbar),
        path_ids=store(dest.path_ids if dest else None, source.path_ids),
    )
    diag = group.diagnostics
    if diag is not None:
        prev = result.diagnostics if result is not None else None
        diag = replace(
            diag,
            ess_fraction=store(prev.ess_fraction if prev else None, diag.ess_fraction),
            newton_iter=store(prev.newton_iter if prev else None, diag.newton_iter),
            cg_newton=store(prev.cg_newton if prev else None, diag.cg_newton),
            cg_draws=store(prev.cg_draws if prev else None, diag.cg_draws),
            terminal=store(prev.terminal if prev else None, diag.terminal),
        )
    return Result(
        store(result.samples if result else None, group.samples),
        state,
        schedule,
        diag,
        store(result.failures if result else None, group.failures),
    )
