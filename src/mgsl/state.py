"""Sampler state, and saving and loading it."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from . import _tree

__all__ = ["SLState", "load_state", "save_state"]

FORMAT_VERSION = 2


@dataclass(frozen=True)
class SLState:
    """State of a set of localisation paths at one observation time.

    It holds everything needed to continue the paths: :func:`mgsl.advance` continues them and
    :func:`mgsl.finalize` draws samples from them. Random numbers are derived from the run's
    key, the global path ID and the global step, so a run split into several :func:`mgsl.advance`
    calls gives the samples of one uninterrupted run over the same grid points with the same
    options (bit for bit with the same ``batch_size``, ``devices`` and ``vectorize``; to
    rounding otherwise).

    Attributes
    ----------
    y : numpy.ndarray
        ``(n_paths, d)``: the accumulated localisation observation of each path (flat latent).
    xbar : numpy.ndarray
        ``(n_paths, d)``: the centre of each path's most recent local fit, the warm start of
        the next.
    tau : float
        Localisation time.
    step : int
        Number of steps taken since the start.
    key_data : numpy.ndarray
        Raw data of the run's random key.
    key_impl : str
        Name of the key's PRNG implementation.
    struct : pytree of jax.ShapeDtypeStruct
        Structure of the latent.
    path_ids : numpy.ndarray or None
        Global path IDs, in row order. None uses consecutive IDs starting at zero.
    """

    y: np.ndarray
    xbar: np.ndarray
    tau: float
    step: int
    key_data: np.ndarray
    key_impl: str
    struct: Any
    path_ids: np.ndarray | None = None

    @property
    def n_paths(self) -> int:
        return int(self.y.shape[0])

    @property
    def d(self) -> int:
        return int(self.y.shape[1])

    @property
    def key(self) -> jax.Array:
        return jax.random.wrap_key_data(jnp.asarray(self.key_data), impl=self.key_impl)

    def __repr__(self):
        return f"SLState(n_paths={self.n_paths}, d={self.d}, tau={self.tau:.6g}, step={self.step})"


def _struct_meta(struct) -> tuple[str, list, list]:
    leaves, treedef = jax.tree_util.tree_flatten(struct)
    dtypes = [np.dtype(s.dtype) for s in leaves]
    names = [dtype.name if dtype.isbuiltin == 2 else dtype.str for dtype in dtypes]
    return str(treedef), [list(s.shape) for s in leaves], names


def _check_struct_meta(meta, treedef, shapes, dtypes=None):
    if meta["treedef"] != str(treedef):
        raise ValueError(
            f"latent structure mismatch: file has {meta['treedef']}, like= has {treedef}"
        )
    if meta["shapes"] != shapes:
        raise ValueError(
            f"latent leaf mismatch: file has shapes {meta['shapes']}, like= has {shapes}"
        )
    if dtypes is not None and meta["dtypes"] != dtypes:
        raise ValueError(
            f"latent leaf mismatch: file has dtypes {meta['dtypes']}, like= has {dtypes}"
        )


def _archive_array(name: str, array: np.ndarray) -> dict[str, np.ndarray]:
    array = np.asarray(array)
    if array.dtype.isbuiltin != 2:
        return {name: array}
    # NumPy's NPY header records extended JAX dtypes as opaque bytes.
    return {
        name: array.view(f"V{array.dtype.itemsize}"),
        f"{name}_dtype": np.asarray(array.dtype.name),
    }


def _read_array(archive, name: str) -> np.ndarray:
    array = archive[name]
    dtype_name = f"{name}_dtype"
    if dtype_name not in archive:
        return array
    dtype = np.dtype(str(archive[dtype_name]))
    if dtype.isbuiltin != 2 or array.dtype != np.dtype(f"V{dtype.itemsize}"):
        raise ValueError(f"invalid stored dtype for {name}: {dtype}")
    return array.view(dtype)


def save_state(path: str | os.PathLike, state: SLState) -> None:
    """Save a state to an ``.npz`` file (written to a temporary file, then renamed, so an
    existing file is never left half-written).

    The file stores the arrays, the observation time and step, the key, any explicit path IDs,
    and the latent's structure, shapes and dtypes, which :func:`load_state` checks.
    """
    treedef, shapes, dtypes = _struct_meta(state.struct)
    path = os.fspath(path)
    tmp = path + ".tmp"
    version = 1 if state.path_ids is None else FORMAT_VERSION
    extra = {} if state.path_ids is None else {"path_ids": np.asarray(state.path_ids)}
    with open(tmp, "wb") as f:
        np.savez(
            f,
            format_version=np.asarray(version),
            tau=np.asarray(state.tau, np.float64),
            step=np.asarray(state.step, np.int64),
            key_data=np.asarray(state.key_data),
            key_impl=np.asarray(state.key_impl),
            meta=np.asarray(json.dumps({"treedef": treedef, "shapes": shapes, "dtypes": dtypes})),
            **_archive_array("y", state.y),
            **_archive_array("xbar", state.xbar),
            **extra,
        )
    os.replace(tmp, path)  # atomic: a crash mid-write leaves the previous file intact


def load_state(path: str | os.PathLike, like: Any) -> SLState:
    """Load a state saved by :func:`save_state`.

    Version 1 files use row indices as path IDs.

    Parameters
    ----------
    path : str or path-like
    like : pytree
        A latent (arrays or ``jax.ShapeDtypeStruct``) with the structure the state was made
        with; it restores the pytree structure.

    Raises
    ------
    ValueError
        If the file's format version, structure, shapes or dtypes do not match.
    """
    with np.load(path, allow_pickle=False) as f:
        version = int(f["format_version"])
        if version not in (1, FORMAT_VERSION):
            raise ValueError(
                f"state file format version {version}, this mgsl reads versions 1 and "
                f"{FORMAT_VERSION}"
            )
        meta = json.loads(str(f["meta"]))
        struct = _tree.latent_struct(like)
        treedef, shapes, dtypes = _struct_meta(struct)
        _check_struct_meta(meta, treedef, shapes, dtypes)
        return SLState(
            y=_read_array(f, "y"),
            xbar=_read_array(f, "xbar"),
            tau=float(f["tau"]),
            step=int(f["step"]),
            key_data=f["key_data"],
            key_impl=str(f["key_impl"]),
            struct=struct,
            path_ids=f["path_ids"] if version == FORMAT_VERSION else None,
        )
