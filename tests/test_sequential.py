"""Grouped execution and reproducibility across batch sizes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from problems import LinGauss, LinGaussPytree, tight_options

import mgsl
from mgsl import sampler


def test_sequential_finishes_active_group_before_starting_next(key, tmp_path, monkeypatch):
    problem = LinGaussPytree.make()
    mu = problem.zeros()
    draws = jax.tree_util.tree_map(
        lambda leaf: (
            jnp.linspace(-0.5, 0.5, 16).reshape((16,) + (1,) * leaf.ndim) + jnp.zeros_like(leaf)
        ),
        mu,
    )
    schedule = mgsl.Schedule(16, 1.0, 10.0, 2)
    args = (key, problem.lik(), mu, schedule, tight_options())
    kw = {"initial_samples": draws, "progress": False}
    reference = mgsl.sample(*args, **kw)
    run_dir = tmp_path / "run"
    init = sampler._init
    starts = []

    def check_group(*args, path_ids, **kwargs):
        start = int(path_ids[0])
        starts.append(path_ids.tolist())
        assert {p.name for p in run_dir.iterdir()} == {f"path-{i}" for i in range(start)}
        if start:
            first = run_dir / "path-0"
            saved = mgsl.load_sample(first / "sample.npz", like=mu)
            jax.tree_util.tree_map(
                lambda actual, expected: np.testing.assert_allclose(
                    actual, expected[0], rtol=1e-8, atol=1e-10
                ),
                saved,
                reference.samples,
            )
            assert mgsl.load_state(first / "state.npz", like=mu).tau == schedule.tau_final
        return init(*args, path_ids=path_ids, **kwargs)

    monkeypatch.setattr(sampler, "_init", check_group)
    result = mgsl.sample(*args, batch_size=8, sequential=True, output_dir=run_dir, **kw)
    assert starts == [list(range(8)), list(range(8, 16))]
    assert len(list(run_dir.iterdir())) == 16
    assert result.schedule is schedule
    np.testing.assert_array_equal(result.state.path_ids, np.arange(16))
    for actual, expected in (
        (result.samples, reference.samples),
        (result.state.y, reference.state.y),
        (result.state.xbar, reference.state.xbar),
        (result.diagnostics.ess_fraction, reference.diagnostics.ess_fraction),
        (result.diagnostics.terminal, reference.diagnostics.terminal),
        (result.failures, reference.failures),
    ):
        jax.tree_util.tree_map(
            lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-10),
            actual,
            expected,
        )


@pytest.mark.parametrize("impl", ["rbg", "unsafe_rbg"])
def test_vectorized_rbg_is_independent_of_groups(impl, tmp_path):
    p = LinGauss.make(d=2, n=3)
    lik, mu, options = p.lik(), jnp.asarray(p.mean), tight_options()
    schedule = mgsl.Schedule(3, 1.0, 10.0, 2)
    args = (jax.random.key(0, impl=impl), lik, mu, schedule, options)
    kw = {"initial_samples": jnp.zeros((3, 2)), "vectorize": True, "progress": False}
    ref = mgsl.sample(*args, **kw)
    directory = tmp_path / "samples"
    out = mgsl.sample(*args, sequential=True, batch_size=2, output_dir=directory, **kw)
    np.testing.assert_allclose(out.samples, ref.samples, rtol=1e-8, atol=1e-10)
    saved = mgsl.load_state(directory / "path-1" / "state.npz", like=mu)
    continued, _ = mgsl.finalize(lik, saved, options, vectorize=True, progress=False)
    np.testing.assert_allclose(continued[0], ref.samples[1], rtol=1e-8, atol=1e-10)
