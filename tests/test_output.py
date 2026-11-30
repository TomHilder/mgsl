"""Per-path sample output and checkpoint continuation."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from problems import LinGauss, LinGaussPytree, tight_options

import mgsl


def test_saved_samples_and_checkpoints(tmp_path, key, monkeypatch):
    monkeypatch.chdir(tmp_path)
    problem = LinGaussPytree.make()
    lik, mu, opts = problem.lik(), problem.zeros(), tight_options()
    args = (key, lik, mu, mgsl.Schedule(3, 1.0, 10.0, 3), opts)
    kwargs = {"batch_size": 1, "calculate_diagnostics": False, "progress": False}
    output_dir = tmp_path / "samples"
    reference = mgsl.sample(*args, **kwargs)
    assert list(tmp_path.iterdir()) == []
    output_dir.mkdir()
    note = output_dir / "notes.txt"
    note.write_text("keep me")
    collision = output_dir / "path-2"
    collision.touch()
    with pytest.raises(FileExistsError, match="path-2"):
        mgsl.sample(*args, output_dir=output_dir, **kwargs)
    assert set(output_dir.iterdir()) == {note, collision}
    collision.unlink()
    result = mgsl.sample(*args, output_dir=output_dir, **kwargs)
    assert note.read_text() == "keep me"

    grid = mgsl.grid(result.state.tau, 100.0, 3)
    continued, _ = mgsl.advance(lik, reference.state, grid, opts, **kwargs)
    refined, _ = mgsl.finalize(lik, continued, opts, **kwargs)
    for name in result.samples:
        np.testing.assert_array_equal(result.samples[name], reference.samples[name])
    assert sorted(p.name for p in output_dir.glob("path-*")) == ["path-0", "path-1", "path-2"]
    wrong_structure = dict(zip(("different_a", "different_b"), jax.tree_util.tree_leaves(mu)))
    with pytest.raises(ValueError, match="latent structure mismatch"):
        mgsl.load_sample(output_dir / "path-0" / "sample.npz", like=wrong_structure)
    for path_id in range(3):
        path = output_dir / f"path-{path_id}"
        with np.load(path / "sample.npz", allow_pickle=False) as saved:
            for index, leaf in enumerate(jax.tree_util.tree_leaves(reference.samples)):
                np.testing.assert_array_equal(saved[f"leaf_{index}"], leaf[path_id], strict=True)
        restored = mgsl.load_sample(path / "sample.npz", like=jax.eval_shape(lambda: mu))
        for name in reference.samples:
            np.testing.assert_array_equal(
                restored[name], reference.samples[name][path_id], strict=True
            )
        assert json.loads((path / "metadata.json").read_text()) == {
            "path_id": path_id,
            "tau_final": 10.0,
            "failures": dict.fromkeys(result.failures.totals(), 0),
        }
        state = mgsl.load_state(path / "state.npz", like=mu)
        np.testing.assert_array_equal(state.y, reference.state.y[path_id : path_id + 1])
        same, _ = mgsl.finalize(lik, state, opts, **kwargs)
        state, _ = mgsl.advance(lik, state, grid, opts, **kwargs)
        sample, _ = mgsl.finalize(lik, state, opts, **kwargs)
        for name in reference.samples:
            np.testing.assert_array_equal(same[name][0], reference.samples[name][path_id])
            np.testing.assert_array_equal(sample[name][0], refined[name][path_id])

    before = {p: p.read_bytes() for p in output_dir.glob("*/*")}
    with pytest.raises(FileExistsError):
        mgsl.sample(*args, output_dir=str(output_dir), **kwargs)
    assert {p: p.read_bytes() for p in output_dir.glob("*/*")} == before


def test_saved_frozen_paths_contain_nan_and_failure_counts(tmp_path, key):
    good = LinGauss.make(d=3, n=4).lik()
    lik = mgsl.Likelihood(
        log_likelihood=lambda x: jnp.where(x[0] > 1.5, jnp.nan, good.log_likelihood(x)),
        fisher=good.fisher,
        fisher_sqrt=good.fisher_sqrt,
        data_shape=good.data_shape,
    )
    mu = jnp.array([2.0, 0.0, 0.0])
    output_dir = tmp_path / "samples"
    with pytest.warns(RuntimeWarning, match="nonfinite") as warnings:
        result = mgsl.sample(
            key,
            lik,
            mu,
            mgsl.Schedule(2, 1.0, 10.0, 3),
            tight_options(),
            output_dir=output_dir,
            sequential=True,
            progress=False,
        )
    assert len(warnings) == 1
    assert np.isnan(result.samples).all()
    np.testing.assert_array_equal(result.failures.nonfinite, [3, 3])
    for path_id in range(2):
        path = output_dir / f"path-{path_id}"
        with np.load(path / "sample.npz", allow_pickle=False) as saved:
            assert np.isnan(saved["leaf_0"]).all()
        meta = json.loads((path / "metadata.json").read_text())
        assert meta["failures"]["nonfinite"] == 3  # Both steps and the terminal fit.
        assert meta["failures"] == {
            name: int(counts[path_id]) for name, counts in result.failures._asdict().items()
        }
        assert mgsl.load_state(path / "state.npz", like=mu).n_paths == 1


def test_failed_publish_leaves_only_complete_paths(tmp_path, key, monkeypatch):
    output_dir = tmp_path / "samples"
    rename = Path.rename

    def fail_second_publish(self, target):
        if target == output_dir / "path-1":
            raise OSError("simulated rename failure")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_second_publish)
    lik = LinGauss.make(d=3, n=4).lik()
    with pytest.raises(OSError, match="simulated rename failure"):
        mgsl.sample(
            key,
            lik,
            jnp.zeros(3),
            mgsl.Schedule(2, 1.0, 10.0, 3),
            tight_options(),
            output_dir=output_dir,
            progress=False,
        )
    assert {p.name for p in output_dir.iterdir()} == {"path-0"}
    assert {p.name for p in (output_dir / "path-0").iterdir()} == {
        "sample.npz",
        "state.npz",
        "metadata.json",
    }


def test_completed_terminal_batch_survives_next_batch_failure(tmp_path, key, monkeypatch):
    from mgsl import sampler

    p = LinGauss.make(d=2, n=3)
    terminal = sampler._JITTED[sampler._terminal_kernel]
    directory = tmp_path / "run"
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            assert (directory / "path-0" / "sample.npz").is_file()
            raise RuntimeError("second terminal batch interrupted")
        return terminal(*args, **kwargs)

    monkeypatch.setitem(sampler._JITTED, sampler._terminal_kernel, interrupt)
    with pytest.raises(RuntimeError, match="second terminal batch interrupted"):
        mgsl.sample(
            key,
            p.lik(),
            jnp.asarray(p.mean),
            mgsl.Schedule(2, 1.0, 10.0, 2),
            tight_options(),
            batch_size=1,
            output_dir=directory,
            progress=False,
        )
    assert {p.name for p in directory.iterdir()} == {"path-0"}


def test_extended_dtype_round_trips(tmp_path, key):
    mu = jnp.zeros(2, dtype=jnp.bfloat16)
    lik = mgsl.gaussian(lambda x: x, mu, noise_std=1.0)
    directory = tmp_path / "run"
    cg = mgsl.CGOptions(tol=0.05, miniter=0)
    options = mgsl.MGVIOptions(1, 1, mgsl.NewtonOptions(maxiter=2, cg=cg), draw_cg=cg)
    result = mgsl.sample(
        key,
        lik,
        mu,
        mgsl.Schedule(1, 1.0, 10.0, 2),
        options,
        output_dir=directory,
        progress=False,
    )
    path = directory / "path-0"
    saved = mgsl.load_sample(path / "sample.npz", like=mu)
    np.testing.assert_array_equal(saved, result.samples[0], strict=True)
    assert saved.dtype == np.dtype(jnp.bfloat16)
    state = mgsl.load_state(path / "state.npz", like=mu)
    np.testing.assert_array_equal(state.y, result.state.y, strict=True)
    np.testing.assert_array_equal(state.xbar, result.state.xbar, strict=True)
    reloaded, _ = mgsl.finalize(lik, state, options, progress=False)
    np.testing.assert_array_equal(reloaded, result.samples, strict=True)
