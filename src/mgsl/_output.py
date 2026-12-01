"""Write a completed sample and its checkpoint together."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import numpy as np

from .state import _archive_array, _check_struct_meta, _read_array, _struct_meta, save_state


def _available_path(directory: Path, path_id: int) -> Path:
    path = directory / f"path-{path_id}"
    if os.path.lexists(path):
        raise FileExistsError(f"sample output already exists: {path}")
    return path


def _create_output_dir(output_dir: str | os.PathLike[str], n_paths: int) -> Path:
    """Create or validate the directory before starting the run."""
    path = Path(output_dir)
    path.mkdir(exist_ok=True)
    for path_id in range(n_paths):
        _available_path(path, path_id)
    return path


def _write_samples(output_dir: Path, samples, state, failures, rows: slice) -> None:
    """Publish one directory per row of a completed group of paths."""
    leaves = jax.tree_util.tree_leaves(samples)
    failures = failures._asdict()
    treedef, shapes, dtypes = _struct_meta(state.struct)
    sample_meta = np.asarray(json.dumps({"treedef": treedef, "shapes": shapes, "dtypes": dtypes}))
    for row, index in enumerate(range(rows.start, rows.stop)):
        path_id = index if state.path_ids is None else state.path_ids[index]
        target = _available_path(output_dir, path_id)
        path_row = slice(index, index + 1)
        checkpoint = replace(
            state,
            y=state.y[path_row],
            xbar=state.xbar[path_row],
            path_ids=np.asarray([path_id], dtype=np.int32),
        )
        metadata = {
            "path_id": int(path_id),
            "tau_final": state.tau,
            "failures": {name: int(counts[row]) for name, counts in failures.items()},
        }
        with TemporaryDirectory(dir=output_dir, prefix=".sample-") as staging:
            # Move the child so the temporary directory can always be cleaned up.
            pending = Path(staging) / target.name
            pending.mkdir()
            arrays = {}
            for index, leaf in enumerate(leaves):
                arrays.update(_archive_array(f"leaf_{index}", leaf[row]))
            np.savez(pending / "sample.npz", meta=sample_meta, **arrays)
            save_state(pending / "state.npz", checkpoint)
            (pending / "metadata.json").write_text(json.dumps(metadata) + "\n", encoding="utf-8")
            pending.rename(target)


def load_sample(path: str | os.PathLike[str], like):
    """Load one ``sample.npz`` written by ``mgsl.sample(..., output_dir=...)``.

    Pass a latent or a pytree of ``jax.ShapeDtypeStruct`` as ``like`` to supply the
    original sample structure and leaf shapes. MGSL checks them against the archive
    metadata when present. Returned NumPy arrays keep their saved dtypes and have no
    leading path axis.
    """
    leaves, treedef = jax.tree_util.tree_flatten(like)
    shapes = [list(np.shape(leaf)) for leaf in leaves]
    with np.load(path, allow_pickle=False) as archive:
        if "meta" in archive:
            _check_struct_meta(json.loads(str(archive["meta"])), treedef, shapes)
        if sum(name.startswith("leaf_") and name[5:].isdigit() for name in archive.files) != len(
            leaves
        ):
            raise ValueError("saved sample has a different number of leaves than like")
        arrays = [_read_array(archive, f"leaf_{index}") for index in range(len(leaves))]
    for index, (array, shape) in enumerate(zip(arrays, shapes)):
        if array.shape != tuple(shape):
            raise ValueError(
                f"saved sample leaf {index} has shape {array.shape}, expected {tuple(shape)}"
            )
    return jax.tree_util.tree_unflatten(treedef, arrays)
