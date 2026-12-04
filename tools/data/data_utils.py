"""Pickle dataset utilities."""
from __future__ import annotations

from pathlib import Path
import pickle
from typing import Any

import numpy as np


def check_extension(filename: str) -> str:
    """Ensure the filename ends with .pkl."""
    return filename if filename.endswith(".pkl") else f"{filename}.pkl"


def save_dataset(dataset: Any, filename: str) -> Path:
    """Serialize a dataset to a pickle file."""
    path = Path(check_extension(filename))
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(dataset, f, pickle.HIGHEST_PROTOCOL)
    return path


def load_dataset(filename: str) -> Any:
    """Load a dataset from a pickle file."""
    path = Path(check_extension(filename))
    with open(path, "rb") as f:
        return pickle.load(f)


def _normalize_graph_array(graph_data: Any) -> np.ndarray:
    """Normalize graph data to numpy array with shape [B, N, 2]."""
    if isinstance(graph_data, np.ndarray):
        graph_array = graph_data.astype(np.float32, copy=False)
    else:
        graph_array = np.asarray(graph_data, dtype=np.float32)

    if graph_array.ndim == 2 and graph_array.shape[-1] == 2:
        graph_array = graph_array[None, ...]

    if graph_array.ndim != 3 or graph_array.shape[-1] != 2:
        raise ValueError(
            "Graph dataset must have shape [N, 2] or [B, N, 2], "
            f"got {graph_array.shape}"
        )

    return graph_array


def _select_mapping_value(
    mapping: dict[str, Any],
    key: str | None,
    *,
    source_name: str,
    missing_key_label: str,
) -> Any:
    if key is None:
        if len(mapping) != 1:
            raise ValueError(
                f"{source_name} contains multiple fields; provide `key` explicitly."
            )
        return next(iter(mapping.values()))

    if key not in mapping:
        raise KeyError(
            f"Key '{key}' not found in {missing_key_label}. "
            f"Available keys: {list(mapping.keys())}"
        )
    return mapping[key]


def _load_npz_graph_data(path: Path, key: str | None) -> Any:
    with np.load(path) as npz_data:
        mapping = {name: npz_data[name] for name in npz_data.files}
    return _select_mapping_value(
        mapping,
        key,
        source_name="NPZ",
        missing_key_label="NPZ",
    )


def _load_pickle_graph_data(path: Path, key: str | None) -> Any:
    raw_data = load_dataset(str(path))
    if not isinstance(raw_data, dict):
        return raw_data
    return _select_mapping_value(
        raw_data,
        key,
        source_name="Pickle",
        missing_key_label="dataset",
    )


def _load_graph_data(path: Path, key: str | None) -> Any:
    suffix = path.suffix.lower()
    if suffix == ".npz":
        return _load_npz_graph_data(path, key)
    if suffix == ".npy":
        return np.load(path)
    return _load_pickle_graph_data(path, key)


def _apply_offset(graph_array: np.ndarray, offset: int) -> np.ndarray:
    if offset < 0:
        raise ValueError(f"offset must be >= 0, got {offset}")
    if offset > graph_array.shape[0]:
        raise ValueError(
            f"offset ({offset}) exceeds dataset size ({graph_array.shape[0]})"
        )
    return graph_array[offset:]


def _apply_num_samples(
    graph_array: np.ndarray,
    num_samples: int | None,
) -> np.ndarray:
    if num_samples is None:
        return graph_array
    if num_samples < 0:
        raise ValueError(f"num_samples must be >= 0, got {num_samples}")
    return graph_array[:num_samples]


def _apply_city_num(graph_array: np.ndarray, city_num: int | None) -> np.ndarray:
    if city_num is None:
        return graph_array
    if city_num <= 0:
        raise ValueError(f"city_num must be > 0, got {city_num}")
    if graph_array.shape[1] < city_num:
        raise ValueError(
            f"Dataset city count ({graph_array.shape[1]}) is smaller than city_num ({city_num})"
        )
    return graph_array[:, :city_num, :]


def load_graph_dataset(
    filename: str,
    key: str | None = None,
    *,
    offset: int = 0,
    num_samples: int | None = None,
    city_num: int | None = None,
) -> np.ndarray:
    """Load graph dataset from pickle/npy/npz and normalize to [B, N, 2]."""
    graph_array = _normalize_graph_array(_load_graph_data(Path(filename), key))
    graph_array = _apply_offset(graph_array, offset)
    graph_array = _apply_num_samples(graph_array, num_samples)
    graph_array = _apply_city_num(graph_array, city_num)
    return graph_array
