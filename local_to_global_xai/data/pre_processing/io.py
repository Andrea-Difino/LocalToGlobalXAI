from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from local_to_global_xai.data.pre_processing.feature_map import FeatureReaggregationMap

DATASET_FILENAME = "dataset.npz"
FEATURE_MAP_FILENAME = "feature_map.json"


@dataclass(frozen=True, slots=True)
class PreparedDataset:
    """Contenitore finale di soli dati puri + mappa feature (zero sklearn)."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_map: FeatureReaggregationMap


def save_prepared_dataset(
    data: PreparedDataset,
    output_dir: str | Path,
    *,
    compressed: bool = False,
) -> tuple[Path, Path]:

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    npz_path = target_dir / DATASET_FILENAME
    map_path = target_dir / FEATURE_MAP_FILENAME

    saver = np.savez_compressed if compressed else np.savez
    saver(
        npz_path,
        X_train = data.X_train,
        X_val = data.X_val,
        X_test = data.X_test,
        y_train = data.y_train,
        y_val = data.y_val,
        y_test = data.y_test,
    )

    payload = {
        "shapes": {
            "X_train": list(data.X_train.shape),
            "X_test": list(data.X_test.shape),
            "y_train": list(data.y_train.shape),
            "y_test": list(data.y_test.shape),
        },
        "dtypes": {
            "X_train": str(data.X_train.dtype),
            "y_train": str(data.y_train.dtype),
        },
        **data.feature_map.to_dict(),
    }
    map_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return npz_path, map_path


def load_prepared_dataset(input_dir: str | Path) -> PreparedDataset:
    source_dir = Path(input_dir)
    npz_path = source_dir / DATASET_FILENAME
    map_path = source_dir / FEATURE_MAP_FILENAME

    if not npz_path.is_file() or not map_path.is_file():
        raise FileNotFoundError(
            f"Artefatti incompleti in '{source_dir}'. "
            f"Attesi '{DATASET_FILENAME}' e '{FEATURE_MAP_FILENAME}'."
        )

    payload = json.loads(map_path.read_text(encoding="utf-8"))
    feature_map = FeatureReaggregationMap.from_dict(payload)

    with np.load(npz_path, allow_pickle=False) as npz:
        X_train = npz["X_train"]
        X_val = npz["X_val"]
        X_test = npz["X_test"]
        y_train = npz["y_train"]
        y_val = npz["y_val"]
        y_test = npz["y_test"]

    if (
        X_train.shape[1] != feature_map.n_proc_features
        or X_test.shape[1] != feature_map.n_proc_features
    ):
        raise ValueError(
            f"Disallineamento: X_train={X_train.shape}, X_test={X_test.shape}, "
            f"ma feature_map dichiara {feature_map.n_proc_features} colonne."
        )

    return PreparedDataset(
        X_train=X_train,
        X_val = X_val,
        X_test=X_test,
        y_train=y_train,
        y_val = y_val,
        y_test=y_test,
        feature_map=feature_map,
    )