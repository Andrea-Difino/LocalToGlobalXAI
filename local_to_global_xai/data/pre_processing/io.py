from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from local_to_global_xai.data.pre_processing.feature_map import FeatureReaggregationMap

DATASET_FILENAME = "dataset.npz"
FEATURE_MAP_FILENAME = "feature_map.json"
RAW_TEST_FILENAME = "X_test_raw.parquet"

@dataclass(frozen=True, slots=True)
class PreparedDataset:
    """Contenitore finale di soli dati puri + mappa feature (zero sklearn)."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    test_orig_idx: np.ndarray
    feature_map: FeatureReaggregationMap

def normalize_index(index: pd.Index) -> np.ndarray:
    """
    Evita array dtype=object (es. indici stringa) così dataset.npz resta
    sempre salvabile e caricabile con allow_pickle=False.
    """
    arr = index.to_numpy()
    if arr.dtype == object:
        return arr.astype(str)
    return arr

def save_prepared_dataset(
    data: PreparedDataset,
    X_test_raw: pd.DataFrame,
    output_dir: str | Path,
    *,
    compressed: bool = False,
) -> tuple[Path, Path, Path]:
    """
    Salva in blocco i tre artefatti allineati:
    - dataset.npz        (array numerici + test_orig_idx, zero pickle)
    - feature_map.json   (mappa riaggregazione + metadati)
    - X_test_raw.parquet (feature grezze di X_test + Index originale intatto)
    """
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    npz_path = target_dir / DATASET_FILENAME
    map_path = target_dir / FEATURE_MAP_FILENAME
    parquet_path = target_dir / RAW_TEST_FILENAME

    saver = np.savez_compressed if compressed else np.savez
    saver(
        npz_path,
        X_train = data.X_train,
        X_val = data.X_val,
        X_test = data.X_test,
        y_train = data.y_train,
        y_val = data.y_val,
        y_test = data.y_test,
        test_orig_idx=data.test_orig_idx,
    )

    X_test_raw.to_parquet(parquet_path, index=True)

    payload = {
        "shapes": {
            "X_train": list(data.X_train.shape),
            "X_val": list(data.X_val.shape),
            "X_test": list(data.X_test.shape),
            "y_train": list(data.y_train.shape),
            "y_val": list(data.y_val.shape),
            "y_test": list(data.y_test.shape),
            "X_test_raw": list(X_test_raw.shape),
        },
        "dtypes": {
            "X_train": str(data.X_train.dtype),
            "y_train": str(data.y_train.dtype),
            "X_val": str(data.X_val.dtype),
            "y_val": str(data.y_val.dtype),
            "X_test": str(data.X_test.dtype),
            "y_test": str(data.y_test.dtype),
            "test_orig_idx": str(data.test_orig_idx.dtype),
        },
        **data.feature_map.to_dict(),
    }
    map_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return npz_path, map_path, parquet_path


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
        test_orig_idx = npz["test_orig_idx"]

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
        test_orig_idx=test_orig_idx,
        feature_map=feature_map,
    )

def load_test_raw(input_dir: str | Path) -> pd.DataFrame:
    """
    Carica X_test_raw.parquet per la fase XAI e verifica l'allineamento esatto
    con test_orig_idx salvato dentro dataset.npz.
    """
    import pandas as pd

    source_dir = Path(input_dir)
    parquet_path = source_dir / RAW_TEST_FILENAME
    npz_path = source_dir / DATASET_FILENAME

    if not parquet_path.is_file():
        raise FileNotFoundError(f"File grezzo non trovato: '{parquet_path}'.")
    if not npz_path.is_file():
        raise FileNotFoundError(f"Dataset numpy non trovato: '{npz_path}'.")

    X_test_raw = pd.read_parquet(parquet_path)

    with np.load(npz_path, allow_pickle=False) as npz:
        expected_idx = npz["test_orig_idx"]

    if len(X_test_raw) != len(expected_idx) or not np.array_equal(
        normalize_index(X_test_raw.index), expected_idx
    ):
        raise ValueError(
            "X_test_raw.parquet non è allineato con dataset.npz! "
            "Riesegui scripts/a_prepare_data.py per rigenerare tutti gli artefatti insieme."
        )

    return X_test_raw