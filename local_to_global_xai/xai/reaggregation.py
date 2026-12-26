from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from local_to_global_xai.data.pre_processing.feature_map import (
        FeatureReaggregationMap,
    )

def aggregate_attributions(
    attributions_proc: np.ndarray,
    feature_map: FeatureReaggregationMap,
    feature_order: tuple[str,...] | list[str] | None = None
) -> tuple[np.ndarray, list[str]]:
    """
    Sum the attributions of the transformed dummy columns back to the original features. 
    """
    arr = np.asarray(attributions_proc, dtype=np.float64)
    if arr.ndim not in (1,2):
        raise ValueError(f"Expected 1D or 2D array but got {arr.shape}")

    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[np.newaxis, :]

    if arr.shape[1] != feature_map.n_proc_features:
        raise ValueError(
            f"Attributions have shape {arr.shape[1]}"
            f"but feature map has {feature_map.n_proc_features}"
        )

    order = (
        list(feature_order)
        if feature_order is not None
        else list(feature_map.orig_feature_order)
    )

    agg = np.column_stack(
        [arr[:, list(feature_map.feature_idx_map[feat])].sum(axis=1) for feat in order]
    )
    return (agg[0], order) if is_1d else (agg, order)