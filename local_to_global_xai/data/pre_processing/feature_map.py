from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self

if TYPE_CHECKING:
    from sklearn.compose import ColumnTransformer

@dataclass(frozen=True, slots=True)
class FeatureReaggregationMap:
    feature_idx_map: dict[str, tuple[int, ...]]
    feature_name_map: dict[str, tuple[str, ...]]
    orig_feature_order: tuple[str, ...]
    proc_feature_names: tuple[str, ...]

    @property
    def n_proc_features(self) -> int:
        return len(self.proc_feature_names)

    @property
    def n_orig_features(self) -> int:
        return len(self.orig_feature_order)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_proc_features": self.n_proc_features,
            "n_orig_features": self.n_orig_features,
            "orig_feature_order": list(self.orig_feature_order),
            "proc_feature_names": list(self.proc_feature_names),
            "feature_idx_map": {k: list(v) for k, v in self.feature_idx_map.items()},
            "feature_name_map": {k: list(v) for k, v in self.feature_name_map.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        return cls(
            feature_idx_map={
                k: tuple(int(i) for i in v)
                for k, v in data["feature_idx_map"].items()
            },
            feature_name_map={
                k: tuple(str(n) for n in v)
                for k, v in data["feature_name_map"].items()
            },
            orig_feature_order=tuple(str(f) for f in data["orig_feature_order"]),
            proc_feature_names=tuple(str(n) for n in data["proc_feature_names"]),
        )
    
    def format_summary(self) -> str:
        lines = [
            (f"Preprocessed columns: {self.n_proc_features} "
            f"-> Aggregate features: {self.n_orig_features}\n")
        ]
        for feat in self.orig_feature_order:
            idxs = self.feature_idx_map[feat]
            preview = list(self.feature_name_map[feat][:2])
            lines.append(f"  {feat:20s} -> {len(idxs):2d} col. | es.: {preview}")
        return "\n".join(lines)

def build_feature_reaggregation_map(
    preprocessor: ColumnTransformer
) -> FeatureReaggregationMap:
    proc_feature_names = tuple(str(n) for n in preprocessor.get_feature_names_out())

    transformer_cols: dict[str, list[str]] = {}
    for t_name, trans, cols in preprocessor.transformers_:
        if trans == "drop":
            continue
        transformer_cols[t_name] = [cols] if isinstance(cols, str) else list(cols)

    all_candidate_cols = [c for cols in transformer_cols.values() for c in cols]
    raw_idx_map: dict[str, list[int]] = {}
    raw_name_map: dict[str, list[str]] = {}

    for idx, full_name in enumerate(proc_feature_names):
        prefix, sep, rest = full_name.partition("__")
        if sep and prefix in transformer_cols:
            inner_name = rest
            candidate_cols = transformer_cols[prefix]
        else:
            inner_name = full_name
            candidate_cols = all_candidate_cols

        parent: str | None = None

        if sep and prefix in transformer_cols and len(candidate_cols) == 1:
            parent = candidate_cols[0]
        elif inner_name in candidate_cols:
            parent = inner_name
        else:
            for col in sorted(candidate_cols, key=len, reverse=True):
                if inner_name.startswith(f"{col}_"):
                    parent = col
                    break

        if parent is None:
            raise ValueError(
                f"Impossible to associate '{full_name}' back to a original feature"
            )

        raw_idx_map.setdefault(parent, []).append(idx)
        raw_name_map.setdefault(parent, []).append(full_name)

    return FeatureReaggregationMap(
        feature_idx_map={k: tuple(v) for k, v in raw_idx_map.items()},
        feature_name_map={k: tuple(v) for k, v in raw_name_map.items()},
        orig_feature_order=tuple(raw_idx_map.keys()),
        proc_feature_names=proc_feature_names,
    )