from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split


@dataclass(frozen=True, slots=True)
class SplitConfig:
    target_col: str = "target"
    test_size: float = 0.2
    random_state: int = 42
    stratify: bool = True
    target_dtype: str | None = None

@dataclass(frozen=True, slots=True)
class ProcessedDataset:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: tuple[str, ...]
    transformer: ColumnTransformer

class TabularPreprocessor:

    def __init__(self, transformer: ColumnTransformer, config: SplitConfig) -> None:
        self._base_transformer = clone(transformer)
        self.config = config
        self._fitted_transformer: ColumnTransformer | None = None

    def _split(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        if self.config.target_col not in df.columns:
            raise KeyError(
                f"Target column {self.config.target_col} not found in the DataFrame"
            )

        x = df.drop(columns=[self.config.target_col])
        y = df[self.config.target_col]

        X_train, X_val_test, y_train, y_val_test = train_test_split(
            x, y, test_size=0.2, stratify=y, random_state=self.config.random_state
        )

        X_val, X_test, y_val, y_test = train_test_split(
            X_val_test, y_val_test, test_size=0.5, stratify=y_val_test, random_state=self.config.random_state
        )

        return X_train, X_val, X_test, y_train, y_val, y_test

    def fit_transform(self, df: pd.DataFrame) -> ProcessedDataset:
        X_train, X_val, X_test, y_train, y_val, y_test = self._split(df)

        transformer = clone(self._base_transformer)

        X_train_proc = transformer.fit_transform(X_train)
        X_val_proc = transformer.transform(X_val)
        X_test_proc = transformer.transform(X_test)
        self._fitted_transformer = transformer

        y_train_arr = self._convert_target(y_train)
        y_val_arr = self._convert_target(y_val)
        y_test_arr = self._convert_target(y_test)

        feature_names = tuple(str(name) for name in transformer.get_feature_names_out())

        return ProcessedDataset(
            X_train=X_train_proc,
            X_val=X_val_proc,
            X_test=X_test_proc,
            y_train=y_train_arr,
            y_val=y_val_arr,
            y_test=y_test_arr,
            feature_names=feature_names,
            transformer=transformer
        )

    #def transform(self, X_new: pd.DataFrame) -> np.ndarray:
    #    if self._fitted_transformer is None:
    #       raise RuntimeError(
    #           "Call fit_transform() before invoking transform()"
    #        )
    #    raw = self._fitted_transformer.transform(X_new)
    #    return np.asarray(raw, dtype="float32")

    def _convert_target(self, target: pd.Series) -> np.ndarray:
        if self.config.target_dtype is not None:
            return target.to_numpy(dtype=self.config.target_dtype)
        return target.to_numpy()