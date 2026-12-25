from collections.abc import Mapping, Sequence

import kagglehub
import numpy as np
import pandas as pd
import seaborn as sns
from kagglehub import KaggleDatasetAdapter
from matplotlib import pyplot as plt


class Dataset:
    
    def __init__(self, file_path: str, repo_name: str):
        self.file_path = file_path
        self.repo_name = repo_name

        self.dataset: pd.DataFrame = self.get_dataset()

    def get_dataset(self) -> pd.DataFrame:
        return kagglehub.load_dataset(
            KaggleDatasetAdapter.PANDAS,
            self.repo_name,
            self.file_path
        )

    @staticmethod
    def remove_features(
        df: pd.DataFrame,
        features_to_remove: Sequence[str],
    ) -> pd.DataFrame:
        return df.drop(columns=features_to_remove, errors="ignore")

    @staticmethod
    def rename_columns(
        df: pd.DataFrame,
        rename_mapping: Mapping[str, str],
    ) -> pd.DataFrame:
        return df.rename(columns=rename_mapping)

    @staticmethod
    def transform_target_to_binary(
        df: pd.DataFrame,
        threshold_value: float | str,
        target_column_name: str = "target",
        is_continuous: bool = False,
    ) -> pd.DataFrame:
        unique_vals = set(df[target_column_name].dropna().unique())
        if unique_vals and unique_vals.issubset({0, 1}):
            return df.copy()

        result = df.copy()
        
        if is_continuous:
            result[target_column_name] = (
                result[target_column_name] >= threshold_value
            ).astype(int)
        else:
            result[target_column_name] = (
                result[target_column_name] == threshold_value
            ).astype(int)

        return result

    @staticmethod
    def replace_with_nan(
        df: pd.DataFrame,
        columns_names: Sequence[str],
        value_to_replace: int | str,
    ) -> pd.DataFrame:
        result = df.copy()
        cols = list(columns_names)
        result[cols] = result[cols].replace(to_replace=value_to_replace, value=np.nan)
        return result

    @staticmethod
    def plot_distribution(df: pd.DataFrame) -> None:
        df.hist(bins=20, figsize=(20,15), color='skyblue', edgecolor='black')
        plt.suptitle('Numerical features distribution', fontsize=16)
        plt.tight_layout()
        plt.show()

        cat_cols = df.select_dtypes(include=['object', 'bool']).columns

        for col in cat_cols:
            plt.figure(figsize=(10,4))
            sns.countplot(data=df, x=col, order=df[col].value_counts().index, palette='viridis', hue=col, legend=False)
            plt.title(f'Distribution of {col}')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()