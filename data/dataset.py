from collections.abc import Mapping, Sequence

import kagglehub
import pandas as pd
from kagglehub import KaggleDatasetAdapter


class Dataset:
    
    def __init__(self, file_path: str, repo_name: str):
        self.file_path = file_path
        self.repo_name = repo_name

        self.dataset: pd.DataFrame = self.get_dataset()

    def get_dataset(self) -> pd.DataFrame:
        dataset = kagglehub.load_dataset(
            KaggleDatasetAdapter.PANDAS,
            self.repo_name,
            self.file_path
        )

        return dataset

    def remove_features(self, features_to_remove: Sequence[str]) -> pd.DataFrame:
        return self.dataset.drop(columns=features_to_remove, errors="ignore")

    def rename_columns(self, rename_mapping: Mapping[str, str]) -> pd.DataFrame:
        return self.dataset.rename(columns=rename_mapping)