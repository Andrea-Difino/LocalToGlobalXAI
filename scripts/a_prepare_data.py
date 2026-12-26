from pathlib import Path

import pandas as pd

from local_to_global_xai.config import AppConfig
from local_to_global_xai.data.dataset import Dataset
from local_to_global_xai.data.pre_processing.io import (
    save_prepared_dataset,
)
from local_to_global_xai.data.pre_processing.recipes import build_adult_preprocessor
from local_to_global_xai.data.pre_processing.runner import (
    SplitConfig,
    TabularPreprocessor,
)


def data_cleaning() -> None:
    adult_census_data = Dataset("adult.csv", "uciml/adult-census-income")

    dataset = (
        adult_census_data.dataset
        .pipe(Dataset.remove_features, features_to_remove=["fnlwgt", "education"])
        .pipe(Dataset.rename_columns, rename_mapping={"income": "target"})
    )

    print("===TARGET DISTRIBUTION===\n", dataset["target"].value_counts(normalize=False))
    #Dataset.plot_distribution(dataset)

    dataset = (
        dataset
        .pipe(Dataset.transform_target_to_binary, threshold_value = ">50K")
        .pipe(
            Dataset.replace_with_nan, 
            columns_names = ['occupation', "workclass", "native.country"], 
            value_to_replace="?"
        )
    )

    output_path = Path("./artifacts/datasets/adult_census_cleaned.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_path, index=False)



def pre_processing(config: AppConfig, needs_cleaning: bool = False) -> None:
    if needs_cleaning:
        data_cleaning()

    dataset = pd.read_csv(Path("./artifacts/datasets/adult_census_cleaned.csv"))

    processed, X_test_df = TabularPreprocessor(
        transformer=build_adult_preprocessor(),
        config=SplitConfig(target_col="target", test_size=0.2, random_state=config.seed, stratify=True)
    ).fit_transform(dataset)

    save_prepared_dataset(processed, X_test_df, config.artifacts_dir / "datasets" / "processed" / "adult")

    print(f"Shape train: {processed.X_train.shape} | Shape val: {processed.X_val.shape} | Shape test: {processed.X_test.shape}")



if __name__ == "__main__":
    data_cleaning()