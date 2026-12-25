from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler, StandardScaler

from .blocks import (
    make_categorical_pipeline,
    make_log_scaled_pipeline,
)


def build_adult_preprocessor() -> ColumnTransformer:
    skewed_zero_cols = ['capital.gain', 'capital.loss']
    age_col = ['age']
    hours_col = ['hours.per.week']
    ord_num_cols = ['education.num']
    cat_cols = ['workclass', 'marital.status', 'occupation', 'relationship', 'race', 'sex']
    country_col = ["native.country"]

    return ColumnTransformer(
        transformers=[
            ("capital", make_log_scaled_pipeline(), skewed_zero_cols),
            ("age", StandardScaler(), age_col),
            ("hours", RobustScaler(), hours_col),
            ("edu", StandardScaler(), ord_num_cols),
            ("cat", make_categorical_pipeline(), cat_cols),
            (
                "country",
                make_categorical_pipeline(min_frequency=80),
                country_col,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

def build_second_dataset_preprocessor() -> ColumnTransformer:
    #TODO creare il trasformer per il secondo dataset
    ...

