import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)


def make_log_scaled_pipeline(
    scaler: StandardScaler | RobustScaler | None = None
) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "log1p",
                FunctionTransformer(np.log1p, feature_names_out="one-to-one")
            ),
            ("scaler", scaler if scaler is not None else StandardScaler())
        ]
    )

def make_categorical_pipeline(
    fill_value: str = "Missing",
    min_frequency: float | None = None
) -> Pipeline:
    handle_unknown = (
        "infrequent_if_exist" if min_frequency is not None else "ignore"
    )
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=fill_value)),
            (
                "encoder",
                OneHotEncoder(
                    min_frequency=min_frequency,
                    handle_unknown=handle_unknown,
                    sparse_output=False
                )
            )
        ]
    )