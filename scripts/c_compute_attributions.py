from local_to_global_xai.config import AppConfig
from local_to_global_xai.data.pre_processing.io import (
    load_prepared_dataset,
    load_test_raw,
)
from local_to_global_xai.models.neural_net import NN
from local_to_global_xai.xai.engine import XAIEngine
from local_to_global_xai.xai.reaggregation import aggregate_attributions


def compute_att(config: AppConfig):
    data_dir = config.artifacts_dir / "datasets" / "processed" / "adult"
    
    data = load_prepared_dataset(data_dir)
    print(data.feature_map.format_summary())
    X_test_raw = load_test_raw(data_dir)
    
    model, meta = NN.from_checkpoint(
        config.artifacts_dir / "models"/ "adult"/ "best_model.pt",
        device=config.device,
    )
    model.eval()
    print(f"Caricato modello epoca {meta['best_epoch']} (val_loss={meta['best_val_loss']:.4f})")

    engine = XAIEngine(model, config.device)
    
    subset = engine.build_explain_subset(
        data=data,
        X_test_raw=X_test_raw,
        seed=config.seed,
    )
    print(f"X_explain_proc shape: {subset.X_explain_proc.shape}")
    print(
        f"Proporzione classe 1 -> Test completo: {data.y_test.mean():.4f} "
        f"| X_explain: {subset.y_explain_true.mean():.4f}"
    )
    print(f"Proporzione predetta 1 su X_explain:   {subset.explain_preds.mean():.4f}")
    
    #shap_values_proc = ...
    #agg_attr, orig_order = aggregate_attributions(
    #   attributions_proc=shap_values_proc,
    #    feature_map=data.feature_map,
    #)