from local_to_global_xai.config import AppConfig
from local_to_global_xai.data.pre_processing.io import load_prepared_dataset
from local_to_global_xai.models.neural_net import NN
from local_to_global_xai.xai.reaggregation import aggregate_attributions


def compute_att(config: AppConfig):
    data = load_prepared_dataset(config.artifacts_dir / "datasets" / "processed" / "adult")
    print(data.feature_map.format_summary())

    model, meta = NN.from_checkpoint(
        config.artifacts_dir / "models"/ "adult"/ "best_model.pt",
        device=config.device,
    )
    print(f"Caricato modello epoca {meta['best_epoch']} (val_loss={meta['best_val_loss']:.4f})")

    #shap_values_proc = ...
    #agg_attr, orig_order = aggregate_attributions(
    #   attributions_proc=shap_values_proc,
    #    feature_map=data.feature_map,
    #)