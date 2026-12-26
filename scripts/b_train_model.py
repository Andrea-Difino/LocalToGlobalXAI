from torch import nn
from torch.optim import AdamW

from local_to_global_xai.config import AppConfig, seed_everything
from local_to_global_xai.data.pre_processing.io import load_prepared_dataset
from local_to_global_xai.models.neural_net import NN, NNConfig
from local_to_global_xai.training.trainer import Trainer
from local_to_global_xai.training.visualizer import TrainVisualizer


def train_model(config: AppConfig):
    data = load_prepared_dataset(config.artifacts_dir / "datasets" / "processed" / "adult")
    seed_everything(config.seed, config.device)

    train_loader = Trainer.make_loader(data.X_train, data.y_train, shuffle=True)
    val_loader = Trainer.make_loader(data.X_val, data.y_val)
    test_loader = Trainer.make_loader(data.X_test, data.y_test)

    model = NN(
        NNConfig(
            n_in=data.X_train.shape[1],
            hidden_dim=32,
            dropout=.2,
            num_classes=2
        )
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    trainer = Trainer(model, config.device, criterion, optimizer, config.artifacts_dir / "models" / "adult" / "best_model.pt")
    history = trainer.train_and_validate(train_loader, val_loader, 150, patience=7)

    test_loss, y_true, y_pred, y_probs = trainer.predict_on_loader(test_loader)

    TrainVisualizer.print_report(test_loss, y_true, y_pred, y_probs)
    TrainVisualizer.plot_training_curves(history)
    TrainVisualizer.plot_confusion_matrices(y_true, y_pred)