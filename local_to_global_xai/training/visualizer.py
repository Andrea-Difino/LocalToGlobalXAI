import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    roc_auc_score,
)


class TrainVisualizer:

    @staticmethod
    def print_report(test_loss: float, y_true: np.ndarray, y_pred: np.ndarray, y_probs: np.ndarray):
        test_acc = (y_true == y_pred).mean()
        test_auc = roc_auc_score(y_true, y_probs)
                
        print("\n" + "=" * 60)
        print(f"RISULTATI TEST SET -> Loss: {test_loss:.4f} | Accuracy: {test_acc:.4f} | ROC-AUC (OvR): {test_auc:.4f}")
        print("=" * 60)
        print(classification_report(y_true, y_pred, digits=4))

    @staticmethod
    def plot_training_curves(history: dict):
        epochs_range = range(1, len(history["train_loss"]) + 1)
        _, axes = plt.subplots(1, 2, figsize=(13, 4.5))

        axes[0].plot(epochs_range, history["train_loss"], label="Train Loss", marker="o", markersize=3)
        axes[0].plot(epochs_range, history["val_loss"], label="Validation Loss", marker="o", markersize=3)
        axes[0].set_title("Cross-Entropy Loss per Epoca")
        axes[0].set_xlabel("Epoca")
        axes[0].set_ylabel("Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(epochs_range, history["train_acc"], label="Train Accuracy", marker="o", markersize=3)
        axes[1].plot(epochs_range, history["val_acc"], label="Validation Accuracy", marker="o", markersize=3)
        axes[1].set_title("Accuracy per Epoca")
        axes[1].set_xlabel("Epoca")
        axes[1].set_ylabel("Accuracy")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_confusion_matrices(y_true: np.ndarray, y_pred: np.ndarray):
        _, axes = plt.subplots(1, 2, figsize=(13, 5))

        ConfusionMatrixDisplay.from_predictions(
            y_true,
            y_pred,
            display_labels=[0,1],
            cmap="Blues",
            ax=axes[0],
        )
        axes[0].set_title("Confusion Matrix (Conteggi assoluti)")

        ConfusionMatrixDisplay.from_predictions(
            y_true,
            y_pred,
            display_labels=[0,1],
            normalize="true",
            values_format=".2f",
            cmap="Blues",
            ax=axes[1],
        )
        axes[1].set_title("Confusion Matrix (Normalizzata per classe reale)")

        plt.tight_layout()
        plt.show()