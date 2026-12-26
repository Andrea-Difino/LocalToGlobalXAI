import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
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

    def plot_training_curves():
        ...

    def plot_confusion_matrices():
        ...