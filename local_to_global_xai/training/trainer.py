from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

from local_to_global_xai.config import Device
from local_to_global_xai.models.neural_net import NN

BATCH_SIZE: int = 256

class Trainer:

    def __init__(self, model: NN, device: Device, criterion, optimizer, checkpoint_path: str | Path | None = None):
        self.model = model.to(device)
        self.device = device
        self.criterion = criterion
        self.optimizer = optimizer
        self.checkpoint_path = checkpoint_path

    @staticmethod
    def make_loader(X_data: np.ndarray, y_data: np.ndarray, shuffle: bool = False):
        X_tensor = torch.tensor(np.asarray(X_data), dtype=torch.float32)
        y_tensor = torch.tensor(np.asarray(y_data, dtype=np.int64), dtype=torch.long)
        return DataLoader(TensorDataset(X_tensor, y_tensor), batch_size=BATCH_SIZE, shuffle=shuffle)

    def run_eval_epoch(self, loader: DataLoader):
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        with torch.inference_mode():
            for x_batch, y_batch in loader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                logits = self.model(x_batch)
                loss = self.criterion(logits, y_batch)

                batch_n = x_batch.size(0)
                total_loss += loss.item() * batch_n
                preds = logits.argmax(dim=1)
                total_correct += (preds == y_batch).sum().item()
                total_samples += batch_n

        return total_loss / total_samples, total_correct / total_samples

    def predict_on_loader(self, loader: DataLoader) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Return loss, real labels, predictions and softmax probabilities on test set"""
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        all_targets = []
        all_preds = []
        all_probs = []

        with torch.inference_mode():
            for x_batch, y_batch in loader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                logits = self.model(x_batch)
                loss = self.criterion(logits, y_batch)

                probs = torch.softmax(logits, dim=1)[:, 1]
                
                preds = logits.argmax(dim=1)

                batch_n = x_batch.size(0)
                total_loss += loss.item() * batch_n
                total_samples += batch_n

                all_targets.append(y_batch.cpu().numpy())
                all_preds.append(preds.cpu().numpy())
                all_probs.append(probs.cpu().numpy())

        return (
            total_loss / total_samples,
            np.concatenate(all_targets),
            np.concatenate(all_preds),
            np.concatenate(all_probs),
        )

    def _snapshot_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def train_and_validate(self, train_loader, val_loader, epochs: int, patience=15):
        """Train the network monitoring validation loss and saving best weights"""
        history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
        }

        best_val_loss = float("inf")
        best_state_dict = self._snapshot_state_dict()
        epochs_no_improve = 0

        for epoch in range(1, epochs + 1):
            self.model.train()
            train_loss_sum = 0.0
            train_correct = 0
            train_samples = 0

            for x_batch, y_batch in train_loader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(x_batch)
                loss = self.criterion(logits, y_batch)
                loss.backward()
                self.optimizer.step()

                batch_n = x_batch.size(0)
                train_loss_sum += loss.item() * batch_n
                train_correct += (logits.argmax(dim=1) == y_batch).sum().item()
                train_samples += batch_n

            train_loss = train_loss_sum / train_samples
            train_acc = train_correct / train_samples

            val_loss, val_acc = self.run_eval_epoch(val_loader)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)

            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_acc
                best_epoch = epoch
                best_state_dict = self._snapshot_state_dict()
                epochs_no_improve = 0

                if self.checkpoint_path is not None:
                    self.model.save_checkpoint(
                        self.checkpoint_path,
                        state_dict=best_state_dict,
                        best_epoch=best_epoch,
                        best_val_loss=best_val_loss,
                        best_val_acc=best_val_acc,
                    )
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"Early stopping attivato all'epoca {epoch} (miglior Val Loss: {best_val_loss:.4f}).")
                    break

        self.model.load_state_dict(best_state_dict)
        return history

    def print_results(self, test_loss, y_true, y_pred, y_probs) -> None:
        test_acc = (y_true == y_pred).mean()
        test_auc = roc_auc_score(y_true, y_probs)
        
        print("\n" + "=" * 60)
        print(f"RISULTATI TEST SET -> Loss: {test_loss:.4f} | Accuracy: {test_acc:.4f} | ROC-AUC (OvR): {test_auc:.4f}")
        print("=" * 60)
        print(classification_report(y_true, y_pred, digits=4))