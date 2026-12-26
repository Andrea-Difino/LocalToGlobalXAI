import numpy as np
import pandas as pd
import torch
from dataclasses import dataclass
from sklearn.model_selection import train_test_split
from local_to_global_xai.models.neural_net import NN
from local_to_global_xai.data.pre_processing.io import PreparedDataset


@dataclass(frozen=True, slots=True)
class ExplainSubset:
    explain_pos_idx: np.ndarray
    explain_orig_idx: np.ndarray
    X_explain_proc: np.ndarray
    X_explain_raw: pd.DataFrame
    y_explain_true: np.ndarray
    explain_probs: np.ndarray
    explain_probs_pos: np.ndarray
    explain_preds: np.ndarray

class XAIEngine:
    N_EXPLAIN: int = 500

    def __init__(self, model: NN, device: str, n_explain: int = 500):
        self.model = model
        self.device = device
        self.N_EXPLAIN = n_explain

    @torch.inference_mode()
    def predict_proba_fn(self, X_proc: np.ndarray | pd.DataFrame, batch_size: int = 1024) -> np.ndarray:
        """
        Wrapper unificato per LIME e interfacce sklearn-like.
        Input:  matrice preprocessata X_proc di shape (N, d_proc) o (d_proc,)
        Output: probabilità softmax [P(y=0), P(y=1)] di shape (N, 2)
        """
        self.model.eval()
        X_np = np.asarray(X_proc, dtype=np.float32)
        if X_np.ndim == 1:
            X_np = X_np[np.newaxis, :]
        if len(X_np) == 0:
            return np.empty((0, 2), dtype=np.float32)

        probs_chunks = []
        for start in range(0, len(X_np), batch_size):
            x_batch = torch.from_numpy(X_np[start : start + batch_size]).to(self.device)
            logits = self.model(x_batch)
            probs = torch.softmax(logits, dim=1)
            probs_chunks.append(probs.cpu().numpy())

        return np.vstack(probs_chunks)

    def predict_proba_pos_fn(self, X_proc: np.ndarray | pd.DataFrame, batch_size: int = 1024) -> np.ndarray:
        """
        Wrapper scalare per SHAP.
        Output: vettore P(y=1) di shape (N,)
        """
        return self.predict_proba_fn(X_proc, batch_size=batch_size)[:, 1]

    def build_explain_subset(
        self,
        data: PreparedDataset,
        X_test_raw: pd.DataFrame,
        *,
        seed: int,
    ) -> ExplainSubset:
        n_test = len(data.X_test)
        n_explain = min(self.N_EXPLAIN, n_test)

        all_test_pos = np.arange(n_test, dtype=np.intp)
        if n_explain < n_test:
            raw_pos, _ = train_test_split(
                all_test_pos,
                train_size=n_explain,
                stratify=data.y_test,
                random_state=seed,
            )
            explain_pos_idx = np.sort(np.asarray(raw_pos, dtype=np.intp))
        else:
            explain_pos_idx = all_test_pos

        X_explain_proc = np.asarray(data.X_test[explain_pos_idx], dtype=np.float32)
        X_explain_raw = X_test_raw.iloc[explain_pos_idx].copy()
        y_explain_true = data.y_test[explain_pos_idx]
        explain_orig_idx = X_test_raw.index[explain_pos_idx].to_numpy()

        explain_probs = self.predict_proba_fn(X_explain_proc)
        explain_probs_pos = explain_probs[:, 1]
        explain_preds = explain_probs.argmax(axis=1)

        return ExplainSubset(
            explain_pos_idx=explain_pos_idx,
            explain_orig_idx=explain_orig_idx,
            X_explain_proc=X_explain_proc,
            X_explain_raw=X_explain_raw,
            y_explain_true=y_explain_true,
            explain_probs=explain_probs,
            explain_probs_pos=explain_probs_pos,
            explain_preds=explain_preds,
        )
    