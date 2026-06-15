import numpy as np
import pandas as pd
import pickle
import os
import json
import logging
from datetime import datetime, timezone
from typing import Tuple, List, Optional, Any, Dict

from ..config import AppConfig

logger = logging.getLogger("SolarFlareForecaster")

# Attempt to load ML libraries with fallbacks
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from sklearn.ensemble import RandomForestClassifier
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

if TORCH_AVAILABLE:
    class SolarLSTMNet(nn.Module):
        def __init__(self, input_dim: int = 12, hidden_dim: int = 32, num_layers: int = 1):
            super().__init__()
            self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
            self.fc = nn.Linear(hidden_dim, 1)
        def forward(self, x):
            out, _ = self.lstm(x)
            logits = self.fc(out[:, -1, :])
            return logits

class SolarFlareForecaster:
    VERSION = "2.0.0"
    """
    Hybrid Ensemble Forecasting Engine.
    Configuration-driven hyperparameter mapping. Supports model registry serialization.
    """
    def __init__(self, forecast_horizon_seconds: Optional[int] = None, 
                 lead_latency_seconds: Optional[int] = None, 
                 sequence_len: Optional[int] = None,
                 model_dir: Optional[str] = None):
        config = AppConfig().forecasting
        self.forecast_horizon = forecast_horizon_seconds or config.get("forecast_horizon_seconds", 1800)
        self.lead_latency = lead_latency_seconds or config.get("lead_latency_seconds", 60)
        self.sequence_len = sequence_len or config.get("sequence_len", 300)
        
        # Registry directory
        self.model_dir = model_dir or "models"
        
        self.tree_model: Any = None
        self.lstm_model: Any = None
        
        # Configurations
        self.n_estimators = config.get("n_estimators", 50)
        self.max_depth = config.get("max_depth", 4)
        self.learning_rate = config.get("learning_rate", 0.05)
        self.test_split_rotation_count = config.get("test_split_rotation_count", 2)
        
        self.features_list = [
            "solexs_flux_adj", "hel1os_flux_adj", "solexs_diff_10", 
            "solexs_diff_60", "solexs_diff_300", "solexs_ratio_300_3600",
            "hel1os_int_300", "hel1os_int_600", "hel1os_int_1800", 
            "hel1os_vol_60", "hardness_ratio_adj", "ndi"
        ]
        self.platt_a = -1.0
        self.platt_b = 0.0
        self.last_eval_metrics: Dict[str, Any] = {}

        # Attempt to auto-load latest registered model from the registry directory
        self.load_latest_model()

    def calculate_carrington_rotation(self, timestamps: pd.Series) -> pd.Series:
        epoch = datetime(1853, 11, 9, 12, 0, 0, tzinfo=timezone.utc)
        dur_seconds = 27.2753 * 24 * 3600
        sec_since_epoch = (timestamps - epoch).dt.total_seconds()
        return (sec_since_epoch / dur_seconds).astype(int)

    def create_labels(self, df: pd.DataFrame) -> pd.Series:
        df_sorted = df.sort_values(by="timestamp").copy()
        lead_rows = self.lead_latency
        horizon_rows = self.forecast_horizon
        flux = df_sorted["solexs_flux"].values
        n = len(flux)
        
        rev_flux = flux[::-1]
        df_rev = pd.DataFrame({"flux": rev_flux})
        rolling_max_rev = df_rev["flux"].rolling(window=(horizon_rows - lead_rows + 1), min_periods=1).max()
        forward_max = rolling_max_rev.values[::-1]
        
        forward_max_shifted = np.zeros(n)
        forward_max_shifted[:-lead_rows] = forward_max[lead_rows:]
        forward_max_shifted[-lead_rows:] = 0.0
        
        labels = (forward_max_shifted >= 1.0e-6).astype(int)
        return pd.Series(labels, index=df_sorted.index)

    def _prepare_lstm_sequences(self, df: pd.DataFrame, feature_cols: Optional[List[str]] = None) -> Tuple[np.ndarray, np.ndarray]:
        if feature_cols is not None and all(col in df.columns for col in feature_cols):
            flux_data = df[feature_cols].values
        else:
            flux_data = df[["solexs_flux", "hel1os_flux"]].values
        labels = df["label"].values
        n = len(df)
        input_dim = flux_data.shape[1]
        if n < self.sequence_len:
            return np.zeros((0, self.sequence_len, input_dim)), np.zeros((0,))
        X_seq = []
        y_seq = []
        for i in range(n - self.sequence_len + 1):
            X_seq.append(flux_data[i : i + self.sequence_len])
            y_seq.append(labels[i + self.sequence_len - 1])
        return np.array(X_seq), np.array(y_seq)

    def train(self, df: pd.DataFrame, test_split_rotation_count: Optional[int] = None) -> Dict[str, Any]:
        df_feats = df.sort_values(by="timestamp").copy()
        df_feats["label"] = self.create_labels(df_feats)
        df_feats["carrington"] = self.calculate_carrington_rotation(df_feats["timestamp"])
        
        rotations = sorted(df_feats["carrington"].unique())
        split_rot = test_split_rotation_count or self.test_split_rotation_count
        
        if len(rotations) < 3:
            split_idx = int(len(df_feats) * 0.8)
            train_df = df_feats.iloc[:split_idx]
            val_df = df_feats.iloc[split_idx:]
        else:
            val_rotations = rotations[-split_rot:]
            train_df = df_feats[~df_feats["carrington"].isin(val_rotations)]
            val_df = df_feats[df_feats["carrington"].isin(val_rotations)]
            
        X_train_tab = train_df[self.features_list].fillna(0.0).values
        y_train_tab = train_df["label"].values
        X_val_tab = val_df[self.features_list].fillna(0.0).values
        y_val_tab = val_df["label"].values
        
        tree_val_preds = np.zeros(len(val_df))
        
        if XGBOOST_AVAILABLE:
            pos_count = np.sum(y_train_tab == 1)
            neg_count = np.sum(y_train_tab == 0)
            scale_pos = float(neg_count / max(1, pos_count))
            
            self.tree_model = xgb.XGBClassifier(
                n_estimators=self.n_estimators, max_depth=self.max_depth, learning_rate=self.learning_rate,
                scale_pos_weight=scale_pos, random_state=42, eval_metric="logloss"
            )
            self.tree_model.fit(X_train_tab, y_train_tab)
            tree_val_preds = self.tree_model.predict_proba(X_val_tab)[:, 1]
        elif SKLEARN_AVAILABLE:
            self.tree_model = RandomForestClassifier(n_estimators=self.n_estimators, max_depth=self.max_depth + 2, random_state=42, class_weight="balanced")
            self.tree_model.fit(X_train_tab, y_train_tab)
            tree_val_preds = self.tree_model.predict_proba(X_val_tab)[:, 1]
        else:
            self.tree_model = "mock_tree"
            tree_val_preds = np.linspace(0.1, 0.9, len(val_df))

        lstm_val_preds = np.zeros(len(val_df))
        
        if TORCH_AVAILABLE and len(train_df) >= self.sequence_len and len(val_df) >= self.sequence_len:
            X_tr_seq, y_tr_seq = self._prepare_lstm_sequences(train_df, feature_cols=self.features_list)
            X_va_seq, y_va_seq = self._prepare_lstm_sequences(val_df, feature_cols=self.features_list)
            if len(X_tr_seq) > 0:
                self.lstm_model = SolarLSTMNet(input_dim=X_tr_seq.shape[2], hidden_dim=32)
                criterion = nn.BCEWithLogitsLoss()
                optimizer = optim.Adam(self.lstm_model.parameters(), lr=0.01)
                dataset = TensorDataset(torch.FloatTensor(X_tr_seq), torch.FloatTensor(y_tr_seq).unsqueeze(1))
                loader = DataLoader(dataset, batch_size=64, shuffle=True)
                
                self.lstm_model.train()
                for epoch in range(3):
                    for bx, by in loader:
                        optimizer.zero_grad()
                        out = self.lstm_model(bx)
                        loss = criterion(out, by)
                        loss.backward()
                        optimizer.step()
                
                self.lstm_model.eval()
                with torch.no_grad():
                    inputs_val = torch.FloatTensor(X_va_seq)
                    logits_val = self.lstm_model(inputs_val).squeeze(1).numpy()
                    lstm_val_preds_seq = 1.0 / (1.0 + np.exp(-logits_val))
                    pad_len = len(val_df) - len(lstm_val_preds_seq)
                    lstm_val_preds = np.zeros(len(val_df))
                    lstm_val_preds[pad_len:] = lstm_val_preds_seq
                    lstm_val_preds[:pad_len] = lstm_val_preds_seq[0] if len(lstm_val_preds_seq) > 0 else 0.0
        else:
            self.lstm_model = None
            lstm_val_preds = tree_val_preds.copy()

        blended_preds = 0.5 * tree_val_preds + 0.5 * lstm_val_preds
        scores = np.log((blended_preds + 1e-15) / (1.0 - blended_preds + 1e-15))
        self._fit_platt_sigmoid(scores, y_val_tab)
        
        # Calculate validation probabilities and evaluate performance
        val_probs = 1.0 / (1.0 + np.exp(np.clip(self.platt_a * scores + self.platt_b, -20.0, 20.0)))
        eval_metrics = self.evaluate_performance(X_val_tab, y_val_tab, val_probs)
        self.last_eval_metrics = eval_metrics

        # Auto-serialize model to local registry
        try:
            self.save_model("latest")
        except Exception as e:
            logger.error(f"Failed to auto-save trained model: {str(e)}")

        return {
            "train_samples": len(train_df),
            "val_samples": len(val_df),
            "torch_enabled": self.lstm_model is not None,
            "tree_enabled": self.tree_model is not None and self.tree_model != "mock_tree",
            "eval_metrics": eval_metrics
        }

    def evaluate_performance(self, X_val: np.ndarray, y_val: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
        auc_roc = 0.5
        if len(np.unique(y_val)) > 1:
            try:
                from sklearn.metrics import roc_auc_score
                auc_roc = float(roc_auc_score(y_val, probs))
            except Exception:
                pass
        
        preds = (probs >= 0.5).astype(int)
        tp = int(np.sum((y_val == 1) & (preds == 1)))
        fn = int(np.sum((y_val == 1) & (preds == 0)))
        fp = int(np.sum((y_val == 0) & (preds == 1)))
        tn = int(np.sum((y_val == 0) & (preds == 0)))
        
        tpr_at_threshold = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        far_at_threshold = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        
        # Find positive label sequences
        onsets = []
        for idx in range(len(y_val)):
            if y_val[idx] == 1:
                if idx == 0 or y_val[idx - 1] == 0:
                    onsets.append(idx)
                    
        prev_end = -1
        total_lead_time = 0.0
        for onset in onsets:
            search_start = prev_end + 1
            search_end = onset - 1
            
            earliest_pred_idx = None
            for j in range(search_start, search_end + 1):
                if probs[j] >= 0.5:
                    earliest_pred_idx = j
                    break
                    
            if earliest_pred_idx is not None:
                lead_steps = onset - earliest_pred_idx
                lead_time = lead_steps * self.lead_latency
                total_lead_time += lead_time
            
            curr_idx = onset
            while curr_idx < len(y_val) and y_val[curr_idx] == 1:
                curr_idx += 1
            prev_end = curr_idx - 1
            
        avg_lead_time_seconds = float(total_lead_time / len(onsets)) if len(onsets) > 0 else 0.0
        
        return {
            "auc_roc": auc_roc,
            "tpr_at_threshold": tpr_at_threshold,
            "far_at_threshold": far_at_threshold,
            "avg_lead_time_seconds": avg_lead_time_seconds,
            "n_val_samples": len(y_val),
            "n_positive": int(np.sum(y_val))
        }

    def _fit_platt_sigmoid(self, scores: np.ndarray, labels: np.ndarray, epochs: int = 100, lr: float = 0.1):
        a = -1.0
        b = 0.0
        n = len(labels)
        if n == 0:
            return
        for _ in range(epochs):
            z = a * scores + b
            probs = 1.0 / (1.0 + np.exp(np.clip(z, -20.0, 20.0)))
            error = probs - labels
            grad_a = np.mean(error * scores)
            grad_b = np.mean(error)
            a -= lr * grad_a
            b -= lr * grad_b
        self.platt_a = float(a)
        self.platt_b = float(b)

    def save_model(self, version: str):
        """
        Saves model weights, calibration factors, and metadata to model registry.
        """
        registry_path = os.path.join(self.model_dir, version)
        os.makedirs(registry_path, exist_ok=True)
        
        metadata = {
            "platt_a": self.platt_a,
            "platt_b": self.platt_b,
            "features_list": self.features_list,
            "sequence_len": self.sequence_len,
            "forecast_horizon": self.forecast_horizon,
            "lead_latency": self.lead_latency,
            "serialized_at": datetime.now(timezone.utc).isoformat(),
            "xgboost_available": XGBOOST_AVAILABLE,
            "sklearn_available": SKLEARN_AVAILABLE,
            "torch_available": TORCH_AVAILABLE,
            "sfd_version": self.VERSION,
            "eval_metrics": getattr(self, "last_eval_metrics", {})
        }
        
        with open(os.path.join(registry_path, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)
            
        # Save tabular tree model
        if self.tree_model is not None and self.tree_model != "mock_tree":
            with open(os.path.join(registry_path, "tree_model.pkl"), "wb") as f:
                pickle.dump(self.tree_model, f)
                
        # Save LSTM state dict if PyTorch model exists
        if self.lstm_model is not None and TORCH_AVAILABLE:
            torch.save(self.lstm_model.state_dict(), os.path.join(registry_path, "lstm_model.pth"))
            
        logger.info(f"Successfully saved model version '{version}' to registry: {registry_path}")

    def load_model(self, version: str) -> bool:
        """
        Loads pre-trained model instances and scaling attributes from registry.
        """
        registry_path = os.path.join(self.model_dir, version)
        meta_file = os.path.join(registry_path, "metadata.json")
        if not os.path.exists(meta_file):
            return False
            
        try:
            with open(meta_file, "r") as f:
                meta = json.load(f)
                
            self.platt_a = meta["platt_a"]
            self.platt_b = meta["platt_b"]
            self.features_list = meta["features_list"]
            self.sequence_len = meta["sequence_len"]
            
            tree_file = os.path.join(registry_path, "tree_model.pkl")
            if os.path.exists(tree_file):
                with open(tree_file, "rb") as f:
                    self.tree_model = pickle.load(f)
            else:
                self.tree_model = "mock_tree"
                
            lstm_file = os.path.join(registry_path, "lstm_model.pth")
            if os.path.exists(lstm_file) and TORCH_AVAILABLE:
                state_dict = torch.load(lstm_file, weights_only=True)
                input_dim = state_dict['lstm.weight_ih_l0'].shape[1] if 'lstm.weight_ih_l0' in state_dict else 12
                self.lstm_model = SolarLSTMNet(input_dim=input_dim, hidden_dim=32)
                self.lstm_model.load_state_dict(state_dict)
                self.lstm_model.eval()
            else:
                self.lstm_model = None
                
            logger.info(f"Successfully loaded model version '{version}' from registry.")
            return True
        except Exception as e:
            logger.error(f"Failed to load model from registry: {str(e)}")
            return False

    def load_latest_model(self):
        """
        Attempts to find and load the latest available model.
        """
        if os.path.exists(os.path.join(self.model_dir, "latest", "metadata.json")):
            self.load_model("latest")
        else:
            logger.warning("No pre-trained model found in registry. Running in fallback/uninitialized model mode.")

    def predict_probability(self, features_df: pd.DataFrame) -> np.ndarray:
        n = len(features_df)
        if n == 0:
            return np.zeros(0)
        X_tab = features_df[self.features_list].fillna(0.0).values
        if self.tree_model is None:
            return np.zeros(n)
        if self.tree_model == "mock_tree":
            sxr_diff = features_df["solexs_diff_60"].values
            hxr_int = features_df["hel1os_int_600"].values
            score = (sxr_diff * 1e6) + (hxr_int / 100.0)
            tree_probs = 1.0 / (1.0 + np.exp(-score))
        else:
            tree_probs = self.tree_model.predict_proba(X_tab)[:, 1]

        lstm_probs = tree_probs.copy()
        if self.lstm_model is not None and TORCH_AVAILABLE and n >= self.sequence_len:
            input_size = self.lstm_model.lstm.input_size
            if input_size == len(self.features_list) and all(col in features_df.columns for col in self.features_list):
                flux_data = features_df[self.features_list].values
            else:
                flux_data = features_df[["solexs_flux", "hel1os_flux"]].values
            X_seq = []
            for i in range(n):
                if i < self.sequence_len - 1:
                    pad = np.tile(flux_data[0], (self.sequence_len - 1 - i, 1))
                    X_seq.append(np.concatenate([pad, flux_data[:i+1]], axis=0))
                else:
                    X_seq.append(flux_data[i - self.sequence_len + 1 : i + 1])
            X_seq_arr = np.array(X_seq)
            self.lstm_model.eval()
            with torch.no_grad():
                inputs = torch.FloatTensor(X_seq_arr)
                logits = self.lstm_model(inputs).squeeze(1).numpy()
                lstm_probs = 1.0 / (1.0 + np.exp(-logits))
                
        blended = 0.5 * tree_probs + 0.5 * lstm_probs
        scores = np.log((blended + 1e-15) / (1.0 - blended + 1e-15))
        z = self.platt_a * scores + self.platt_b
        calibrated_probs = 1.0 / (1.0 + np.exp(np.clip(z, -20.0, 20.0)))
        return calibrated_probs
