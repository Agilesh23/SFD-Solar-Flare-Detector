import pandas as pd
import numpy as np
from typing import List

from ..config import AppConfig

class FeatureExtractor:
    """
    Extracts strictly causal, background-adjusted rolling features from 
    aligned telemetry dataframes. Configuration-driven.
    """
    def __init__(self, epsilon: float = 1e-12):
        self.epsilon = epsilon
        config = AppConfig().forecasting
        self.alpha = config.get("alpha", 1.0e-11)

    def compute_features(self, df: pd.DataFrame) -> pd.DataFrame:
        feats = df.sort_values(by="timestamp").copy()
        
        # 1. Background-adjusted fluxes
        feats["solexs_flux_adj"] = feats["solexs_flux"] - feats["solexs_bg"]
        feats["solexs_flux_adj"] = feats["solexs_flux_adj"].clip(lower=0.0)
        feats["hel1os_flux_adj"] = feats["hel1os_flux"] - feats["hel1os_bg"]
        feats["hel1os_flux_adj"] = feats["hel1os_flux_adj"].clip(lower=0.0)

        # 2. SXR Temporal Derivatives
        for w in [10, 60, 300]:
            feats[f"solexs_diff_{w}"] = feats["solexs_flux"].diff(periods=w) / float(w)
            feats[f"solexs_diff_{w}"] = feats[f"solexs_diff_{w}"].fillna(0.0)

        # 3. SXR crossovers
        ema_300 = feats["solexs_flux"].ewm(span=300, adjust=False).mean()
        ema_3600 = feats["solexs_flux"].ewm(span=3600, adjust=False).mean()
        ema_3600_safe = ema_3600.clip(lower=self.epsilon)
        feats["solexs_ratio_300_3600"] = ema_300 / ema_3600_safe

        # 4. Integrated HXR Energy
        for w in [300, 600, 1800]:
            feats[f"hel1os_int_{w}"] = feats["hel1os_flux_adj"].rolling(window=w, min_periods=1).sum()
            feats[f"hel1os_int_{w}"] = feats[f"hel1os_int_{w}"].fillna(0.0)

        # 5. Volatility
        hxr_std_60 = feats["hel1os_flux_adj"].rolling(window=60, min_periods=5).std()
        hxr_bg_safe = feats["hel1os_bg"].clip(lower=0.1)
        feats["hel1os_vol_60"] = hxr_std_60.fillna(0.0) / hxr_bg_safe

        # 6. Hardness Ratio
        sxr_adj_safe = feats["solexs_flux_adj"].clip(lower=self.epsilon)
        feats["hardness_ratio_adj"] = feats["hel1os_flux_adj"] / sxr_adj_safe
        
        # 7. Neupert Deviation Index (using loaded configuration alpha)
        feats["ndi"] = (feats["solexs_diff_60"] - self.alpha * feats["hel1os_flux_adj"]).abs()

        return feats

    def get_feature_names(self) -> List[str]:
        return [
            "solexs_flux_adj",
            "hel1os_flux_adj",
            "solexs_diff_10",
            "solexs_diff_60",
            "solexs_diff_300",
            "solexs_ratio_300_3600",
            "hel1os_int_300",
            "hel1os_int_600",
            "hel1os_int_1800",
            "hel1os_vol_60",
            "hardness_ratio_adj",
            "ndi"
        ]
