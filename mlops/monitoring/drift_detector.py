import numpy as np
import pandas as pd
import logging
from typing import Dict, Any, Tuple

try:
    from scipy.stats import ks_2samp
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MLOpsDriftDetector")

class SolarDriftDetector:
    """
    Evaluates distribution drift on streaming telemetry data.
    Uses Kolmogorov-Smirnov (KS) tests to identify feature drift
    and Brier/TSS scoring checks to identify concept drift.
    """
    def __init__(self, significance_level: float = 0.05, tss_threshold: float = 0.60):
        self.significance_level = significance_level
        self.tss_threshold = tss_threshold

    def detect_feature_drift(self, baseline: np.ndarray, current: np.ndarray) -> Tuple[bool, float]:
        """
        Runs a two-sample Kolmogorov-Smirnov test to check if the current telemetry
        distribution has drifted from the training baseline distribution.
        
        Returns:
            is_drifted: True if drift is statistically significant.
            p_value: The probability of observing this difference by chance.
        """
        # Clean inputs: drop NaNs
        base_clean = baseline[~np.isnan(baseline)]
        curr_clean = current[~np.isnan(current)]
        
        if len(base_clean) < 30 or len(curr_clean) < 30:
            logger.warning("Insufficient data samples to compute Kolmogorov-Smirnov test. Minimum required: 30.")
            return False, 1.0
            
        if not SCIPY_AVAILABLE:
            # Fallback statistic: simple mean and standard deviation deviation check
            mean_diff = abs(np.mean(base_clean) - np.mean(curr_clean))
            pooled_std = np.sqrt(np.var(base_clean) + np.var(curr_clean))
            
            if pooled_std == 0:
                return False, 1.0
                
            z_score = mean_diff / pooled_std
            # Treat z_score > 3.0 as a significant drift
            is_drifted = z_score > 3.0
            p_value = 0.001 if is_drifted else 0.5
            
            logger.warning("Scipy not available. Using fallback statistical variance check for drift.")
            return is_drifted, p_value

        # Run Kolmogorov-Smirnov test
        stat, p_value = ks_2samp(base_clean, curr_clean)
        is_drifted = p_value < self.significance_level
        
        if is_drifted:
            logger.warning(f"Feature distribution drift detected! KS statistic: {stat:.4f}, p-value: {p_value:.6f}")
        else:
            logger.info(f"Feature distributions are stable. KS statistic: {stat:.4f}, p-value: {p_value:.6f}")
            
        return is_drifted, p_value

    def detect_concept_drift(self, y_true: np.ndarray, y_pred_prob: np.ndarray) -> Tuple[bool, float]:
        """
        Monitors prediction quality by calculating the Brier Score or True Skill Statistic (TSS).
        Triggers a concept drift flag if performance falls below a critical threshold.
        """
        if len(y_true) < 100:
            logger.warning("Insufficient prediction logs to evaluate concept drift. Minimum required: 100.")
            return False, 1.0
            
        # Calculate Brier Score: mean squared error of probability predictions
        brier_score = float(np.mean((y_pred_prob - y_true) ** 2))
        
        # Calculate TSS (True Skill Statistic): Sensitivity + Specificity - 1
        # Convert probabilities to binary using standard 0.5 threshold
        y_pred = (y_pred_prob >= 0.5).astype(int)
        
        tp = np.sum((y_true == 1) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        tss = sensitivity + specificity - 1.0
        
        is_drifted = tss < self.tss_threshold
        
        if is_drifted:
            logger.error(f"Concept drift triggered! Forecasting performance degraded. TSS: {tss:.4f} (Threshold: {self.tss_threshold:.2f}), Brier Score: {brier_score:.4f}")
        else:
            logger.info(f"Forecasting performance nominal. TSS: {tss:.4f}, Brier Score: {brier_score:.4f}")
            
        return is_drifted, tss

if __name__ == "__main__":
    detector = SolarDriftDetector()
    
    # Simple verification mock run
    baseline = np.random.normal(0, 1, 1000)
    current_nominal = np.random.normal(0, 1, 1000)
    current_drifted = np.random.normal(0.5, 1, 1000)
    
    print("Testing Nominal Stream:")
    detector.detect_feature_drift(baseline, current_nominal)
    print("Testing Drifted Stream:")
    detector.detect_feature_drift(baseline, current_drifted)
