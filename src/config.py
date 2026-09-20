"""
src/config.py
Centralized configuration, hyperparameters, and logging for FAITH-XAI.
"""
import os
import logging

# Decision Threshold (unified across training evaluation, inference, counterfactuals, and UI)
DECISION_THRESHOLD = 0.15

# Trust Metric Configuration
METRIC_VERSION = os.getenv("METRIC_VERSION", "v1")  # "v1" (baseline study guide) or "v2" (relative & bounded)
TRUST_WEIGHTS = {
    "faithfulness": 0.5,
    "robustness": 0.5
}
TRUST_THRESHOLDS = {
    "HIGH": 0.8,
    "MEDIUM": 0.6
}

# SHAP Explainer Configuration
SHAP_CONFIG = {
    "nsamples": 200,
    "random_seed": 42,
    "background_samples": 100
}

# Counterfactual Generation Configuration
CF_CONFIG = {
    "max_income_increase": 0.5,  # Cap income increase search at +50%
    "max_credit_decrease": 0.5,  # Cap credit decrease search at -50%
    "step": 0.1,                 # 10% search increments
    "min_credit_floor": 1000.0   # Absolute minimum loan amount
}

# Fairness and Categorical Configuration
EXCLUDE_PROTECTED = False       # If True, drops CODE_GENDER
ENCODING = "label"              # "label" (default) or "onehot"

# Logging setup
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

def setup_logging(name="faith_xai"):
    """Configures and returns a standardized logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    return logger

logger = setup_logging()
