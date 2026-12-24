"""Inference helper for single-customer churn prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

MODELS_DIR = Path("models")


class ChurnPredictor:
    """Loads the trained pipeline once and serves churn predictions."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.pipeline = joblib.load(models_dir / "best_model.pkl")
        self.bundle = joblib.load(models_dir / "preprocessing.pkl")
        self.preprocessor = self.bundle["preprocessor"]
        self.feature_names: List[str] = self.bundle["feature_names"]
        self.model_name: str = self.bundle.get("best_model_name", "Best Model")
        self.estimator = self.pipeline.named_steps["model"]

    @staticmethod
    def _risk_band(prob: float) -> str:
        if prob >= 0.65:
            return "high"
        if prob >= 0.35:
            return "medium"
        return "low"

    def _top_risk_factors(self, customer_df: pd.DataFrame, top_k: int = 3) -> List[str]:
        """Identify top features pushing churn probability upward."""
        transformed = self.preprocessor.transform(customer_df)[0]
        if hasattr(self.estimator, "coef_"):
            contribs = self.estimator.coef_[0] * transformed
        else:
            importances = getattr(self.estimator, "feature_importances_", np.zeros(len(transformed)))
            contribs = importances * np.abs(transformed)
        top_idx = np.argsort(contribs)[::-1][:top_k]
        return [self.feature_names[i] for i in top_idx]

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Return churn probability, risk band, and top risk factors."""
        customer_df = pd.DataFrame([payload])
        prob = float(self.pipeline.predict_proba(customer_df)[0, 1])
        return {
            "churn_probability": round(prob, 4),
            "risk_band": self._risk_band(prob),
            "top_risk_factors": self._top_risk_factors(customer_df),
            "model_name": self.model_name,
        }


if __name__ == "__main__":
    import json

    sample_path = Path("api/sample_request.json")
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    predictor = ChurnPredictor()
    print(json.dumps(predictor.predict(sample), indent=2))
