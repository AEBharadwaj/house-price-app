"""
House Price Prediction — Deployment Script
==========================================
Drop-in predictor. Load once, call predict() anywhere.

Usage:
    from predict import HousePricePredictor
    p = HousePricePredictor("house_price_model.pkl", "model_metadata.pkl")
    price = p.predict({
        "area": 5000,
        "bedrooms": 3,
        "bathrooms": 2,
        "stories": 2,
        "mainroad": "yes",
        "guestroom": "no",
        "basement": "no",
        "hotwaterheating": "no",
        "airconditioning": "yes",
        "parking": 1,
        "prefarea": "no",
        "furnishingstatus": "semi-furnished"
    })
    print(f"Predicted price: ₹{price:,.0f}")
"""

import joblib
import numpy as np
import pandas as pd


class HousePricePredictor:
    def __init__(self, model_path: str, metadata_path: str):
        self.model    = joblib.load(model_path)
        self.metadata = joblib.load(metadata_path)
        self._binary_cols  = self.metadata["binary_cols"]
        self._furnish_map  = self.metadata["furnish_map"]
        self._feature_names = self.metadata["feature_names"]
        print(f"[HousePricePredictor] Model loaded.")
        print(f"  Test R²   : {self.metadata['test_r2']:.4f}")
        print(f"  Test MAE  : {self.metadata['test_mae']:,.0f}")
        print(f"  Test RMSE : {self.metadata['test_rmse']:,.0f}")
        print(f"  Test MAPE : {self.metadata['test_mape']:.2f}%")

    def _preprocess(self, raw: dict) -> pd.DataFrame:
        df = pd.DataFrame([raw])

        # Encode binary yes/no
        for col in self._binary_cols:
            if col in df.columns:
                df[col] = df[col].map({"yes": 1, "no": 0})

        # Encode furnishing status
        df["furnishingstatus"] = df["furnishingstatus"].map(self._furnish_map)

        # Feature engineering
        df["area_per_bedroom"] = df["area"] / (df["bedrooms"] + 1)
        df["total_rooms"]      = df["bedrooms"] + df["bathrooms"]
        df["luxury_score"]     = (
            df["airconditioning"] + df["hotwaterheating"] +
            df["basement"] + df["guestroom"] + df["prefarea"]
        )

        # Ensure column order matches training
        return df[self._feature_names]

    def predict(self, raw_input: dict) -> float:
        """
        Accepts raw input dict (same fields as original CSV row minus price).
        Returns predicted price as float.
        """
        X = self._preprocess(raw_input)
        pred = self.model.predict(X)[0]
        return float(pred)

    def predict_with_range(self, raw_input: dict, confidence: float = 0.15):
        """
        Returns predicted price with an uncertainty range.
        confidence=0.15 means ±15% band (based on ~MAPE).
        """
        price = self.predict(raw_input)
        low   = price * (1 - confidence)
        high  = price * (1 + confidence)
        return {"predicted": price, "low": low, "high": high}


# ─── Quick demo ─────────────────────────────────────────
if __name__ == "__main__":
    p = HousePricePredictor(
        "house_price_model.pkl",
        "model_metadata.pkl"
    )

    sample = {
        "area": 6000,
        "bedrooms": 3,
        "bathrooms": 2,
        "stories": 2,
        "mainroad": "yes",
        "guestroom": "no",
        "basement": "yes",
        "hotwaterheating": "no",
        "airconditioning": "yes",
        "parking": 1,
        "prefarea": "yes",
        "furnishingstatus": "semi-furnished"
    }

    result = p.predict_with_range(sample)
    print(f"\nSample House Prediction:")
    print(f"  Predicted : ₹{result['predicted']:>12,.0f}")
    print(f"  Range     : ₹{result['low']:>12,.0f}  –  ₹{result['high']:>12,.0f}")
