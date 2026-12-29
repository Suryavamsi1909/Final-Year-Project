import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

from features import FEATURES, validate


@lru_cache(maxsize=1)
def load_artifacts():
    try:
        with open("metrics.json") as f:
            thresholds = {name: m["threshold"] for name, m in json.load(f).items()}
        return (
            joblib.load("preprocessor.pkl"),
            {
                "Random Forest": joblib.load("rf_model.pkl"),
                "XGBoost": joblib.load("xgb_model.pkl"),
                "Logistic Regression": joblib.load("log_model.pkl"),
            },
            load_model("ffnn_model.keras"),
            thresholds,
        )
    except (FileNotFoundError, ValueError) as e:
        raise RuntimeError(
            "Trained models not found. Run data_preprocessing.py, then train_models.py."
        ) from e


def predict(sample_input: dict):
    """Return {model name: {"label", "probability" in %, "threshold" in %}}."""
    validate(sample_input)
    preprocessor, sklearn_models, ffnn_model, thresholds = load_artifacts()
    X = preprocessor.transform(pd.DataFrame([sample_input])[FEATURES]).astype("float32")

    probabilities = {
        name: float(model.predict_proba(X)[0][1]) for name, model in sklearn_models.items()
    }
    probabilities["Feedforward Neural Network"] = float(ffnn_model.predict(X, verbose=0)[0][0])
    # Ensemble prediction (average probability)
    probabilities["Ensemble"] = float(np.mean(list(probabilities.values())))

    return {
        name: {
            "label": "High Risk" if p >= thresholds[name] else "Low Risk",
            "probability": round(p * 100, 2),
            "threshold": round(thresholds[name] * 100, 2),
        }
        for name, p in probabilities.items()
    }


if __name__ == "__main__":
    sample_input = {
        "BMI": 28.0,
        "Smoking": "Yes",
        "AlcoholDrinking": "No",
        "Stroke": "No",
        "DiffWalking": "No",
        "Sex": "Female",
        "AgeCategory": "55-59",
        "Race": "White",
        "Diabetic": "No",
        "PhysicalActivity": "Yes",
        "GenHealth": "Very good",
        "SleepTime": 7,
        "Asthma": "No",
        "KidneyDisease": "No",
        "SkinCancer": "No",
    }
    for model, res in predict(sample_input).items():
        print(f"{model}: {res['label']} ({res['probability']}%)")
