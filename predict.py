import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from features import AGE_CATEGORIES, FEATURES, validate


def load_network():
    with np.load("models/ffnn_model.npz") as saved:
        return [saved[name] for name in saved.files]  # weights and bias of each layer in turn


def run_network(weights, X):
    """The neural network from train_models.py. Dropout is only used while training."""
    for i in range(0, len(weights), 2):
        X = X @ weights[i] + weights[i + 1]
        last = i == len(weights) - 2
        X = 1 / (1 + np.exp(-X)) if last else np.maximum(X, 0)
    return X[:, 0]


@lru_cache(maxsize=1)
def load_artifacts():
    try:
        with open("metrics.json") as f:
            thresholds = {name: m["threshold"] for name, m in json.load(f).items()}
        models = {
            "Random Forest": joblib.load("models/rf_model.pkl"),
            "XGBoost": joblib.load("models/xgb_model.pkl"),
            "Logistic Regression": joblib.load("models/log_model.pkl"),
        }
        models["Random Forest"].n_jobs = 1  # starting threads is slower for small inputs
        return joblib.load("models/preprocessor.pkl"), models, load_network(), thresholds
    except FileNotFoundError as e:
        raise RuntimeError(
            "Trained models not found. Run data_preprocessing.py, then train_models.py."
        ) from e


@lru_cache(maxsize=1)
def load_background():
    return joblib.load("models/background.pkl")


def probabilities(people):
    """Heart disease probability for each person, from each model and their average."""
    return model_probabilities(load_artifacts()[0].transform(people[FEATURES]).astype("float32"))


def model_probabilities(X):
    _, sklearn_models, network, _ = load_artifacts()
    result = {name: model.predict_proba(X)[:, 1] for name, model in sklearn_models.items()}
    result["Feedforward Neural Network"] = run_network(network, X)
    result["Ensemble"] = np.mean(list(result.values()), axis=0)
    return result


def predict(sample_input: dict):
    """Return {model name: {"label", "probability" in %, "threshold" in %}}."""
    validate(sample_input)
    thresholds = load_artifacts()[3]
    return {
        name: {
            "label": "High Risk" if p[0] >= thresholds[name] else "Low Risk",
            "probability": round(float(p[0]) * 100, 2),
            "threshold": round(thresholds[name] * 100, 2),
        }
        for name, p in probabilities(pd.DataFrame([sample_input])).items()
    }


def fill_in(known):
    """One row per possible person: known answers fixed, the rest from real people."""
    if len(known) == len(FEATURES):
        return pd.DataFrame([known])
    return load_background().assign(**known)


def estimate(known):
    """Average probability for people who share the known answers."""
    return float(probabilities(fill_in(known))["Ensemble"].mean())


def explain(known):
    """How far each answer moves the estimate, compared with leaving it blank."""
    without = [fill_in({k: v for k, v in known.items() if k != name}) for name in known]
    p = probabilities(pd.concat([fill_in(known), *without], ignore_index=True))["Ensemble"]
    blank = p[1:].reshape(len(known), -1).mean(axis=1)
    effects = {name: float(p[0] - b) for name, b in zip(known, blank)}
    return dict(sorted(effects.items(), key=lambda item: -abs(item[1])))


def by_age(known):
    """The estimate for the same answers in every age band."""
    people = pd.DataFrame([{**known, "AgeCategory": band} for band in AGE_CATEGORIES])
    return dict(zip(AGE_CATEGORIES, probabilities(people)["Ensemble"].tolist()))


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
