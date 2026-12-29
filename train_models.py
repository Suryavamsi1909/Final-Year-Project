import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # Suppress TensorFlow INFO/WARNINGS

import json

import joblib
import numpy as np
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from xgboost import XGBClassifier

# Share of real heart disease cases the "high risk" label should catch.
# Only about 9% of people in the data have heart disease, so the usual 50%
# cut-off misses nearly all of them. Raising this also raises false alarms.
TARGET_RECALL = 0.80


def choose_threshold(y_true, probabilities, target_recall=TARGET_RECALL):
    """Highest cut-off, in whole people per 1,000, that catches target_recall of real cases."""
    positives = np.sort(np.asarray(probabilities)[np.asarray(y_true) == 1])[::-1]
    exact = positives[int(np.ceil(target_recall * len(positives))) - 1]
    return float(np.floor(exact * 1000 + 1e-6) / 1000)


def score(y_true, probabilities, threshold):
    predicted = probabilities >= threshold
    return {
        "threshold": round(threshold, 4),
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
        "recall": round(float(recall_score(y_true, predicted)), 4),
        "precision": round(float(precision_score(y_true, predicted)), 4),
        "specificity": round(float(recall_score(y_true, predicted, pos_label=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, predicted)), 4),
    }


def train():
    X_train, X_val, X_test, y_train, y_val, y_test = joblib.load("dataset.pkl")
    tf.keras.utils.set_random_seed(42)

    # Heart disease gets more common with age, so the tree models may not
    # learn a drop with age from the few unusual young people in the data.
    rising_with_age = [1] + [0] * (X_train.shape[1] - 1)

    # ------------------ Random Forest ------------------
    # min_samples_leaf limits overfitting and keeps the saved model small
    rf_model = RandomForestClassifier(
        n_estimators=100, min_samples_leaf=20, monotonic_cst=rising_with_age,
        random_state=42, n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    joblib.dump(rf_model, "models/rf_model.pkl", compress=3)

    # ------------------ XGBoost ------------------
    xgb_model = XGBClassifier(
        eval_metric="logloss", n_estimators=200, learning_rate=0.1, max_depth=4,
        monotone_constraints=tuple(rising_with_age), random_state=42,
    )
    xgb_model.fit(X_train, y_train)
    joblib.dump(xgb_model, "models/xgb_model.pkl")

    # ------------------ Logistic Regression ------------------
    log_model = LogisticRegression(max_iter=1000)
    log_model.fit(X_train, y_train)
    joblib.dump(log_model, "models/log_model.pkl")

    # ------------------ Feedforward Neural Network ------------------
    ffnn_model = Sequential([
        Input(shape=(X_train.shape[1],)),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dropout(0.2),
        Dense(1, activation="sigmoid"),
    ])
    ffnn_model.compile(optimizer=Adam(learning_rate=0.001), loss="binary_crossentropy")
    ffnn_model.fit(
        X_train, y_train,
        epochs=20,
        batch_size=512,
        validation_data=(X_val, y_val),
        callbacks=[EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
        verbose=0,
    )
    # Saved as plain arrays, so the app can run the network without TensorFlow
    np.savez("models/ffnn_model.npz", *ffnn_model.get_weights())

    # ------------------ Evaluation ------------------
    def probabilities(X):
        result = {
            "Random Forest": rf_model.predict_proba(X)[:, 1],
            "XGBoost": xgb_model.predict_proba(X)[:, 1],
            "Logistic Regression": log_model.predict_proba(X)[:, 1],
            "Feedforward Neural Network": ffnn_model.predict(X, batch_size=4096, verbose=0)[:, 0],
        }
        result["Ensemble"] = np.mean(list(result.values()), axis=0)
        return result

    # Cut-offs come from the validation rows, scores from the untouched test rows
    val, test = probabilities(X_val), probabilities(X_test)
    metrics = {name: score(y_test, test[name], choose_threshold(y_val, val[name])) for name in val}
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
        f.write("\n")
    return metrics


if __name__ == "__main__":
    for name, result in train().items():
        print(f"{name}: " + ", ".join(f"{k} {v:.4f}" for k, v in result.items()))
