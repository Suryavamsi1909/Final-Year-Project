import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from features import AGE_CATEGORIES, CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES

UNORDERED_FEATURES = [name for name in CATEGORICAL_FEATURES if name != "AgeCategory"]


class DataProcessor:
    def __init__(self, file_path="Dataset.csv.csv"):
        self.df = pd.read_csv(file_path)
        self.preprocessor = ColumnTransformer(
            transformers=[
                # Age bands have an order, so they become one rising number. train_models.py
                # relies on age being the first column.
                (
                    "age",
                    make_pipeline(OrdinalEncoder(categories=[AGE_CATEGORIES]), StandardScaler()),
                    ["AgeCategory"],
                ),
                ("num", StandardScaler(), NUMERIC_FEATURES),
                (
                    "cat",
                    OneHotEncoder(
                        categories=[CATEGORICAL_FEATURES[name] for name in UNORDERED_FEATURES],
                        drop="first",
                        handle_unknown="error",
                        sparse_output=False,
                    ),
                    UNORDERED_FEATURES,
                ),
            ]
        )

    def preprocess(self):
        y = self.df["HeartDisease"].map({"Yes": 1, "No": 0})
        X = self.df[FEATURES]  # PhysicalHealth and MentalHealth are not used

        # 64% train, 16% validation (early stopping and thresholds), 20% test.
        # The test rows are only used for the final scores.
        X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(
            X_rest, y_rest, test_size=0.2, random_state=42, stratify=y_rest
        )

        # Real people who stand in for questions a visitor has not answered yet
        joblib.dump(X_train.sample(400, random_state=42).reset_index(drop=True), "models/background.pkl")

        # Fit on the training rows only, so nothing leaks from the other two sets
        X_train = self.preprocessor.fit_transform(X_train).astype("float32")
        X_val = self.preprocessor.transform(X_val).astype("float32")
        X_test = self.preprocessor.transform(X_test).astype("float32")

        joblib.dump(self.preprocessor, "models/preprocessor.pkl")
        joblib.dump((X_train, X_val, X_test, y_train, y_val, y_test), "dataset.pkl")
        return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    X_train, X_val, X_test, *_ = DataProcessor().preprocess()
    print(f"Training rows: {len(X_train)}, validation: {len(X_val)}, test: {len(X_test)}")
