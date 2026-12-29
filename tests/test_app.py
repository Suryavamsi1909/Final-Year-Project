"""Run with `python -m pytest`, after data_preprocessing.py and train_models.py."""
import joblib
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from features import AGE_CATEGORIES, CATEGORICAL_FEATURES, age_to_category, calculate_bmi
from predict import load_artifacts, predict
from train_models import choose_threshold

PERSON = {
    "BMI": 28.0, "Smoking": "Yes", "AlcoholDrinking": "No", "Stroke": "No",
    "DiffWalking": "No", "Sex": "Male", "AgeCategory": "55-59", "Race": "Asian",
    "Diabetic": "No", "PhysicalActivity": "Yes", "GenHealth": "Good", "SleepTime": 7,
    "Asthma": "No", "KidneyDisease": "No", "SkinCancer": "No",
}


def risk(**changes):
    return predict({**PERSON, **changes})["Ensemble"]["probability"]


@pytest.mark.parametrize("age, band", [
    (18, "18-24"), (24, "18-24"), (25, "25-29"), (29, "25-29"), (30, "30-34"),
    (67, "65-69"), (79, "75-79"), (80, "80 or older"), (100, "80 or older"),
])
def test_age_to_category(age, band):
    assert age_to_category(age) == band


def test_every_adult_age_maps_to_a_known_band():
    assert {age_to_category(a) for a in range(18, 121)} == set(AGE_CATEGORIES)


def test_children_are_rejected():
    with pytest.raises(ValueError):
        age_to_category(17)


def test_bmi():
    assert calculate_bmi(70, 175) == 22.86
    with pytest.raises(ValueError):
        calculate_bmi(70, 0)


def test_older_age_raises_risk():
    # The original app ignored age completely
    assert risk(AgeCategory="18-24") < risk(AgeCategory="55-59") < risk(AgeCategory="80 or older")


def test_stroke_raises_risk():
    assert risk(Stroke="Yes") > risk(Stroke="No")


@pytest.mark.parametrize("change", [{"AgeCategory": "67"}, {"Race": "Indian"}, {"Smoking": "yes"}])
def test_unknown_values_are_rejected(change):
    with pytest.raises(ValueError):
        risk(**change)


def test_missing_input_is_rejected():
    with pytest.raises(ValueError, match="BMI"):
        predict({k: v for k, v in PERSON.items() if k != "BMI"})


def test_every_category_value_is_accepted():
    preprocessor = load_artifacts()[0]
    encoder = preprocessor.named_transformers_["cat"]
    assert [list(c) for c in encoder.categories_] == list(CATEGORICAL_FEATURES.values())


def test_choose_threshold_reaches_target():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.6, 0.3, 0.5, 0.7, 0.8, 0.9])
    threshold = choose_threshold(y, p, 0.8)
    assert threshold == 0.5
    assert (p[y == 1] >= threshold).mean() == 0.8


def test_probabilities_match_real_rates():
    """Among test people given about 20% risk, about 20% should have heart disease."""
    _, _, X_test, _, _, y_test = joblib.load("dataset.pkl")
    _, models, ffnn, _ = load_artifacts()
    probs = [m.predict_proba(X_test)[:, 1] for m in models.values()]
    probs.append(ffnn.predict(X_test, batch_size=4096, verbose=0)[:, 0])
    p = np.mean(probs, axis=0)
    for low, high in [(0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5)]:
        group = (p >= low) & (p < high)
        assert abs(p[group].mean() - y_test[group].mean()) < 0.03


def run_app(age):
    app = AppTest.from_file("../webpage.py", default_timeout=60).run()
    app.number_input[0].set_value(age)
    app.button[0].click().run()
    assert not app.exception and not app.error
    return app


def test_web_app_uses_age():
    young, old = (run_app(a).session_state["report"][1]["Ensemble"] for a in (20, 85))
    assert young["label"] == "Low Risk"
    assert young["probability"] < old["probability"]


def test_result_survives_theme_change():
    app = run_app(60)
    app.sidebar.radio[0].set_value("Light").run()
    assert any("Prediction Result" in m.value for m in app.markdown)
