"""Run with `python -m pytest`, after data_preprocessing.py and train_models.py."""
import base64
import json
import re
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from data_preprocessing import UNORDERED_FEATURES
from features import (
    AGE_CATEGORIES, CATEGORICAL_FEATURES, FEATURES, QUESTIONS,
    age_to_category, calculate_bmi, to_model_inputs,
)
from predict import by_age, estimate, explain, load_artifacts, model_probabilities, predict
from train_models import choose_threshold
from view import EFFECT_LABELS, build_view

ROOT = Path(__file__).parent.parent
ANSWERS = {
    "age": 57, "Sex": "Male", "Race": "Asian", "height": 170, "weight": 80,
    "GenHealth": "Good", "PhysicalActivity": "Yes", "DiffWalking": "No", "SleepTime": 7,
    "Smoking": "Yes", "AlcoholDrinking": "No", "Stroke": "No", "Diabetic": "No",
    "KidneyDisease": "No", "Asthma": "No", "SkinCancer": "No",
}
PERSON = to_model_inputs(ANSWERS)


def risk(**changes):
    return estimate({**PERSON, **changes})


# ---------- Inputs ----------
@pytest.mark.parametrize("age, band", [
    (18, "18-24"), (24, "18-24"), (25, "25-29"), (29, "25-29"), (30, "30-34"),
    (67, "65-69"), (79, "75-79"), (80, "80 or older"), (100, "80 or older"),
])
def test_age_to_category(age, band):
    assert age_to_category(age) == band


def test_children_are_rejected():
    with pytest.raises(ValueError):
        age_to_category(17)


def test_bmi():
    assert calculate_bmi(70, 175) == 22.86
    with pytest.raises(ValueError):
        calculate_bmi(70, 0)


def test_questions_cover_every_model_input():
    assert set(PERSON) == set(FEATURES) == set(EFFECT_LABELS)
    for question in QUESTIONS:
        if question["type"] == "choice":
            values = {option["value"] for option in question["options"]}
            assert values == set(CATEGORICAL_FEATURES[question["id"]])


@pytest.mark.parametrize("change", [
    {"age": 12}, {"age": "67"}, {"age": True}, {"height": 0}, {"SleepTime": float("nan")},
    {"Race": "Indian"}, {"Smoking": "yes"},
])
def test_bad_answers_show_an_error(change):
    view = build_view({**ANSWERS, **change})
    assert view["error"] and view["details"] is None


@pytest.mark.parametrize("change", [{"AgeCategory": "67"}, {"Race": "Indian"}])
def test_predict_rejects_values_the_models_never_saw(change):
    with pytest.raises(ValueError):
        predict({**PERSON, **change})


def test_predict_rejects_missing_input():
    with pytest.raises(ValueError, match="BMI"):
        predict({k: v for k, v in PERSON.items() if k != "BMI"})


# ---------- Models ----------
def test_encoder_knows_every_category():
    encoder = load_artifacts()[0].named_transformers_["cat"]
    assert [list(c) for c in encoder.categories_] == [CATEGORICAL_FEATURES[n] for n in UNORDERED_FEATURES]


def test_risk_rises_with_age():
    # The original app ignored age completely
    risks = list(by_age(PERSON).values())
    assert risks == sorted(risks) and risks[-1] > 3 * risks[0]


def test_stroke_raises_risk():
    assert risk(Stroke="Yes") > risk(Stroke="No")


def test_choose_threshold():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.6, 0.3, 0.5, 0.7, 0.8, 0.9])
    assert choose_threshold(y, p, 0.8) == 0.5


def test_probabilities_match_real_rates():
    """Among test people given about 20% risk, about 20% should have heart disease."""
    _, _, X_test, _, _, y_test = joblib.load("dataset.pkl")
    p = model_probabilities(X_test)["Ensemble"]
    for low, high in [(0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5)]:
        group = (p >= low) & (p < high)
        assert abs(p[group].mean() - y_test[group].mean()) < 0.03


# ---------- What the page shows ----------
def test_no_answers_shows_the_survey_average():
    view = build_view({})
    assert view["number"] == view["average"] == 86 and view["details"] is None
    survey_average = joblib.load("dataset.pkl")[3].mean() * 1000
    assert abs(survey_average - 86) < 1


def test_partial_answers_move_the_number():
    assert build_view({"age": 20})["number"] < 86 < build_view({"age": 85})["number"]
    assert build_view({"height": 170})["number"] == 86  # no BMI without weight


@pytest.mark.parametrize("age", range(18, 100, 4))
def test_number_and_label_agree(age):
    view = build_view({**ANSWERS, "age": age})
    label = predict(to_model_inputs({**ANSWERS, "age": age}))["Ensemble"]["label"]
    assert view["details"]["high"] == (label == "High Risk") == (view["number"] >= view["cutoff"])


def test_complete_answers_explain_the_number():
    view = build_view(ANSWERS)
    details = view["details"]
    assert len(details["effects"]) == len(FEATURES)
    assert [a["number"] for a in details["ages"] if a["you"]] == [view["number"]]
    assert abs(np.mean([m["number"] for m in details["models"]]) - view["number"]) <= 1
    assert base64.b64decode(details["report"]).startswith(b"%PDF")
    assert explain(PERSON)["AgeCategory"] == pytest.approx(
        estimate(PERSON) - estimate({k: v for k, v in PERSON.items() if k != "AgeCategory"}), abs=1e-6)
    json.dumps(view)  # everything can be sent to the browser


def test_report_fits_one_page():
    # The longest answers and an extra note still have to fit
    report = base64.b64decode(build_view({**ANSWERS, "Diabetic": "Yes (during pregnancy)"})["details"]["report"])
    assert len(re.findall(rb"/Type /Page\b", report)) == 1


def test_heart_has_1000_people():
    heart = json.loads((ROOT / "ui" / "people.json").read_text())
    levels = [person[2] for person in heart["people"]]
    assert len(levels) == 1000 and levels == sorted(levels) and levels[-1] <= 1


def test_app_does_not_need_tensorflow():
    # TensorFlow is too large for free hosting, so only training may use it
    code = "import sys, view; view.build_view({'age': 40}); sys.exit('tensorflow' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0


def test_page_loads():
    app = AppTest.from_file("../webpage.py", default_timeout=60).run()
    assert not app.exception
