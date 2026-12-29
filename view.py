"""Turns a visitor's answers into everything the page shows."""
import base64
import json

from features import FEATURES, QUESTIONS, to_model_inputs
from predict import by_age, estimate, explain, load_artifacts, probabilities, fill_in
from report import SOUTH_ASIAN_NOTE, build_report

AVERAGE = 86  # people per 1,000 in the survey who reported heart disease

EFFECT_LABELS = {
    "AgeCategory": "Age", "BMI": "Body mass index", "Sex": "Sex", "Race": "Survey group",
    "GenHealth": "General health", "PhysicalActivity": "Exercise",
    "DiffWalking": "Trouble walking", "SleepTime": "Sleep", "Smoking": "Smoked",
    "AlcoholDrinking": "Heavy drinking", "Stroke": "Past stroke", "Diabetic": "Diabetes",
    "KidneyDisease": "Kidney disease", "Asthma": "Asthma", "SkinCancer": "Skin cancer",
}


def per_1000(probability):
    # Rounded down, so the number shown always agrees with the cut-off
    return int(probability * 1000 + 1e-6)


def answer_text(name, value):
    for question in QUESTIONS:
        if question["id"] == name and question["type"] == "choice":
            return next(o["label"] for o in question["options"] if o["value"] == value)
    if name == "SleepTime":
        return f"{value:g} hours"
    if name == "AgeCategory":
        return value.replace("-", " to ")
    return f"{value:.1f}"


def build_view(answers):
    cutoff = per_1000(load_artifacts()[3]["Ensemble"])
    view = {"number": AVERAGE, "cutoff": cutoff, "average": AVERAGE, "details": None, "error": None}
    try:
        known = to_model_inputs(answers)
    except ValueError as e:
        return {**view, "error": str(e)}
    if not known:
        return view
    view["number"] = per_1000(estimate(known))
    if len(known) < len(FEATURES):
        return view

    with open("metrics.json") as f:
        scores = json.load(f)["Ensemble"]
    details = {
        "high": view["number"] >= cutoff,
        "effects": [
            {"label": EFFECT_LABELS[name], "answer": answer_text(name, known[name]),
             "change": round(change * 1000)}
            for name, change in explain(known).items()
        ],
        "ages": [
            {"band": band, "number": per_1000(p), "you": band == known["AgeCategory"]}
            for band, p in by_age(known).items()
        ],
        "models": [
            {"name": name, "number": per_1000(p[0])}
            for name, p in probabilities(fill_in(known)).items() if name != "Ensemble"
        ],
        "note": SOUTH_ASIAN_NOTE if known["Race"] == "Asian" else "",
        "recall": round(scores["recall"] * 100),
        "precision": round(scores["precision"] * 100),
    }
    view["details"] = details
    details["report"] = base64.b64encode(build_report(view)).decode()
    return view
