"""Input definitions shared by training, prediction and the web app."""

AGE_CATEGORIES = [
    "18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
    "55-59", "60-64", "65-69", "70-74", "75-79", "80 or older",
]
YES_NO = ["No", "Yes"]

NUMERIC_FEATURES = ["BMI", "SleepTime"]

# Every value the dataset contains. Anything else is rejected, because a value
# the models never saw would otherwise be silently ignored.
CATEGORICAL_FEATURES = {
    "Smoking": YES_NO,
    "AlcoholDrinking": YES_NO,
    "Stroke": YES_NO,
    "DiffWalking": YES_NO,
    "Sex": ["Female", "Male"],
    "AgeCategory": AGE_CATEGORIES,
    "Race": ["American Indian/Alaskan Native", "Asian", "Black", "Hispanic", "Other", "White"],
    "Diabetic": ["No", "No, borderline diabetes", "Yes", "Yes (during pregnancy)"],
    "PhysicalActivity": YES_NO,
    "GenHealth": ["Poor", "Fair", "Good", "Very good", "Excellent"],
    "Asthma": YES_NO,
    "KidneyDisease": YES_NO,
    "SkinCancer": YES_NO,
}

FEATURES = NUMERIC_FEATURES + list(CATEGORICAL_FEATURES)


def age_to_category(age):
    """Convert an age in years to the dataset's age band, e.g. 67 -> '65-69'."""
    if age < 18:
        raise ValueError("The models were trained on adults only (18 or older).")
    if age >= 80:
        return "80 or older"
    if age < 25:
        return "18-24"
    return AGE_CATEGORIES[(int(age) - 25) // 5 + 1]


def calculate_bmi(weight_kg, height_cm):
    if weight_kg <= 0 or height_cm <= 0:
        raise ValueError("Weight and height must be greater than zero.")
    return round(weight_kg / (height_cm / 100) ** 2, 2)


def validate(sample):
    """Raise ValueError if an input is missing or not something the models know."""
    missing = [name for name in FEATURES if name not in sample]
    if missing:
        raise ValueError(f"Missing inputs: {', '.join(missing)}")
    for name, allowed in CATEGORICAL_FEATURES.items():
        if sample[name] not in allowed:
            raise ValueError(f"{name} must be one of {allowed}, got {sample[name]!r}")


def _choices(values, **labels):
    return [{"value": v, "label": labels.get(v, v)} for v in values]


# What the page asks, in order. Height and weight become BMI, and age becomes
# an age band, before anything reaches the models.
QUESTIONS = [
    {"id": "age", "group": "About you", "label": "How old are you?",
     "type": "slider", "min": 18, "max": 100, "start": 50, "unit": "years"},
    {"id": "Sex", "group": "About you", "label": "What is your sex?",
     "type": "choice", "options": _choices(["Female", "Male"])},
    {"id": "Race", "group": "About you", "label": "Which group describes you best?",
     "hint": "These are the groups used in the US survey behind this tool.",
     "type": "choice", "options": [
         {"value": "Asian", "label": "Asian, including South Asian"},
         {"value": "Black", "label": "Black"},
         {"value": "Hispanic", "label": "Hispanic"},
         {"value": "American Indian/Alaskan Native", "label": "Native American or Alaskan"},
         {"value": "White", "label": "White"},
         {"value": "Other", "label": "Another group"},
     ]},
    {"id": "height", "group": "About you", "label": "How tall are you?",
     "type": "number", "min": 100, "max": 250, "unit": "cm"},
    {"id": "weight", "group": "About you", "label": "How much do you weigh?",
     "type": "number", "min": 30, "max": 300, "unit": "kg"},
    {"id": "GenHealth", "group": "Daily life", "label": "How is your health in general?",
     "type": "choice", "options": _choices(CATEGORICAL_FEATURES["GenHealth"])},
    {"id": "PhysicalActivity", "group": "Daily life",
     "label": "Have you exercised in the past 30 days?",
     "hint": "Outside your regular job.", "type": "choice", "options": _choices(YES_NO)},
    {"id": "DiffWalking", "group": "Daily life",
     "label": "Is it hard for you to walk or climb stairs?",
     "type": "choice", "options": _choices(YES_NO)},
    {"id": "SleepTime", "group": "Daily life", "label": "How long do you sleep?",
     "type": "slider", "min": 1, "max": 16, "start": 7, "unit": "hours a day"},
    {"id": "Smoking", "group": "Daily life",
     "label": "Have you smoked 100 or more cigarettes in your life?",
     "hint": "That is about five packs.", "type": "choice", "options": _choices(YES_NO)},
    {"id": "AlcoholDrinking", "group": "Daily life", "label": "Do you drink heavily?",
     "hint": "More than 14 drinks a week for men, or 7 for women.",
     "type": "choice", "options": _choices(YES_NO)},
    {"id": "Stroke", "group": "Health history", "label": "Have you ever had a stroke?",
     "type": "choice", "options": _choices(YES_NO)},
    {"id": "Diabetic", "group": "Health history", "label": "Have you ever had diabetes?",
     "type": "choice", "options": [
         {"value": "No", "label": "No"},
         {"value": "No, borderline diabetes", "label": "Borderline"},
         {"value": "Yes (during pregnancy)", "label": "Only while pregnant"},
         {"value": "Yes", "label": "Yes"},
     ]},
    {"id": "KidneyDisease", "group": "Health history", "label": "Do you have kidney disease?",
     "type": "choice", "options": _choices(YES_NO)},
    {"id": "Asthma", "group": "Health history", "label": "Have you ever had asthma?",
     "type": "choice", "options": _choices(YES_NO)},
    {"id": "SkinCancer", "group": "Health history", "label": "Have you ever had skin cancer?",
     "type": "choice", "options": _choices(YES_NO)},
]


def to_model_inputs(answers):
    """Turn page answers, possibly only some of them, into checked model inputs."""
    inputs = {}
    for question in QUESTIONS:
        value = answers.get(question["id"])
        if value is None:
            continue
        if question["type"] == "choice":
            if value not in [o["value"] for o in question["options"]]:
                raise ValueError(f"{question['label']} got an unknown answer: {value!r}")
            inputs[question["id"]] = value
        elif (isinstance(value, bool) or not isinstance(value, (int, float))
              or not question["min"] <= value <= question["max"]):
            raise ValueError(
                f"{question['label']} Enter a number from {question['min']} to {question['max']}."
            )
    if answers.get("age") is not None:
        inputs["AgeCategory"] = age_to_category(answers["age"])
    if answers.get("SleepTime") is not None:
        inputs["SleepTime"] = answers["SleepTime"]
    if answers.get("height") is not None and answers.get("weight") is not None:
        inputs["BMI"] = calculate_bmi(answers["weight"], answers["height"])
    return inputs
