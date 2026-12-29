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
