# Final-Year-Project
CARDIO CARE: INTELLIGENT RISK ASSESSMENT SYSTEM  FOR HEART DISEASE

A machine learning-powered web app designed to assess an individual’s risk of developing heart disease based on lifestyle and clinical inputs. This AI-driven tool helps bridge the gap between raw health data and actionable insights for early intervention and preventive care.

![CardioCare showing a completed estimate](docs/desktop.png)

## Project Overview

Cardiovascular diseases (CVDs) are the leading cause of death worldwide. Traditional diagnostic tools are limited, invasive, and often inaccessible to many. CardioCare gives a quick, non-invasive risk estimate from demographic, lifestyle and medical history data. It is a student project, not a medical diagnosis.

## Key Features

- **1,000 people in the shape of a heart.** Each dot is a person, and the red ones have heart disease. The heart updates with every answer.
- **An explanation of the result:** how far each answer moves the number, the same answers at other ages, and what each model estimated.
- **Four models averaged:** Random Forest, XGBoost, Logistic Regression and a neural network.
- **A one-page PDF report**, built in memory so no health data is saved on the server.
- **Dark and light themes**, a phone layout, keyboard support and reduced motion.

## Run It

Works with Python 3.12 and 3.13. The trained models are included.

```bash
pip install -r requirements.txt
streamlit run webpage.py
```

To train the models again, or run the tests:

```bash
pip install -r requirements-train.txt
python data_preprocessing.py    # prepares Dataset.csv.csv
python train_models.py          # trains and scores the models, about a minute
python -m pytest
```

## Put It Online

On [Streamlit Community Cloud](https://share.streamlit.io), sign in with GitHub and choose **Create app**. Pick this repository, the `main` branch and `webpage.py`, then deploy.

## Tech Stack

- **Python**, **Scikit-learn**, **XGBoost**, **TensorFlow/Keras**
- **Streamlit** (server and live updates), with a custom HTML, CSS and JavaScript page
- **Pandas**, **NumPy**
- **fpdf2** (for report generation)
- **Joblib** (for model serialization). TensorFlow is only needed for training; the app runs the neural network with NumPy.

## Machine Learning Models Used

- Logistic Regression
- Random Forest
- XGBoost (Extreme Gradient Boosting)
- Feedforward Neural Network (FFNN)
- Ensemble (average of the four probabilities)

## Results

Scores on 63,959 test rows that were not used for training or for choosing cut-offs:

| Model | ROC AUC | Recall | Specificity | Precision | Accuracy |
|---|---|---|---|---|---|
| Random Forest | 0.835 | 79.2% | 72.9% | 21.9% | 73.5% |
| XGBoost | 0.838 | 79.5% | 73.2% | 22.1% | 73.7% |
| Logistic Regression | 0.836 | 79.0% | 73.4% | 22.2% | 73.9% |
| Feedforward Neural Network | 0.840 | 79.4% | 73.8% | 22.5% | 74.3% |
| Ensemble | 0.840 | 79.3% | 73.7% | 22.4% | 74.2% |

**Why accuracy is not the headline.** Only 8.6% of people in the data have heart disease, so a model that always answers "no" is 91% accurate and catches nobody. Each cut-off is instead chosen on separate validation rows to catch about 80% of real cases. The cost is false alarms: about 1 in 4 or 5 people marked high risk have heart disease.

## Data

`Dataset.csv.csv` has 319,795 rows and appears to be the "Personal Key Indicators of Heart Disease" dataset, based on the CDC's 2020 BRFSS survey of US adults.

## Files

| File | What it does |
|---|---|
| `features.py` | The questions, allowed values and input checks |
| `data_preprocessing.py`, `train_models.py` | Prepare the data, then train and score the models |
| `predict.py` | Estimates, live partial estimates and explanations |
| `view.py`, `report.py` | What the page shows, and the PDF |
| `models/` | The trained models the app uses |
| `webpage.py`, `ui/` | The Streamlit app and its page |
| `heart_shape.py` | Places the 1,000 people (`ui/people.json`). Needs a rerun only to change the shape. |

## Limitations

- The data is self-reported and shows who already has heart disease. It does not show who will develop it.
- It covers US adults, so results may not carry over to other countries.
- It has no blood pressure, cholesterol or ECG values, and does not say which type of heart disease a person has.
- Survey groups are broad. People of South Asian descent often have a higher heart risk than the survey's Asian group as a whole, so estimates for them may be too low.

## Credits

The [Lexend](https://github.com/googlefonts/lexend) typeface is used under the SIL Open Font License (`static/FONT-LICENSE.txt`).

![Phone layout and explanations](docs/phone.png)
