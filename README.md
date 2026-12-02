# Hospital Waiting Time Analysis and Prediction Using Statistical and Machine Learning Techniques

## Introduction

This project is a local web application for a **Statistics for Machine Learning** laboratory.
It analyses **synthetic hospital operational data** and estimates **patient waiting time**.
It is not a diagnosis tool, does not store real patient records, and does not connect to a hospital information system.

Users can load the bundled sample dataset (or upload a compatible CSV), inspect descriptive statistics,
visualise patterns, run correlation and hypothesis tests, train regression models, and estimate waiting time
for a new operational profile.

## Objectives

- Describe waiting time using mean, median, variance, standard deviation, quartiles, and IQR.
- Show how waiting time varies by department and other operational factors.
- Measure linear association between numerical variables and waiting time (Pearson correlation).
- Detect unusually long waits with the IQR outlier rule (without automatically deleting them).
- Test whether two groups have different mean waiting times (Welch two-sample t-test).
- Train **Linear Regression** and **Random Forest Regression**, compare MAE, MSE, RMSE, and R², and produce an estimate.

## Technologies used

- Python, Flask
- Pandas, NumPy
- SciPy
- Scikit-learn
- Matplotlib, Seaborn
- Chart.js (interactive dashboard charts)
- HTML5, CSS3, JavaScript
- SQLite (prediction history and current dataset path)

## Statistical techniques

- **Mean / median**: centre of waiting time; comparing them suggests skewness.
- **Variance / standard deviation**: spread of waiting times.
- **Quartiles and IQR**: robust spread; used for outlier fences.
- **Pearson correlation**: linear association; correlation is not causation.
- **Hypothesis testing**: H₀ of equal group means vs H₁ of a difference, using a two-sample t-test at α = 0.05.

## Machine learning techniques

- **Linear Regression**: a linear model after one-hot encoding of categorical features.
- **Random Forest Regression**: an ensemble of decision trees; feature importances are taken from the fitted forest.

Both models use an 80% / 20% train/test split with `random_state=42`.

## Installation

Use Python 3.10 or newer.

```bash
cd hospital_waiting_time
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS / Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the application

Generate (or regenerate) the sample dataset:

```bash
python generate_dataset.py
```

Start the server:

```bash
python app.py
```

Open a browser at [http://127.0.0.1:5000](http://127.0.0.1:5000).

On first launch the app preprocesses the sample CSV, trains both models, and writes chart images under `static/charts/`.

## Project structure

| Path | Role |
| --- | --- |
| `app.py` | Flask routes, SQLite, page wiring |
| `generate_dataset.py` | Synthetic CSV generator |
| `data/` | Sample dataset and uploads |
| `utils/data_processing.py` | Validation, imputation, IQR outliers |
| `utils/statistics.py` | Descriptive stats, correlation, t-tests, key findings |
| `utils/visualization.py` | Matplotlib / Seaborn figures and Chart.js payloads |
| `utils/ml_models.py` | Training, metrics, prediction, feature importance |
| `templates/` | HTML pages |
| `static/` | CSS, JavaScript, generated charts |
| `models/` | Saved scikit-learn pipelines |
| `hospital_app.db` | SQLite database created at runtime |

## Dataset

The file `data/hospital_waiting_time.csv` is **synthetic**. Waiting time is generated with a noisy relationship to
queue length, doctor/staff availability, department, emergency status, appointment type, and day of week,
plus a small number of extreme values so IQR outlier detection can be demonstrated.

Expected columns:

`Patient_ID`, `Age`, `Gender`, `Department`, `Arrival_Time`, `Day_of_Week`,
`Number_of_Patients_Ahead`, `Doctor_Availability`, `Staff_Availability`,
`Emergency_Case`, `Appointment_Type`, `Consultation_Duration`, `Waiting_Time`.

## Limitations

This is an educational project. Results should not be treated as real hospital performance, clinical triage,
or a guaranteed waiting time for any patient.

## Typical demonstration flow

1. Dataset summary and preprocessing  
2. Descriptive statistics  
3. Visualizations  
4. Department analysis  
5. Correlation  
6. IQR outliers  
7. Hypothesis test  
8. Model comparison, feature importance, and prediction  
9. Prediction history  
