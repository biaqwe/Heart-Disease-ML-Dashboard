# Heart Disease Machine Learning Dashboard

A Streamlit dashboard for exploring a heart disease dataset and comparing several machine learning models. The app includes exploratory data analysis, model training, evaluation charts, and live sample predictions.

## Features

- Dataset overview with record count, feature count, disease rate, preview table, summary statistics, correlation heatmap, and feature distributions
- Logistic Regression with accuracy, confusion matrix, prediction probability distribution, and sample prediction
- Random Forest with accuracy, feature importance, confusion matrix, and sample prediction
- Support Vector Machine with ROC curve, AUC score, confusion matrix, and sample prediction
- K-Nearest Neighbors with K-value accuracy comparison, confusion matrix, and sample prediction
- Decision Tree visualization with model accuracy and sample prediction
- K-Means clustering with PCA-based 2D visualization and cluster summaries

## Project Files

```text
.
├── app.py
├── test.py
├── Heart Prediction Quantum Dataset.csv
├── README.md
├── requirements.txt
└── .gitignore
```

The app expects the dataset file to be named exactly:

```text
Heart Prediction Quantum Dataset.csv
```

and placed in the same folder as `app.py`.

Dataset source: [Heart Prediction Dataset Quantum on Kaggle](https://www.kaggle.com/code/rishabhbhartiya/heart-prediction-dataset-quantum/notebook).

## Requirements

Main Python packages used:

- streamlit
- pandas
- numpy
- seaborn
- matplotlib
- scikit-learn

## Setup

Activate the existing virtual environment:

```bash
source venv/bin/activate
```

If you need to recreate the environment, run:

```bash
python3 -m venv venv
source venv/bin/activate
pip install streamlit pandas numpy seaborn matplotlib scikit-learn
```

## Run The App

From the project folder:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal.
