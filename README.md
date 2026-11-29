# 🏠 House Price Prediction | Machine Learning Project

## 📌 Project Overview

This project aims to predict house prices using Machine Learning regression techniques.

The model estimates property prices based on several housing characteristics, including square footage, number of bedrooms, number of bathrooms, year built, lot size, garage size, and neighborhood quality.

The project demonstrates an end-to-end Machine Learning workflow, covering data analysis, preprocessing, model training, experiment tracking, evaluation, and deployment.

## 🎯 Project Objectives

- Analyze housing data and identify the key factors influencing house prices.
- Perform data preprocessing and exploratory data analysis (EDA).
- Build and train Machine Learning regression models.
- Evaluate and compare model performance.
- Track experiments and evaluation metrics using MLflow.
- Develop an interactive application for house price prediction.

## 📊 Dataset Description

The dataset contains housing-related features used to predict the target variable `House_Price`.

| Feature | Description |
|---|---|
| Square_Footage | Total house area |
| Num_Bedrooms | Number of bedrooms |
| Num_Bathrooms | Number of bathrooms |
| Year_Built | Construction year |
| Lot_Size | Total lot size |
| Garage_Size | Garage size |
| Neighborhood_Quality | Neighborhood quality score |

**Target Variable:** `House_Price`

## 🛠️ Technologies & Tools

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- MLflow
- FastAPI
- Streamlit
- Joblib

## ⚙️ Machine Learning Workflow

1. Data Loading and Understanding
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Analysis
5. Model Training
6. Model Evaluation
7. Experiment Tracking with MLflow
8. Model Deployment

## 📈 Experiment Tracking with MLflow

MLflow is used to manage and track Machine Learning experiments.

The experiments record:

- Model parameters.
- Training and evaluation metrics.
- Different model runs.
- Model performance comparisons.

Evaluation metrics include:

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² Score

## 📂 Project Structure

```text
House-Price-Prediction/
│
├── App.py
├── main.py
├── train.py
├── HouseHold.ipynb
├── README.md
└── requirements.txt
```

## 🚀 Installation & Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project directory

```bash
cd House-Price-Prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the Machine Learning models

```bash
python train.py
```

### 5. Launch MLflow UI

```bash
mlflow ui
```

Open:

http://127.0.0.1:5000

### 6. Run the FastAPI application

```bash
python -m uvicorn main:app --reload
```

Open the API documentation:

http://127.0.0.1:8000/docs

### 7. Run the Streamlit application

```bash
streamlit run App.py
```

## 🔮 Future Improvements

- Experiment with additional regression algorithms.
- Apply hyperparameter optimization.
- Improve model generalization.
- Enhance the user interface.
- Expand the dataset with additional housing features.

## 👩‍💻 Author

**Nadia Mohamed**

Machine Learning Enthusiast

GitHub: https://github.com/NadiaMohamed94

---

*This project was developed to demonstrate practical Machine Learning skills, model evaluation, experiment tracking, and deployment.*
