
import pandas as pd
import mlflow
import mlflow.sklearn
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor


# ==========================================
# 1. Project Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "house_price.csv"

MODEL_PATH = BASE_DIR / "house_price_model.pkl"

MLFLOW_DB = BASE_DIR / "mlflow.db"


# ==========================================
# 2. MLflow Configuration
# ==========================================

mlflow.set_tracking_uri(
    f"sqlite:///{MLFLOW_DB.as_posix()}"
)

mlflow.set_experiment("House Price Prediction")

print("\nMLflow Tracking URI:")
print(mlflow.get_tracking_uri())


# ==========================================
# 3. Load Dataset
# ==========================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("\nDataset Loaded Successfully!")

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Preview:")
print(df.head())


# ==========================================
# 4. Data Validation
# ==========================================

TARGET = "House_Price"

if TARGET not in df.columns:
    raise ValueError(
        f"Target column '{TARGET}' not found!"
    )

if df.isnull().any().any():
    raise ValueError(
        "Dataset contains missing values. "
        "Please handle them before training."
    )

if df.empty:
    raise ValueError("Dataset is empty!")


# ==========================================
# 5. Features and Target
# ==========================================

X = df.drop(columns=[TARGET])

y = df[TARGET]

print("\nNumber of Features:", X.shape[1])

print("Number of Samples:", X.shape[0])


# ==========================================
# 6. Split Dataset
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Samples:", len(X_train))

print("Testing Samples:", len(X_test))


# ==========================================
# 7. Define Models
# ==========================================

models = {

    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
}


# ==========================================
# 8. Train and Track Models
# ==========================================

results = []

for model_name, model in models.items():

    print("\n" + "=" * 50)
    print("Training:", model_name)
    print("=" * 50)

    with mlflow.start_run(run_name=model_name):

        # ----------------------------------
        # Train Model
        # ----------------------------------

        model.fit(X_train, y_train)

        # ----------------------------------
        # Predictions
        # ----------------------------------

        train_predictions = model.predict(X_train)

        test_predictions = model.predict(X_test)

        # ----------------------------------
        # Evaluation Metrics
        # ----------------------------------

        mae = mean_absolute_error(
            y_test,
            test_predictions
        )

        mse = mean_squared_error(
            y_test,
            test_predictions
        )

        rmse = mse ** 0.5

        r2 = r2_score(
            y_test,
            test_predictions
        )

        train_r2 = r2_score(
            y_train,
            train_predictions
        )

        # ----------------------------------
        # Log Parameters
        # ----------------------------------

        mlflow.log_param("model_name", model_name)

        mlflow.log_param("test_size", 0.2)

        mlflow.log_param("random_state", 42)

        mlflow.log_param("dataset_rows", len(df))

        mlflow.log_param(
            "number_of_features",
            X.shape[1]
        )

        mlflow.log_param(
            "training_rows",
            len(X_train)
        )

        mlflow.log_param(
            "testing_rows",
            len(X_test)
        )

        # Model-specific Parameters

        if model_name == "Random Forest":

            mlflow.log_params({
                "n_estimators": 200,
                "max_depth": 10
            })

        elif model_name == "XGBoost":

            mlflow.log_params({
                "n_estimators": 300,
                "learning_rate": 0.05,
                "max_depth": 6,
                "subsample": 0.8,
                "colsample_bytree": 0.8
            })

        # ----------------------------------
        # Log Metrics
        # ----------------------------------

        mlflow.log_metrics({

            "MAE": mae,

            "MSE": mse,

            "RMSE": rmse,

            "R2": r2,

            "Train_R2": train_r2

        })

        # ----------------------------------
        # Log Model
        # ----------------------------------

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=X_train.head(5)
        )

        # ----------------------------------
        # Print Results
        # ----------------------------------

        print("MAE:", mae)

        print("MSE:", mse)

        print("RMSE:", rmse)

        print("Test R2:", r2)

        print("Train R2:", train_r2)

        # ----------------------------------
        # Save Results
        # ----------------------------------

        results.append({

            "Model": model_name,

            "MAE": mae,

            "MSE": mse,

            "RMSE": rmse,

            "R2": r2,

            "Train_R2": train_r2

        })


# ==========================================
# 9. Compare Models
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="RMSE",
    ascending=True
)

print("\n" + "=" * 60)

print("MODEL COMPARISON")

print("=" * 60)

print(results_df.to_string(index=False))


# ==========================================
# 10. Select Best Model
# ==========================================

best_model_name = results_df.iloc[0]["Model"]

best_model = models[best_model_name]

best_rmse = results_df.iloc[0]["RMSE"]

best_r2 = results_df.iloc[0]["R2"]


# ==========================================
# 11. Save Best Model
# ==========================================

joblib.dump(
    best_model,
    MODEL_PATH
)

print("\n" + "=" * 60)

print("BEST MODEL INFORMATION")

print("=" * 60)

print("Best Model:", best_model_name)

print("Best RMSE:", best_rmse)

print("Best R2:", best_r2)

print("\nBest Model Saved Successfully!")

print("Model Path:", MODEL_PATH)


# ==========================================
# 12. Save Comparison Results
# ==========================================

RESULTS_PATH = BASE_DIR / "model_comparison.csv"

results_df.to_csv(
    RESULTS_PATH,
    index=False
)

print("\nComparison Results Saved!")

print("Results Path:", RESULTS_PATH)

print("\nALL TRAINING EXPERIMENTS COMPLETED!")
