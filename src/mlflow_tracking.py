
import os
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.compose import TransformedTargetRegressor

# Project paths
PROJECT_ROOT = os.getcwd()

TRAIN_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed", "train_features.csv"
)
TEST_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed", "test_features.csv"
)

TARGET = "target_pm25_next_hour"

# Load datasets
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

# Separate features and target
feature_columns = [
    "PM2.5",
    "pm25_lag1",
    "pm25_lag2",
    "hour_of_day"
]

X_train = train[feature_columns]
y_train = train[TARGET]

X_test = test[feature_columns]
y_test = test[TARGET]

# MLflow experiment
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Beijing_PM25_MLOps")

# Run three experiments
for alpha in [0.1, 1.0, 10.0]:

    with mlflow.start_run(run_name=f"Ridge_alpha_{alpha}"):

        # Create model pipeline
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha))
        ])

        # Train model
        model.fit(X_train, y_train)

        # Predictions
        predictions = model.predict(X_test)

        # Evaluation
        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5

        # Log parameters
        mlflow.log_param("model", "Ridge Regression")
        mlflow.log_param("alpha", alpha)
        mlflow.log_param("feature_count", len(feature_columns))
        mlflow.log_param("target", TARGET)
        mlflow.log_param("training_rows", len(X_train))
        mlflow.log_param("test_rows", len(X_test))

        # Log metrics
        mlflow.log_metric("MAE", mae)
        mlflow.log_metric("RMSE", rmse)

        # Log tags
        mlflow.set_tag("station", "Aotizhongxin")
        mlflow.set_tag("forecast_horizon", "1 hour")

        # Save prediction results
        results = pd.DataFrame({
            "actual": y_test,
            "predicted": predictions
        })

        results.to_csv("predictions_for_mlflow.csv", index=False)

        mlflow.log_artifact("predictions_for_mlflow.csv")

     
        # Log trained model
        mlflow.sklearn.log_model(
            sk_model=model,
            name="ridge_model",
            skops_trusted_types=["numpy.dtype"]
        )

        print(f"\nRidge alpha: {alpha}")
        print(f"MAE: {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")

print("\nAll three MLflow experiments completed.")

