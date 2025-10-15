import warnings
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Suppress sklearn warnings and set a custom MLflow experiment
warnings.filterwarnings("ignore")
mlflow.set_experiment("Basic-MLOps-Project")

def evaluate(actual, pred):
    """Calculates common regression metrics."""
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2

# --- Simplified Data for a basic example (replace with real data ingestion) ---
# NOTE: Using a simple synthetic dataset as Boston is deprecated
np.random.seed(42)
X = pd.DataFrame(np.random.rand(100, 5), columns=[f'feature_{i}' for i in range(5)])
y = 5 * X['feature_0'] + 2 * X['feature_1'] - 1 + np.random.randn(100) * 0.5
df = X.copy()
df['target'] = y
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    # 1. Start MLflow Run
    with mlflow.start_run():
        
        # 2. Data Preparation
        train, test = train_test_split(df, test_size=0.2, random_state=42)
        train_x = train.drop(["target"], axis=1)
        test_x = test.drop(["target"], axis=1)
        train_y = train[["target"]]
        test_y = test[["target"]]

        # 3. Model Training
        lr = LinearRegression()
        lr.fit(train_x, train_y)
        predictions = lr.predict(test_x)

        # 4. Evaluation
        (rmse, mae, r2) = evaluate(test_y, predictions)
        
        print(f"Linear Regression Model Metrics:")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {mae:.4f}")
        print(f"  R2: {r2:.4f}")

        # 5. MLflow Logging (Model, Metrics, Parameters)
        
        # Log hyperparameters (in this case, none for LinearRegression, but good practice)
        mlflow.log_param("model_name", "LinearRegression")
        mlflow.log_param("test_split", 0.2)

        # Log metrics
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)

        # Log the model (artifact)
        mlflow.sklearn.log_model(lr, "model")
        
        print(f"MLflow Run ID: {mlflow.last_active_run().info.run_id}")
