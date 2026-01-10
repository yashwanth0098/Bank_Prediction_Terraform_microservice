import mlflow
import dagshub
from mlflow.exceptions import MlflowException


def load_model():
    dagshub.init(
        repo_owner="yashwanth0098",
        repo_name="Bank_Term_Deposit_terraform",
        mlflow=True,
    )

    try:
        model_uri = "models:/Bank_Term_Deposit_Prediction_Azure_Aws/Production"
        return mlflow.sklearn.load_model(model_uri)

    except MlflowException:
        print("⚠️ Production model not found. Falling back to latest.")
        model_uri = "models:/Bank_Term_Deposit_Prediction_Azure_Aws/latest"
        return mlflow.sklearn.load_model(model_uri)
