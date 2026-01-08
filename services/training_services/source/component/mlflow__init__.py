import mlflow
import dagshub


def init_mlflow():
    """
    Initializes MLflow with DagsHub tracking & registry.
    Safe for multiple runs.
    """
    dagshub.init(
        repo_owner="yashwanth0098",
        repo_name="Bank_Term_Deposit_Prediction_Azure_Aws",
        mlflow=True,
    )


    EXPERIMENT_NAME = "Bank_Term_Deposit_Model_Training_and_Evaluate"
    mlflow.set_experiment(EXPERIMENT_NAME)
    mlflow.set_registry_uri(mlflow.get_tracking_uri())