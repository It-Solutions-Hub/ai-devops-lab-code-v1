
"""
Kubeflow pipeline component:
Trains a candidate Random Forest model and logs it to MLflow.

Features:
- Fixed dataset and deterministic train/test split.
- Configurable n_estimators and max_depth.
- Explicit MLflow tracking URI validation.
- Cloudpickle model serialization to avoid the skops
  untrusted sklearn.tree._tree.Tree error.
- Dataset and input validation.
- Preserves RUN_ID, ACCURACY and F1 output format.
"""

import argparse
import os
import sys
import traceback

import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATASET_PATH = os.environ.get(
    "LAB_DATASET_PATH",
    "/opt/lab/dataset/churn_dataset.csv"
)

DEFAULT_EXPERIMENT = "churn-model-training"


# --------------------------------------------------
# Dataset validation
# --------------------------------------------------

def load_dataset():

    if not os.path.isfile(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    if df.empty:
        raise ValueError("Dataset is empty.")

    if "target" not in df.columns:
        raise ValueError(
            "Dataset must contain a 'target' column."
        )

    if df.isnull().any().any():
        raise ValueError(
            "Dataset contains missing values. "
            "Please check the input dataset."
        )

    X = df.drop(columns=["target"])
    y = df["target"]

    if X.empty or X.shape[1] == 0:
        raise ValueError(
            "Dataset does not contain feature columns."
        )

    if y.nunique() != 2:
        raise ValueError(
            "This lab expects a binary classification target."
        )

    if y.value_counts().min() < 2:
        raise ValueError(
            "Each target class must contain at least two records."
        )

    return X, y


# --------------------------------------------------
# MLflow configuration
# --------------------------------------------------

def configure_mlflow(experiment_name):

    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI"
    )

    if not tracking_uri:
        raise RuntimeError(
            "MLFLOW_TRACKING_URI environment variable is missing. "
            "Check the Kubeflow pipeline configuration."
        )

    if not tracking_uri.startswith(("http://", "https://")):
        raise ValueError(
            f"Invalid MLflow tracking URI: {tracking_uri}. "
            "Expected an HTTP or HTTPS URL."
        )

    mlflow.set_tracking_uri(tracking_uri)

    print(
        f"MLflow tracking URI: {mlflow.get_tracking_uri()}",
        flush=True
    )

    mlflow.set_experiment(experiment_name)


# --------------------------------------------------
# Training
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Train and log a Random Forest candidate model."
    )

    parser.add_argument(
        "--label",
        required=True,
        choices=["v1", "v2"],
        help="Candidate version label."
    )

    parser.add_argument(
        "--n-estimators",
        type=int,
        required=True
    )

    parser.add_argument(
        "--max-depth",
        type=int,
        required=True
    )

    parser.add_argument(
        "--experiment",
        default=DEFAULT_EXPERIMENT
    )

    args = parser.parse_args()

    if args.n_estimators <= 0:
        raise ValueError(
            "n_estimators must be greater than zero."
        )

    if args.max_depth <= 0:
        raise ValueError(
            "max_depth must be greater than zero."
        )

    print("========== TRAINING STARTED ==========", flush=True)

    # Configure remote MLflow tracking.
    configure_mlflow(args.experiment)

    # Load and validate dataset.
    X, y = load_dataset()

    print(
        f"Dataset loaded successfully: {X.shape[0]} rows, "
        f"{X.shape[1]} features",
        flush=True
    )

    # Deterministic train/test split.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=7,
        stratify=y
    )

    print(
        f"Training records: {len(X_train)}",
        flush=True
    )

    print(
        f"Testing records: {len(X_test)}",
        flush=True
    )

    # Start MLflow run.
    with mlflow.start_run(
        run_name=f"candidate-{args.label}"
    ) as run:

        # Create Random Forest model.
        clf = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            random_state=42
        )

        # Train model.
        print("Training Random Forest model...", flush=True)

        clf.fit(X_train, y_train)

        # Generate predictions.
        preds = clf.predict(X_test)

        # Calculate evaluation metrics.
        acc = accuracy_score(y_test, preds)

        f1 = f1_score(
            y_test,
            preds,
            zero_division=0
        )

        # Log model parameters.
        mlflow.log_param(
            "n_estimators",
            args.n_estimators
        )

        mlflow.log_param(
            "max_depth",
            args.max_depth
        )

        mlflow.log_param(
            "random_state",
            42
        )

        mlflow.log_param(
            "train_test_random_state",
            7
        )

        # Log evaluation metrics.
        mlflow.log_metric(
            "accuracy",
            float(acc)
        )

        mlflow.log_metric(
            "f1_score",
            float(f1)
        )

        # Add candidate label.
        mlflow.set_tag(
            "lab_version",
            args.label
        )

        # Log model using cloudpickle serialization.
        # This avoids the current skops untrusted-type error.
        print("Logging model to MLflow...", flush=True)

        mlflow.sklearn.log_model(
            sk_model=clf,
            artifact_path="model",
            serialization_format="cloudpickle"
        )

        # Preserve output format required by train_op.
        print(
            f"RUN_ID={run.info.run_id}",
            flush=True
        )

        print(
            f"ACCURACY={acc:.4f}",
            flush=True
        )

        print(
            f"F1={f1:.4f}",
            flush=True
        )

    print("========== TRAINING COMPLETED ==========", flush=True)


# --------------------------------------------------
# Entry point
# --------------------------------------------------

if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print(
            f"TRAINING ERROR: {exc}",
            file=sys.stderr,
            flush=True
        )

        traceback.print_exc()

        sys.exit(1)
