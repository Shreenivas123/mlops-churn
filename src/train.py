"""
Trains an XGBoost churn classifier, logs everything to MLflow
(params, metrics, model artifact, feature schema), registers the
model version, and also drops a plain joblib copy for the pipeline's
own DVC-tracked output (models/model.joblib) so `dvc repro` has a
concrete artifact to hash even if the MLflow server is unreachable.
"""
import json
import joblib
import yaml
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


CATEGORICAL = ["contract_type"]
NUMERIC = [
    "tenure_months", "monthly_charges", "total_charges",
    "tech_support", "num_support_tickets", "payment_delay_days", "is_senior",
]
TARGET = "churned"


def build_pipeline(hp: dict) -> Pipeline:
    preprocess = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
        remainder="passthrough",
    )
    model = XGBClassifier(
        n_estimators=hp["n_estimators"],
        max_depth=hp["max_depth"],
        learning_rate=hp["learning_rate"],
        subsample=hp["subsample"],
        colsample_bytree=hp["colsample_bytree"],
        eval_metric="logloss",
        random_state=42,
    )
    return Pipeline(steps=[("preprocess", preprocess), ("model", model)])


def main():
    cfg = yaml.safe_load(open("params.yaml"))["train"]
    hp = cfg["hyperparams"]

    df = pd.read_csv(cfg["data_path"])
    X, y = df[CATEGORICAL + NUMERIC], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["test_size"], random_state=cfg["seed"], stratify=y
    )

    mlflow.set_tracking_uri(cfg["mlflow_tracking_uri"])
    mlflow.set_experiment(cfg["mlflow_experiment"])

    with mlflow.start_run():
        mlflow.log_params(hp)
        mlflow.log_param("train_rows", len(X_train))
        mlflow.log_param("test_rows", len(X_test))

        pipe = build_pipeline(hp)
        pipe.fit(X_train, y_train)

        preds = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, preds),
            "f1": f1_score(y_test, preds),
            "precision": precision_score(y_test, preds),
            "recall": recall_score(y_test, preds),
            "roc_auc": roc_auc_score(y_test, proba),
        }
        mlflow.log_metrics(metrics)
        print("Eval metrics:", json.dumps(metrics, indent=2))

        signature = mlflow.models.infer_signature(X_train, pipe.predict(X_train))
        mlflow.sklearn.log_model(
            pipe,
            artifact_path="model",
            signature=signature,
            registered_model_name=cfg["register_model_name"],
            serialization_format="cloudpickle",
        )

        # local artifact for DVC to track / for FastAPI to load without
        # needing a live MLflow server (useful inside the k8s pod)
        out_path = Path(cfg["model_output"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, out_path)

        metrics_path = Path("models/metrics.json")
        metrics_path.write_text(json.dumps(metrics, indent=2))

        print(f"Model saved to {out_path}, run_id={mlflow.active_run().info.run_id}")


if __name__ == "__main__":
    main()
