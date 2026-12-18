import json
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import yaml

ROOT = Path(__file__).resolve().parents[1]
TARGET = "Machine failure"
CATEGORICAL_FEATURES = ["Type"]
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
MODEL_NAME = "predictive-maintenance-model"


def load_split(name: str) -> tuple[pd.DataFrame, pd.Series]:
  df = pd.read_csv(ROOT / f"data/processed/{name}.csv")
  return df[CATEGORICAL_FEATURES + NUMERIC_FEATURES], df[TARGET]


def main() -> None:
  params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
  train_cfg = params["train"]

  tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
  mlflow.set_tracking_uri(tracking_uri)
  mlflow.set_experiment("ai4i-predictive-maintenance")

  X_train, y_train = load_split("train")
  X_val, y_val = load_split("validation")

  preprocessor = ColumnTransformer(
      transformers=[
          (
              "cat",
              OneHotEncoder(
                  categories=[["L", "M", "H"]], handle_unknown="ignore"
              ),
              CATEGORICAL_FEATURES,
          ),
          ("num", StandardScaler(), NUMERIC_FEATURES),
      ]
  )

  classifier = RandomForestClassifier(
      n_estimators=train_cfg["n_estimators"],
      max_depth=train_cfg["max_depth"],
      min_samples_split=train_cfg["min_samples_split"],
      class_weight=train_cfg.get("class_weight", "balanced"),
      random_state=train_cfg["random_state"],
      n_jobs=-1,
  )

  pipeline = Pipeline([
      ("preprocessor", preprocessor),
      ("classifier", classifier),
  ])

  with mlflow.start_run() as run:
    # 1. Log des paramètres
    mlflow.log_params(params["prepare"])
    mlflow.log_params(train_cfg)

    # 2. Entraînement
    pipeline.fit(X_train, y_train)

    # 3. Métriques de validation
    val_preds = pipeline.predict(X_val)
    val_probas = pipeline.predict_proba(X_val)[:, 1]
    val_metrics = {
        "val_accuracy": float(accuracy_score(y_val, val_preds)),
        "val_precision": float(
            precision_score(y_val, val_preds, zero_division=0)
        ),
        "val_recall": float(recall_score(y_val, val_preds, zero_division=0)),
        "val_f1": float(f1_score(y_val, val_preds, zero_division=0)),
        "val_roc_auc": float(roc_auc_score(y_val, val_probas)),
    }
    mlflow.log_metrics(val_metrics)
    print(f"Validation F1: {val_metrics['val_f1']:.4f}")

    # 4. Enregistrement du modèle dans le Model Registry
    model_info = mlflow.sklearn.log_model(
        sk_model=pipeline,
        name="model",
        input_example=X_train.iloc[:3],
        registered_model_name=MODEL_NAME,
    )

    # 5. Sauvegarde des infos du run pour l'étape evaluate.py
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    run_info = {
        "run_id": run.info.run_id,
        "model_name": MODEL_NAME,
        "model_version": str(model_info.registered_model_version),
    }
    (reports_dir / "run_info.json").write_text(
        json.dumps(run_info, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
  main()