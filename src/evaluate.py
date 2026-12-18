import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import yaml

ROOT = Path(__file__).resolve().parents[1]
TARGET = "Machine failure"
FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


def save_plots(
    model, X_test: pd.DataFrame, y_test: pd.Series, out_dir: Path
) -> list[Path]:
  preds = model.predict(X_test)
  probas = model.predict_proba(X_test)[:, 1]

  cm_path = out_dir / "confusion_matrix.png"
  fig, ax = plt.subplots(figsize=(6, 5))
  ConfusionMatrixDisplay.from_predictions(y_test, preds, ax=ax, cmap="Blues")
  ax.set_title("Matrice de confusion (Test)")
  fig.savefig(cm_path, bbox_inches="tight")
  plt.close(fig)

  pr_path = out_dir / "precision_recall_curve.png"
  fig, ax = plt.subplots(figsize=(6, 5))
  PrecisionRecallDisplay.from_predictions(y_test, probas, ax=ax)
  ax.set_title("Courbe Precision-Recall (Test)")
  fig.savefig(pr_path, bbox_inches="tight")
  plt.close(fig)

  return [cm_path, pr_path]


def main() -> None:
  params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
  min_f1 = params["evaluate"]["min_f1_threshold"]

  reports_dir = ROOT / "reports"
  run_info = json.loads(
      (reports_dir / "run_info.json").read_text(encoding="utf-8")
  )
  model_name = run_info["model_name"]
  model_version = run_info["model_version"]
  run_id = run_info["run_id"]

  tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
  mlflow.set_tracking_uri(tracking_uri)
  client = MlflowClient()

  # 1. Chargement du jeu de test et du modèle candidat
  test_df = pd.read_csv(ROOT / "data/processed/test.csv")
  X_test, y_test = test_df[FEATURES], test_df[TARGET]
  model = mlflow.sklearn.load_model(f"models:/{model_name}/{model_version}")

  # 2. Calcul des métriques de test
  preds = model.predict(X_test)
  probas = model.predict_proba(X_test)[:, 1]
  test_metrics = {
      "test_accuracy": float(accuracy_score(y_test, preds)),
      "test_precision": float(precision_score(y_test, preds, zero_division=0)),
      "test_recall": float(recall_score(y_test, preds, zero_division=0)),
      "test_f1": float(f1_score(y_test, preds, zero_division=0)),
      "test_roc_auc": float(roc_auc_score(y_test, probas)),
  }
  print(
      f"Test F1 (v{model_version}): {test_metrics['test_f1']:.4f} | ROC-AUC:"
      f" {test_metrics['test_roc_auc']:.4f}"
  )

  # 3. Log des métriques et artefacts graphiques dans le run MLflow
  plot_paths = save_plots(model, X_test, y_test, reports_dir)
  with mlflow.start_run(run_id=run_id):
    mlflow.log_metrics(test_metrics)
    for plot in plot_paths:
      mlflow.log_artifact(str(plot), artifact_path="evaluation_plots")

  # Export JSON suivi par DVC
  (reports_dir / "metrics.json").write_text(
      json.dumps(test_metrics, indent=2), encoding="utf-8"
  )

  # 4. Vérification du seuil et attribution de l'alias @staging
  if test_metrics["test_f1"] < min_f1:
    raise ValueError(
        f"Modèle v{model_version} rejeté : test_f1"
        f" ({test_metrics['test_f1']:.4f}) < seuil ({min_f1})."
    )

  client.set_registered_model_alias(
      name=model_name,
      alias="staging",
      version=model_version,
  )
  print(
      f"✅ Modèle '{model_name}' v{model_version} enregistré avec l'alias"
      " @staging !"
  )


if __name__ == "__main__":
  main()