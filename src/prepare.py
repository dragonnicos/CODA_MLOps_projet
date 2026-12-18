from pathlib import Path

import pandas as pd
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


def main() -> None:
    config = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))["prepare"]
    raw = pd.read_csv(ROOT / "data/raw/ai4i2020.csv")
    data = raw[[*FEATURES, TARGET]]
    if data.isna().any().any() or set(data[TARGET]) != {0, 1}:
        raise ValueError("Le dataset contient des valeurs manquantes ou une cible inattendue.")

    valid_fraction = config["validation_fraction"]
    test_fraction = config["test_fraction"]
    if min(valid_fraction, test_fraction) <= 0 or valid_fraction + test_fraction >= 1:
        raise ValueError("Les fractions de validation et de test doivent laisser des données d'entraînement.")
    validation_start = round(len(data) * (1 - valid_fraction - test_fraction))
    test_start = round(len(data) * (1 - test_fraction))
    splits = {
        "train": data.iloc[:validation_start],
        "validation": data.iloc[validation_start:test_start],
        "test": data.iloc[test_start:],
    }
    if any(split[TARGET].nunique() != 2 for split in splits.values()):
        raise ValueError("Les trois sous-ensembles doivent contenir les deux classes.")
    out = ROOT / "data/processed"
    out.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        split.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: {len(split)} observations, {split[TARGET].sum()} défaillances")


if __name__ == "__main__":
    main()
