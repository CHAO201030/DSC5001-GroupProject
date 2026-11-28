"""Experiment 0: majority-class baseline.

The majority label is estimated on yelp_train only and applied unchanged to
every test split.  Probabilistic metrics (ROC-AUC, PR-AUC, Brier, ECE) are not
meaningful for a constant predictor and are therefore omitted.
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

DATA_PATH = "./data/processed/"
SAVE_PATH = "./result/"

SPLITS = [
    "yelp_test.csv",
    "imdb_test.csv",
    "steam_test.csv",
    "imdb_test_lengthmatched.csv",
    "steam_test_lengthmatched.csv",
    "steam_test_min5.csv",
]


def get_majority_label(train_path):
    labels = pd.read_csv(train_path)["label"]
    counts = labels.value_counts()
    top = counts[counts == counts.max()].index
    tie = len(top) > 1
    # Deterministic tie-break: choose the smallest label.
    return int(sorted(top)[0]), bool(tie), counts.to_dict()


def evaluate(y_true, y_pred):
    labels = [0, 1]
    return {
        "n": int(len(y_true)),
        "positive": int((y_true == 1).sum()),
        "negative": int((y_true == 0).sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "negative_f1": float(
            f1_score(y_true, y_pred, pos_label=0, zero_division=0)
        ),
        "positive_f1": float(
            f1_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "labels": labels,
    }


def main():
    majority, tie, train_counts = get_majority_label(
        DATA_PATH + "yelp_train.csv"
    )
    print(
        f"yelp_train label counts: {train_counts} | "
        f"majority={majority} | tie={tie}"
    )

    results = {
        "experiment": "e0",
        "model": "majority",
        "majority_label": majority,
        "tie": tie,
        "train_counts": {str(k): int(v) for k, v in train_counts.items()},
        "splits": {},
    }

    for data_name in SPLITS:
        data = pd.read_csv(DATA_PATH + data_name)
        y_true = data["label"].to_numpy()
        y_pred = np.full(len(y_true), majority, dtype=int)
        metrics = evaluate(y_true, y_pred)
        results["splits"][data_name] = metrics
        print(
            f"{data_name:32s} n={metrics['n']:4d} "
            f"acc={metrics['accuracy']:.4f} "
            f"macro_f1={metrics['macro_f1']:.4f}"
        )

    with open(SAVE_PATH + "e0_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
