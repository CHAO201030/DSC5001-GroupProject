"""Collect the final e0/e1/e2/e3 results into JSON, CSV and Markdown."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)

sys.path.insert(0, ".")

import experiment2
import experiment3
from model.experiment_param import ExperimentParam
from model.tfidf_lr import TILRModel
from model.tfidf_mlp import MLPClassifierModel, make_dataloader

DATA_PATH = Path("data/processed")
RESULT_PATH = Path("result")
SPLITS = ["yelp_test.csv", "imdb_test.csv", "steam_test.csv"]


def ece(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true)
    prob = np.asarray(y_prob)
    conf = np.maximum(prob, 1 - prob)
    pred = (prob >= 0.5).astype(int)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (conf > low) & (conf <= high)
        if mask.any():
            acc = (pred[mask] == y_true[mask]).mean()
            error += mask.mean() * abs(acc - conf[mask].mean())
    return float(error)


def metrics(y_true, y_pred, y_prob):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": ece(y_true, y_prob),
    }


def find_best(record_path):
    with open(record_path, "r", encoding="utf-8") as f:
        record = json.load(f)
    f1 = record["macro_f1"]
    best_epoch = max(range(1, len(f1) + 1), key=lambda i: f1[i - 1])
    return {
        "epochs_run": len(f1),
        "best_epoch": best_epoch,
        "best_val_macro_f1": float(max(f1)),
    }


def eval_mlp(model, features, targets):
    model.eval()
    probs, labels = [], []
    loader = make_dataloader(features, targets, batch_size=512, shuffle=False)
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb)
            probs.append(torch.softmax(logits, dim=1)[:, 1].cpu())
            labels.append(yb.cpu())
    prob = torch.cat(probs).numpy()
    y_true = torch.cat(labels).numpy()
    pred = (prob >= 0.5).astype(int)
    return metrics(y_true, pred, prob)


def main():
    y_true = {
        name: pd.read_csv(DATA_PATH / name)["label"].to_numpy()
        for name in SPLITS
    }

    results = {"models": {}}

    # M0
    with open(RESULT_PATH / "e0_results.json", "r", encoding="utf-8") as f:
        e0 = json.load(f)
    results["models"]["M0"] = {
        "display": "M0 Majority",
        "hidden_dim": None,
        "splits": {
            name: {
                "accuracy": e0["splits"][name]["accuracy"],
                "macro_f1": e0["splits"][name]["macro_f1"],
                "roc_auc": None,
                "pr_auc": None,
                "brier": None,
                "ece": None,
            }
            for name in SPLITS
        },
    }

    # M1
    m1 = TILRModel()
    m1.load_weights(RESULT_PATH / "TILR_weights.joblib")
    m1_splits = {}
    for name in SPLITS:
        pred, prob = m1.predict(DATA_PATH / name)
        m1_splits[name] = metrics(y_true[name], pred, prob)
    results["models"]["M1"] = {
        "display": "M1 TF-IDF + LR",
        "hidden_dim": None,
        "splits": m1_splits,
    }

    # M2 (e2)
    enc2 = experiment2.Encoder(RESULT_PATH / "TILR_weights.joblib")
    input_dim2 = len(enc2.encoder.vocabulary_)
    X2 = {name: enc2.encode(DATA_PATH / name) for name in SPLITS}
    for hidden in (16, 256):
        model = MLPClassifierModel(
            input_dim2,
            hidden_dim=hidden,
            output_dim=2,
            drop_rate=0.4,
        )
        model.load_weights(RESULT_PATH / f"e2_MLP_weights_{hidden}.pth")
        splits = {
            name: eval_mlp(model, X2[name], torch.as_tensor(y_true[name]))
            for name in SPLITS
        }
        results["models"][f"M2-{hidden}"] = {
            "display": f"M2 TF-IDF + MLP ({hidden})",
            "hidden_dim": hidden,
            "splits": splits,
            "training": find_best(
                RESULT_PATH / f"e2_MLP_train_record_{hidden}.json"
            ),
        }

    # M3 (e3)
    param3 = ExperimentParam(exp_name="e3", hidden_dim=256)
    enc3 = experiment3.Encoder(param3)
    X3 = {name: enc3.encode(DATA_PATH / name) for name in SPLITS}
    for hidden in (16, 256):
        model = MLPClassifierModel(
            384,
            hidden_dim=hidden,
            output_dim=2,
            drop_rate=0.4,
        )
        model.load_weights(RESULT_PATH / f"e3_MLP_weights_{hidden}.pth")
        splits = {
            name: eval_mlp(model, X3[name], torch.as_tensor(y_true[name]))
            for name in SPLITS
        }
        results["models"][f"M3-{hidden}"] = {
            "display": f"M3 MiniLM + MLP ({hidden})",
            "hidden_dim": hidden,
            "splits": splits,
            "training": find_best(
                RESULT_PATH / f"e3_MLP_train_record_{hidden}.json"
            ),
        }

    # Drops relative to yelp_test
    for model_info in results["models"].values():
        yelp = model_info["splits"]["yelp_test.csv"]["macro_f1"]
        model_info["drops"] = {
            "imdb": yelp - model_info["splits"]["imdb_test.csv"]["macro_f1"],
            "steam": yelp - model_info["splits"]["steam_test.csv"]["macro_f1"],
        }

    with open(RESULT_PATH / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # CSV
    rows = []
    for key, info in results["models"].items():
        for split, m in info["splits"].items():
            rows.append(
                {
                    "model": key,
                    "display": info["display"],
                    "hidden_dim": info["hidden_dim"],
                    "split": split.replace(".csv", ""),
                    **m,
                }
            )
    pd.DataFrame(rows).to_csv(
        RESULT_PATH / "results_summary.csv", index=False
    )

    # Markdown
    lines = []
    lines.append("# Experimental results (seed=42)\n")
    lines.append("## Main results (macro-F1)\n")
    lines.append(
        "| Model | Yelp | IMDb | Steam | IMDb drop | Steam drop |\n"
        "|---|---:|---:|---:|---:|---:|\n"
    )
    for key, info in results["models"].items():
        s = info["splits"]
        lines.append(
            f"| {info['display']} | "
            f"{s['yelp_test.csv']['macro_f1']:.4f} | "
            f"{s['imdb_test.csv']['macro_f1']:.4f} | "
            f"{s['steam_test.csv']['macro_f1']:.4f} | "
            f"{info['drops']['imdb']:.4f} | "
            f"{info['drops']['steam']:.4f} |\n"
        )

    lines.append("\n## Calibration\n")
    lines.append(
        "| Model | Yelp ECE | IMDb ECE | Steam ECE | "
        "Yelp Brier | IMDb Brier | Steam Brier |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
    )
    for info in results["models"].values():
        s = info["splits"]
        e = [s[k]["ece"] for k in ("yelp_test.csv", "imdb_test.csv", "steam_test.csv")]
        b = [s[k]["brier"] for k in ("yelp_test.csv", "imdb_test.csv", "steam_test.csv")]
        if e[0] is None:
            continue
        lines.append(
            f"| {info['display']} | "
            f"{e[0]:.4f} | {e[1]:.4f} | {e[2]:.4f} | "
            f"{b[0]:.4f} | {b[1]:.4f} | {b[2]:.4f} |\n"
        )

    lines.append("\n## Training records\n")
    lines.append(
        "| Model | epochs run | best epoch | best val macro-F1 |\n"
        "|---|---:|---:|---:|\n"
    )
    for info in results["models"].values():
        tr = info.get("training")
        if tr:
            lines.append(
                f"| {info['display']} | {tr['epochs_run']} | "
                f"{tr['best_epoch']} | {tr['best_val_macro_f1']:.4f} |\n"
            )

    with open(RESULT_PATH / "results_summary.md", "w", encoding="utf-8") as f:
        f.writelines(lines)

    print(Path(RESULT_PATH / "results_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
