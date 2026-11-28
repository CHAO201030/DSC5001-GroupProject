import argparse
import random
import numpy as np
import pandas as pd
from model.tfidf_lr import TILRModel
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, brier_score_loss, average_precision_score


DATA_PATH = "./data/processed/"
SAVE_PATH = "./result/"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


def ece(y_true, y_pred_prob, n_bins=10):
    y_true = np.asarray(y_true)
    prob = np.asarray(y_pred_prob)
    conf = np.maximum(prob, 1 - prob)
    pred = (prob >= 0.5).astype(int)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (conf > low) & (conf <= high)
        if not mask.any():
            continue
        acc = (pred[mask] == y_true[mask]).mean()
        error += mask.mean() * abs(acc - conf[mask].mean())
    return float(error)


def train():
    model = TILRModel()
    model.fit(data_path=DATA_PATH + "yelp_train.csv")
    model.save_weights(SAVE_PATH + "TILR_weights.joblib")


def evaluate(y_true, y_pred, y_pred_prob):
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"Macro-F1: {f1_score(y_true, y_pred, average="macro", zero_division=0):.4f}")
    print(f"ROC_AUC: {roc_auc_score(y_true, y_pred_prob):.4f}")
    print(f"PR-AUC: {average_precision_score(y_true, y_pred_prob):.4f}")
    print(f"Brier: {brier_score_loss(y_true, y_pred_prob):.4f}")
    print(f"ECE: {ece(y_true, y_pred_prob):.4f}")
    # print(classification_report(y_true, y_pred))


def inference():
    model = TILRModel()
    model.load_weights(SAVE_PATH + "TILR_weights.joblib")

    for data_name in ["yelp_test.csv", "imdb_test.csv", "steam_test.csv"]:
        print("="*50, f" {data_name} ", "="*50, sep="")
    
        y_true = pd.read_csv(DATA_PATH + data_name)["label"]
        y_pred, y_pred_prob = model.predict(DATA_PATH + data_name)

        evaluate(y_true, y_pred, y_pred_prob)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=["train", "infer"] , default="infer")
    args = parser.parse_args()

    set_seed()

    if args.mode == "train":
        train()
    elif args.mode == "infer":
        inference()
    else:
        print("train or infer")


if __name__ == "__main__":
    # print(DATA_PATH + "yelp_train.csv")
    main()