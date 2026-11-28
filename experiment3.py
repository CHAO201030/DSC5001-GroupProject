import argparse
import copy
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.nn import CrossEntropyLoss
import joblib
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, brier_score_loss, average_precision_score
from model.experiment_param import ExperimentParam
from model.tfidf_mlp import MLPClassifierModel, make_dataloader, get_device
from tqdm import tqdm


DATA_PATH = "./data/processed/"
SAVE_PATH = "./result/"
EMBEDDING_DIR = Path(__file__).resolve().parent / "result" / "embeddings"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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


class Encoder:
    def __init__(self, param: ExperimentParam, path=None):
        # `path` is kept for framework compatibility; the sentence encoder
        # does not use TF-IDF weights.
        device = get_device()
        self.embedding_batch_size = param.embedding_batch_size
        self.encoder = SentenceTransformer(param.sentence_model, device=device)
        self.encoder.max_seq_length = param.max_seq_length
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)

    def encode(self, data_path):
        cache_path = (
            EMBEDDING_DIR / f"minilm_l6_v2_{Path(data_path).stem}.npy"
        )
        if cache_path.exists():
            return torch.from_numpy(np.load(cache_path)).float()

        data = pd.read_csv(data_path)
        emb = self.encoder.encode(
            data["text"].tolist(),
            batch_size=self.embedding_batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )

        EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, emb)
        return torch.from_numpy(emb).float()


class EarlyStop:
    def __init__(self, patience=3, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = -float("inf")
        self.counter = 0
        self.stop = False

    def update(self, score):
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.stop = True
        return False

    def is_stop(self):
        return self.stop


def train(param: ExperimentParam):
    encoder = Encoder(param)

    # train data
    train_data = encoder.encode(DATA_PATH + "yelp_train.csv")
    train_target = torch.as_tensor(
        pd.read_csv(DATA_PATH + "yelp_train.csv")["label"].to_numpy()
    )
    train_dataloader = make_dataloader(
        train_data,
        train_target,
        batch_size=param.batch_size,
        shuffle=True,
        seed=param.seed,
    )

    # valid data
    valid_data = encoder.encode(DATA_PATH + "yelp_val.csv")
    valid_target = torch.as_tensor(
        pd.read_csv(DATA_PATH + "yelp_val.csv")["label"].to_numpy()
    )
    valid_dataloader = make_dataloader(
        valid_data,
        valid_target,
        batch_size=param.valid_batch_size,
        shuffle=False,
    )

    model = MLPClassifierModel(
        train_data.shape[-1],
        hidden_dim=param.hidden_dim,
        output_dim=param.output_dim,
        drop_rate=param.drop_rate,
    )
    optimizer = AdamW(
        model.parameters(),
        lr=param.lr,
        weight_decay=param.weight_decay,
    )
    loss_func = CrossEntropyLoss()
    earlystop = EarlyStop(patience=param.patience, min_delta=param.min_delta)

    best_state = None
    epochs = param.epochs
    history = {
        "train_loss": [],
        "epoch_train_loss": [],
        "valid_loss": [],
        "macro_f1": [],
        "param": asdict(param),
    }

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        for x_train, y_train in tqdm(
            train_dataloader, desc=f"epoch {epoch + 1}/{epochs}"
        ):
            x_train = x_train.to(model.device)
            y_train = y_train.to(model.device)

            logits = model(x_train)
            loss = loss_func(logits, y_train)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            history["train_loss"].append(float(loss.item()))
            epoch_loss += loss.item() * len(y_train)

        # test early stop
        model.eval()
        val_pred, val_label = [], []
        valid_loss_sum = 0.0
        with torch.no_grad():
            for x_valid, y_valid in valid_dataloader:
                x_valid = x_valid.to(model.device)
                y_valid_dev = y_valid.to(model.device)
                logits = model(x_valid)
                valid_loss_sum += loss_func(logits, y_valid_dev).item() * len(y_valid)
                val_pred.append(torch.argmax(logits, dim=1).cpu())
                val_label.append(y_valid.cpu())

        val_f1 = f1_score(
            torch.cat(val_label).numpy(),
            torch.cat(val_pred).numpy(),
            average="macro",
            zero_division=0,
        )
        valid_loss = valid_loss_sum / len(valid_target)

        improved = earlystop.update(val_f1)
        if improved:
            best_state = copy.deepcopy(model.state_dict())
            model.save_weights(SAVE_PATH + param.weights_filename)

        history["epoch_train_loss"].append(float(epoch_loss / len(train_target)))
        history["valid_loss"].append(float(valid_loss))
        history["macro_f1"].append(float(val_f1))

        if earlystop.is_stop():
            print(f"Early stop at epoch {epoch + 1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(model.device)
    model.save_weights(SAVE_PATH + param.weights_filename)

    with open(
        SAVE_PATH + param.record_filename,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(history, f, indent=2)


def evaluate(y_true, y_pred, y_pred_prob):
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"Macro-F1: {f1_score(y_true, y_pred, average="macro", zero_division=0):.4f}")
    print(f"ROC_AUC: {roc_auc_score(y_true, y_pred_prob):.4f}")
    print(f"PR-AUC: {average_precision_score(y_true, y_pred_prob):.4f}")
    print(f"Brier: {brier_score_loss(y_true, y_pred_prob):.4f}")
    print(f"ECE: {ece(y_true, y_pred_prob):.4f}")
    # print(classification_report(y_true, y_pred))


@torch.no_grad()
def inference(param: ExperimentParam):
    encoder = Encoder(param)
    model = MLPClassifierModel(
        384,
        hidden_dim=param.hidden_dim,
        output_dim=param.output_dim,
        drop_rate=param.drop_rate,
    )
    model.load_weights(SAVE_PATH + param.weights_filename)

    model.eval()
    for data_name in ["yelp_test.csv", "imdb_test.csv", "steam_test.csv"]:
        test_data = encoder.encode(DATA_PATH + data_name).to(model.device)
        test_target = torch.as_tensor(
            pd.read_csv(DATA_PATH + data_name)["label"].to_numpy()
        ).to(model.device)

        print("="*50, f" {data_name} ", "="*50, sep="")
        all_prob = []
        all_pred = []
        all_label = []
        test_dataloader = make_dataloader(
            test_data, test_target, batch_size=param.batch_size, shuffle=False
        )

        for pred_data, y_true in test_dataloader:
            pred_data = pred_data.to(model.device)
            y_true = y_true.to(model.device)

            logits = model(pred_data)
            y_prob = torch.softmax(logits, dim=-1)[:, 1]
            y_pred = torch.argmax(logits, dim=-1)

            all_prob.append(y_prob.cpu())
            all_pred.append(y_pred.cpu())
            all_label.append(y_true.cpu())

        prob = torch.cat(all_prob).numpy()
        pred = torch.cat(all_pred).numpy()
        label = torch.cat(all_label).numpy()

        evaluate(label, pred, prob)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=["train", "infer"], default="infer")
    parser.add_argument("--hidden-dim", type=int, default=256)
    args = parser.parse_args()

    param = ExperimentParam(exp_name="e3", hidden_dim=args.hidden_dim)
    set_seed(param.seed)

    if args.mode == "train":
        train(param)
    elif args.mode == "infer":
        inference(param)


if __name__ == "__main__":
    # print(DATA_PATH + "yelp_train.csv")
    main()