from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import numpy as np
import pandas as pd
import joblib


DEFAULT_WEIGHTS_FILE = "TILR_weights.joblib"


class TILRModel:
    def __init__(self, seed=42):
        self.seed = seed

        self.tf_idf = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=50000,
            min_df=3,
            sublinear_tf=True
        )

        self.classifier = LogisticRegression(max_iter=1000, random_state=seed)

    def _fit_tfidf(self, data):
        return self.tf_idf.fit_transform(data["text"])

    def _fit_classifier(self, train, target):
        self.classifier.fit(train, target)

    def fit(self, data_path):
        train_data = pd.read_csv(data_path)

        x_train = self._fit_tfidf(train_data)
        x_target = train_data["label"]

        self._fit_classifier(x_train, x_target)

    def get_prob(self, data_path):
        data = pd.read_csv(data_path)
        x_data = self.tf_idf.transform(data["text"])
        return self.classifier.predict_proba(x_data)[:, 1]

    def predict(self, data_path):
        prob = self.get_prob(data_path)
        label = (prob >= 0.5).astype(int)
        return label, prob

    def _resolve_weights_path(self, path):
        raw = str(path)
        resolved = Path(raw)
        if resolved.is_dir() or raw.endswith(("/", "\\")):
            resolved = resolved / DEFAULT_WEIGHTS_FILE
        return resolved

    def save_weights(self, path):
        resolved = self._resolve_weights_path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "tf_idf": self.tf_idf,
                "classifier": self.classifier,
                "seed": self.seed,
            },
            resolved,
        )

    def load_weights(self, path):
        state = joblib.load(self._resolve_weights_path(path))
        self.tf_idf = state["tf_idf"]
        self.classifier = state["classifier"]
        self.seed = state.get("seed", self.seed)


def test():
    train_data_path = "../data/processed/yelp_train.csv"
    test_data_path = "../data/processed/yelp_test.csv"
    val_data_path = "../data/processed/yelp_val.csv"

    model = TILRModel()

    test_data = pd.read_csv(test_data_path)

    model.fit(train_data_path)
    res, prob = model.predict(test_data_path)

    print(classification_report(test_data["label"], res))



if __name__ == "__main__":
    test()