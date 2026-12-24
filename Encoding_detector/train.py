import string
import sys
from collections import Counter
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.sparse import csr_matrix, hstack
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_is_fitted


if __name__ == "__main__":
    sys.modules["train"] = sys.modules[__name__]


_ASCII_ALPHABETS = {
    "binary": set("01"),
    "octal": set("01234567"),
    "decimal": set(string.digits),
    "hexadecimal": set(string.hexdigits),
    "base32": set("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567="),
    "base64": set(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/="
    ),
    "base64_url": set(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_="
    ),
    "base58": set(
        "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
    ),
}

_DELIMITERS = "=+/\\:;,_-.%&?#[]{}()<>|~'\"`@!*"
_TRANSITION_CATEGORIES = 7
_ENGINEERED_FEATURE_COUNT = (
    3
    + 129
    + 1
    + len(_ASCII_ALPHABETS)
    + len(_DELIMITERS)
    + 3
    + 16
    + _TRANSITION_CATEGORIES**2
)


def _as_texts(values):
    if isinstance(values, str):
        values = [values]
    return ["" if value is None else str(value) for value in values]


def _character_distribution(text):
    counts = np.zeros(129, dtype=float)
    if text:
        for character in text:
            codepoint = ord(character)
            counts[codepoint if codepoint < 128 else 128] += 1
        counts /= len(text)
    return counts


def _entropy(text):
    if not text:
        return 0.0
    counts = Counter(text)
    probabilities = np.asarray(list(counts.values()), dtype=float) / len(text)
    return float(-np.sum(probabilities * np.log2(probabilities)))


def _alphabet_similarity(text):
    characters = [character for character in text if not character.isspace()]
    if not characters:
        return np.zeros(len(_ASCII_ALPHABETS), dtype=float)
    return np.asarray(
        [
            sum(character in alphabet for character in characters) / len(characters)
            for alphabet in _ASCII_ALPHABETS.values()
        ],
        dtype=float,
    )


def _special_character_features(text):
    length = max(len(text), 1)
    delimiter_counts = np.asarray(
        [text.count(delimiter) / length for delimiter in _DELIMITERS],
        dtype=float,
    )

    delimiter_positions = [
        index for index, character in enumerate(text) if character in _DELIMITERS
    ]
    delimiter_runs = 0
    longest_run = 0
    current_run = 0
    previous_was_delimiter = False
    for character in text:
        is_delimiter = character in _DELIMITERS
        if is_delimiter:
            current_run = current_run + 1 if previous_was_delimiter else 1
            longest_run = max(longest_run, current_run)
            if not previous_was_delimiter:
                delimiter_runs += 1
        else:
            current_run = 0
        previous_was_delimiter = is_delimiter

    return np.concatenate(
        (
            delimiter_counts,
            np.asarray(
                [
                    len(delimiter_positions) / length,
                    delimiter_runs / length,
                    longest_run / length,
                ],
                dtype=float,
            ),
        )
    )


def _structural_features(text):
    length = len(text)
    denominator = max(length, 1)
    words = text.split()
    letters = sum(character.isalpha() for character in text)
    digits = sum(character.isdigit() for character in text)
    whitespace = sum(character.isspace() for character in text)
    upper = sum(character.isupper() for character in text)
    lower = sum(character.islower() for character in text)
    punctuation = sum(character in string.punctuation for character in text)
    printable = sum(character.isprintable() for character in text)
    numeric_runs = sum(
        character.isdigit()
        and (index == 0 or not text[index - 1].isdigit())
        for index, character in enumerate(text)
    )
    word_lengths = [len(word) for word in words]

    return np.asarray(
        [
            np.log1p(length),
            np.log1p(len(words)),
            np.log1p(text.count("\n") + 1) if text else 0.0,
            len(set(text)) / denominator,
            letters / denominator,
            digits / denominator,
            whitespace / denominator,
            upper / denominator,
            lower / denominator,
            punctuation / denominator,
            printable / denominator,
            numeric_runs / denominator,
            (sum(word_lengths) / len(word_lengths) / denominator)
            if word_lengths
            else 0.0,
            (max(word_lengths) / denominator) if word_lengths else 0.0,
            float(bool(text) and text[0].isalnum()),
            float(bool(text) and text[-1].isalnum()),
        ],
        dtype=float,
    )


def _transition_category(character):
    if ord(character) > 127:
        return 5
    if character.islower():
        return 0
    if character.isupper():
        return 1
    if character.isdigit():
        return 2
    if character.isspace():
        return 3
    if character in string.punctuation:
        return 4
    return 6


def _transition_probabilities(text):
    transitions = np.zeros(
        (_TRANSITION_CATEGORIES, _TRANSITION_CATEGORIES), dtype=float
    )
    for first, second in zip(text, text[1:]):
        transitions[_transition_category(first), _transition_category(second)] += 1

    row_totals = transitions.sum(axis=1, keepdims=True)
    np.divide(transitions, row_totals, out=transitions, where=row_totals != 0)
    return transitions.ravel()


class EncodingFeatureExtractor(BaseEstimator, TransformerMixin):
    """Combine character n-gram TF-IDF and encoding-oriented text features."""

    def __init__(self, max_features=10000, ngram_range=(1, 5)):
        self.max_features = max_features
        self.ngram_range = ngram_range

    def fit(self, X, _y=None):
        texts = _as_texts(X)
        self.tfidf_vectorizer_ = TfidfVectorizer(
            analyzer="char",
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            lowercase=False,
            sublinear_tf=True,
        )
        self.tfidf_vectorizer_.fit(texts)
        return self

    def transform(self, X):
        check_is_fitted(self, "tfidf_vectorizer_")
        texts = _as_texts(X)
        if not texts:
            feature_count = len(self.tfidf_vectorizer_.vocabulary_)
            return csr_matrix(
                (0, feature_count + _ENGINEERED_FEATURE_COUNT),
                dtype=float,
            )

        tfidf_features = self.tfidf_vectorizer_.transform(texts)
        engineered_features = []

        for index, text in enumerate(texts):
            scores = tfidf_features[index].data
            score_features = np.asarray(
                [
                    float(scores.max()) if scores.size else 0.0,
                    float(scores.mean()) if scores.size else 0.0,
                    float(scores.std()) if scores.size else 0.0,
                ],
                dtype=float,
            )
            engineered_features.append(
                np.concatenate(
                    (
                        score_features,
                        _character_distribution(text),
                        np.asarray([_entropy(text)], dtype=float),
                        _alphabet_similarity(text),
                        _special_character_features(text),
                        _structural_features(text),
                        _transition_probabilities(text),
                    )
                )
            )

        feature_values = np.asarray(engineered_features, dtype=float).reshape(
            len(texts), -1
        )
        numeric_features = csr_matrix(feature_values)
        return hstack((tfidf_features, numeric_features), format="csr")


EncodingFeatureExtractor.__module__ = "train"


def train_model():
    dataset_path = Path(__file__).resolve().parent / "encoding_dataset.csv"
    output_dir = Path(__file__).resolve().parent

    df = pd.read_csv(dataset_path)

    print("Dataset Loaded Successfully")
    print("Dataset Shape:", df.shape)
    print(df.head())

    df = df.dropna(subset=["input_text", "label"])
    df["input_text"] = df["input_text"].astype(str)
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    df = df[df["input_text"].str.strip() != ""]

    X = df["input_text"]
    y = df["label"]

    print("\nTotal Samples:", len(df))
    print("Number of Classes:", y.nunique())
    print("\nClass Distribution:")
    print(y.value_counts())

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.20,
        random_state=42,
        stratify=y_encoded,
    )

    print("\nTraining Samples:", len(X_train))
    print("Testing Samples:", len(X_test))

    feature_extractor = EncodingFeatureExtractor(
        ngram_range=(1, 5),
        max_features=10000,
    )
    X_train_features = feature_extractor.fit_transform(X_train)
    X_test_features = feature_extractor.transform(X_test)

    print("\nFeature Extraction Completed")
    print("Training Feature Shape:", X_train_features.shape)

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    print("\nTraining Random Forest Model...")
    model.fit(X_train_features, y_train)
    print("Model Training Completed!")

    y_pred = model.predict(X_test_features)
    accuracy = accuracy_score(y_test, y_pred)

    print("\n========== MODEL EVALUATION ==========")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=np.arange(len(label_encoder.classes_)),
            target_names=label_encoder.classes_,
            zero_division=0,
        )
    )

    joblib.dump(model, output_dir / "random_forest_model.pkl")
    joblib.dump(
        feature_extractor.tfidf_vectorizer_,
        output_dir / "tfidf_vectorizer.pkl",
    )
    joblib.dump(label_encoder, output_dir / "label_encoder.pkl")

    print("\nModel Saved Successfully!")
    print("Files:")
    print(output_dir / "random_forest_model.pkl")
    print(output_dir / "tfidf_vectorizer.pkl")
    print(output_dir / "label_encoder.pkl")

    def predict_encoding(text):
        features = feature_extractor.transform([text])
        prediction = model.predict(features)
        label = label_encoder.inverse_transform(prediction)[0]
        probabilities = model.predict_proba(features)[0]
        confidence = max(probabilities) * 100

        print("\nInput Text:", text)
        print("Predicted Class:", label)
        print("Confidence:", round(confidence, 2), "%")
        return label

    print("\n========== CUSTOM TEST ==========")
    predict_encoding("SGVsbG8gV29ybGQ=")
    predict_encoding("Hello World")
    predict_encoding("414243")

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=np.arange(len(label_encoder.classes_)),
    )

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_,
    )
    plt.title("Random Forest Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    confusion_matrix_path = output_dir / "confusion_matrix.png"
    plt.savefig(confusion_matrix_path, dpi=300, bbox_inches="tight")
    print(f"\nConfusion matrix saved to: {confusion_matrix_path}")
    plt.show()


if __name__ == "__main__":
    train_model()
