import base64
import string
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack


MODEL_DIR = Path(__file__).resolve().parent
model = joblib.load(MODEL_DIR / "random_forest_model.pkl")
vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")
label_encoder = joblib.load(MODEL_DIR / "label_encoder.pkl")

ASCII_ALPHABETS = {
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

DELIMITERS = "=+/\\:;,_-.%&?#[]{}()<>|~'\"`@!*"
TRANSITION_CATEGORIES = 7
ENGINEERED_FEATURE_COUNT = (
    3
    + 129
    + 1
    + len(ASCII_ALPHABETS)
    + len(DELIMITERS)
    + 3
    + 16
    + TRANSITION_CATEGORIES**2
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
        return np.zeros(len(ASCII_ALPHABETS), dtype=float)
    return np.asarray(
        [
            sum(character in alphabet for character in characters) / len(characters)
            for alphabet in ASCII_ALPHABETS.values()
        ],
        dtype=float,
    )


def _special_character_features(text):
    length = max(len(text), 1)
    delimiter_counts = np.asarray(
        [text.count(delimiter) / length for delimiter in DELIMITERS],
        dtype=float,
    )

    delimiter_positions = [
        index for index, character in enumerate(text) if character in DELIMITERS
    ]
    delimiter_runs = 0
    longest_run = 0
    current_run = 0
    previous_was_delimiter = False
    for character in text:
        is_delimiter = character in DELIMITERS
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
        (TRANSITION_CATEGORIES, TRANSITION_CATEGORIES),
        dtype=float,
    )
    for first, second in zip(text, text[1:]):
        transitions[_transition_category(first), _transition_category(second)] += 1

    row_totals = transitions.sum(axis=1, keepdims=True)
    np.divide(transitions, row_totals, out=transitions, where=row_totals != 0)
    return transitions.ravel()


def extract_features(values):
    texts = _as_texts(values)
    if not texts:
        feature_count = len(vectorizer.vocabulary_)
        return csr_matrix(
            (0, feature_count + ENGINEERED_FEATURE_COUNT),
            dtype=float,
        )

    tfidf_features = vectorizer.transform(texts)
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

    numeric_features = csr_matrix(np.asarray(engineered_features, dtype=float))
    return hstack((tfidf_features, numeric_features), format="csr")


def detect_encoding(text):
    features = extract_features([text])
    prediction = model.predict(features)
    predicted_label = label_encoder.inverse_transform(prediction)[0]

    probabilities = model.predict_proba(features)[0]
    confidence = np.max(probabilities) * 100

    print("\nDetection Result")
    print("Input Text      :", text)
    print("Predicted Label :", predicted_label)
    print("Confidence      :", round(confidence, 2), "%")
    return predicted_label


def _decode_encoded_text(text, encoding):
    if encoding == "ASCII":
        groups = text.split()
        if not groups or any(
            not value or any(character not in string.digits for character in value)
            for value in groups
        ):
            raise ValueError("Invalid decimal ASCII input")
        values = [int(value, 10) for value in groups]
        if not values or any(value < 0 or value > 127 for value in values):
            raise ValueError("Invalid decimal ASCII input")
        return "".join(chr(value) for value in values)

    if encoding == "OCTAL":
        groups = text.split()
        if not groups or any(
            not value or any(character not in "01234567" for character in value)
            for value in groups
        ):
            raise ValueError("Invalid octal input")
        values = [int(value, 8) for value in groups]
        return bytes(values).decode("utf-8")

    if encoding == "BINARY":
        groups = text.split()
        if not groups:
            raise ValueError("Empty binary input")
        if len(groups) == 1 and len(groups[0]) > 8:
            bits = groups[0]
            if len(bits) % 8:
                raise ValueError("Binary input length must be divisible by 8")
            groups = [bits[index:index + 8] for index in range(0, len(bits), 8)]
        if any(
            not 1 <= len(group) <= 8 or set(group) - {"0", "1"}
            for group in groups
        ):
            raise ValueError("Invalid binary input")
        return bytes(int(group, 2) for group in groups).decode("utf-8")

    if encoding == "BASE16_HEX":
        return bytes.fromhex(text).decode("utf-8")

    if encoding == "BASE32":
        decoded = base64.b32decode(text, casefold=False)
        return decoded.decode("utf-8")

    if encoding == "BASE64":
        decoded = base64.b64decode(text, validate=True)
        return decoded.decode("utf-8")

    raise ValueError("Unsupported encoding label")


def detect_and_decode(text):
    """Return a code and text result for plain or recognized encoded input."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    features = extract_features([text])
    prediction = model.predict(features)
    predicted_label = label_encoder.inverse_transform(prediction)[0]

    if predicted_label == "PLAIN_TEXT":
        return {"code": "code-101", "text": text}

    if predicted_label in {
        "ASCII",
        "OCTAL",
        "BINARY",
        "BASE16_HEX",
        "BASE32",
        "BASE64",
    }:
        try:
            decoded_text = _decode_encoded_text(text, predicted_label)
        except (ValueError, UnicodeError):
            return {"code": "code-103", "text": text}
        return {"code": "code-102", "text": decoded_text}

    return {"code": "code-103", "text": text}


if __name__ == "__main__":
    while True:
        text = input("\nEnter text (or type 'exit' to quit): ")

        if text.lower() == "exit":
            break

        detect_encoding(text)
