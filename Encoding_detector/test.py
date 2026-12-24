import sys
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix


PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_DIR / "encoding_dataset.csv"

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from detect import detect_and_decode


CLASS_CODES = [101, 102, 103]

CLASS_NAMES = {
    101: "Plain Text",
    102: "Encoded & Decoded",
    103: "Unknown / Decode Failed",
}

LABEL_MAP = {
    "PLAIN_TEXT": 101,
    "BASE64": 102,
    "BASE16_HEX": 102,
    "BASE32": 102,
    "ASCII": 102,
    "BINARY": 102,
    "OCTAL": 102,
    "UNKNOWN": 103,
}


def evaluate_classifier():
    df = pd.read_csv(DATASET_PATH)
    required_columns = {"id", "input_text", "label", "decoded_text", "description"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Missing dataset columns: {sorted(missing_columns)}")

    y_true = []
    y_pred = []
    failed_results = []
    timings = []

    for _, row in df.iterrows():
        input_text = "" if pd.isna(row["input_text"]) else str(row["input_text"])
        dataset_label = str(row["label"]).strip().upper()

        start_time = perf_counter()
        prediction = detect_and_decode(input_text)
        elapsed_ms = (perf_counter() - start_time) * 1000

        try:
            predicted_code = int(prediction["code"].rsplit("-", maxsplit=1)[-1])
        except (KeyError, ValueError) as error:
            raise ValueError(f"Invalid classifier result: {prediction!r}") from error
        if predicted_code not in CLASS_CODES:
            raise ValueError(f"Unexpected classifier result code: {prediction['code']}")

        timings.append({
            "dataset_label": dataset_label,
            "evaluation_time_ms": elapsed_ms,
        })

        if dataset_label == "AMBIGUOUS":
            continue
        if dataset_label not in LABEL_MAP:
            raise ValueError(f"Unknown dataset label: {dataset_label}")

        expected_code = LABEL_MAP[dataset_label]
        y_true.append(expected_code)
        y_pred.append(predicted_code)

        if expected_code != predicted_code:
            failed_results.append({
                "id": row["id"],
                "input_text": input_text,
                "dataset_label": dataset_label,
                "expected_code": expected_code,
                "predicted_code": predicted_code,
                "predicted_text": prediction.get("text", input_text),
                "expected_decoded_text": row["decoded_text"],
                "description": row["description"],
            })

    cm = confusion_matrix(y_true, y_pred, labels=CLASS_CODES)
    cm_df = pd.DataFrame(
        cm,
        index=[CLASS_NAMES[code] for code in CLASS_CODES],
        columns=[CLASS_NAMES[code] for code in CLASS_CODES],
    )

    plt.figure(figsize=(9, 7))
    sns.heatmap(
        cm_df,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=0.5,
        cbar=True,
    )
    plt.title("Encoding Classifier Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=300)
    plt.close()

    pd.DataFrame(failed_results).to_csv(
        OUTPUT_DIR / "failed_test_values.csv",
        index=False,
    )

    timing_df = pd.DataFrame(timings)
    time_summary = timing_df.groupby("dataset_label").agg(
        sample_count=("evaluation_time_ms", "count"),
        total_evaluation_time_ms=("evaluation_time_ms", "sum"),
        average_time_per_sample_ms=("evaluation_time_ms", "mean"),
    )
    time_summary["samples_per_second"] = (
        time_summary["sample_count"]
        / (time_summary["total_evaluation_time_ms"] / 1000)
    )
    time_summary.to_csv(OUTPUT_DIR / "time_efficiency.csv")

    plt.figure(figsize=(10, 6))
    time_summary["average_time_per_sample_ms"].sort_values().plot(
        kind="bar",
        color="steelblue",
    )
    plt.title("Average Evaluation Time by Dataset Label")
    plt.xlabel("Dataset Label")
    plt.ylabel("Average Time per Sample (ms)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "time_evaluation_bar_graph.png", dpi=300)
    plt.close()

    print(f"Evaluated samples: {len(y_true)}")
    print(f"Failed test values: {len(failed_results)}")
    print(f"Results saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    evaluate_classifier()
