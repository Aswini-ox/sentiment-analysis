"""Train a beginner-friendly sentiment analysis model.

This script downloads a small public sentiment dataset, cleans the text,
trains Logistic Regression models with TF-IDF features, and saves the best
model plus vectorizer for the Streamlit app.
"""

from __future__ import annotations

import json
import pickle
import re
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
ASSETS_DIR = BASE_DIR / "assets"
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"
METRICS_PATH = ASSETS_DIR / "training_metrics.json"

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/331/"
    "sentiment+labelled+sentences.zip"
)
DATASET_ZIP_URLS = [
    DATASET_URL,
    (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/"
        "00331/sentiment%20labelled%20sentences.zip"
    ),
]
FALLBACK_FILE_URLS = {
    "amazon_cells_labelled.txt": (
        "https://raw.githubusercontent.com/microsoft/ML-Server-Python-Samples/"
        "master/microsoftml/202/data/sentiment_analysis/amazon_cells_labelled.txt"
    ),
    "imdb_labelled.txt": (
        "https://raw.githubusercontent.com/microsoft/ML-Server-Python-Samples/"
        "master/microsoftml/202/data/sentiment_analysis/imdb_labelled.txt"
    ),
    "yelp_labelled.txt": (
        "https://raw.githubusercontent.com/microsoft/ML-Server-Python-Samples/"
        "master/microsoftml/202/data/sentiment_analysis/yelp_labelled.txt"
    ),
}
ZIP_PATH = DATASET_DIR / "sentiment_labelled_sentences.zip"
COMBINED_DATA_PATH = DATASET_DIR / "sentiment_dataset.csv"
MAX_DATASET_SIZE_MB = 100
RANDOM_STATE = 42
TEST_SIZE = 0.2

SOURCE_FILES = {
    "Amazon": "amazon_cells_labelled.txt",
    "IMDB": "imdb_labelled.txt",
    "Yelp": "yelp_labelled.txt",
}

NEGATION_WORDS = {
    "no",
    "nor",
    "not",
    "never",
    "none",
    "nothing",
    "neither",
    "cannot",
}
CUSTOM_STOP_WORDS = sorted(set(ENGLISH_STOP_WORDS) - NEGATION_WORDS)


def download_dataset() -> None:
    """Download and extract the UCI Sentiment Labelled Sentences dataset."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    extracted_folder = DATASET_DIR / "sentiment labelled sentences"
    expected_files = [extracted_folder / file_name for file_name in SOURCE_FILES.values()]
    if all(path.exists() for path in expected_files):
        print("Dataset already exists. Skipping download.")
        return

    errors: list[str] = []
    for url in DATASET_ZIP_URLS:
        print(f"Trying dataset zip download: {url}")
        try:
            data = _download_bytes(url)
            _validate_dataset_size(len(data))
            ZIP_PATH.write_bytes(data)

            with zipfile.ZipFile(ZIP_PATH, "r") as zip_file:
                _safe_extract(zip_file, DATASET_DIR)

            if all(path.exists() for path in expected_files):
                print("Dataset downloaded and extracted successfully.")
                return
        except Exception as exc:
            errors.append(f"{url} -> {exc}")

    print("Zip download failed. Trying public text-file mirror...")
    try:
        extracted_folder.mkdir(parents=True, exist_ok=True)
        total_bytes = 0
        for file_name, url in FALLBACK_FILE_URLS.items():
            data = _download_bytes(url)
            total_bytes += len(data)
            (extracted_folder / file_name).write_bytes(data)

        _validate_dataset_size(total_bytes)
        if all(path.exists() for path in expected_files):
            print("Dataset downloaded successfully from fallback mirror.")
            return
    except Exception as exc:
        errors.append(f"fallback mirror -> {exc}")

    raise RuntimeError(
        "Could not download the dataset automatically. "
        "Please check your internet connection and run the script again.\n"
        + "\n".join(errors)
    )


def _download_bytes(url: str) -> bytes:
    """Download a URL as bytes with a browser-like user agent."""
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=90) as response:
        return response.read()


def _validate_dataset_size(size_bytes: int) -> None:
    """Ensure downloaded data stays inside the project size requirement."""
    size_mb = size_bytes / (1024 * 1024)
    if size_mb > MAX_DATASET_SIZE_MB:
        raise ValueError(
            f"Dataset is {size_mb:.2f} MB, which is above the "
            f"{MAX_DATASET_SIZE_MB} MB project limit."
        )


def _safe_extract(zip_file: zipfile.ZipFile, target_dir: Path) -> None:
    """Extract a zip file while preventing path traversal."""
    target_dir = target_dir.resolve()
    for member in zip_file.infolist():
        destination = (target_dir / member.filename).resolve()
        if not str(destination).startswith(str(target_dir)):
            raise ValueError(f"Unsafe path detected in zip file: {member.filename}")
        zip_file.extract(member, target_dir)


def load_dataset() -> pd.DataFrame:
    """Load the raw text files and combine them into one dataframe."""
    download_dataset()

    extracted_folder = DATASET_DIR / "sentiment labelled sentences"
    frames: list[pd.DataFrame] = []

    for source_name, file_name in SOURCE_FILES.items():
        file_path = extracted_folder / file_name
        if not file_path.exists():
            raise FileNotFoundError(f"Missing dataset file: {file_path}")

        frame = pd.read_csv(
            file_path,
            sep="\t",
            names=["text", "label"],
            encoding="utf-8",
            quoting=3,
        )
        frame["source"] = source_name
        frames.append(frame)

    dataset = pd.concat(frames, ignore_index=True)
    dataset = dataset.dropna(subset=["text", "label"])
    dataset["label"] = dataset["label"].astype(int)
    dataset = dataset.drop_duplicates(subset=["text"]).reset_index(drop=True)
    dataset.to_csv(COMBINED_DATA_PATH, index=False)

    print(f"Prepared combined dataset: {len(dataset)} reviews")
    return dataset


def clean_text(text: str, mode: str = "basic") -> str:
    """Clean review text before converting it into TF-IDF features."""
    text = str(text).lower()

    contractions = {
        "can't": "can not",
        "won't": "will not",
        "n't": " not",
        "'re": " are",
        "'s": " is",
        "'d": " would",
        "'ll": " will",
        "'t": " not",
        "'ve": " have",
        "'m": " am",
    }
    for old, new in contractions.items():
        text = text.replace(old, new)

    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if mode == "compact":
        tokens = [
            word
            for word in text.split()
            if len(word) > 2 or word in {"no", "not"}
        ]
        text = " ".join(tokens)

    return text if text else "empty review"


def build_experiments() -> list[dict]:
    """Create a small grid of beginner-friendly TF-IDF and model settings."""
    experiments: list[dict] = []
    stop_word_options = {
        "none": None,
        "english_keep_negations": CUSTOM_STOP_WORDS,
    }

    for preprocessing_mode in ["basic", "compact"]:
        for ngram_range in [(1, 1), (1, 2)]:
            for max_features in [5000, 10000]:
                for min_df in [1, 2]:
                    for stop_word_name, stop_words in stop_word_options.items():
                        for c_value in [0.5, 1.0, 2.0, 4.0]:
                            experiments.append(
                                {
                                    "preprocessing_mode": preprocessing_mode,
                                    "vectorizer_params": {
                                        "ngram_range": ngram_range,
                                        "max_features": max_features,
                                        "min_df": min_df,
                                        "max_df": 0.95,
                                        "sublinear_tf": True,
                                        "stop_words": stop_words,
                                    },
                                    "model_params": {
                                        "C": c_value,
                                        "class_weight": None,
                                    },
                                    "stop_words_name": stop_word_name,
                                }
                            )

    return experiments


def train_and_select_best_model(dataset: pd.DataFrame) -> dict:
    """Train multiple simple models and keep the one with best accuracy."""
    x_train_raw, x_test_raw, y_train, y_test = train_test_split(
        dataset["text"],
        dataset["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=dataset["label"],
    )

    best_result: dict | None = None

    for index, experiment in enumerate(build_experiments(), start=1):
        preprocessing_mode = experiment["preprocessing_mode"]

        x_train = x_train_raw.apply(lambda value: clean_text(value, preprocessing_mode))
        x_test = x_test_raw.apply(lambda value: clean_text(value, preprocessing_mode))

        vectorizer = TfidfVectorizer(**experiment["vectorizer_params"])
        x_train_tfidf = vectorizer.fit_transform(x_train)
        x_test_tfidf = vectorizer.transform(x_test)

        model = LogisticRegression(
            solver="liblinear",
            max_iter=1000,
            random_state=RANDOM_STATE,
            **experiment["model_params"],
        )
        model.fit(x_train_tfidf, y_train)

        predictions = model.predict(x_test_tfidf)
        accuracy = accuracy_score(y_test, predictions)

        if best_result is None or accuracy > best_result["accuracy"]:
            best_result = {
                "accuracy": accuracy,
                "model": model,
                "vectorizer": vectorizer,
                "y_test": y_test,
                "predictions": predictions,
                "experiment": experiment,
                "experiment_number": index,
            }

    if best_result is None:
        raise RuntimeError("No model was trained successfully.")

    return best_result


def save_artifacts(best_result: dict, dataset: pd.DataFrame) -> None:
    """Save the trained model, vectorizer, and evaluation files."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    model = best_result["model"]
    vectorizer = best_result["vectorizer"]
    y_test = best_result["y_test"]
    predictions = best_result["predictions"]
    experiment = best_result["experiment"]

    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(model, model_file)

    with VECTORIZER_PATH.open("wb") as vectorizer_file:
        pickle.dump(vectorizer, vectorizer_file)

    labels = ["Negative", "Positive"]
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    report_dict = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )

    matrix_df = pd.DataFrame(matrix, index=labels, columns=labels)
    report_df = pd.DataFrame(report_dict).transpose()

    matrix_df.to_csv(ASSETS_DIR / "confusion_matrix.csv")
    report_df.to_csv(ASSETS_DIR / "classification_report.csv")

    vectorizer_params = experiment["vectorizer_params"].copy()
    vectorizer_params["ngram_range"] = list(vectorizer_params["ngram_range"])
    vectorizer_params["stop_words"] = experiment["stop_words_name"]

    metrics = {
        "accuracy": round(float(best_result["accuracy"]), 4),
        "accuracy_percent": round(float(best_result["accuracy"]) * 100, 2),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "dataset_rows": int(len(dataset)),
        "dataset_url": DATASET_URL,
        "preprocessing_mode": experiment["preprocessing_mode"],
        "best_experiment_number": best_result["experiment_number"],
        "vectorizer_params": vectorizer_params,
        "model_params": experiment["model_params"],
        "label_mapping": {"0": "Negative", "1": "Positive"},
        "confusion_matrix": matrix.tolist(),
        "classification_report": report_dict,
    }

    with METRICS_PATH.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=4)


def main() -> None:
    """Run the full training pipeline."""
    dataset = load_dataset()
    best_result = train_and_select_best_model(dataset)
    save_artifacts(best_result, dataset)

    print("\nTraining complete!")
    print(f"Best accuracy: {best_result['accuracy'] * 100:.2f}%")
    print(f"Model saved to: {MODEL_PATH.name}")
    print(f"Vectorizer saved to: {VECTORIZER_PATH.name}")
    print(f"Metrics saved to: {METRICS_PATH.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
