# Sentiment Analysis Project

A beginner-friendly Data Science internship project that predicts whether a text review is **Positive** or **Negative**.

The project uses text cleaning, TF-IDF vectorization, and Logistic Regression. It includes a complete training script, saved model files, a Streamlit app, evaluation metrics, and the downloaded dataset.

## Tech Stack

- Python 3
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Pickle

## Machine Learning Workflow

1. Download the public sentiment dataset automatically.
2. Clean review text by lowercasing text, expanding common contractions, removing URLs, HTML tags, symbols, and extra spaces.
3. Convert text into numerical features using `TfidfVectorizer`.
4. Split the dataset into training and testing sets.
5. Train Logistic Regression models with different beginner-friendly parameters.
6. Select the model with the best test accuracy.
7. Save `model.pkl` and `vectorizer.pkl`.
8. Display accuracy, confusion matrix, and classification report.

## Dataset

Dataset: **Sentiment Labelled Sentences Data Set** from the UCI Machine Learning Repository.

Source: [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences)

The dataset contains labelled review sentences from Amazon, IMDB, and Yelp. The labels are:

- `0` = Negative
- `1` = Positive

The dataset is much smaller than 100 MB and is included inside the `dataset/` folder. The training script first tries the UCI download URL and then uses a public mirror for the same text files if the UCI server is unavailable.

## Project Structure

```text
sentiment-analysis/
|-- app.py
|-- train_model.py
|-- requirements.txt
|-- README.md
|-- model.pkl
|-- vectorizer.pkl
|-- dataset/
|-- screenshots/
`-- assets/
```

## How to Run

Open a terminal in the project folder:

```bash
cd sentiment-analysis
```

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

The trained model files are already included. To retrain the model:

```bash
python train_model.py
```

Run the Streamlit app:

```bash
python -m streamlit run app.py
```

## Model Performance

Latest trained accuracy: **83.58%**

The latest training run saves:

- Accuracy in `assets/training_metrics.json`
- Confusion matrix in `assets/confusion_matrix.csv`
- Classification report in `assets/classification_report.csv`

These results are also shown inside the Streamlit application.

## 2-3 Minute Presentation Flow

1. Explain the goal: predict positive or negative sentiment from user text.
2. Show the dataset and mention that it contains Amazon, IMDB, and Yelp labelled sentences.
3. Explain preprocessing and TF-IDF in simple terms.
4. Mention Logistic Regression as the classification model.
5. Show accuracy, confusion matrix, and classification report.
6. Open the Streamlit app and test one positive and one negative sentence.

## Notes

- No TensorFlow or PyTorch is used.
- No paid API or external service is required.
- The model is simple, explainable, and suitable for a first-year Data Science internship submission.
