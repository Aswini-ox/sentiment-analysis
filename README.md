# 💬 Sentiment Analysis using Machine Learning

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange" />
  <img src="https://img.shields.io/badge/NLP-Sentiment%20Analysis-purple" />
  <img src="https://img.shields.io/badge/Level-Beginner-success" />
</p>

## 📌 About the Project

This project implements a **Sentiment Analysis System** using Python and Machine Learning. It analyses text reviews and classifies them into two categories:

- 😊 **Positive Sentiment**
- 😞 **Negative Sentiment**

The project uses Natural Language Processing (NLP), TF-IDF text vectorization, and Logistic Regression to understand text and predict its sentiment.

## 🎯 Objectives

- Understand basic Natural Language Processing.
- Convert text into numerical features using TF-IDF.
- Train a machine learning classification model.
- Predict positive and negative sentiments.
- Evaluate model performance using accuracy and classification metrics.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data handling |
| Scikit-Learn | Machine learning |
| TF-IDF | Text feature extraction |
| Logistic Regression | Sentiment classification |
| Streamlit | Interactive web application |

## ⚙️ Project Workflow

```text
       Input Text / Review
               |
               ▼
       Text Preprocessing
               |
               ▼
        TF-IDF Vectorizer
               |
               ▼
     Logistic Regression
               |
               ▼
      Sentiment Prediction
               |
        ┌──────┴──────┐
        ▼             ▼
     Positive       Negative
```

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Aswini-ox/sentiment-analysis.git
```

### 2. Navigate to the project folder

```bash
cd sentiment-analysis
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Train the model

```bash
python train_model.py
```

### 5. Run the Streamlit application

```bash
python -m streamlit run app.py
```

## 📊 Example Predictions

| Input Text | Predicted Sentiment |
|---|---|
| This product is amazing and useful! | 😊 Positive |
| I really enjoyed this experience. | 😊 Positive |
| This is a terrible experience. | 😞 Negative |
| The service was very disappointing. | 😞 Negative |

## 📈 Model Evaluation

The model can be evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

The reference repository reports **83.58% accuracy** for its latest trained model. Actual results may vary when retraining.

## 📁 Project Structure

```text
sentiment-analysis/
│
├── assets/
├── dataset/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
└── model.pkl
```

*Note: The actual files and folders may differ depending on the repository version.*

## 🎓 Internship Task Details

| Detail | Information |
|---|---|
| Internship | TEN – AI/ML |
| Task | Day 7 – Task 2 |
| Project | Sentiment Classification |
| Level | Beginner |
| Domain | Artificial Intelligence & Machine Learning |

## 💡 Learning Outcomes

Through this project, I learned:

- Basics of NLP and sentiment analysis.
- Text preprocessing and feature extraction.
- TF-IDF vectorization.
- Logistic Regression classification.
- Model evaluation and prediction.

## 👩‍💻 Author

**Aswini R I**

Computer Science and Engineering Student

GitHub: [@Aswini-ox](https://github.com/Aswini-ox)

---

<p align="center">
  ⭐ If you find this project useful, consider giving it a star!
  <br/>
  <b>Learning Machine Learning, One Project at a Time 🚀</b>
</p>
