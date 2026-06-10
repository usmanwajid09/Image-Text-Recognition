# Project 4: Image and Text Recognition
DecodeLabs Industrial Training | Project 4

A multimodal application implementing handwritten digit classification (Image Recognition) and Named Entity Recognition (NER) combined with sentiment classification (Text Recognition).

## Key Components

### Part A: Image Recognition (Handwritten Digits)
- Trains and evaluates three classifiers on the MNIST-like digit dataset (8x8 pixel images):
  - **K-Nearest Neighbors (KNN)**
  - **Support Vector Machine (SVM)**
  - **Multi-Layer Perceptron (MLP) Neural Network**
- Visualizes correct vs. incorrect predictions for the best performing model.

### Part B: Text Recognition (NER & Sentiment)
- **Named Entity Recognition**: Custom regex engine extracting entities like `PERSON`, `ORGANIZATION`, `EMAIL`, `DATE`, `URL`, `MONEY`, and `TECH_TERM`.
- **Text Classification**: A machine learning pipeline (`TfidfVectorizer` + `LogisticRegression`) trained to categorize text sentiments into positive, negative, or neutral.

## Tech Stack
- **Python 3.x**
- **Libraries**: `scikit-learn`, `numpy`, `matplotlib`, `seaborn`

## Visualizations Generated
- `project4_digit_samples.png`: Grid of digit images from the dataset.
- `project4_predictions.png`: Visual evaluation of correct vs. wrong predictions.
- `project4_results.png`: Model comparisons, confusion matrices, text classification confidence distributions, and NER frequencies.

## How to Run
```bash
python project4_recognition.py
```
