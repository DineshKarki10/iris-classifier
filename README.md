# Iris Species Classifier

A simple Streamlit app that predicts Iris flower species using a K-Nearest Neighbors model trained on the classic Iris dataset.

## Project Overview

- `train_model.py` trains a `KNeighborsClassifier` on the Iris dataset.
- It scales features with `StandardScaler` and saves both the trained model (`knn_model.pkl`) and scaler (`scaler.pkl`).
- `app.py` loads the saved model and scaler, then provides an interactive web UI for predicting species based on flower measurements.

## Requirements

Install dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Usage

1. Train the model and save artifacts:

```bash
python train_model.py
```

2. Run the Streamlit app:

```bash
streamlit run app.py
```

3. Open the local URL shown in the terminal to interact with the app.

## App Features

- Interactive sliders for sepal length, sepal width, petal length, and petal width.
- Real-time species prediction: Setosa, Versicolor, or Virginica.
- Confidence score and probability distribution chart.

## Files

- `app.py` - Streamlit app for making predictions.
- `train_model.py` - Script to train and save the KNN model and scaler.
- `requirements.txt` - Python package dependencies.
- `knn_model.pkl` - Saved KNN model artifact (generated after training).
- `scaler.pkl` - Saved scaler artifact (generated after training).

## Notes

- The app expects `knn_model.pkl` and `scaler.pkl` to exist in the same directory as `app.py`.
- If you update the training script or dataset, re-run `train_model.py` before using the app.
