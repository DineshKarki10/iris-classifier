# train_model.py
# ------------------------------------------------------------------
# SECTION 1: IMPORTS – bringing in tools we need
# ------------------------------------------------------------------
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
import pickle

# Why these imports?
# - pandas: to view data as a table (DataFrame). Not strictly needed for training, but useful for EDA.
# - numpy: for arrays and math.
# - load_iris: gives us the dataset without downloading.
# - train_test_split: automatically shuffles and splits data into train/test.
# - StandardScaler: transforms features to have mean=0, std=1.
# - KNeighborsClassifier: implements the KNN algorithm.
# - pickle: saves Python objects to disk, so we don't retrain every time.

# ------------------------------------------------------------------
# SECTION 2: LOAD & EXPLORE DATA
# ------------------------------------------------------------------
iris = load_iris()
# 'iris' is a Bunch object (like a dictionary with dot notation).
# It contains:
#   iris.data : 2D array, shape (150,4) – the measurements.
#   iris.target : 1D array, shape (150,) – class labels 0,1,2.
#   iris.feature_names : list of four feature names.
#   iris.target_names : list of three species names.

# Convert to pandas DataFrame (optional, but helps visual inspection)
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target
print(df.head())        # Shows first 5 rows – good sanity check.
print(df['species'].value_counts())   # 50 each – balanced dataset.

# ------------------------------------------------------------------
# SECTION 3: PREPARE FEATURES (X) AND TARGET (y)
# ------------------------------------------------------------------
X = iris.data      # shape (150,4)
y = iris.target    # shape (150,)

# ------------------------------------------------------------------
# SECTION 4: SPLIT INTO TRAINING AND TESTING SETS
# ------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,      # 20% for testing, 80% for training.
    random_state=42,    # Fixes the random shuffle – same split every run.
    stratify=y          # Ensures each class appears in train/test proportionally.
)
# Why stratify? Without it, you might accidentally get 0 setosa in test set.
# With stratify, train and test each have 40 setosa, 40 versicolor, 40 virginica?

print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
# Expected: Train size: 120, Test size: 30

# ------------------------------------------------------------------
# SECTION 5: FEATURE SCALING
# ------------------------------------------------------------------
scaler = StandardScaler()
# StandardScaler computes:
#   mean of each feature on training data
#   standard deviation of each feature on training data
# Then transforms: (x - mean) / std

X_train_scaled = scaler.fit_transform(X_train)
# .fit_transform() does two things:
#   1. .fit() – calculates mean & std from X_train.
#   2. .transform() – applies the scaling to X_train.
# So after this, X_train_scaled has mean≈0 and std≈1.

X_test_scaled = scaler.transform(X_test)
# Only .transform() on test data – using the SAME mean/std from training.
# This is crucial: test data must be scaled identically, not using its own stats.

# ------------------------------------------------------------------
# SECTION 6: TRAIN KNN CLASSIFIER
# ------------------------------------------------------------------
knn = KNeighborsClassifier(n_neighbors=3)
# KNN stores all training points. When predicting a new point:
#   - Find the 3 closest points in the training set (using Euclidean distance).
#   - Take the majority class among those 3 neighbors.
#   - Ties are broken by choosing the class that appears first (by index).

knn.fit(X_train_scaled, y_train)
# For KNN, .fit() basically just stores the training data in memory.
# It's a "lazy learner" – no heavy computation happens here.

# ------------------------------------------------------------------
# SECTION 7: EVALUATE ON TEST SET
# ------------------------------------------------------------------
accuracy = knn.score(X_test_scaled, y_test)
# .score() computes mean accuracy: (number of correct predictions) / (total test samples)

print(f"Test accuracy: {accuracy:.4f}")
# Usually prints 1.0000 or 0.9667 – excellent for Iris.

# Optional: show detailed classification report
from sklearn.metrics import classification_report
y_pred = knn.predict(X_test_scaled)
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# ------------------------------------------------------------------
# SECTION 8: SAVE MODEL AND SCALER WITH PICKLE
# ------------------------------------------------------------------
with open('knn_model.pkl', 'wb') as model_file:
    pickle.dump(knn, model_file)
# 'wb' means "write binary". Pickle serializes the Python object into a file.
# 'knn_model.pkl' will hold the trained model.

with open('scaler.pkl', 'wb') as scaler_file:
    pickle.dump(scaler, scaler_file)

print("Model and scaler saved successfully.")