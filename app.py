# app.py
# ------------------------------------------------------------------
# SECTION 1: IMPORTS
# ------------------------------------------------------------------
import streamlit as st
import pickle
import numpy as np

# streamlit: turns Python scripts into interactive web apps.
# pickle: loads the previously saved model and scaler.
# numpy: handles array operations.

# ------------------------------------------------------------------
# SECTION 2: LOAD SAVED MODEL AND SCALER
# ------------------------------------------------------------------
with open('knn_model.pkl', 'rb') as model_file:
    knn = pickle.load(model_file)
# 'rb' = "read binary". pickle.load() reconstructs the Python object.

with open('scaler.pkl', 'rb') as scaler_file:
    scaler = pickle.load(scaler_file)

# ------------------------------------------------------------------
# SECTION 3: CONFIGURE WEB PAGE
# ------------------------------------------------------------------
st.set_page_config(page_title="Iris Classifier", page_icon="🌼")
st.title("🌼 Iris Species Prediction App")
st.markdown("""
This app uses a **K‑Nearest Neighbors** model trained on the classic Iris dataset.
Adjust the sliders and see the prediction update instantly.
""")

# ------------------------------------------------------------------
# SECTION 4: INPUT WIDGETS (Sliders)
# ------------------------------------------------------------------
st.sidebar.header("Input flower measurements")
# .sidebar places the widgets in the left panel.

sepal_length = st.sidebar.slider(
    "Sepal length (cm)", 
    min_value=4.0, max_value=8.0, value=5.2, step=0.1
)
# slider returns a float. min/max based on Iris data range (4.0–8.0). Default = 5.2.

sepal_width = st.sidebar.slider(
    "Sepal width (cm)", 
    min_value=2.0, max_value=4.5, value=3.0, step=0.1
)

petal_length = st.sidebar.slider(
    "Petal length (cm)", 
    min_value=1.0, max_value=7.0, value=3.5, step=0.1
)

petal_width = st.sidebar.slider(
    "Petal width (cm)", 
    min_value=0.1, max_value=2.5, value=1.2, step=0.1
)

# ------------------------------------------------------------------
# SECTION 5: PREPARE INPUT FOR MODEL
# ------------------------------------------------------------------
# KNN expects a 2D array: each row is a sample, each column is a feature.
# We have 1 sample (the user input) with 4 features.
input_features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

# Scale using the SAME scaler from training.
input_scaled = scaler.transform(input_features)   # shape (1,4)

# ------------------------------------------------------------------
# SECTION 6: GET PREDICTION AND PROBABILITIES
# ------------------------------------------------------------------
predicted_class = knn.predict(input_scaled)[0]  
# .predict() returns a 1-element array, e.g., [1]. [0] extracts 1.

probabilities = knn.predict_proba(input_scaled)[0]
# .predict_proba() returns shape (1,3) – probabilities for class 0,1,2.
# [0] extracts the first row (our single sample).

# Map numeric class to species name
species_names = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
predicted_species = species_names[predicted_class]

# ------------------------------------------------------------------
# SECTION 7: DISPLAY RESULTS
# ------------------------------------------------------------------
st.subheader(f"Prediction: **{predicted_species}**")
st.write(f"Confidence: {max(probabilities)*100:.1f}%")

# Show bar chart of probabilities
st.subheader("Probability distribution")
prob_df = {
    "Species": ["Setosa", "Versicolor", "Virginica"],
    "Probability": probabilities
}
st.bar_chart(prob_df, x="Species", y="Probability")

# ------------------------------------------------------------------
# SECTION 8: (Optional) Show raw inputs
# ------------------------------------------------------------------
with st.expander("Show input values"):
    st.write(f"Sepal length: {sepal_length} cm")
    st.write(f"Sepal width:  {sepal_width} cm")
    st.write(f"Petal length: {petal_length} cm")
    st.write(f"Petal width:  {petal_width} cm")