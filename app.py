import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

st.set_page_config(page_title="Disease Prediction Demo", page_icon="🔬")

st.title("Disease Prediction Demo")
st.write("A learning project using sample data and machine-learning models.")

st.warning(
    "For education only. This demo is not for diagnosis or medical decisions."
)
# Load the example dataset.
data = load_breast_cancer()
X = data.data
y = data.target

# Set aside examples for the website's demonstration.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train Logistic Regression with feature scaling.
logistic_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000)
)
logistic_model.fit(X_train, y_train)

# Train a Random Forest model.
forest_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)
forest_model.fit(X_train, y_train)
st.header("Try a sample from the dataset")

model_name = st.selectbox(
    "Choose a model",
    ["Logistic Regression", "Random Forest"]
)

sample_number = st.slider(
    "Choose a test example",
    min_value=0,
    max_value=len(X_test) - 1,
    value=0
)

# Select the chosen model.
if model_name == "Logistic Regression":
    selected_model = logistic_model
else:
    selected_model = forest_model

# Predict the category for one held-out sample.
sample = X_test[sample_number].reshape(1, -1)
prediction = selected_model.predict(sample)[0]
actual_label = y_test[sample_number]

st.write("Model prediction:", data.target_names[prediction])
st.write("Dataset label:", data.target_names[actual_label])
if prediction == actual_label:
    st.success("For this sample, the prediction matches the dataset label.")
else:
    st.info("For this sample, the prediction differs from the dataset label.")
st.write(
    "Model accuracy on the held-out sample set:",
    f"{selected_model.score(X_test, y_test):.1%}"
)
# Summarize predictions for all held-out samples.
all_predictions = selected_model.predict(X_test)
matrix = confusion_matrix(y_test, all_predictions)

st.subheader("Confusion matrix")
st.caption(
    "Rows are dataset labels; columns are model predictions. "
    "Class order: malignant, benign."
)

st.table({
    "Dataset label": ["Malignant", "Benign"],
    "Predicted malignant": matrix[:, 0].tolist(),
    "Predicted benign": matrix[:, 1].tolist()
})
st.subheader("About the data and models")

st.write(
    f"The sample dataset has {X.shape[0]} examples and "
    f"{X.shape[1]} numeric measurements per example. "
    "The models are trained on 80% of the examples and evaluated "
    "on the remaining 20%."
)

st.write(
    "**Logistic Regression** learns patterns from the measurements. "
    "This version scales the measurements before training."
)

st.write(
    "**Random Forest** combines many decision trees to make a prediction. "
    "It does not need scaled measurements."
)