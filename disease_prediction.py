# Disease Prediction project
# This project is for learning machine learning with sample data.
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Load the example dataset into a variable named "data"
data = load_breast_cancer()

print(data.feature_names)
# X contains the measurements the model will learn from.
X = data.data

# y contains the correct category for each sample.
y = data.target

print("Measurements shape:", X.shape)
print("Labels shape:", y.shape)
print("Categories:", data.target_names)
# Keep 20% of the data for checking the model later.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", X_train.shape[0])
print("Test samples:", X_test.shape[0])
# Create a Logistic Regression classification model.
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000)
)

# Let the model learn from the training measurements and labels.
model.fit(X_train, y_train)

print("Model training complete.")
# Predict labels for the test measurements the model has not trained on.
predictions = model.predict(X_test)

# Compare predictions with the correct test labels.
accuracy = accuracy_score(y_test, predictions)

print("Test accuracy:", accuracy)
# Show correct and incorrect predictions for each category.
print("Confusion matrix:")
print(confusion_matrix(y_test, predictions))

# Show precision, recall, and F1-score for each category.
print("Classification report:")
print(classification_report(y_test, predictions, target_names=data.target_names))
# Create and train a Random Forest model.
forest_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)
forest_model.fit(X_train, y_train)

# Predict the test labels and show the results.
forest_predictions = forest_model.predict(X_test)

print("\nRandom Forest accuracy:",
      accuracy_score(y_test, forest_predictions))
print("Random Forest classification report:")
print(classification_report(
    y_test,
    forest_predictions,
    target_names=data.target_names
))