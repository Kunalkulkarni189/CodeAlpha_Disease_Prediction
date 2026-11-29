# Disease Prediction from Medical Data

This is a learning project for CodeAlpha Task 4. It uses the Breast Cancer Wisconsin dataset included with scikit-learn to compare two classification models.

## What the program does

1. Loads example medical measurement data.
2. Splits the examples into training and test sets.
3. Trains Logistic Regression and Random Forest models.
4. Compares their predictions using accuracy, precision, recall, F1-score, and a confusion matrix.

## Run the project

Install the required package:

    python -m pip install -r requirements.txt

Run the program:

    python disease_prediction.py

## Important

This is a classroom exercise using a sample dataset. It is not a medical diagnosis tool and must not be used to make health decisions.
## Open the website

Make sure the required packages are installed:

    python -m pip install -r requirements.txt

Start the website:

    python -m streamlit run app.py

The app opens in your browser on your computer. It demonstrates predictions using sample dataset entries only.