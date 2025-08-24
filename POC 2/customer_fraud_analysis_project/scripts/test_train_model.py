import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import traceback

def train_fraud_model(df, model_path="models/fraud_model.pkl"):
    try:

        if "Is Fraudulent" in df.columns:
            df = df.rename(columns={"Is Fraudulent": "is_fraud"})

        if "is_fraud" not in df.columns:
            print("ERROR: 'is_fraud' column missing from DataFrame.")
            return

        df = df.dropna(subset=["is_fraud"])

        cols_to_drop = [
            "Transaction ID",
            "Customer ID",
            "Transaction Date",
            "IP Address",
            "Shipping Address",
            "Billing Address"
        ]
        df = df.drop(columns=[col for col in cols_to_drop if col in df.columns])

        print("Columns used for training: {df.columns.tolist()}")

        X = df.drop(columns=["is_fraud"])
        y = df["is_fraud"]

        if X.shape[1] == 0:
            print("ERROR: No features left after dropping columns.")
            return

        cat_cols = X.select_dtypes(include=['object']).columns
        for col in cat_cols:
            X[col] = X[col].fillna('Unknown')

        num_cols = X.select_dtypes(include=['number']).columns
        for col in num_cols:
            X[col] = X[col].fillna(X[col].median())

        print(f"Categorical columns: {list(cat_cols)}")
        print(f"Numeric columns: {list(num_cols)}")

        if len(cat_cols) == 0 and len(num_cols) == 0:
            print("ERROR: No categorical or numeric columns available for training.")
            return

        if len(X) < 2:
            print("ERROR: Not enough samples to split for training/testing.")
            return

        if not set(y.unique()).issubset({0, 1}):
            print("ERROR: Target variable 'is_fraud' must be binary (0/1).")
            return

        preprocessor = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), list(cat_cols)),
                ("num", "passthrough", list(num_cols)),
            ]
        )

        model = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(random_state=42))
        ])

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
        except Exception as split_err:
            print("Error during train/test split: {split_err}")
            traceback.print_exc()
            return

        print("Training model...")
        try:
            model.fit(X_train, y_train)
        except Exception as fit_err:
            print("Error during model fitting: {fit_err}")
            traceback.print_exc()
            return

        try:
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            print("Model trained. Accuracy: {acc:.2%}")
        except Exception as pred_err:
            print("Error during prediction or accuracy calculation: {pred_err}")
    
        try:
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            joblib.dump(model, model_path)
            print("Model saved at {model_path}")
        except Exception as save_err:
            print("Error saving model: {save_err}")
            traceback.print_exc()

    except Exception as e:
        print("An error occurred during model training: {e}")
        traceback.print_exc()
