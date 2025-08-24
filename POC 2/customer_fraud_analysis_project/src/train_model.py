import os
import joblib
import traceback
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

def train_fraud_model(history_df, model_path="models/fraud_model.pkl"):
    try:
       
        if history_df is None or history_df.empty:
            print(" Warning: Training DataFrame is empty.")
            return

        if "is_fraud" not in history_df.columns:
            print("Error: 'is_fraud' column missing from training data.")
            return

        X = history_df.drop("is_fraud", axis=1)
        y = history_df["is_fraud"]

        if X.empty or y.empty:
            print(" Error: Features or target are empty.")
            return

        if not set(y.unique()).issubset({0, 1}):
            print(" Error: Target variable 'is_fraud' must be binary (0/1).")
            return

       
        cat_cols = X.select_dtypes(include=['object']).columns
        num_cols = X.select_dtypes(include=['number']).columns

        for col in cat_cols:
            X[col] = X[col].fillna("Unknown")
        for col in num_cols:
            X[col] = X[col].fillna(X[col].median())

        print(" Categorical columns: {list(cat_cols)}")
        print(" Numeric columns: {list(num_cols)}")
      
        preprocessor = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                ("num", "passthrough", num_cols),
            ]
        )

        model_pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(random_state=42))
        ])

      
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        
        print(" Training model...")
        model_pipeline.fit(X_train, y_train)

        
        y_pred = model_pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(" Model trained successfully. Accuracy: {acc:.2%}")

        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(model_pipeline, model_path)
        print(" Model saved at {model_path}")

    except Exception as e:
        print(" Error during model training: {e}")
        traceback.print_exc()
