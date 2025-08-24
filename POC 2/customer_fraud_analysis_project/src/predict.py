import pandas as pd
import joblib
import traceback
import os

def predict_fraud(new_df, model_path="models/fraud_model.pkl", output_path="output/predictions.csv"):
    """Predict fraud on new transactions and save results with fraud cases on top."""
    try:
        if not isinstance(new_df, pd.DataFrame):
            print("Error: Input is not a pandas DataFrame.")
            return pd.DataFrame()

        customer_id_col = new_df["Customer ID"] if "Customer ID" in new_df.columns else None

        features = new_df.drop(
            columns=[
                "Transaction ID",
                "Customer ID",
                "Transaction Date",
                "IP Address",
                "Shipping Address",
                "Billing Address"
            ],
            errors="ignore"
        )

        if features.empty:
            print("Error: No features available for prediction after dropping columns.")
            new_df["Predicted Fraud"] = None
            return new_df

        if not os.path.exists(model_path):
            print("Error: Model file not found at {model_path}")
            new_df["Predicted Fraud"] = None
            return new_df

        try:
            model = joblib.load(model_path)
        except Exception as load_err:
            print("Error loading model: {load_err}")
            traceback.print_exc()
            new_df["Predicted Fraud"] = None
            return new_df

        if hasattr(model, "feature_names_in_"):
            model_cols = list(model.feature_names_in_)

            unseen = set(features.columns) - set(model_cols)
            if unseen:
                print("Warning: Dropping unseen columns for prediction: {list(unseen)}")
                features = features.drop(columns=list(unseen), errors="ignore")

            for col in model_cols:
                if col not in features.columns:
                    features[col] = 0

            features = features[model_cols]

        if features.empty:
            print("Error: No matching features for model. Prediction aborted.")
            new_df["Predicted Fraud"] = None
            return new_df

        try:
            predictions = model.predict(features)
        except Exception as pred_err:
            print("Error during prediction: {pred_err}")
            traceback.print_exc()
            new_df["Predicted Fraud"] = None
            return new_df

        new_df["Predicted Fraud"] = predictions

        new_df = new_df.sort_values(by="Predicted Fraud", ascending=False)

        if customer_id_col is not None:
            cols = ["Customer ID"] + [col for col in new_df.columns if col != "Customer ID"]
            new_df = new_df[cols]

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        new_df.to_csv(output_path, index=False)
        print("Predictions saved to {output_path}")

        return new_df

    except Exception as e:
        print("Error during fraud prediction: {e}")
        traceback.print_exc()
        new_df["Predicted Fraud"] = None
        return new_df
