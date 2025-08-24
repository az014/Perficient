import sys
import os
import traceback

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocess import load_data, clean_data
from src.compare import compare_data
from src.scoring import apply_scoring
from src.train_model import train_fraud_model
from src.predict import predict_fraud
from src.model import FraudModel


def pipeline():
    """Run the full fake order detection pipeline."""
    history_path = os.path.join("data", "history_data.csv")
    new_data_path = os.path.join("data", "new_data.csv")
    model_path = os.path.join("models", "fraud_model.pkl")
    results_path = os.path.join("output", "results.csv")

    try:
        print("Loading data...")
        history_df = load_data(history_path)
        new_df = load_data(new_data_path)

        print("Cleaning data...")
        history_df = clean_data(history_df)
        new_df = clean_data(new_df)

        if history_df is None or history_df.empty:
            print("Error: Historical data is empty or could not be loaded.")
            return
        if new_df is None or new_df.empty:
            print("Error: New data is empty or could not be loaded.")
            return

        if "Customer ID" in history_df.columns:
            repeating_ids = history_df["Customer ID"][history_df["Customer ID"].duplicated(keep=False)]
            if not repeating_ids.empty:
                print(f"Repeating Customer IDs found: {repeating_ids.unique()}")
            else:
                print("No repeating Customer IDs found.")
        else:
            print("'Customer ID' column not found in historical data.")

        print("Comparing new data with history...")
        comparison_df = compare_data(history_df, new_df)
        if comparison_df is None or comparison_df.empty:
            print("Error: Comparison DataFrame is empty.")
            return

        if "Customer ID" in comparison_df.columns:
            customer_ids = comparison_df["Customer ID"].reset_index(drop=True)
        else:
            print("Warning: 'Customer ID' not found in comparison data.")
            customer_ids = None

        numeric_history_df = history_df.select_dtypes(include=['number'])
        numeric_comparison_df = comparison_df.select_dtypes(include=['number'])

        if numeric_history_df.empty:
            print("Error: No numeric columns found in historical data for model training.")
            return
        if numeric_comparison_df.empty:
            print("Error: No numeric columns found in comparison data for scoring.")
            return

        print("Applying scoring...")
        scored_df = apply_scoring(numeric_comparison_df)
        if scored_df is None or scored_df.empty:
            print("Error: Scored DataFrame is empty.")
            return

        print("Training fraud detection model...")
        train_fraud_model(numeric_history_df, model_path=model_path)

        print("Predicting fraud on new data...")
        predicted_df = predict_fraud(scored_df, model_path=model_path)
        if predicted_df is None or predicted_df.empty:
            print("Error: Prediction DataFrame is empty.")
            return

        if customer_ids is not None and len(customer_ids) == len(predicted_df):
            predicted_df.insert(0, "Customer ID", customer_ids)

        if "Predicted Fraud" in predicted_df.columns:
            predicted_df = predicted_df.sort_values(by="Predicted Fraud", ascending=False)

        os.makedirs(os.path.dirname(results_path), exist_ok=True)
        try:
            predicted_df.to_csv(results_path, index=False)
            print(f"Analysis complete. Results saved to {results_path}")
        except Exception as save_err:
            print(f"Could not save results to {results_path}: {save_err}")

    except FileNotFoundError as fnf_err:
        print(f"File error: {fnf_err}")
        traceback.print_exc()
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python main.py [pipeline|train|predict]")
        sys.exit(1)

    action = sys.argv[1].lower()
    model = FraudModel()

    if action == "pipeline":
        pipeline()

    elif action == "train":
        model.train("data/history_data.csv")
        print("Model trained and saved.")

    elif action == "predict":
        results = model.predict("data/new_data.csv")
        print(results)

    else:
        print("Usage: python main.py [pipeline|train|predict]")
