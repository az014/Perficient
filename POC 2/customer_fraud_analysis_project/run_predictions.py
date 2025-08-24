import os, sys
from pathlib import Path

# Ensure we can import the local "src" package
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import FraudModel

def main():
    # Make sure output folder exists
    output_dir = PROJECT_ROOT / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Input CSV
    input_csv = PROJECT_ROOT / "data" / "new_data.csv"
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    # Ensure the trained model exists
    model_path = PROJECT_ROOT / "artifacts" / "fraud_model_v1.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found: {model_path}. Run: python main.py train")

    # Predict
    model = FraudModel()
    results = model.predict(str(input_csv))

    # Save output
    out_path = output_dir / "fraud_predictions.csv"
    results.to_csv(out_path, index=False)
    print(f"Predictions saved to: {out_path}")

if __name__ == "__main__":
    main()
