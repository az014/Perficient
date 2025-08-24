import joblib
from .preprocess import load_data, clean_data
from .compare import compare_data
from .scoring import apply_scoring

class FraudModel:
    def __init__(self):
        self.model = None

    def train(self, history_path):
        df_history = load_data(history_path)
        df_history = clean_data(df_history)
        # For training, we compare history with itself or a baseline
        df_compared = compare_data(df_history, df_history)
        df_scored = apply_scoring(df_compared)
        self.model = df_scored  # placeholder for actual ML model
        joblib.dump(self.model, 'artifacts/fraud_model_v1.joblib')

    def predict(self, new_data_path):
        if self.model is None:
            self.model = joblib.load('artifacts/fraud_model_v1.joblib')
        df_new = load_data(new_data_path)
        df_new = clean_data(df_new)
        # Compare new data against the historical model data
        df_compared = compare_data(self.model, df_new)
        df_scored = apply_scoring(df_compared)
        return df_scored