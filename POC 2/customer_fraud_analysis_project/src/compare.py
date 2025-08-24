import pandas as pd
import traceback

def compare_data(history_df, new_df):
    """Compare new data with history for same customer/product patterns safely."""
    try:
        if not isinstance(history_df, pd.DataFrame) or not isinstance(new_df, pd.DataFrame):
            print("Error: Inputs must be pandas DataFrames.")
            return pd.DataFrame()

        if history_df is None or history_df.empty or new_df is None or new_df.empty:
            print("Warning: One or both input DataFrames are empty.")
            return new_df if isinstance(new_df, pd.DataFrame) else pd.DataFrame()

        if "Customer ID" not in history_df.columns:
            history_df["Customer ID"] = []
        if "Customer ID" not in new_df.columns:
            new_df["Customer ID"] = []

        history_df["Customer ID"] = history_df["Customer ID"].astype(str)
        new_df["Customer ID"] = new_df["Customer ID"].astype(str)

        comparison = new_df.copy()
        comparison["Is Existing Customer"] = comparison["Customer ID"].isin(history_df["Customer ID"])

        return comparison

    except Exception as e:
        print("Error during data comparison: {e}")
        traceback.print_exc()
        return pd.DataFrame()
