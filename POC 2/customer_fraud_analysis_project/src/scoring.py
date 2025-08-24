import pandas as pd
import traceback
from datetime import datetime

def score_transaction(row):
    """Assign a risk score based on enhanced multi-rule checks."""
    try:
        score = 0

        try:
            amount = float(row.get("Transaction Amount", 0))
            if amount > 1000:
                score += 3
            elif amount > 500:
                score += 2
        except Exception as e:
            print("Error parsing Transaction Amount: {e}")
            amount = 0

        billing = str(row.get("Billing Address", "")).strip().lower()
        shipping = str(row.get("Shipping Address", "")).strip().lower()
        if billing and shipping and billing != shipping:
            score += 2

        try:
            hour = int(row.get("Transaction Hour", -1))
            if hour >= 0 and (hour < 6 or hour > 22):
                score += 1
        except Exception as e:
            print("Error parsing Transaction Hour: {e}")

        try:
            acc_age = int(row.get("Account Age Days", 9999))
            if acc_age < 30 and amount > 500:
                score += 2
        except Exception as e:
            print("Error parsing Account Age Days: {e}")

        ip_loc = str(row.get("IP Address", "")).split(".")[0]
        cust_loc = str(row.get("Customer Location", "")).lower()
        if ip_loc and cust_loc and ip_loc not in cust_loc:
            score += 1

        if int(row.get("email_risk", 0)) == 1:
            score += 2

        if int(row.get("payment_risk", 0)) == 1:
            score += 2

        if int(row.get("discount_risk", 0)) == 1:
            score += 1

        if score >= 7:
            return "High Risk"
        elif score >= 4:
            return "Medium Risk"
        else:
            return "Low Risk"

    except Exception as e:
        print("Error in score_transaction: {e}")
        return "Unknown"


def apply_scoring(df):
    """Apply scoring logic to DataFrame."""
    try:
        if df is None or df.empty:
            print("Warning: DataFrame is empty during scoring.")
            return pd.DataFrame()

        if "Transaction Amount" in df.columns:
            df["Risk Level"] = df.apply(score_transaction, axis=1)
        else:
            print("Warning: 'Transaction Amount' column missing. Setting 'Risk Level' to 'Unknown'.")
            df["Risk Level"] = "Unknown"

        return df

    except Exception as e:
        print("Error during scoring: {e}")
        traceback.print_exc()
        return pd.DataFrame()
