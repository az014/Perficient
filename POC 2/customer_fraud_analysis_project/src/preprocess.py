import pandas as pd
import os
import traceback
import re

def load_data(file_path):
    """Load CSV data into pandas DataFrame safely."""
    try:
        if not os.path.exists(file_path):
            print("File not found: {file_path}")
            return pd.DataFrame()

        df = pd.read_csv(file_path)
        print("Data loaded successfully from {file_path}. Shape: {df.shape}")
        return df

    except Exception as e:
        print("Error loading {file_path}: {e}")
        traceback.print_exc()
        return pd.DataFrame()


def clean_data(df):
    """Clean data: handle missing values, format dates, strip strings, normalize data, and add fraud features."""
    try:
        if df is None or df.empty:
            print("Warning: DataFrame is empty during cleaning.")
            return pd.DataFrame()

        df = df.copy()

        df.ffill(inplace=True)
        df.bfill(inplace=True)

        if 'Transaction Date' in df.columns:
            df['Transaction Date'] = pd.to_datetime(df['Transaction Date'], errors='coerce')
            df.dropna(subset=['Transaction Date'], inplace=True)

        for col in df.select_dtypes(include=['object']).columns:
            df[col] = df[col].str.strip().str.lower()

        if 'Phone Number' in df.columns:
            df['Phone Number'] = df['Phone Number'].astype(str).apply(lambda x: re.sub(r'\D', '', x))

        if 'Email' in df.columns:
            suspicious_domains = ['tempmail.com', '10minutemail.com', 'disposable.com']
            df['email_risk'] = df['Email'].apply(lambda x: any(domain in x for domain in suspicious_domains)).astype(int)
        else:
            df['email_risk'] = 0

        if 'Transaction Amount' in df.columns:
            df['payment_risk'] = 0
            df.loc[df['Transaction Amount'] > 300000, 'payment_risk'] = 1
            if 'Quantity' in df.columns:
                df.loc[(df['Transaction Amount'] < 100) & (df['Quantity'] > 5), 'payment_risk'] = 1
        else:
            df['payment_risk'] = 0

        if 'Discount %' in df.columns:
            df['discount_risk'] = (df['Discount %'] > 80).astype(int)
        else:
            df['discount_risk'] = 0

        if 'Billing Address' in df.columns and 'Shipping Address' in df.columns:
            df['address_mismatch'] = (df['Billing Address'] != df['Shipping Address']).astype(int)
        else:
            df['address_mismatch'] = 0

        print("Data cleaned, standardized, and fraud features added successfully.")
        return df

    except Exception as e:
        print("Error during cleaning: {e}")
        traceback.print_exc()
        return pd.DataFrame()
