# compare_history_scoring.py
# College-style, step-by-step script:
# - combine Kaggle files into a "history" table if needed
# - compute per-customer history stats (2020 -> today)
# - compare each new order to that customer's whole history
# - score and label as Fair / Unfair / Needs Review
#
# Edit file names at top if your CSV names are different.

import pandas as pd
import numpy as np
from datetime import timedelta

# ---------- CONFIG ----------
HISTORY_FILE = "historical_data.csv"    # your big history CSV (all transactions since 2020)
NEW_FILE     = "new_data.csv"            # new orders you want to check (latest)
OUTPUT_FILE  = "comparison_with_scores.csv"

# scoring thresholds (easy to change)
POINTS_VALUE_SPIKE = 3    # order > 3x avg
POINTS_ODD_HOUR    = 2    # order between 00:00-05:00
POINTS_NEW_CUST    = 1
POINTS_ADDR_CHANGE = 2
POINTS_FREQ_SPIKE  = 3    # many recent orders in short time
LABEL_THRESHOLDS = { "Fair": (0,1), "Unfair": (2,3), "Needs Review": (4,999) }

# ---------- helper functions ----------
def clean_column_names(df):
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df

def safe_get_mode(series):
    if series.dropna().empty:
        return np.nan
    mode = series.mode()
    return mode.iloc[0] if not mode.empty else np.nan

# ---------- Step 1: load & standardize ----------
print("Loading files...")
hist = pd.read_csv(HISTORY_FILE)   # could be big
new = pd.read_csv(NEW_FILE)

hist = clean_column_names(hist)
new  = clean_column_names(new)

# ---------- Step 2: ensure required columns exist ----------
# We want these standardized names:
# customer_id, name, date_of_purchase, purchase_amount, address, device, payment
# If your CSV uses other names, adjust this mapping.
expected = {
    "customer_id": ["customer_id", "cust_id", "id"],
    "name": ["name", "customer_name"],
    "date_of_purchase": ["date_of_purchase", "order_date", "date"],
    "purchase_amount": ["purchase_amount", "amount", "order_amount", "price"],
    "address": ["address", "shipping_address"],
    "device": ["device", "device_ordered", "device_type"],
    "payment": ["payment", "payment_method", "payment_type"]
}

# quick function to find which column exists and rename
def find_and_rename(df, expected_map):
    ren = {}
    for std, candidates in expected_map.items():
        for c in candidates:
            if c in df.columns:
                ren[c] = std
                break
    df = df.rename(columns=ren)
    return df

hist = find_and_rename(hist, expected)
new  = find_and_rename(new, expected)

# If some columns are missing, we'll create them (device/payment) with placeholders so script runs.
for col in ["customer_id","date_of_purchase","purchase_amount","address","device","payment","name"]:
    if col not in hist.columns:
        hist[col] = np.nan
    if col not in new.columns:
        new[col] = np.nan

# ---------- Step 3: convert dates & clean basic stuff ----------
print("Cleaning and converting types...")
hist["date_of_purchase"] = pd.to_datetime(hist["date_of_purchase"], errors="coerce")
new["date_of_purchase"]  = pd.to_datetime(new["date_of_purchase"], errors="coerce")

# Trim strings
for df in [hist, new]:
    for col in ["customer_id","name","address","device","payment"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().replace("nan", np.nan)

# fill purchase_amount numeric
hist["purchase_amount"] = pd.to_numeric(hist["purchase_amount"], errors="coerce").fillna(0.0)
new["purchase_amount"]  = pd.to_numeric(new["purchase_amount"], errors="coerce").fillna(0.0)

# ---------- Step 4: some data enrichment if fields missing ----------
# If device or payment are mostly missing, you can simulate reasonable values for testing:
if hist["device"].isna().mean() > 0.5:
    print("Simulating device values in history for testing...")
    hist["device"] = hist["device"].fillna(np.random.choice(["Mobile","Laptop"], size=len(hist)))

if hist["payment"].isna().mean() > 0.5:
    print("Simulating payment values in history for testing...")
    hist["payment"] = hist["payment"].fillna(np.random.choice(["COD","UPI","Card"], size=len(hist)))

# Same for new, if missing (small chance)
if new["device"].isna().mean() > 0.5:
    new["device"] = new["device"].fillna(np.random.choice(["Mobile","Laptop"], size=len(new)))
if new["payment"].isna().mean() > 0.5:
    new["payment"] = new["payment"].fillna(np.random.choice(["COD","UPI","Card"], size=len(new)))

# ---------- Step 5: build per-customer history summary (2020 -> now) ----------
print("Aggregating customer history (first/last/avg/etc)...")
hist = hist.sort_values(["customer_id","date_of_purchase"])

agg = hist.groupby("customer_id").agg(
    first_purchase=("date_of_purchase","min"),
    last_purchase=("date_of_purchase","max"),
    total_orders=("date_of_purchase","count"),
    avg_amount=("purchase_amount","mean"),
    median_amount=("purchase_amount","median"),
    max_amount=("purchase_amount","max"),
    addresses_used=("address", lambda s: list(pd.Series(s.dropna().unique())),
                  ),
    most_common_device=("device", lambda s: safe_get_mode(s)),
    most_common_payment=("payment", lambda s: safe_get_mode(s))
).reset_index()

# For speed / safety: ensure avg_amount numeric
agg["avg_amount"] = agg["avg_amount"].fillna(0.0)

# ---------- Step 6: get extra quick stats for "recent activity" ----------
# For each new order row we may want to know how many historical orders the same customer had in the last 7 days
print("Preparing helper index for recent activity checks...")
hist_index = hist.set_index("customer_id")  # we will use .loc for quick slices

# ---------- Step 7: merge new orders with history summary ----------
print("Merging new orders with historic summary...")
merged = new.merge(agg, on="customer_id", how="left", suffixes=("","_hist"))

# ---------- Step 8: scoring function that uses history and hist dataframe ----------
def compute_score_and_reasons(row):
    score = 0
    reasons = []
    cust = row["customer_id"]
    order_amount = float(row["purchase_amount"] if not pd.isna(row["purchase_amount"]) else 0.0)
    order_time = pd.to_datetime(row["date_of_purchase"])
    
    # New customer?
    if pd.isna(row["first_purchase"]):
        score += POINTS_NEW_CUST
        reasons.append("new_customer")

    else:
        # order value spike (>3x historical avg)
        avg_v = row["avg_amount"]
        if avg_v > 0 and order_amount > 3 * avg_v:
            score += POINTS_VALUE_SPIKE
            reasons.append("value_spike")

        # address change (if new address not in historical addresses)
        hist_addrs = row["addresses_used"] if isinstance(row["addresses_used"], list) else []
        if row["address"] and (row["address"] not in hist_addrs):
            score += POINTS_ADDR_CHANGE
            reasons.append("address_change")

        # recent frequency: number of historical orders in last 7 days before this order
        try:
            cust_hist = hist_index.loc[cust]
            # if single-row Series, convert to DataFrame
            if isinstance(cust_hist, pd.Series):
                cust_hist = cust_hist.to_frame().T
            # count orders in last 7 days before this order_time
            start_7d = order_time - timedelta(days=7)
            recent_count = cust_hist[(cust_hist["date_of_purchase"] >= start_7d) & 
                                     (cust_hist["date_of_purchase"] < order_time)].shape[0]
            if recent_count >= 3:
                score += POINTS_FREQ_SPIKE
                reasons.append("recent_frequency_spike")
        except KeyError:
            # no historical rows
            pass

    # odd hour check
    if not pd.isna(order_time):
        if 0 <= order_time.hour < 5:
            score += POINTS_ODD_HOUR
            reasons.append("odd_hour_order")

    # final label
    label = None
    for lab, (lo, hi) in LABEL_THRESHOLDS.items():
        if lo <= score <= hi:
            label = lab
            break
    if label is None:
        label = "Needs Review"

    return pd.Series({"score": score, "label": label, "reasons": ";".join(reasons)})

# ---------- Step 9: apply scoring to merged new orders ----------
print("Scoring new orders (this may take a little while for big files)...")
scored = merged.apply(compute_score_and_reasons, axis=1)
final = pd.concat([merged, scored], axis=1)

# ---------- Step 10: save result (use safe filename to avoid permission issues) ----------
out_name = OUTPUT_FILE
print(f"Saving results to {out_name} ...")
final.to_csv(out_name, index=False)
print("Done! Check the output file for flagged orders and reasons.")
