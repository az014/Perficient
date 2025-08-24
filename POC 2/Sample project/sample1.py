import pandas as pd
from datetime import timedelta

print("Loading CSV files...")
old_df = pd.read_csv("existing_orders.csv")
new_df = pd.read_csv("new_orders.csv")

old_df["timestamp"] = pd.to_datetime(old_df["timestamp"])
new_df["timestamp"] = pd.to_datetime(new_df["timestamp"])

old_df = old_df.dropna()
new_df = new_df.dropna()

avg_order_value = old_df.groupby("customer_id")["order_value"].mean()

def score_order(order, customer_orders):
    score = 0
    cust_id = order["customer_id"]
    order_time = order["timestamp"]
    order_val = order["order_value"]

    if cust_id not in old_df["customer_id"].values:
        score += 1

    else:
        avg_val = avg_order_value.get(cust_id, 0)
        if avg_val > 0 and order_val > 3 * avg_val:
            score += 3

    if 0 <= order_time.hour < 5:
        score += 2

    time_window_start = order_time - timedelta(hours=1)
    recent_orders = customer_orders[(customer_orders["timestamp"] >= time_window_start) & 
                                    (customer_orders["timestamp"] < order_time)]
    if len(recent_orders) >= 3:
        score += 3

    return score

print("Scoring orders...")
new_orders_grouped = new_df.groupby("customer_id")
scores = []
labels = []

for idx, order in new_df.iterrows():
    cust_id = order["customer_id"]
    customer_orders = new_orders_grouped.get_group(cust_id) if cust_id in new_orders_grouped.groups else pd.DataFrame()
    score = score_order(order, customer_orders)
    scores.append(score)

    if score <= 1:
        labels.append("Fair")
    elif 2 <= score <= 3:
        labels.append("Unfair")
    else:
        labels.append("No Good")

new_df["score"] = scores
new_df["status"] = labels

new_df.to_csv("flagged_orders_scored.csv", index=False)
print("Done! Results saved to flagged_orders_scored.csv")

