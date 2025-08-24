import pandas as pd
from datetime import datetime, timedelta

print("Loading CSV files...")
old_df = pd.read_csv("existing_orders.csv")
new_df = pd.read_csv("new_orders.csv")

# Convert timestamp columns to datetime type
old_df["timestamp"] = pd.to_datetime(old_df["timestamp"])
new_df["timestamp"] = pd.to_datetime(new_df["timestamp"])

# Remove any rows with null values just in case
old_df = old_df.dropna()
new_df = new_df.dropna()

# Calculate average order value per customer from old orders
avg_order_value = old_df.groupby("customer_id")["order_value"].mean()

# Helper function to check if an order is suspicious
def is_suspicious(order, customer_orders):
    reasons = []
    cust_id = order["customer_id"]
    order_time = order["timestamp"]
    order_val = order["order_value"]
    
    # Check order value spike (3x average)
    avg_val = avg_order_value.get(cust_id, None)
    if avg_val and order_val > 3 * avg_val:
        reasons.append("High order value spike")

    # Check orders placed between 12 AM and 5 AM
    if order_time.hour >= 0 and order_time.hour < 5:
        reasons.append("Order placed at odd hour")
    
    # Check order frequency: count orders in last 1 hour from same customer in new_df
    time_window_start = order_time - timedelta(hours=1)
    recent_orders = customer_orders[(customer_orders["timestamp"] >= time_window_start) & 
                                    (customer_orders["timestamp"] < order_time)]
    if len(recent_orders) >= 3:
        reasons.append("High frequency orders within 1 hour")
    
    return reasons

print("Checking for suspicious orders...")
results = []

# Group new orders by customer for frequency checks
new_orders_grouped = new_df.groupby("customer_id")

for idx, order in new_df.iterrows():
    cust_id = order["customer_id"]
    customer_orders = new_orders_grouped.get_group(cust_id) if cust_id in new_orders_grouped.groups else pd.DataFrame()
    
    # Check if customer exists in old data
    if cust_id not in old_df["customer_id"].values:
        results.append("New Customer")
        continue
    
    # Check suspicious conditions
    for idx, order in new_df.iterrows():
        cust_id = order["customer_id"]
        customer_orders = new_orders_grouped.get_group(cust_id) if cust_id in new_orders_grouped.groups else pd.DataFrame()
    
    score = 0
    
    if cust_id not in old_df["customer_id"].values:
        score += 1
    else:
        avg_val = avg_order_value.get(cust_id, 0)
        if avg_val > 0 and order["order_value"] > 3 * avg_val:
            score += 3

    if 0 <= order["timestamp"].hour < 5:
        score += 2

    time_window_start = order["timestamp"] - timedelta(hours=1)
    recent_orders = customer_orders[(customer_orders["timestamp"] >= time_window_start) & 
                                    (customer_orders["timestamp"] < order["timestamp"])]
    if len(recent_orders) >= 3:
        score += 3

    if score <= 1:
        results.append("Fair")
    elif 2 <= score <= 3:
        results.append("Unfair")
    else:
        results.append("No Good")

# Add results column to new_df and save
new_df["status"] = results
new_df.to_csv("flagged_orders_with_features.csv", index=False)
print("Done! Results saved to flagged_orders_with_features.csv")
