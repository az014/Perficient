import pandas as pd
from datetime import timedelta

print("Starting the fake order check...")

old_orders = pd.read_csv("existing_orders.csv")
new_orders = pd.read_csv("new_orders.csv")

old_orders["timestamp"] = pd.to_datetime(old_orders["timestamp"])
new_orders["timestamp"] = pd.to_datetime(new_orders["timestamp"])

old_orders.dropna(inplace=True)
new_orders.dropna(inplace=True)

avg_val_per_cust = old_orders.groupby("customer_id")["order_value"].mean()

print("Starting to check each new order...")

status_list = []
grouped_new = new_orders.groupby("customer_id")

for i, order in new_orders.iterrows():
    cust = order["customer_id"]
    order_time = order["timestamp"]
    order_value = order["order_value"]

    if cust in grouped_new.groups:
        cust_orders = grouped_new.get_group(cust)
    else:
        cust_orders = pd.DataFrame() 

    score = 0  

    if cust not in old_orders["customer_id"].values:
        score += 1
    else:
        avg_val = avg_val_per_cust.get(cust, 0)
        if avg_val > 0 and order_value > 3 * avg_val:
            score += 3
    if 0 <= order_time.hour < 5:
        score += 2

    one_hour_ago = order_time - timedelta(hours=1)
    recent_orders = cust_orders[(cust_orders["timestamp"] >= one_hour_ago) & (cust_orders["timestamp"] < order_time)]
    if len(recent_orders) >= 3:
        score += 3

    if score <= 1:
        status_list.append("Fair")
    elif score <= 3:
        status_list.append("Unfair")
    else:
        status_list.append("No Good")

    print(f"Order {order['order_id'] if 'order_id' in order else i}: Customer {cust} scored {score} => {status_list[-1]}")

new_orders["status"] = status_list
new_orders.to_csv("flagged_orders_student_style.csv", index=False)

print("All done! Check flagged_orders_student_style.csv for results.")
