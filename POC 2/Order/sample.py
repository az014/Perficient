import pandas as pd
import random
from datetime import datetime
from faker import Faker

fake = Faker()

def create_orders(num_orders, start_date, end_date):

    orders = []
    for i in range(num_orders):
        order = {
            "order_id": "ORD{1000 + i}",
            "customer_id": "CUST{random.randint(1, 50)}",
            "order_date": fake.date_between(start_date=start_date, end_date=end_date),
            "amount": round(random.uniform(100, 5000), 2),
            "payment_method": random.choice(["Credit Card", "Debit Card", "PayPal", "Bank Transfer"]),
            "shipping_address": fake.address().replace("\n", ", ")
        }
        orders.append(order)
    return pd.DataFrame(orders)

previous_data = create_orders(100, datetime(2025, 6, 1), datetime(2025, 7, 31))
new_data = create_orders(50, datetime(2025, 8, 1), datetime(2025, 8, 7))

previous_data.to_csv("previous_data.csv", index=False)
new_data.to_csv("new_data.csv", index=False)

print("Previous Data Sample:")
print(previous_data.head())

print("\nNew Data Sample:")
print(new_data.head())
