"""
generate_data.py

Generates a SYNTHETIC (artificial) sales dataset for demonstration purposes.
No real company, customer, or transaction data is used anywhere.

Usage:
    python generate_data.py

Output:
    sample_data.csv  (800 sales transactions, 20 products, 5 categories)
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_TRANSACTIONS = 800
START_DATE = "2025-01-01"
END_DATE = "2025-12-31"
OUTPUT_FILE = Path(__file__).parent / "sample_data.csv"

# (product_id, product_name, category, unit_cost, list_price,
#  popularity_weight, stock_quantity, reorder_level)
# Prices are in Indian Rupees (INR). Stock levels are deliberately mixed so the
# dashboard has low-stock, out-of-stock and overstocked items to demonstrate.
PRODUCTS = [
    ("EA101", "USB-C Charging Cable 1m", "Electronics Accessories", 90, 199, 10, 140, 50),
    ("EA102", "Wireless Mouse", "Electronics Accessories", 220, 499, 8, 18, 40),
    ("EA103", "Bluetooth Earphones", "Electronics Accessories", 650, 1299, 7, 60, 30),
    ("EA104", "20000mAh Power Bank", "Electronics Accessories", 900, 1599, 5, 0, 25),
    ("ST201", "A4 Notebook (Pack of 5)", "Stationery", 120, 249, 9, 200, 60),
    ("ST202", "Gel Pen Box (10 pcs)", "Stationery", 60, 129, 10, 25, 50),
    ("ST203", "Desk Organizer", "Stationery", 180, 399, 3, 90, 20),
    ("ST204", "Sticky Notes Pack", "Stationery", 35, 79, 2, 150, 30),
    ("HK301", "Stainless Steel Water Bottle", "Home & Kitchen", 150, 349, 8, 85, 35),
    ("HK302", "Non-Stick Frying Pan", "Home & Kitchen", 380, 799, 5, 12, 20),
    ("HK303", "Ceramic Mug Set (Pack of 4)", "Home & Kitchen", 210, 449, 4, 70, 25),
    ("HK304", "LED Desk Lamp", "Home & Kitchen", 320, 699, 6, 45, 25),
    ("PC401", "Herbal Shampoo 250ml", "Personal Care", 95, 189, 9, 110, 50),
    ("PC402", "Moisturising Lotion 200ml", "Personal Care", 110, 229, 7, 30, 40),
    ("PC403", "Electric Trimmer", "Personal Care", 700, 1499, 3, 35, 15),
    ("PC404", "Sunscreen SPF50", "Personal Care", 130, 299, 5, 65, 30),
    ("SB501", "Roasted Almonds 200g", "Snacks & Beverages", 140, 259, 8, 95, 40),
    ("SB502", "Green Tea Box (25 bags)", "Snacks & Beverages", 75, 165, 7, 8, 35),
    ("SB503", "Protein Bar (Box of 6)", "Snacks & Beverages", 180, 359, 4, 55, 20),
    ("SB504", "Instant Coffee 100g", "Snacks & Beverages", 120, 249, 6, 120, 40),
]

# Simple seasonality: higher demand in the festive months (Oct-Dec).
MONTH_WEIGHT = {
    1: 0.80, 2: 0.80, 3: 0.90, 4: 0.90, 5: 0.95, 6: 0.90,
    7: 0.95, 8: 1.00, 9: 1.05, 10: 1.30, 11: 1.35, 12: 1.20,
}
REGIONS = ["North", "South", "East", "West"]
REGION_PROBS = [0.25, 0.25, 0.30, 0.20]


def generate(n=N_TRANSACTIONS, seed=SEED):
    """Return a DataFrame of synthetic sales transactions."""
    rng = np.random.default_rng(seed)

    columns = [
        "product_id", "product_name", "category", "unit_cost", "list_price",
        "popularity", "stock_quantity", "reorder_level",
    ]
    products = pd.DataFrame(PRODUCTS, columns=columns)

    # Pick transaction dates (more orders on weekends and in festive months)
    days = pd.date_range(START_DATE, END_DATE, freq="D")
    day_weights = np.array(
        [MONTH_WEIGHT[d.month] * (1.25 if d.weekday() >= 5 else 1.0) for d in days]
    )
    day_weights = day_weights / day_weights.sum()
    dates = np.sort(rng.choice(days.to_numpy(), size=n, p=day_weights))

    # Pick products according to their popularity weight
    probs = (products["popularity"] / products["popularity"].sum()).to_numpy()
    chosen = products.iloc[rng.choice(len(products), size=n, p=probs)].reset_index(drop=True)

    # Expensive items sell in smaller quantities
    quantity = np.where(
        chosen["list_price"].to_numpy() > 1000,
        rng.integers(1, 3, size=n),
        rng.integers(1, 7, size=n),
    )
    # Occasional discounts create some margin variation
    discount = rng.choice([1.0, 1.0, 1.0, 0.95, 0.90], size=n)
    unit_price = np.round(chosen["list_price"].to_numpy() * discount, 2)

    df = pd.DataFrame(
        {
            "order_id": [f"ORD-{i:04d}" for i in range(1, n + 1)],
            "order_date": pd.to_datetime(dates).strftime("%Y-%m-%d"),
            "product_id": chosen["product_id"],
            "product_name": chosen["product_name"],
            "category": chosen["category"],
            "quantity": quantity,
            "unit_price": unit_price,
            "unit_cost": chosen["unit_cost"],
            "region": rng.choice(REGIONS, size=n, p=REGION_PROBS),
            "stock_quantity": chosen["stock_quantity"],
            "reorder_level": chosen["reorder_level"],
            "data_label": "SYNTHETIC DATA",
        }
    )
    return df


if __name__ == "__main__":
    data = generate()
    data.to_csv(OUTPUT_FILE, index=False)
    revenue = (data["quantity"] * data["unit_price"]).sum()
    print(f"Saved {len(data)} SYNTHETIC transactions to {OUTPUT_FILE.name}")
    print(f"Date range: {data['order_date'].min()} to {data['order_date'].max()}")
    print(f"Total synthetic revenue: INR {revenue:,.0f}")
