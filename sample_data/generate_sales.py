"""Generate a reproducible CSV of synthetic retail and e-commerce sales."""

import csv
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 42
ORDER_COUNT = 500
START_DATE = date(2025, 1, 1)
END_DATE = date(2025, 12, 31)
FIELDS = (
    "order_id",
    "order_date",
    "product_name",
    "category",
    "quantity",
    "unit_price",
    "region",
)
PRODUCTS = (  # Product name, category, unit price in TRY.
    ("Wireless Mouse", "Electronics", "549.90"),
    ("USB-C Charger", "Electronics", "699.90"),
    ("Bluetooth Speaker", "Electronics", "1299.00"),
    ("Cotton T-Shirt", "Apparel", "349.90"),
    ("Denim Jacket", "Apparel", "1499.00"),
    ("Canvas Sneakers", "Apparel", "899.90"),
    ("Ceramic Mug", "Home & Kitchen", "189.90"),
    ("Glass Food Container", "Home & Kitchen", "329.90"),
    ("Desk Lamp", "Home & Kitchen", "749.00"),
    ("Yoga Mat", "Sports & Outdoors", "599.90"),
    ("Insulated Water Bottle", "Sports & Outdoors", "449.90"),
    ("Resistance Band Set", "Sports & Outdoors", "379.90"),
)
REGIONS = ("Marmara", "Aegean", "Central Anatolia", "Mediterranean", "Black Sea")


def generate_sales(output_path: Path) -> None:
    """Write the same synthetic sales records on every run."""
    rng = random.Random(SEED)
    date_span = (END_DATE - START_DATE).days

    with output_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file, lineterminator="\n")
        writer.writerow(FIELDS)

        for order_number in range(1, ORDER_COUNT + 1):
            order_date = START_DATE + timedelta(days=rng.randint(0, date_span))
            product_name, category, unit_price = rng.choice(PRODUCTS)
            quantity = rng.randint(1, 8)
            region = rng.choice(REGIONS)
            writer.writerow(
                (
                    f"ORD-{order_number:04d}",
                    order_date.isoformat(),
                    product_name,
                    category,
                    quantity,
                    unit_price,
                    region,
                )
            )


if __name__ == "__main__":
    generate_sales(Path(__file__).with_name("retail_sales.csv"))
