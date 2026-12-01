"""
database.py

SQLite storage layer plus CSV validation and cleaning.

Tables
------
products : one row per product (master data + current stock level)
sales    : one row per sales transaction line
"""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "inventory.db"
SAMPLE_CSV = BASE_DIR / "sample_data.csv"

REQUIRED_COLUMNS = [
    "order_id", "order_date", "product_id", "product_name", "category",
    "quantity", "unit_price", "unit_cost", "stock_quantity", "reorder_level",
]
OPTIONAL_COLUMNS = ["region"]
NUMERIC_COLUMNS = ["quantity", "unit_price", "unit_cost", "stock_quantity", "reorder_level"]
TEXT_COLUMNS = ["order_id", "product_id", "product_name", "category", "region"]


def get_connection():
    return sqlite3.connect(DB_PATH)


def init_db():
    """Create the tables if they do not exist yet."""
    with closing(get_connection()) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS products (
                product_id      TEXT PRIMARY KEY,
                product_name    TEXT NOT NULL,
                category        TEXT NOT NULL,
                unit_cost       REAL NOT NULL,
                unit_price      REAL NOT NULL,
                stock_quantity  INTEGER NOT NULL,
                reorder_level   INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sales (
                order_id    TEXT PRIMARY KEY,
                order_date  TEXT NOT NULL,
                product_id  TEXT NOT NULL,
                quantity    INTEGER NOT NULL,
                unit_price  REAL NOT NULL,
                unit_cost   REAL NOT NULL,
                region      TEXT,
                FOREIGN KEY (product_id) REFERENCES products (product_id)
            );
            """
        )
        conn.commit()


def has_data():
    init_db()
    with closing(get_connection()) as conn:
        return conn.execute("SELECT COUNT(*) FROM sales").fetchone()[0] > 0


def _keep(df, mask, message, report):
    """Keep rows where mask is True and log how many rows were removed."""
    mask = mask.fillna(False)
    removed = int((~mask).sum())
    if removed:
        report.append(f"Removed {removed} row(s): {message}")
    return df[mask].copy()


def validate_and_clean(df):
    """
    Validate and clean a raw sales DataFrame.

    Returns (clean_df, report) where report is a list of human-readable messages.
    Raises ValueError if required columns are missing or no valid rows remain.
    """
    report = []
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing))

    if "region" not in df.columns:
        df["region"] = "Unknown"
        report.append("Optional column 'region' not found - filled with 'Unknown'.")

    df = df[REQUIRED_COLUMNS + OPTIONAL_COLUMNS]
    received = len(df)
    df = df.dropna(how="all")

    # Text columns: trim spaces, treat blanks as missing
    for col in TEXT_COLUMNS:
        df[col] = df[col].astype(object).where(df[col].notna(), None)
        df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)
        df[col] = df[col].map(lambda v: None if v == "" else v)
    df["region"] = df["region"].fillna("Unknown")
    required_text = ["order_id", "product_id", "product_name", "category"]
    df = _keep(df, df[required_text].notna().all(axis=1), "missing order/product/category text", report)
    for col in TEXT_COLUMNS:
        df[col] = df[col].astype(str)

    # Dates
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce", format="mixed")
    df = _keep(df, df["order_date"].notna(), "invalid or missing order_date", report)

    # Numbers
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = _keep(df, df[NUMERIC_COLUMNS].notna().all(axis=1), "non-numeric or missing number fields", report)
    df = _keep(df, df["quantity"] > 0, "quantity must be greater than 0", report)
    df = _keep(df, df["unit_price"] > 0, "unit_price must be greater than 0", report)
    df = _keep(df, df["unit_cost"] >= 0, "unit_cost cannot be negative", report)
    df = _keep(df, df["stock_quantity"] >= 0, "stock_quantity cannot be negative", report)
    df = _keep(df, df["reorder_level"] >= 0, "reorder_level cannot be negative", report)

    # Duplicates (order_id must be unique)
    df = _keep(df, ~df["order_id"].duplicated(keep="first"), "duplicate order_id", report)

    if df.empty:
        raise ValueError("No valid rows remain after cleaning. Please check your file.")

    for col in ["quantity", "stock_quantity", "reorder_level"]:
        df[col] = df[col].round().astype(int)
    df["order_date"] = df["order_date"].dt.normalize()
    df = df.reset_index(drop=True)

    report.insert(0, f"Rows received: {received}")
    report.append(f"Rows accepted: {len(df)}")
    return df, report


def save_to_db(df):
    """Replace all data in the database with the cleaned DataFrame."""
    init_db()

    latest = df.sort_values("order_date").drop_duplicates("product_id", keep="last")
    products = latest[
        ["product_id", "product_name", "category", "unit_cost", "unit_price",
         "stock_quantity", "reorder_level"]
    ]
    sales = df[
        ["order_id", "order_date", "product_id", "quantity", "unit_price", "unit_cost", "region"]
    ].copy()
    sales["order_date"] = sales["order_date"].dt.strftime("%Y-%m-%d")

    with closing(get_connection()) as conn:
        with conn:  # one transaction: all-or-nothing
            conn.execute("DELETE FROM sales")
            conn.execute("DELETE FROM products")
            conn.executemany(
                "INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)",
                products.astype(object).values.tolist(),
            )
            conn.executemany(
                "INSERT INTO sales VALUES (?, ?, ?, ?, ?, ?, ?)",
                sales.astype(object).values.tolist(),
            )


def load_sales():
    """Return all sales joined with product info, with revenue and profit columns."""
    init_db()
    query = """
        SELECT s.order_id, s.order_date, s.product_id, p.product_name, p.category,
               s.quantity, s.unit_price, s.unit_cost, s.region
        FROM sales s
        JOIN products p ON s.product_id = p.product_id
        ORDER BY s.order_date
    """
    with closing(get_connection()) as conn:
        df = pd.read_sql_query(query, conn)
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["revenue"] = df["quantity"] * df["unit_price"]
    df["profit"] = df["quantity"] * (df["unit_price"] - df["unit_cost"])
    return df


def load_inventory():
    """Return the products table (current stock levels)."""
    init_db()
    with closing(get_connection()) as conn:
        return pd.read_sql_query("SELECT * FROM products ORDER BY product_id", conn)


def load_sample_into_db():
    """Load the bundled synthetic sample_data.csv into the database."""
    if not SAMPLE_CSV.exists():
        raise FileNotFoundError("sample_data.csv not found. Run: python generate_data.py")
    clean, report = validate_and_clean(pd.read_csv(SAMPLE_CSV))
    save_to_db(clean)
    return report
