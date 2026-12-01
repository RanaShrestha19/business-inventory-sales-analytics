"""
app.py - Business Inventory and Sales Analytics Dashboard (Streamlit)

Run with:  streamlit run app.py
The default dataset is SYNTHETIC and is included for demonstration only.
"""

from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import database as db

CURRENCY = "₹"
STATUS_LABELS = {
    "Out of Stock": "🔴 Out of Stock",
    "Low Stock": "🟠 Low Stock",
    "In Stock": "🟢 In Stock",
}
LOW_COVER_DAYS = 14

st.set_page_config(
    page_title="Business Inventory & Sales Analytics",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background: rgba(100, 120, 160, 0.10);
        border: 1px solid rgba(100, 120, 160, 0.25);
        border-radius: 12px;
        padding: 14px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------
def money(x):
    return f"{CURRENCY}{x:,.0f}"


def money_txt(x):
    return f"INR {x:,.0f}"


def show_chart(fig):
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)


def show_table(df):
    st.dataframe(df, hide_index=True, use_container_width=True)


def csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


def read_uploaded_csv(uploaded):
    try:
        return pd.read_csv(uploaded)
    except UnicodeDecodeError:
        uploaded.seek(0)
        return pd.read_csv(uploaded, encoding="latin-1")


def name_list(df, n=5):
    names = list(df["product_name"])
    text = ", ".join(names[:n])
    if len(names) > n:
        text += f" and {len(names) - n} more"
    return text


def prepare_inventory(inv, sales, start_date, end_date):
    """Add stock status, sales rate, days of cover and reorder suggestion."""
    inv = inv.copy()
    days = max((end_date - start_date).days + 1, 1)
    units = sales.groupby("product_id")["quantity"].sum()
    inv["units_sold"] = inv["product_id"].map(units).fillna(0).astype(int)
    inv["avg_daily_sales"] = inv["units_sold"] / days
    inv["days_of_cover"] = np.where(
        inv["avg_daily_sales"] > 0,
        inv["stock_quantity"] / inv["avg_daily_sales"].replace(0, np.nan),
        np.nan,
    )
    inv["status"] = np.select(
        [inv["stock_quantity"] <= 0, inv["stock_quantity"] <= inv["reorder_level"]],
        ["Out of Stock", "Low Stock"],
        default="In Stock",
    )
    inv["stock_value"] = inv["stock_quantity"] * inv["unit_cost"]
    inv["suggested_reorder_qty"] = np.where(
        inv["status"] != "In Stock",
        np.maximum(inv["reorder_level"] * 2 - inv["stock_quantity"], 0),
        0,
    ).astype(int)
    return inv


def product_summary(sales, inv):
    """One row per product (including products with zero sales in the period)."""
    grouped = sales.groupby("product_id", as_index=False).agg(
        units_sold=("quantity", "sum"),
        revenue=("revenue", "sum"),
        profit=("profit", "sum"),
        orders=("order_id", "nunique"),
    )
    base = inv[["product_id", "product_name", "category"]]
    summary = base.merge(grouped, on="product_id", how="left")
    for col in ["units_sold", "revenue", "profit", "orders"]:
        summary[col] = summary[col].fillna(0)
    summary["margin_pct"] = np.where(
        summary["revenue"] > 0, summary["profit"] / summary["revenue"].replace(0, np.nan) * 100, 0
    )
    return summary


def monthly_summary(sales):
    monthly = (
        sales.assign(month=sales["order_date"].dt.to_period("M").dt.to_timestamp())
        .groupby("month", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            profit=("profit", "sum"),
            units=("quantity", "sum"),
            orders=("order_id", "nunique"),
        )
    )
    monthly["mom_growth_pct"] = monthly["revenue"].pct_change() * 100
    return monthly


def generate_insights(sales, summary, inv, monthly):
    """Rule-based insights. Returns a list of (level, message)."""
    out = []
    total_revenue = sales["revenue"].sum()
    overall_margin = sales["profit"].sum() / total_revenue * 100 if total_revenue else 0

    # 1. Top category
    cat = sales.groupby("category")["revenue"].sum().sort_values(ascending=False)
    if len(cat) > 0:
        share = cat.iloc[0] / cat.sum() * 100
        out.append(("info", f"**{cat.index[0]}** is the top category with {share:.1f}% of revenue. "
                            "Keep its best sellers well stocked."))

    # 2. Most profitable product
    top = summary.sort_values("profit", ascending=False).iloc[0]
    out.append(("success", f"**{top['product_name']}** is the most profitable product "
                           f"({money(top['profit'])} profit at {top['margin_pct']:.1f}% margin)."))

    # 3. Stock alerts
    oos = inv[inv["status"] == "Out of Stock"]
    if not oos.empty:
        out.append(("error", f"{len(oos)} product(s) are OUT OF STOCK: {name_list(oos)}. "
                             "Reorder immediately to avoid lost sales."))
    low = inv[inv["status"] == "Low Stock"]
    if not low.empty:
        out.append(("warning", f"{len(low)} product(s) are at or below their reorder level: "
                               f"{name_list(low)}. Plan replenishment soon."))

    # 4. Fast movers with little stock cover
    risk = inv[(inv["days_of_cover"] < LOW_COVER_DAYS) & (inv["status"] != "Out of Stock")]
    if not risk.empty:
        out.append(("warning", f"Stock may run out within {LOW_COVER_DAYS} days at the current sales "
                               f"rate for: {name_list(risk)}."))

    # 5. Slow movers with excess stock
    median_units = inv["units_sold"].median()
    over = inv[(inv["stock_quantity"] > 3 * inv["reorder_level"]) & (inv["units_sold"] < median_units)]
    if not over.empty:
        out.append(("info", f"Slow-moving products holding excess stock: {name_list(over)}. "
                            "Consider bundles or discounts and pause reordering."))

    # 6. High volume but low margin
    low_margin = summary[(summary["margin_pct"] < overall_margin - 5)
                         & (summary["units_sold"] >= summary["units_sold"].median())
                         & (summary["revenue"] > 0)]
    if not low_margin.empty:
        out.append(("warning", f"Popular products with below-average margin: {name_list(low_margin)}. "
                               "Review pricing or supplier cost."))

    # 7. Month-over-month movement
    if len(monthly) >= 2:
        last, prev = monthly.iloc[-1], monthly.iloc[-2]
        if prev["revenue"] > 0:
            change = (last["revenue"] - prev["revenue"]) / prev["revenue"] * 100
            month_name = last["month"].strftime("%b %Y")
            if change <= -10:
                out.append(("warning", f"Revenue in {month_name} fell {abs(change):.1f}% versus the previous "
                                       "month. Check stock-outs, pricing and promotions. "
                                       "(The latest month may be incomplete if your date filter ends mid-month.)"))
            elif change >= 10:
                out.append(("success", f"Revenue in {month_name} grew {change:.1f}% versus the previous month."))

    # 8. Regional concentration
    region = sales.groupby("region")["revenue"].sum().sort_values(ascending=False)
    if len(region) > 1 and region.index[0] != "Unknown":
        out.append(("info", f"**{region.index[0]}** is the strongest region "
                            f"({region.iloc[0] / region.sum() * 100:.1f}% of revenue)."))

    # 9. Lowest sellers
    lowest = summary.sort_values(["units_sold", "revenue"]).head(3)
    out.append(("info", f"Lowest-selling products in this period: {name_list(lowest)}. "
                        "Review demand, visibility and pricing."))
    return out


def build_report(sales, summary, inv, insights, start_date, end_date):
    revenue, profit = sales["revenue"].sum(), sales["profit"].sum()
    orders = sales["order_id"].nunique()
    lines = [
        "BUSINESS INVENTORY AND SALES REPORT",
        "=" * 40,
        f"Period    : {start_date} to {end_date}",
        f"Generated : {datetime.now():%Y-%m-%d %H:%M}",
        "Note      : the default dataset is SYNTHETIC (demo data), not real business data.",
        "",
        "KEY METRICS",
        "-" * 40,
        f"Total revenue   : {money_txt(revenue)}",
        f"Total profit    : {money_txt(profit)}",
        f"Profit margin   : {profit / revenue * 100:.1f}%",
        f"Total orders    : {orders}",
        f"Avg order value : {money_txt(revenue / orders)}",
        f"Units sold      : {int(sales['quantity'].sum())}",
        "",
        "TOP 5 PRODUCTS BY REVENUE",
        "-" * 40,
    ]
    for _, r in summary.sort_values("revenue", ascending=False).head(5).iterrows():
        lines.append(f"- {r['product_name']}: {money_txt(r['revenue'])} ({int(r['units_sold'])} units)")
    lines += ["", "CATEGORY PERFORMANCE", "-" * 40]
    cat = sales.groupby("category")[["revenue", "profit"]].sum().sort_values("revenue", ascending=False)
    for name, r in cat.iterrows():
        lines.append(f"- {name}: revenue {money_txt(r['revenue'])}, profit {money_txt(r['profit'])}")
    lines += ["", "INVENTORY ALERTS", "-" * 40]
    alerts = inv[inv["status"] != "In Stock"].sort_values("stock_quantity")
    if alerts.empty:
        lines.append("No low-stock or out-of-stock items.")
    for _, r in alerts.iterrows():
        lines.append(f"- {r['product_name']}: {r['status']} (stock {r['stock_quantity']}, "
                     f"reorder level {r['reorder_level']}, suggested order {r['suggested_reorder_qty']})")
    lines += ["", "INSIGHTS AND RECOMMENDATIONS", "-" * 40]
    for _, msg in insights:
        lines.append("- " + msg.replace("**", ""))
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Load data (auto-load the synthetic sample on first run)
# ----------------------------------------------------------------------------
db.init_db()
if not db.has_data():
    try:
        db.load_sample_into_db()
    except Exception as exc:
        st.error(f"Could not load sample data: {exc}")
        st.stop()

sales_all = db.load_sales()
inventory_all = db.load_inventory()

st.title("📊 Business Inventory & Sales Analytics Dashboard")
st.caption("The default dataset is SYNTHETIC (artificially generated for demonstration). "
           "Upload your own CSV in the 'Data Management' tab.")

if "flash" in st.session_state:
    st.success(st.session_state.pop("flash"))

# ----------------------------------------------------------------------------
# Sidebar filters
# ----------------------------------------------------------------------------
st.sidebar.header("🔎 Filters")
min_d, max_d = sales_all["order_date"].min().date(), sales_all["order_date"].max().date()
date_sel = st.sidebar.date_input("Date range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
if isinstance(date_sel, (tuple, list)):
    if len(date_sel) == 2:
        start_date, end_date = date_sel
    elif len(date_sel) == 1:
        start_date = end_date = date_sel[0]
    else:
        start_date, end_date = min_d, max_d
else:
    start_date = end_date = date_sel

categories = sorted(inventory_all["category"].unique())
sel_cats = st.sidebar.multiselect("Category (empty = all)", categories)
prod_options = sorted(
    inventory_all[inventory_all["category"].isin(sel_cats)]["product_name"].unique()
    if sel_cats else inventory_all["product_name"].unique()
)
sel_prods = st.sidebar.multiselect("Product (empty = all)", prod_options)

mask = (sales_all["order_date"].dt.date >= start_date) & (sales_all["order_date"].dt.date <= end_date)
if sel_cats:
    mask &= sales_all["category"].isin(sel_cats)
if sel_prods:
    mask &= sales_all["product_name"].isin(sel_prods)
sales = sales_all[mask]

inv_filtered = inventory_all.copy()
if sel_cats:
    inv_filtered = inv_filtered[inv_filtered["category"].isin(sel_cats)]
if sel_prods:
    inv_filtered = inv_filtered[inv_filtered["product_name"].isin(sel_prods)]

st.sidebar.caption(f"Showing {len(sales):,} of {len(sales_all):,} transactions")

if sales.empty:
    st.warning("No sales match the selected filters. Please widen the date range or clear filters.")
    st.stop()

inv = prepare_inventory(inv_filtered, sales, start_date, end_date)
summary = product_summary(sales, inv)
monthly = monthly_summary(sales)
insights = generate_insights(sales, summary, inv, monthly)

# ----------------------------------------------------------------------------
# KPIs
# ----------------------------------------------------------------------------
total_revenue = sales["revenue"].sum()
total_profit = sales["profit"].sum()
total_orders = sales["order_id"].nunique()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Revenue", money(total_revenue))
c2.metric("Total Profit", money(total_profit))
c3.metric("Profit Margin", f"{total_profit / total_revenue * 100:.1f}%")
c4.metric("Total Orders", f"{total_orders:,}")
c5.metric("Avg Order Value", money(total_revenue / total_orders))

n_low = int((inv["status"] == "Low Stock").sum())
n_out = int((inv["status"] == "Out of Stock").sum())
d1, d2, d3, d4, d5 = st.columns(5)
d1.metric("Products Tracked", f"{len(inv)}")
d2.metric("Units Sold", f"{int(sales['quantity'].sum()):,}")
d3.metric("Inventory Value (at cost)", money(inv["stock_value"].sum()))
d4.metric("Low-Stock Items", n_low)
d5.metric("Out-of-Stock Items", n_out)

st.divider()

tab_over, tab_prod, tab_trend, tab_inv, tab_ins, tab_data = st.tabs(
    ["📈 Overview", "🛍️ Products & Categories", "🗓️ Trends", "📦 Inventory",
     "💡 Insights & Reports", "🗄️ Data Management"]
)

# ---------------- Overview ----------------
with tab_over:
    left, right = st.columns([3, 2])
    with left:
        fig = px.line(monthly, x="month", y=["revenue", "profit"], markers=True,
                      title="Monthly Revenue and Profit")
        fig.update_layout(xaxis_title=None, yaxis_title=f"Amount ({CURRENCY})")
        show_chart(fig)
    with right:
        cat_rev = sales.groupby("category", as_index=False)["revenue"].sum()
        fig = px.pie(cat_rev, names="category", values="revenue", hole=0.5,
                     title="Revenue Share by Category")
        show_chart(fig)

    best_col, under_col = st.columns(2)
    cols = {"product_name": "Product", "category": "Category", "units_sold": "Units Sold", "revenue": "Revenue"}
    with best_col:
        st.subheader("🏆 Best-Selling Products")
        best = summary.sort_values(["units_sold", "revenue"], ascending=False).head(5)[list(cols)]
        show_table(best.rename(columns=cols).round({"Revenue": 0}))
    with under_col:
        st.subheader("⚠️ Underperforming Products")
        under = summary.sort_values(["units_sold", "revenue"]).head(5)[list(cols)]
        show_table(under.rename(columns=cols).round({"Revenue": 0}))

# ---------------- Products & Categories ----------------
with tab_prod:
    top10 = summary.sort_values("revenue", ascending=False).head(10)
    fig = px.bar(top10, x="revenue", y="product_name", orientation="h", color="category",
                 title="Top 10 Products by Revenue")
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, xaxis_title=f"Revenue ({CURRENCY})",
                      yaxis_title=None)
    show_chart(fig)

    cat_summary = (
        sales.groupby("category", as_index=False)
        .agg(revenue=("revenue", "sum"), profit=("profit", "sum"),
             units_sold=("quantity", "sum"), orders=("order_id", "nunique"))
        .sort_values("revenue", ascending=False)
    )
    fig = px.bar(cat_summary, x="category", y=["revenue", "profit"], barmode="group",
                 title="Revenue and Profit by Category")
    fig.update_layout(xaxis_title=None, yaxis_title=f"Amount ({CURRENCY})")
    show_chart(fig)

    st.subheader("Product performance")
    table = summary.sort_values("revenue", ascending=False).rename(columns={
        "product_id": "ID", "product_name": "Product", "category": "Category",
        "units_sold": "Units Sold", "revenue": "Revenue", "profit": "Profit",
        "orders": "Orders", "margin_pct": "Margin %"})
    show_table(table.round({"Revenue": 0, "Profit": 0, "Margin %": 1}))

    st.subheader("Category performance")
    show_table(cat_summary.rename(columns={
        "category": "Category", "revenue": "Revenue", "profit": "Profit",
        "units_sold": "Units Sold", "orders": "Orders"}).round({"Revenue": 0, "Profit": 0}))

# ---------------- Trends ----------------
with tab_trend:
    fig = px.bar(monthly, x="month", y="revenue", title="Monthly Revenue")
    fig.update_layout(xaxis_title=None, yaxis_title=f"Revenue ({CURRENCY})")
    show_chart(fig)

    t1, t2 = st.columns(2)
    with t1:
        fig = px.line(monthly, x="month", y="units", markers=True, title="Units Sold per Month")
        fig.update_layout(xaxis_title=None, yaxis_title="Units")
        show_chart(fig)
    with t2:
        growth = monthly.dropna(subset=["mom_growth_pct"])
        if growth.empty:
            st.info("Month-over-month growth needs at least two months of data.")
        else:
            fig = px.bar(growth, x="month", y="mom_growth_pct", title="Month-over-Month Revenue Growth (%)")
            fig.update_layout(xaxis_title=None, yaxis_title="Growth %")
            show_chart(fig)

    t3, t4 = st.columns(2)
    with t3:
        reg = sales.groupby("region", as_index=False)["revenue"].sum().sort_values("revenue", ascending=False)
        fig = px.bar(reg, x="region", y="revenue", title="Revenue by Region")
        fig.update_layout(xaxis_title=None, yaxis_title=f"Revenue ({CURRENCY})")
        show_chart(fig)
    with t4:
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        wk = sales.assign(weekday=sales["order_date"].dt.day_name()).groupby("weekday")["revenue"].sum()
        wk = wk.reindex(order).fillna(0).reset_index()
        fig = px.bar(wk, x="weekday", y="revenue", title="Revenue by Day of Week")
        fig.update_layout(xaxis_title=None, yaxis_title=f"Revenue ({CURRENCY})")
        show_chart(fig)

# ---------------- Inventory ----------------
with tab_inv:
    if n_out:
        st.error(f"🔴 {n_out} product(s) out of stock: {name_list(inv[inv['status'] == 'Out of Stock'])}")
    if n_low:
        st.warning(f"🟠 {n_low} product(s) at or below reorder level: {name_list(inv[inv['status'] == 'Low Stock'])}")
    if not n_out and not n_low:
        st.success("🟢 All tracked products are above their reorder level.")

    status_choice = st.selectbox("Show status", ["All", "Out of Stock", "Low Stock", "In Stock"])
    view = inv if status_choice == "All" else inv[inv["status"] == status_choice]

    gap = inv.assign(gap=inv["stock_quantity"] - inv["reorder_level"]).sort_values("gap").head(10)
    fig = px.bar(gap, x="product_name", y=["stock_quantity", "reorder_level"], barmode="group",
                 title="Stock vs Reorder Level (10 most critical products)")
    fig.update_layout(xaxis_title=None, yaxis_title="Units")
    show_chart(fig)

    inv_table = view.assign(status=view["status"].map(STATUS_LABELS))[
        ["product_id", "product_name", "category", "stock_quantity", "reorder_level",
         "status", "days_of_cover", "suggested_reorder_qty", "stock_value"]
    ].rename(columns={
        "product_id": "ID", "product_name": "Product", "category": "Category",
        "stock_quantity": "Stock", "reorder_level": "Reorder Level", "status": "Status",
        "days_of_cover": "Days of Cover", "suggested_reorder_qty": "Suggested Reorder Qty",
        "stock_value": "Stock Value"})
    show_table(inv_table.round({"Days of Cover": 1, "Stock Value": 0}))
    st.caption("Days of Cover = current stock / average daily sales in the selected period. "
               "Suggested Reorder Qty = (2 x reorder level) - current stock, for low/out-of-stock items.")

# ---------------- Insights & Reports ----------------
with tab_ins:
    st.subheader("Rule-based insights and recommendations")
    st.caption("Generated by simple if/then rules on the filtered data - not machine learning.")
    for level, message in insights:
        getattr(st, level)(message)

    st.subheader("Download reports")
    report_text = build_report(sales, summary, inv, insights, start_date, end_date)
    r1, r2, r3, r4 = st.columns(4)
    r1.download_button("📄 Business report (.txt)", report_text.encode("utf-8"),
                       "business_report.txt", "text/plain")
    r2.download_button("📑 Filtered sales (.csv)",
                       csv_bytes(sales.assign(order_date=sales["order_date"].dt.strftime("%Y-%m-%d"))),
                       "filtered_sales.csv", "text/csv")
    r3.download_button("📊 Product summary (.csv)", csv_bytes(summary.round(2)),
                       "product_summary.csv", "text/csv")
    r4.download_button("📦 Inventory status (.csv)", csv_bytes(inv.round(2)),
                       "inventory_status.csv", "text/csv")
    with st.expander("Preview the text report"):
        st.text(report_text)

# ---------------- Data Management ----------------
with tab_data:
    st.subheader("Upload your own sales CSV")
    st.markdown(
        "**Required columns:** `order_id, order_date, product_id, product_name, category, quantity, "
        "unit_price, unit_cost, stock_quantity, reorder_level`  \n"
        "**Optional:** `region`. Extra columns are ignored. `order_id` must be unique."
    )
    if db.SAMPLE_CSV.exists():
        st.download_button("⬇️ Download CSV template (synthetic sample)",
                           db.SAMPLE_CSV.read_bytes(), "sample_data.csv", "text/csv")

    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded is not None:
        try:
            raw = read_uploaded_csv(uploaded)
            clean, report = db.validate_and_clean(raw)
        except Exception as exc:
            st.error(f"Validation failed: {exc}")
        else:
            st.success("File validated.")
            for line in report:
                st.write("• " + line)
            st.caption("Preview of cleaned data (first 20 rows)")
            show_table(clean.head(20).assign(order_date=clean.head(20)["order_date"].dt.strftime("%Y-%m-%d")))
            if st.button("💾 Replace database with this data", type="primary"):
                db.save_to_db(clean)
                st.session_state["flash"] = f"Saved {len(clean):,} rows to the SQLite database."
                st.rerun()

    st.divider()
    st.subheader("Database status")
    st.write(f"Database file: `{db.DB_PATH.name}` - {len(sales_all):,} sales rows, "
             f"{len(inventory_all)} products.")
    if st.button("♻️ Reset to synthetic sample data"):
        try:
            db.load_sample_into_db()
            st.session_state["flash"] = "Database reset to the synthetic sample dataset."
            st.rerun()
        except Exception as exc:
            st.error(f"Reset failed: {exc}")

st.caption("Built with Python, Pandas, SQLite, Streamlit and Plotly. Portfolio project using synthetic data.")
