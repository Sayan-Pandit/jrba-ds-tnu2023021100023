import os
import sqlite3
import sys
import matplotlib.pyplot as plt
import pandas as pd


def load_raw(path="data/orders.csv"):
    """Read raw orders CSV with every value as string."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# AI-assisted (Gemini), checked by me
def clean_orders(raw):
    """Return a cleaned copy of raw orders applying Rules R1 to R8 in order."""
    df = raw.copy()
    original_cols = list(df.columns)

    # R1: Strip leading and trailing whitespace from every value
    for col in df.columns:
        df[col] = df[col].str.strip()

    # R2: Category in Title case, payment in UPPER case
    df["category"] = df["category"].str.title()
    df["payment"] = df["payment"].str.upper()

    # R3: Clean unit_price ("Rs 1,250" -> 1250)
    df["unit_price"] = (
        df["unit_price"]
        .str.replace("Rs", "", case=False, regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(int)
    )

    # R4: Parse order_date supporting both YYYY-MM-DD and DD-MM-YYYY
    iso_dates = pd.to_datetime(df["order_date"], format="%Y-%m-%d", errors="coerce")
    dmy_dates = pd.to_datetime(df["order_date"], format="%d-%m-%Y", errors="coerce")
    df["order_date"] = iso_dates.fillna(dmy_dates)

    # R5: Convert delivered_late and returned ("Yes"/"No") to 1/0
    df["delivered_late"] = (df["delivered_late"].str.lower() == "yes").astype(int)
    df["returned"] = (df["returned"].str.lower() == "yes").astype(int)

    # R6: Drop duplicate order_id rows, keeping the first occurrence
    df = df.drop_duplicates(subset=["order_id"], keep="first")

    # R7: Keep rows where quantity is a whole number >= 1, convert to int
    qty_num = pd.to_numeric(df["quantity"], errors="coerce")
    valid_qty = qty_num.notna() & (qty_num >= 1) & (qty_num % 1 == 0)
    df = df[valid_qty].copy()
    df["quantity"] = qty_num[valid_qty].astype(int)

    # R8: Add revenue = quantity * unit_price (int), keep original column order + revenue, reset index
    df["revenue"] = (df["quantity"] * df["unit_price"]).astype(int)
    df = df[original_cols + ["revenue"]].reset_index(drop=True)
    return df


def kpis(df):
    """Compute summary KPI dictionary from cleaned orders DataFrame."""
    total_orders = int(len(df))
    unique_customers = int(df["customer_id"].nunique())
    total_revenue = int(df["revenue"].sum())
    aov = round(total_revenue / total_orders, 2) if total_orders > 0 else 0.0

    orders_per_customer = df["customer_id"].value_counts()
    repeat_customers = int((orders_per_customer >= 2).sum())
    repeat_pct = round(repeat_customers * 100.0 / unique_customers, 1) if unique_customers > 0 else 0.0

    late_pct = round(df["delivered_late"].mean() * 100.0, 1) if total_orders > 0 else 0.0
    return_pct = round(df["returned"].mean() * 100.0, 1) if total_orders > 0 else 0.0

    return {
        "orders": total_orders,
        "customers": unique_customers,
        "revenue": total_revenue,
        "aov": aov,
        "repeat_customer_pct": repeat_pct,
        "late_pct": late_pct,
        "return_pct": return_pct,
    }


def late_rate_table(df):
    """Return late-delivery % table by courier (A-Z) across zones and All."""
    zones = ["Tamil Nadu", "Other South", "Rest of India"]
    couriers = sorted(df["courier"].unique())
    rows = []

    for courier in couriers:
        sub = df[df["courier"] == courier]
        row = {}
        for z in zones:
            z_sub = sub[sub["zone"] == z]
            row[z] = round(z_sub["delivered_late"].mean() * 100.0, 1) if len(z_sub) > 0 else 0.0
        row["All"] = round(sub["delivered_late"].mean() * 100.0, 1) if len(sub) > 0 else 0.0
        rows.append(row)

    result = pd.DataFrame(rows, index=couriers)
    result.index.name = "courier"
    return result[zones + ["All"]]


def run_queries(df, sql_path="queries.sql"):
    """Load df into an in-memory SQLite table called orders and run every
    name: query in sql_path."""
    con = sqlite3.connect(":memory:")
    table = df.copy()
    table["order_date"] = table["order_date"].dt.strftime("%Y-%m-%d")
    table.to_sql("orders", con, index=False)
    results, name, lines = {}, None, []
    for line in open(sql_path, encoding="utf-8").read().splitlines() + ["-- name: END"]:
        if line.strip().lower().startswith("-- name:"):
            if name and "".join(lines).strip():
                results[name] = pd.read_sql_query("\n".join(lines), con)
            name, lines = line.split(":", 1)[1].strip(), []
        else:
            lines.append(line)
    con.close()
    return results


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    path = argv[0] if len(argv) > 0 else "data/orders.csv"

    raw = load_raw(path)
    clean = clean_orders(raw)
    metrics = kpis(clean)
    late_tbl = late_rate_table(clean)

    os.makedirs("out", exist_ok=True)

    # Save cleaned CSV with YYYY-MM-DD dates
    clean_export = clean.copy()
    clean_export["order_date"] = clean_export["order_date"].dt.strftime("%Y-%m-%d")
    clean_export.to_csv("out/orders_clean.csv", index=False)

    # Chart 1: Monthly revenue bar chart
    monthly = (
        clean.assign(month=clean["order_date"].dt.strftime("%Y-%m"))
        .groupby("month", as_index=False)["revenue"]
        .sum()
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(monthly["month"], monthly["revenue"], color="#2b5c8f")
    ax.set_title("Nesavu Handlooms - Monthly Revenue (2025)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue (Rs)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    fig.savefig("out/monthly_revenue.png", dpi=150)
    plt.close(fig)

    # Chart 2: Late delivery % by zone and courier (including "All")
    fig, ax = plt.subplots(figsize=(9, 5))
    late_tbl.T.plot(kind="bar", ax=ax, color=["#d95f02", "#1b9e77"])
    ax.set_title("Late Delivery Rate (%) by Zone and Courier (Simpson's Paradox)")
    ax.set_xlabel("Delivery Zone")
    ax.set_ylabel("Late Deliveries (%)")
    ax.set_ylim(0, late_tbl.values.max() * 1.15)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)
    plt.xticks(rotation=0)
    ax.legend(title="Courier")
    plt.tight_layout()
    fig.savefig("out/late_by_courier.png", dpi=150)
    plt.close(fig)

    # Print exact 6 required lines
    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {metrics['orders']}")
    print(f"Revenue: Rs {metrics['revenue']}")
    print(f"Average order value: Rs {metrics['aov']:.2f}")
    print(f"Repeat customers: {metrics['repeat_customer_pct']:.1f}%")
    print(f"Late deliveries: {metrics['late_pct']:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())