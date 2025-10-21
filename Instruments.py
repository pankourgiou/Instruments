import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)

# -----------------------
# Setup
# -----------------------
dates = pd.date_range("2020-01-01", "2025-12-31", freq="MS")
countries = ["USA", "Japan", "UK", "Germany", "China", "Brazil", "Australia", "South Korea", "Canada", "Sweden"]
country_market = {
    "USA": 1.0, "Japan": 0.4, "UK": 0.25, "Germany": 0.22, "China": 0.7,
    "Brazil": 0.12, "Australia": 0.1, "South Korea": 0.18, "Canada": 0.14, "Sweden": 0.04
}

# -----------------------
# Instruments and Brands
# -----------------------
instruments = {
    "Electric Guitar": {
        "brands": ["Fender", "Gibson", "Ibanez", "PRS", "Yamaha", "ESP", "Ernie Ball Music Man", "Gretsch", "Jackson", "Squier"],
        "asp": [1200, 2200, 900, 2100, 700, 1400, 2000, 1500, 850, 250],
        "shares": [0.20, 0.15, 0.13, 0.10, 0.10, 0.08, 0.07, 0.06, 0.06, 0.05],
        "base_units": 14000
    },
    "Drums": {
        "brands": ["Pearl", "Tama", "DW", "Ludwig", "Gretsch (Drums)", "Mapex", "Yamaha (Drums)", "SJC", "Canopus", "Sonor"],
        "asp": [1200, 900, 2500, 1500, 1600, 800, 1300, 1100, 2000, 1400],
        "shares": [0.20, 0.15, 0.12, 0.10, 0.08, 0.10, 0.12, 0.05, 0.04, 0.04],
        "base_units": 6000
    },
    "Electric Bass": {
        "brands": ["Fender (Bass)", "Music Man", "Ibanez (Bass)", "Yamaha (Bass)", "Spector", "Warwick", "G&L", "Jackson (Bass)", "ESP (Bass)", "Squier (Bass)"],
        "asp": [1400, 2000, 1000, 900, 1500, 1700, 1600, 900, 1300, 300],
        "shares": [0.30, 0.12, 0.15, 0.10, 0.06, 0.05, 0.06, 0.06, 0.05, 0.05],
        "base_units": 3000
    },
    "Keyboards": {
        "brands": ["Yamaha (Keys)", "Korg", "Roland", "Kawai", "Nord", "Casio", "Alesis", "Kurzweil", "Dexibell", "Arturia"],
        "asp": [1300, 1100, 1400, 1200, 2200, 350, 400, 2000, 1800, 900],
        "shares": [0.25, 0.18, 0.20, 0.10, 0.08, 0.06, 0.05, 0.03, 0.03, 0.02],
        "base_units": 8000
    }
}

# -----------------------
# Generate synthetic data
# -----------------------
rows = []
for dt in dates:
    year, month = dt.year, dt.month
    for instrument, meta in instruments.items():
        base = meta["base_units"]
        brands = meta["brands"]
        asp_list = meta["asp"]
        shares = np.array(meta["shares"])

        # Yearly trend: +1.5% per year
        trend = 1 + 0.015 * (year - 2020)

        # Seasonality (holiday & summer bump)
        if month in [11, 12]:
            season = 1.15
        elif month in [6, 7]:
            season = 1.08
        elif month in [1, 2]:
            season = 0.95
        else:
            season = 1.00

        global_units = int(base * trend * season * (1 + np.random.normal(0, 0.06)))

        # Country split
        c_weights = np.array([country_market[c] for c in countries])
        c_weights /= c_weights.sum()
        country_units = np.random.multinomial(global_units, c_weights)

        # Brand split inside each country
        for ci, country in enumerate(countries):
            local_units = country_units[ci]
            modifier = np.ones_like(shares)

            # Local preferences
            if country == "USA":
                for i, b in enumerate(brands):
                    if "Fender" in b or "Gibson" in b:
                        modifier[i] *= 1.2
            if country == "Japan":
                for i, b in enumerate(brands):
                    if "Ibanez" in b or "Yamaha" in b:
                        modifier[i] *= 1.3
            if country == "China":
                for i, b in enumerate(brands):
                    if "Yamaha" in b:
                        modifier[i] *= 1.3

            local_share = shares * modifier
            local_share /= local_share.sum()
            brand_units = np.random.multinomial(local_units, local_share)

            for bi, brand in enumerate(brands):
                units = brand_units[bi]
                asp = asp_list[bi]

                # Random month-to-month variation
                volatility = max(0.7, np.random.normal(1.0, 0.15))
                units = int(units * volatility)

                # Occasional launch bump
                if month in [3, 9] and np.random.rand() < 0.1:
                    units = int(units * 1.1)

                revenue = units * asp

                rows.append({
                    "date": dt,
                    "year": year,
                    "month": month,
                    "country": country,
                    "instrument": instrument,
                    "brand": brand,
                    "units": units,
                    "avg_price_usd": asp,
                    "revenue_usd": revenue
                })

df = pd.DataFrame(rows)

# -----------------------
# Save data
# -----------------------
df.to_csv("instrument_sales_2020-2025_synthetic.csv", index=False)
print("✅ Data saved as instrument_sales_2020-2025_synthetic.csv")

# -----------------------
# Statistics
# -----------------------
yearly = df.groupby(["year", "instrument"]).agg(
    total_units=("units", "sum"),
    total_revenue=("revenue_usd", "sum")
).reset_index()

brand_totals = df.groupby(["instrument", "brand"]).agg(
    total_units=("units", "sum"),
    total_revenue=("revenue_usd", "sum")
).reset_index()

country_totals = df.groupby(["country", "instrument"]).agg(
    total_revenue=("revenue_usd", "sum")
).reset_index()

print("\nYearly summary:")
print(yearly.head())
print("\nTop brands per instrument:")
print(brand_totals.sort_values("total_revenue", ascending=False).groupby("instrument").head(3))

# -----------------------
# 1. Yearly revenue by instrument
# -----------------------
pivot_rev = yearly.pivot(index="year", columns="instrument", values="total_revenue")
pivot_rev.plot(kind="bar", stacked=True, figsize=(10,6))
plt.title("Yearly Revenue by Instrument (2020–2025)")
plt.ylabel("Revenue (USD)")
plt.tight_layout()
plt.show()

# -----------------------
# 2. Yearly unit sales by instrument
# -----------------------
for instr in instruments.keys():
    data = yearly[yearly["instrument"] == instr]
    plt.plot(data["year"], data["total_units"], marker="o", label=instr)
plt.title("Yearly Unit Sales by Instrument (2020–2025)")
plt.ylabel("Units Sold")
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------
# 3. Top 5 brands by total revenue per instrument
# -----------------------
for instr in instruments.keys():
    subset = brand_totals[brand_totals["instrument"] == instr].sort_values("total_revenue", ascending=False).head(5)
    plt.figure(figsize=(8,4))
    plt.bar(subset["brand"], subset["total_revenue"])
    plt.title(f"Top 5 Brands by Revenue — {instr}")
    plt.ylabel("Revenue (USD)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()

# -----------------------
# 4. Total revenue by country and instrument (heatmap-like)
# -----------------------
pivot_country = country_totals.pivot(index="country", columns="instrument", values="total_revenue").fillna(0)
pivot_country.plot(kind="bar", figsize=(12,6))
plt.title("Total Revenue by Country and Instrument (2020–2025)")
plt.ylabel("Revenue (USD)")
plt.tight_layout()
plt.show()

# -----------------------
# 5. Monthly trends (line plot per instrument)
# -----------------------
monthly = df.groupby(["date", "instrument"]).agg(units=("units", "sum")).reset_index()
plt.figure(figsize=(12,6))
for instr in instruments.keys():
    sub = monthly[monthly["instrument"] == instr]
    plt.plot(sub["date"], sub["units"], label=instr)
plt.title("Monthly Global Unit Sales Trend (2020–2025)")
plt.xlabel("Date")
plt.ylabel("Units Sold")
plt.legend()
plt.tight_layout()
plt.show()
