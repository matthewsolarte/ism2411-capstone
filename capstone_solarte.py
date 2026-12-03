"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Matthew Solarte
Date: 12/28/2026

Business Questions:
  1. How does the default rate change as credit scores fall?
  2. Which industries make the bank money, and which lose it?
  3. Do riskier borrowers pay enough extra interest to cover the losses?

AI Disclosure: I used AI to assist with data cleaning, visualization tasks, helping with errors in my code and helping clarify the project.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Data quality issues I found when I first looked at the data:
# - Column names have spaces and capitals
# - application_date has blanks and bad values like TBD, pending, 2025-13-01
# - loan_amount and profit are text with $ and commas
# - profit is negative on 521 rows, all of them Default loans
# - industry has typos, wrong capitals, extra spaces, Resturants, constrction
# - region and credit_score have blank cells
# - 40 duplicate rows
# - employees has 9999 in a few rows, which is not a real number

sns.set_theme(style="whitegrid")

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Remove duplicates
# Reason: a loan entered twice would count its profit or loss twice
df = df.drop_duplicates()

# Parse application_date, coerce bad dates to NaT
# Reason: the date is not used in my questions, so I keep these rows
df["application_date"] = pd.to_datetime(df["application_date"], errors="coerce")

# Fix loan_amount: strip "$" and ",", convert to float
df["loan_amount"] = df["loan_amount"].str.replace("$", "", regex=False)
df["loan_amount"] = df["loan_amount"].str.replace(",", "", regex=False).astype(float)

# Fix profit the same way, the minus sign stays so losses stay negative
df["profit"] = df["profit"].str.replace("$", "", regex=False)
df["profit"] = df["profit"].str.replace(",", "", regex=False).astype(float)

# Keep negative profit rows
# Reason: they are all Default loans, money the bank lost, which is
# exactly what my questions are about
print(df[df["profit"] < 0]["loan_status"].value_counts())

# Remove impossible values that describe() reveals
# Reason: 9999 employees is a placeholder someone typed, not a real business
df = df[df["employees"] != 9999]

# Fix industry typos: case and spaces first, then the misspellings
# that value_counts() shows
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)
print(df["industry"].value_counts())

# Fill missing region with "Unknown"
# Reason: region is not used in my questions, the loans are still valid
df["region"] = df["region"].fillna("Unknown")

# Leave missing credit_score blank
# Reason: credit score is the main variable in Q1 and Q3, filling it with
# the median would make up fake borrowers and change the default rates
print("Missing credit scores:", df["credit_score"].isnull().sum())

print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# 1 if the loan defaulted, 0 if not, so the average is the default rate
df["is_default"] = (df["loan_status"] == "Default").astype(int)

# Put credit scores into 5 groups, from riskiest to safest
df["credit_band"] = pd.cut(
    df["credit_score"],
    bins=[0, 599, 649, 699, 749, 850],
    labels=["Under 600", "600-649", "650-699", "700-749", "750+"],
)

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nLoans by status:")
print(df["loan_status"].value_counts())
print("\nTotal profit:", df["profit"].sum())
print("Overall default rate (%):", df["is_default"].mean() * 100)

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Q1: How does the default rate change as credit scores fall?
default_rate = df.groupby("credit_band")["is_default"].mean() * 100
print("\nDefault rate by credit band (%):")
print(default_rate)

plt.figure(figsize=(8, 5))
plt.bar(default_rate.index.astype(str), default_rate, color="steelblue")
plt.title("Default Rate by Credit Score Band")
plt.xlabel("Owner Credit Score Band")
plt.ylabel("Default Rate (% of loans)")
plt.tight_layout()
plt.savefig("charts/q1_default_rate_by_credit.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: owners under 600 default 27.3% of the time vs 3.3% for 750+,
# about 8 times as often. Risk goes up at every step down in credit score.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Q2: Which industries make the bank money, and which lose it?
industry_profit = df.groupby("industry")["profit"].sum().sort_values()
industry_default = df.groupby("industry")["is_default"].mean() * 100
print("\nTotal profit by industry:")
print(industry_profit)
print("\nDefault rate by industry (%):")
print(industry_default.sort_values())

plt.figure(figsize=(9, 5))
plt.barh(industry_profit.index, industry_profit / 1000000, color="steelblue")
plt.title("Net Profit by Industry")
plt.xlabel("Net Profit to Date ($ millions)")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig("charts/q2_profit_by_industry.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Restaurants lost the bank about $4.6M with a 19.8% default rate,
# which wipes out 87% of the $5.3M the four profitable industries earned.
# Technology made the most, about $2.0M.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Q3: Do riskier borrowers pay enough extra interest to cover the losses?
# Compare the average interest rate each band pays with the return
# the bank actually kept after defaults (profit divided by amount lent)
avg_rate = df.groupby("credit_band")["interest_rate"].mean()
band_profit = df.groupby("credit_band")["profit"].sum()
band_lent = df.groupby("credit_band")["loan_amount"].sum()
actual_return = band_profit / band_lent * 100

rate_vs_return = pd.DataFrame({
    "Average interest rate": avg_rate,
    "Actual return after defaults": actual_return,
})
print("\nInterest rate vs actual return by credit band (%):")
print(rate_vs_return)

rate_vs_return.plot(kind="bar", figsize=(9, 5), color=["steelblue", "darkorange"])
plt.title("Interest Rate Charged vs Actual Return by Credit Band")
plt.xlabel("Owner Credit Score Band")
plt.ylabel("Percent of Amount Lent (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/q3_rate_vs_return.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: no. Owners under 600 pay 14.4% interest but the bank lost 5.4%
# on them. Every band under 700 loses money, only 700+ is profitable.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
