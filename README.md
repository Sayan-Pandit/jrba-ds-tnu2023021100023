# Nesavu Handlooms — Data Science Analysis, Experimentation & Forecasting

**Candidate ID:** `TNU2023021100023`

End-to-end data analysis, A/B test evaluation, weekly order forecasting, and statistical unit testing for Nesavu Handlooms' 2025 sales and delivery operations.

## How to Run

1. **Clone the repository and navigate to the project folder:**
   ```bash
   git clone https://github.com/Sayan-Pandit/jrba-ds-tnu2023021100023.git
   cd jrba-ds-tnu2023021100023
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Run the automated test suite:**
   ```bash
   python -m pytest -v
   ```

## Analysis & Modeling Commands

| Command | Task | Description & Key Outputs |
| :--- | :--- | :--- |
| `python analysis.py` | Task 1: Data Cleaning & SQL | Cleans raw 2025 orders (`data/orders.csv`), runs SQLite summary queries, and generates `out/monthly_revenue.png` and `out/late_by_courier.png`. |
| `python abtest.py` | Task 2: A/B Test Evaluation | Evaluates the August 2025 one-page checkout experiment (SRM check, conversion rate z-test, revenue per user test, and Bonferroni-adjusted device segments). |
| `python forecast.py` | Task 3: Weekly Order Forecasting | Trains an OLS regression model chronologically on 88 weeks, evaluates against an 8-week moving average on 16 test weeks, forecasts Pongal 2026 orders, and saves `out/forecast.png`. |