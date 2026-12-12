import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

FORMULA = "orders ~ week_no + festival + ad_spend_k + discount_pct"
NO_FESTIVAL = "orders ~ week_no + ad_spend_k + discount_pct"


def load_weekly(path="data/weekly_orders.csv"):
    """Load weekly orders CSV with parsed dates and sequential week_no (1..N)."""
    df = pd.read_csv(path, parse_dates=["week_start"])
    df["week_no"] = range(1, len(df) + 1)
    return df


def time_split(df, test_weeks=16):
    """Chronologically split df into train and the last test_weeks rows without shuffling."""
    train = df.iloc[:-test_weeks].copy()
    test = df.iloc[-test_weeks:].copy()
    return train, test


def fit_model(train, formula=FORMULA):
    """Fit an OLS regression model on train using the given patsy formula."""
    return smf.ols(formula, data=train).fit()


def coef_table(results):
    """Return DataFrame with coef, 95% ci_low, ci_high, and p_value rounded to 3 decimals."""
    ci = results.conf_int()
    table = pd.DataFrame(
        {
            "coef": results.params.round(3),
            "ci_low": ci[0].round(3),
            "ci_high": ci[1].round(3),
            "p_value": results.pvalues.round(3),
        }
    )
    return table


def baseline_forecast(train, test):
    """Predict the mean of the last 8 training weeks for every test week."""
    mean_last_8 = float(train["orders"].tail(8).mean())
    return pd.Series(mean_last_8, index=test.index)


def mae(actual, predicted):
    """Mean absolute error rounded to 1 decimal."""
    act = np.asarray(actual, dtype=float)
    pred = np.asarray(predicted, dtype=float)
    return round(float(np.mean(np.abs(act - pred))), 1)


def mape(actual, predicted):
    """Mean absolute percentage error in % rounded to 1 decimal."""
    act = np.asarray(actual, dtype=float)
    pred = np.asarray(predicted, dtype=float)
    mask = act != 0
    return round(float(np.mean(np.abs((act[mask] - pred[mask]) / act[mask])) * 100.0), 1)


# AI-assisted (Gemini), checked by me
def what_if(results, week_no, festival, ad_spend_k, discount_pct):
    """Predict orders and 95% prediction interval (forecast, low, high) rounded to int."""
    row = pd.DataFrame(
        [
            {
                "week_no": week_no,
                "festival": festival,
                "ad_spend_k": ad_spend_k,
                "discount_pct": discount_pct,
            }
        ]
    )
    frame = results.get_prediction(row).summary_frame(alpha=0.05)
    forecast_val = int(round(float(frame["mean"].iloc[0])))
    low_val = int(round(float(frame["obs_ci_lower"].iloc[0])))
    high_val = int(round(float(frame["obs_ci_upper"].iloc[0])))
    return (forecast_val, low_val, high_val)


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    path = argv[0] if len(argv) > 0 else "data/weekly_orders.csv"

    df = load_weekly(path)
    train, test = time_split(df, test_weeks=16)

    model_train = fit_model(train, FORMULA)
    coefs = coef_table(model_train)
    test_pred = model_train.predict(test)
    base_pred = baseline_forecast(train, test)

    model_mae = mae(test["orders"], test_pred)
    model_mape = mape(test["orders"], test_pred)
    base_mae = mae(test["orders"], base_pred)
    base_mape = mape(test["orders"], base_pred)

    no_fest_model = fit_model(train, NO_FESTIVAL)
    no_fest_ad_coef = round(float(no_fest_model.params["ad_spend_k"]), 3)

    full_model = fit_model(df, FORMULA)
    pongal_pred, pongal_low, pongal_high = what_if(
        full_model, week_no=107, festival=1, ad_spend_k=25, discount_pct=15
    )

    os.makedirs("out", exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(df["week_start"], df["orders"], label="Actual Orders", color="#1f77b4", linewidth=1.8)
    ax.plot(
        test["week_start"],
        test_pred,
        label="OLS Model Forecast (Test)",
        color="#2ca02c",
        linestyle="--",
        marker="o",
        markersize=4,
    )
    ax.plot(
        test["week_start"],
        base_pred,
        label="8-Week Mean Baseline (Test)",
        color="#d62728",
        linestyle=":",
        linewidth=2,
    )
    ax.axvline(test["week_start"].iloc[0], color="gray", linestyle="-.", alpha=0.7, label="Train/Test Split")
    ax.set_title("Nesavu Handlooms - Weekly Orders Forecast vs Baseline")
    ax.set_xlabel("Week Start")
    ax.set_ylabel("Orders")
    ax.legend()
    plt.tight_layout()
    fig.savefig("out/forecast.png", dpi=150)
    plt.close(fig)

    print(
        f"Train weeks: {len(train)}, Test weeks: {len(test)} "
        f"(first test week: {test['week_start'].iloc[0].strftime('%Y-%m-%d')})"
    )
    print(f"R-squared (train): {model_train.rsquared:.3f}")
    print("\nCoefficient Table (Train):")
    print(coefs.to_string())
    print(f"\nTest MAE  -> Model: {model_mae:.1f}, Baseline: {base_mae:.1f}")
    print(f"Test MAPE -> Model: {model_mape:.1f}%, Baseline: {base_mape:.1f}%")
    print(f"ad_spend_k coef (NO_FESTIVAL): {no_fest_ad_coef:.3f}")
    print(
        f"Pongal 2026 forecast (week 107): {pongal_pred} orders "
        f"(95% prediction interval: {pongal_low} to {pongal_high})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())