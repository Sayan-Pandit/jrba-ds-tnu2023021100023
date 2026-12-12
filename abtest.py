import math
from statistics import NormalDist
import sys
import pandas as pd
from scipy import stats


def load_experiment(path="data/experiment.csv"):
    """Load the checkout A/B experiment dataset."""
    return pd.read_csv(path)


def sample_size_per_group(p_base, mde, alpha=0.05, power=0.80):
    """Calculate required sample size per group using pooled/unpooled normal approximation."""
    p1 = p_base
    p2 = p_base + mde
    p_bar = (p1 + p2) / 2.0
    z_a = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    z_b = NormalDist().inv_cdf(power)
    numerator = (
        z_a * math.sqrt(2.0 * p_bar * (1.0 - p_bar))
        + z_b * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    )
    n = (numerator / mde) ** 2
    return math.ceil(n)


def srm_check(n_a, n_b):
    """Run Sample Ratio Mismatch chi-square check against a 50/50 split."""
    _, p_value = stats.chisquare([n_a, n_b])
    return round(float(p_value), 4)


# AI-assisted (Gemini), checked by me
def proportion_test(conv_a, n_a, conv_b, n_b):
    """Two-proportion z-test (B vs A) with pooled z and unpooled 95% confidence interval."""
    rate_a = conv_a / n_a
    rate_b = conv_b / n_b
    diff = rate_b - rate_a

    p_pool = (conv_a + conv_b) / (n_a + n_b)
    se_pool = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_a + 1.0 / n_b))
    z = diff / se_pool if se_pool > 0 else 0.0
    p_value = 2.0 * (1.0 - NormalDist().cdf(abs(z)))

    se_unpooled = math.sqrt(
        (rate_a * (1.0 - rate_a) / n_a) + (rate_b * (1.0 - rate_b) / n_b)
    )
    ci_low = diff - 1.96 * se_unpooled
    ci_high = diff + 1.96 * se_unpooled

    return {
        "rate_a": round(rate_a, 4),
        "rate_b": round(rate_b, 4),
        "diff": round(diff, 4),
        "z": round(z, 3),
        "p_value": round(p_value, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
    }


def test_groups(df):
    """Count users and conversions for groups A and B and run proportion_test."""
    grp_a = df[df["group"] == "A"]
    grp_b = df[df["group"] == "B"]
    return proportion_test(
        int(grp_a["converted"].sum()),
        int(len(grp_a)),
        int(grp_b["converted"].sum()),
        int(len(grp_b)),
    )


def revenue_test(df):
    """Compare revenue per user (including zeros) between B and A using Welch's t-test."""
    rev_a = df[df["group"] == "A"]["revenue"]
    rev_b = df[df["group"] == "B"]["revenue"]
    t_stat, p_val = stats.ttest_ind(rev_b, rev_a, equal_var=False)
    return {
        "mean_a": round(float(rev_a.mean()), 2),
        "mean_b": round(float(rev_b.mean()), 2),
        "t": round(float(t_stat), 3),
        "p_value": round(float(p_val), 4),
    }


def segment_report(df, by="device"):
    """Compute segment-level conversion rates, lifts, and Bonferroni-adjusted p-values."""
    segments = sorted(df[by].unique())
    k = len(segments)
    rows = []

    for seg in segments:
        sub = df[df[by] == seg]
        grp_a = sub[sub["group"] == "A"]
        grp_b = sub[sub["group"] == "B"]

        n_a = int(len(grp_a))
        n_b = int(len(grp_b))
        conv_a = int(grp_a["converted"].sum())
        conv_b = int(grp_b["converted"].sum())

        res = proportion_test(conv_a, n_a, conv_b, n_b)
        raw_rate_a = conv_a / n_a
        raw_rate_b = conv_b / n_b
        raw_diff = raw_rate_b - raw_rate_a
        p_bonf = min(1.0, res["p_value"] * k)

        rows.append(
            {
                "users_a": n_a,
                "users_b": n_b,
                "rate_a_pct": round(raw_rate_a * 100.0, 2),
                "rate_b_pct": round(raw_rate_b * 100.0, 2),
                "diff_pts": round(raw_diff * 100.0, 2),
                "p_value": res["p_value"],
                "p_bonferroni": round(p_bonf, 4),
            }
        )

    table = pd.DataFrame(rows, index=segments)
    table.index.name = by
    return table


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    path = argv[0] if len(argv) > 0 else "data/experiment.csv"

    df = load_experiment(path)
    n_a = int((df["group"] == "A").sum())
    n_b = int((df["group"] == "B").sum())
    srm_p = srm_check(n_a, n_b)
    needed = sample_size_per_group(0.04, 0.008)
    prop = test_groups(df)
    rev = revenue_test(df)
    seg_table = segment_report(df, by="device")

    print(f"Users: A {n_a}, B {n_b} (SRM p-value {srm_p:.4f})")
    print(f"Needed per group for a 0.8-point lift from 4%: {needed}")
    print(
        f"Conversion: A {prop['rate_a'] * 100:.2f}%, B {prop['rate_b'] * 100:.2f}%, "
        f"lift {prop['diff'] * 100:+.2f} points "
        f"(95% CI {prop['ci_low'] * 100:+.2f} to {prop['ci_high'] * 100:+.2f})"
    )
    print(f"z = {prop['z']:.3f}, p-value = {prop['p_value']:.4f}")
    print(
        f"Revenue per user: A Rs {rev['mean_a']:.2f}, B Rs {rev['mean_b']:.2f} "
        f"(Welch p-value {rev['p_value']:.4f})"
    )
    print(seg_table.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())