import pandas as pd
import pytest
import abtest
import analysis
import forecast
import stats_utils


@pytest.fixture(scope="module")
def orders():
    return analysis.clean_orders(analysis.load_raw("data/orders.csv"))


def test_clean_orders_row_count(orders):
    assert len(orders) == 1196


def test_pct_change_uses_old_value():
    assert stats_utils.pct_change(200, 250) == 25.0


def test_sample_size_per_group():
    assert abtest.sample_size_per_group(0.04, 0.008) == 10317


def test_forecast_split():
    train, test = forecast.time_split(forecast.load_weekly())
    assert (len(train), len(test)) == (88, 16)


# my own tests below

def test_sample_std_divides_by_n_minus_1():
    assert stats_utils.sample_std([2, 4, 4, 4, 5, 5, 7, 9]) == 2.138

def test_proportion_ci_formula():
    assert stats_utils.proportion_ci(48, 1200) == (0.0289, 0.0511)

def test_two_sided_p_positive_negative_zero():
    assert stats_utils.two_sided_p(1.96) == 0.05
    assert stats_utils.two_sided_p(-2.896) == 0.0038
    assert stats_utils.two_sided_p(0) == 1.0

def test_bonferroni_multiplies_and_caps():
    assert stats_utils.bonferroni([0.0001, 0.1343, 0.0384]) == [0.0003, 0.4029, 0.1152]
    assert stats_utils.bonferroni([0.02, 0.5]) == [0.04, 1.0]

def test_mape_skips_zero_actuals():
    assert stats_utils.mape([100, 0, 200], [90, 5, 230]) == 12.5

def test_pct_change_zero_old_raises():
    with pytest.raises(ZeroDivisionError):
        stats_utils.pct_change(0, 100)


def test_clean_orders_does_not_mutate_input(tmp_path):
    csv_file = tmp_path / "mini_orders.csv"
    csv_file.write_text(
        "order_id,order_date,customer_id,state,zone,category,quantity,unit_price,payment,courier,delivered_late,returned\n"
        "NH99001,07-04-2025,C1001,Tamil Nadu,Tamil Nadu, saree ,2,\"Rs 1,250\", cod ,Vel Couriers,Yes,No\n"
        "NH99001,07-04-2025,C1001,Tamil Nadu,Tamil Nadu, saree ,2,\"Rs 1,250\", cod ,Vel Couriers,Yes,No\n"
        "NH99002,2025-04-08,C1002,Kerala,Other South,dhoti,0,500,UPI,SwiftShip,No,No\n",
        encoding="utf-8",
    )
    raw = analysis.load_raw(str(csv_file))
    raw_copy = raw.copy()
    cleaned = analysis.clean_orders(raw)

    assert raw.equals(raw_copy)
    assert len(cleaned) == 1
    assert cleaned.loc[0, "category"] == "Saree"
    assert cleaned.loc[0, "payment"] == "COD"
    assert cleaned.loc[0, "revenue"] == 2500
    assert str(cleaned.loc[0, "order_date"].date()) == "2025-04-07"


def test_kpis_and_late_rate_table(orders):
    metrics = analysis.kpis(orders)
    assert metrics["revenue"] == 2926610
    assert metrics["aov"] == 2447.0
    assert metrics["repeat_customer_pct"] == 65.3

    late_tbl = analysis.late_rate_table(orders)
    assert list(late_tbl.index) == ["SwiftShip", "Vel Couriers"]
    assert late_tbl.loc["SwiftShip", "All"] == 15.9
    assert late_tbl.loc["Vel Couriers", "All"] == 10.8


def test_sql_queries_output(orders):
    res = analysis.run_queries(orders, "queries.sql")
    assert set(res.keys()) == {
        "revenue_by_category",
        "top_customers",
        "monthly_summary",
        "late_by_courier_zone",
    }
    assert len(res["top_customers"]) == 5
    assert res["top_customers"].iloc[0]["customer_id"] == "C1469"


def test_abtest_srm_and_proportion_test():
    assert abtest.srm_check(5000, 5300) == 0.0031
    res = abtest.proportion_test(200, 5000, 250, 5000)
    assert res["z"] == 2.412
    assert res["p_value"] == 0.0159
    assert (res["ci_low"], res["ci_high"]) == (0.0019, 0.0181)


def test_abtest_revenue_and_segments():
    df = abtest.load_experiment("data/experiment.csv")
    rev = abtest.revenue_test(df)
    assert (rev["mean_a"], rev["mean_b"], rev["p_value"]) == (78.45, 81.56, 0.5886)

    seg = abtest.segment_report(df, by="device")
    assert list(seg.index) == ["Android", "Desktop", "iOS"]
    assert seg.loc["iOS", "p_bonferroni"] == 0.1152


def test_forecast_model_and_what_if():
    df = forecast.load_weekly("data/weekly_orders.csv")
    train, test = forecast.time_split(df, test_weeks=16)
    res = forecast.fit_model(train)
    coefs = forecast.coef_table(res)
    assert coefs.loc["festival", "coef"] == 181.825

    full_res = forecast.fit_model(df)
    assert forecast.what_if(full_res, 107, 1, 25, 15) == (721, 680, 761)