from math import exp, expm1

import pandas as pd
import pytest
from os.path import dirname, join


from financepy.utils.date import Date
from financepy.utils.global_types import SwapTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.day_count import DayCountTypes
from financepy.utils.calendar import CalendarTypes
from financepy.market.curves.interpolator import InterpTypes
from financepy.products.rates.ibor_swap import IborSwap
from financepy.products.rates.ibor_fra import IborFRA
from financepy.products.rates.ibor_deposit import IborDeposit
from financepy.market.curves.ibor_single_curve import IborSingleCurve

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.rates.ibor_benchmarks_report import (
    benchmarks_report,
    ibor_benchmarks_report,
    dataframe_to_benchmarks,
)

########################################################################################


def test_ibor_benchmarks_report():

    value_dt = Date(6, 10, 2001)
    cal = CalendarTypes.LONDON
    interp_type = InterpTypes.FLAT_FWD_RATES

    depo_dcc_type = DayCountTypes.ACT_360
    depos = []
    spot_days = 2
    settle_dt = value_dt.add_weekdays(spot_days)
    depo = IborDeposit(settle_dt, "3M", 4.2 / 100.0, depo_dcc_type, calendar_type=cal)
    depos.append(depo)

    fra_dcc_type = DayCountTypes.ACT_360
    fras = []
    fra = IborFRA(
        settle_dt.add_tenor("3M"),
        "3M",
        4.20 / 100.0,
        fra_dcc_type,
        calendar_type=cal,
    )
    fras.append(fra)

    swaps = []
    swap_type = SwapTypes.PAY
    fixed_dcc_type = DayCountTypes.THIRTY_E_360_ISDA
    fixed_freq_type = FrequencyTypes.SEMI_ANNUAL

    swap = IborSwap(
        settle_dt,
        "1Y",
        swap_type,
        4.20 / 100.0,
        fixed_freq_type,
        fixed_dcc_type,
        calendar_type=cal,
    )
    swaps.append(swap)
    swap = IborSwap(
        settle_dt,
        "2Y",
        swap_type,
        4.30 / 100.0,
        fixed_freq_type,
        fixed_dcc_type,
        calendar_type=cal,
    )
    swaps.append(swap)
    swap = IborSwap(
        settle_dt,
        "3Y",
        swap_type,
        4.70 / 100.0,
        fixed_freq_type,
        fixed_dcc_type,
        calendar_type=cal,
    )
    swaps.append(swap)
    swap = IborSwap(
        settle_dt,
        "5Y",
        swap_type,
        5.40 / 100.0,
        fixed_freq_type,
        fixed_dcc_type,
        calendar_type=cal,
    )
    swaps.append(swap)
    swap = IborSwap(
        settle_dt,
        "7Y",
        swap_type,
        5.70 / 100.0,
        fixed_freq_type,
        fixed_dcc_type,
        calendar_type=cal,
    )
    swaps.append(swap)
    swap = IborSwap(
        settle_dt,
        "10Y",
        swap_type,
        6.00 / 100.0,
        fixed_freq_type,
        fixed_dcc_type,
        calendar_type=cal,
    )
    swaps.append(swap)
    swap = IborSwap(
        settle_dt,
        "12Y",
        swap_type,
        6.10 / 100.0,
        fixed_freq_type,
        fixed_dcc_type,
        calendar_type=cal,
    )
    swaps.append(swap)
    swap = IborSwap(
        settle_dt,
        "15Y",
        swap_type,
        5.90 / 100.0,
        fixed_freq_type,
        fixed_dcc_type,
        calendar_type=cal,
    )
    swaps.append(swap)
    swap = IborSwap(
        settle_dt,
        "20Y",
        swap_type,
        5.60 / 100.0,
        fixed_freq_type,
        fixed_dcc_type,
        calendar_type=cal,
    )
    swaps.append(swap)
    swap = IborSwap(
        settle_dt,
        "25Y",
        swap_type,
        5.55 / 100.0,
        fixed_freq_type,
        fixed_dcc_type,
        calendar_type=cal,
    )
    swaps.append(swap)

    # Create but do not build the initial curve
    do_build = True
    curve = IborSingleCurve(
        value_dt,
        depos,
        fras,
        swaps,
        interp_type,
        check_refit_flag=False,
        do_build=do_build,
    )

    benchmarks_report = ibor_benchmarks_report(curve)

    # print(benchmarks_report)

    # Confirm that there are no NaNs. In particular this means that different types of benchmarks
    # return exactly the same keys, just like we want it, with a couple of exceptions
    assert (benchmarks_report.drop(columns=["fixed_freq_type", "fixed_leg_type"]).isnull().values.any()) == False


########################################################################################


def test_dataframe_to_benchmarks():

    path = dirname(__file__)
    filename = "ibor_benchmarks_example.csv"
    full_filename_path = join(path, "data", filename)

    asof = Date(6, 10, 2001)

    df = pd.read_csv(full_filename_path, index_col=0)
    # df['start_dt'] = pd.to_datetime(df['start_dt'], errors='ignore')  # allow tenors
    # df['maturity_dt'] = pd.to_datetime(df['maturity_dt'], errors='ignore')  # allow tenors

    df["start_dt"] = pd.to_datetime(df["start_dt"], format="%d-%b-%y")  # allow tenors
    df["maturity_dt"] = pd.to_datetime(df["maturity_dt"], format="%d-%b-%y")  # allow tenors

    benchmarks = dataframe_to_benchmarks(df, asof_date=asof, calendar_type=CalendarTypes.LONDON)

    assert len(benchmarks["IborDeposit"]) == 2
    assert len(benchmarks["IborFRA"]) == 1
    assert len(benchmarks["IborSwap"]) == 10


########################################################################################


def test_benchmarks_report_round_trip():

    value_dt = Date(6, 1, 2025)
    curve = FlatDiscountCurve(value_dt, 0.03)

    benchmarks = [
        IborDeposit(value_dt, "3M", 0.04, DayCountTypes.ACT_365F),
        IborFRA(value_dt.add_tenor("3M"), "3M", 0.04, DayCountTypes.ACT_360),
        IborSwap(
            value_dt,
            "2Y",
            SwapTypes.PAY,
            0.04,
            FrequencyTypes.SEMI_ANNUAL,
            DayCountTypes.THIRTY_E_360_ISDA,
        ),
    ]

    report = benchmarks_report(benchmarks, value_dt, curve)
    rebuilt = dataframe_to_benchmarks(report, value_dt, CalendarTypes.WEEKEND)
    rebuilt = rebuilt["IborDeposit"] + rebuilt["IborFRA"] + rebuilt["IborSwap"]

    assert rebuilt[0].accrual_dc_type == DayCountTypes.ACT_365F
    assert rebuilt[1].accrual_dc_type == DayCountTypes.ACT_360
    assert rebuilt[2].fixed_leg.accrual_dc_type == DayCountTypes.THIRTY_E_360_ISDA

    rebuilt_report = benchmarks_report(rebuilt, value_dt, curve)
    assert rebuilt_report["value"].tolist() == report["value"].tolist()


########################################################################################

if __name__ == "__main__":
    test_ibor_benchmarks_report()
    test_dataframe_to_benchmarks()
    test_benchmarks_report_round_trip()


########################################################################################


def test_benchmark_values_match_signed_present_values():
    """At zero rates a lender and a fixed receiver each earn one coupon."""
    start = Date(2, 1, 2025)
    end = Date(2, 1, 2026)
    curve = FlatDiscountCurve(start, 0.0)
    dc = DayCountTypes.THIRTY_E_360
    face = 1_000_000.0
    deposit = IborDeposit(start, end, 0.04, dc, face)
    receiver = IborFRA(start, end, 0.04, dc, face, pay_fixed_rate=False)
    swap = IborSwap(start, end, SwapTypes.RECEIVE, 0.04, FrequencyTypes.ANNUAL, dc, face)

    report = benchmarks_report([deposit, receiver, swap], start, curve)
    assert report["value"].tolist() == pytest.approx([40_000.0] * 3, abs=1e-8)
    assert report["unit_value"].tolist() == pytest.approx([0.04] * 3, abs=1e-12)

    # A curve fitted to the deposit discounts its repayment to the initial outlay.
    fitted = IborSingleCurve(start, [deposit], [], [])
    par = ibor_benchmarks_report(fitted).iloc[0]
    assert par["value"] == pytest.approx(0.0, abs=1e-8)
    assert par["unit_value"] == pytest.approx(0.0, abs=1e-12)


########################################################################################


def test_forward_benchmark_report_with_distinct_curves():
    """Use the index for the forward rate and the discount curve for cash flows."""
    anchor = Date(2, 1, 2025)
    value_dt = Date(2, 4, 2025)
    start = Date(2, 7, 2025)
    end = Date(2, 1, 2026)
    discount = FlatDiscountCurve(anchor, 0.05)
    index = FlatDiscountCurve(anchor, 0.01)
    dc = DayCountTypes.THIRTY_E_360
    face = 1_000_000.0
    deposit = IborDeposit(start, end, 0.04, dc, face)
    payer = IborFRA(start, end, 0.04, dc, face, pay_fixed_rate=True)
    receiver = IborFRA(start, end, 0.04, dc, face, pay_fixed_rate=False)
    report = benchmarks_report([deposit, payer, receiver], value_dt, discount, index)

    # The six-month accrual is 0.5. The flat curves use actual days over 365.
    df_start = exp(-0.05 * 181 / 365)
    df_end = exp(-0.05)
    df_value = exp(-0.05 * 90 / 365)
    forward = expm1(0.01 * 184 / 365) / 0.5
    deposit_unit = (1.02 * df_end - df_start) / df_value
    assert deposit.value(value_dt, discount) == pytest.approx(face * deposit_unit, abs=1e-7)
    payer_unit = 0.5 * (forward - 0.04) * df_end / df_value
    units = [deposit_unit, payer_unit, -payer_unit]
    assert report["unit_value"].tolist() == pytest.approx(units, abs=1e-12)
    assert report["value"].tolist() == pytest.approx([face * x for x in units], abs=1e-7)
    assert report["market_rate"].tolist() == pytest.approx(
        [(df_start / df_end - 1) / 0.5, forward, forward], abs=1e-12
    )
    assert report["spot_pvbp"].tolist() == pytest.approx([0.5 * df_end] * 3, abs=1e-12)
    assert report["fwd_pvbp"].tolist() == pytest.approx([0.5 * df_end / df_start] * 3, abs=1e-12)

    # The initial outlay is still due on the start date.
    start_unit = 1.02 * df_end / df_start - 1.0
    assert deposit.value(start, discount) == pytest.approx(face * start_unit, abs=1e-7)

    # After settlement, discount only the repayment to 2 October (day 273).
    seasoned_dt = Date(2, 10, 2025)
    seasoned_unit = 1.02 * exp(-0.05 * (365 - 273) / 365)
    seasoned = deposit.valuation_details(seasoned_dt, discount)
    assert seasoned["value"] == pytest.approx(face * seasoned_unit, abs=1e-7)
    assert seasoned["unit_value"] == pytest.approx(seasoned_unit, abs=1e-12)

    # On maturity the full repayment is due today, with no discounting.
    assert deposit.value(end, discount) == pytest.approx(1_020_000.0, abs=1e-7)
    maturity = benchmarks_report([deposit], end, discount).iloc[0]
    assert maturity["value"] == pytest.approx(1_020_000.0, abs=1e-7)
    assert maturity["unit_value"] == pytest.approx(1.02, abs=1e-12)

    # A zero-sized FRA still has a signed value per unit of notional.
    zero = IborFRA(start, end, 0.04, dc, 0.0, pay_fixed_rate=False)
    details = zero.valuation_details(value_dt, discount, index)
    assert details["value"] == 0.0
    assert details["unit_value"] == pytest.approx(-payer_unit, abs=1e-12)
