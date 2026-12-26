"""A swaption value depends on the forward discount factors from the valuation
date onwards, not on the date on which the discount curve starts."""

import numpy as np
import pytest

from financepy.market.curves.discount_curve import DiscountCurve
from financepy.models.bachelier import Bachelier
from financepy.models.bdt_tree import BDTTree
from financepy.models.bk_tree import BKTree
from financepy.models.black import Black
from financepy.models.black_shifted import BlackShifted
from financepy.models.hw_tree import HWTree
from financepy.models.sabr import SABR
from financepy.models.sabr_normal import NormalSABR
from financepy.models.sabr_shifted import SABRShifted
from financepy.products.rates.ibor_swaption import IborSwaption
from financepy.utils.calendar import CalendarTypes
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import SwapTypes

PAY, RECEIVE = SwapTypes.PAY, SwapTypes.RECEIVE

# Worked examples: a one year option on a one year swap with one fixed payment.
# All the periods are 365 days, so the times are whole years.
START_DT = Date(1, 1, 2025)
VALUE_DT = Date(1, 1, 2026)
EXERCISE_DT = Date(1, 1, 2027)
MATURITY_DT = Date(1, 1, 2028)
NOTIONAL = 1_000_000.0

# The normal distribution of the library is a polynomial and the root search of
# the Hull-White model is not exact. The errors looked for are far larger.
TOL = 0.1


def yearly_curve(start_dt, *fwd_rates):
    """Curve with one annually compounded forward rate for each year."""
    dts = [start_dt.add_years(i + 1) for i in range(len(fwd_rates))]
    return DiscountCurve(start_dt, dts, np.cumprod(1.0 / (1.0 + np.array(fwd_rates))))


def one_year_swaption(side, strike, settle_dt=VALUE_DT):
    return IborSwaption(
        settle_dt, EXERCISE_DT, MATURITY_DT, side, strike,
        FrequencyTypes.ANNUAL, DayCountTypes.THIRTY_E_360,
        notional=NOTIONAL, calendar_type=CalendarTypes.NONE,
    )


# Flat 3% curve, annuity 1 / 1.03^2 = 0.942596, 2 N(0.1) - 1 = 0.0796557.
#   Black 20%, at the money:      annuity x 0.03 x 0.0796557
#   1% shift:                     annuity x 0.04 x 0.0796557
#   normal volatility 0.6%:       annuity x 0.006 / sqrt(2 pi)
#   Hull-White 1%, reversion 0.1: (2 N(s / 2) - 1) / 1.03 with
#       s = 0.01 (1 - e^-0.1) / 0.1 sqrt((1 - e^-0.2) / 0.2) = 0.00905969
#   lognormal trees, strike 2%, next to no volatility: annuity x 0.01
WORKED_VALUES = [
    (Black(0.2), 0.03, 2252.49),
    (SABR(0.2, 1.0, 0.0, 0.0), 0.03, 2252.49),
    (BlackShifted(0.2, 0.01), 0.03, 3003.32),
    (SABRShifted(0.2, 1.0, 0.0, 0.0, 0.01), 0.03, 3003.32),
    (Bachelier(0.006), 0.03, 2256.25),
    (NormalSABR(0.006, 0.0, 0.0), 0.03, 2256.25),
    (HWTree(0.01, 0.1), 0.03, 3509.01),
    (BKTree(0.01, 0.05), 0.02, 9425.96),
    (BDTTree(0.01), 0.02, 9425.96),
]


def model_name(value):
    return None if isinstance(value, float) else type(value).__name__


@pytest.mark.parametrize("start_dt", [START_DT, VALUE_DT], ids=["earlier", "on_date"])
@pytest.mark.parametrize("model, strike, expected", WORKED_VALUES, ids=model_name)
def test_worked_example_flat_curve(model, strike, expected, start_dt):
    curve = yearly_curve(start_dt, 0.03, 0.03, 0.03, 0.03)
    value = one_year_swaption(PAY, strike).value(VALUE_DT, curve, model)
    assert value == pytest.approx(expected, abs=TOL)


# Next to no volatility, so that each value is the discounted intrinsic value
LOW_VOL_MODELS = [
    Black(0.01),
    SABR(0.01, 1.0, 0.0, 0.0),
    BlackShifted(0.01, 0.01),
    SABRShifted(0.01, 1.0, 0.0, 0.0, 0.01),
    Bachelier(0.0001),
    NormalSABR(0.0001, 0.0, 0.0),
    HWTree(0.0001, 0.001),
    BKTree(0.01, 0.05),
    BDTTree(0.01),
]


@pytest.mark.parametrize("model", LOW_VOL_MODELS, ids=model_name)
def test_worked_example_rising_curve(model):
    """Forward rates of 1%, 3% and 5%, valued after the first year. The swap
    fixes at 5% against a strike of 4%, so the payer is worth
    0.01 / (1.03 x 1.05) and the receiver nothing. A tree that reads the curve
    from its start sees 3% instead of 5% and gives the value to the receiver."""

    curve = yearly_curve(START_DT, 0.01, 0.03, 0.05)
    payer, receiver = (
        one_year_swaption(side, 0.04).value(VALUE_DT, curve, model) for side in (PAY, RECEIVE)
    )
    assert payer == pytest.approx(9246.42, abs=TOL)
    assert receiver == pytest.approx(0.0, abs=TOL)


@pytest.mark.parametrize("start_dt", [START_DT, VALUE_DT], ids=["earlier", "on_date"])
def test_settlement_before_the_valuation_date(start_dt):
    """A swaption bought a year ago is worth what a new one is worth."""
    curve = yearly_curve(start_dt, 0.03, 0.03, 0.03, 0.03)
    value = one_year_swaption(PAY, 0.03, settle_dt=START_DT).value(VALUE_DT, curve, Black(0.2))
    assert value == pytest.approx(2252.49, abs=TOL)


@pytest.mark.parametrize("start_dt", [START_DT, VALUE_DT], ids=["earlier", "on_date"])
def test_settlement_after_the_valuation_date(start_dt):
    """Cash paid 73 days (0.2 years) later: 2,252.49 x 1.03^0.2 = 2,265.85."""
    curve = yearly_curve(start_dt, 0.03, 0.03, 0.03, 0.03)
    settle_dt = VALUE_DT.add_days(73)
    value = one_year_swaption(PAY, 0.03, settle_dt=settle_dt).value(VALUE_DT, curve, Black(0.2))
    assert value == pytest.approx(2265.85, abs=TOL)


MODELS = [
    Black(0.2),
    SABR(0.04, 0.5, -0.2, 0.4),
    BlackShifted(0.2, 0.01),
    SABRShifted(0.04, 0.5, -0.2, 0.4, 0.01),
    Bachelier(0.007),
    NormalSABR(0.007, -0.2, 0.4),
    HWTree(0.01, 0.001),
    BKTree(0.2, 0.05),
    BDTTree(0.2),
]


@pytest.mark.parametrize("model", MODELS, ids=model_name)
def test_payer_less_receiver_is_the_forward_swap(model):
    """(0.05 - strike) / (1.03 x 1.05) on the rising curve."""
    curve = yearly_curve(START_DT, 0.01, 0.03, 0.05)

    for strike in (0.04, 0.055):
        payer, receiver = (
            one_year_swaption(side, strike).value(VALUE_DT, curve, model) for side in (PAY, RECEIVE)
        )
        expected = NOTIONAL * (0.05 - strike) / (1.03 * 1.05)
        assert min(payer, receiver) > 100.0
        assert payer - receiver == pytest.approx(expected, abs=TOL)


# The same forward discount factors in a curve that starts a year earlier. The
# forward rates are flat between the knots, so they agree on every date.
KNOT_DTS = [Date(4, 3, 2024).add_tenor(t) for t in ("6M", "1Y", "2Y", "3Y", "5Y", "10Y")]
KNOT_YEARS = np.array([dt - Date(4, 3, 2024) for dt in KNOT_DTS]) / 365.0
ZERO_RATES = {
    "flat": np.full(6, 0.035),
    "sloped": np.array([0.015, 0.018, 0.025, 0.030, 0.037, 0.045]),
}


@pytest.mark.parametrize("side", [PAY, RECEIVE], ids=["payer", "receiver"])
@pytest.mark.parametrize(
    "curve_dc_type", [DayCountTypes.ACT_365F, DayCountTypes.ACT_360], ids=lambda dc: dc.name
)
@pytest.mark.parametrize("shape", ZERO_RATES)
@pytest.mark.parametrize("model", MODELS, ids=model_name)
def test_value_does_not_depend_on_the_curve_start(model, shape, curve_dc_type, side):
    value_dt = Date(4, 3, 2024)
    dfs = np.exp(-ZERO_RATES[shape] * KNOT_YEARS)
    df_first_year = np.exp(-0.035 * 366 / 365)

    on_date = DiscountCurve(value_dt, KNOT_DTS, dfs, curve_dc_type=curve_dc_type)
    earlier = DiscountCurve(
        Date(4, 3, 2023),
        [value_dt] + KNOT_DTS,
        df_first_year * np.append(1.0, dfs),
        curve_dc_type=curve_dc_type,
    )

    for settle_dt in (value_dt, value_dt.add_weekdays(2)):
        swaption = IborSwaption(
            settle_dt, value_dt.add_tenor("2Y"), value_dt.add_tenor("7Y"), side, 0.04,
            FrequencyTypes.SEMI_ANNUAL, DayCountTypes.THIRTY_E_360,
        )
        expected = swaption.value(value_dt, on_date, model)
        assert expected > 1000.0
        assert swaption.value(value_dt, earlier, model) == pytest.approx(expected, rel=1e-7)
