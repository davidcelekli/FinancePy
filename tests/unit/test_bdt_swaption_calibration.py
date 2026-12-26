"""Calibration of the Black-Derman-Toy volatility to European swaptions."""

import numpy as np
import pytest
from scipy.optimize import brentq

from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.volatility.rates_model_calibration import RatesModelCalibration
from financepy.models.bdt_tree import BDTTree
from financepy.models.black import Black
from financepy.products.rates.ibor_swaption import IborSwaption
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import SwapTypes

# The next three anniversaries are business days and exactly 365 days apart
VALUE_DT = Date(2, 2, 2021)
CURVE = FlatDiscountCurve(VALUE_DT, 0.03)
STEEP_CURVE = DiscountCurve(
    VALUE_DT,
    [VALUE_DT.add_years(n) for n in (1, 2, 3, 4)],
    np.exp(-np.array([0.020, 0.028, 0.033, 0.036]) * np.array([1.0, 2.0, 3.0, 4.0])),
)
PAY, RECEIVE = SwapTypes.PAY, SwapTypes.RECEIVE
STEPS = {"num_time_steps": 40}


def swaption(expiry, maturity, leg=PAY, strike=0.03):
    """Option on expiry into the swap that ends maturity years from today."""
    return IborSwaption(
        VALUE_DT,
        VALUE_DT.add_years(expiry),
        VALUE_DT.add_years(maturity),
        leg,
        strike,
        FrequencyTypes.ANNUAL,
        DayCountTypes.ACT_365F,
    )


def calibrate(instruments, quotes, curve=CURVE, **kwargs):
    return RatesModelCalibration(VALUE_DT, curve, instruments, quotes, BDTTree, **kwargs)


def reference_price(sigma, curve, expiry, maturity, leg, strike, num_steps, shift=0.0):
    """European swaption on a BDT tree, written independently of BDTTree.

    The shifted rate at step m is low * exp(2 sigma sqrt(dt) j), j = 0..m, with
    both branches equally likely and low solved to reprice the curve. The
    payoff at expiry is weighted with the state prices, for one million."""
    dt = maturity / num_steps
    expiry_step = round(expiry / dt)
    coupon_steps = [round(year / dt) for year in range(expiry + 1, maturity + 1)]
    dfs = curve.df_t(dt * np.arange(num_steps + 1))

    states, discounts = [np.array([1.0])], []
    for m in range(num_steps):
        spacing = np.exp(2.0 * sigma * np.sqrt(dt) * np.arange(m + 1))

        def one_step(log_low):
            return np.exp(-(np.exp(log_low) * spacing - shift) * dt)

        log_low = brentq(lambda x: states[m] @ one_step(x) - dfs[m + 1], -60.0, 5.0)
        discounts.append(one_step(log_low))
        half = 0.5 * states[m] * discounts[m]
        states.append(np.append(half, 0.0) + np.append(0.0, half))

    bond = np.ones(num_steps + 1)
    for m in range(num_steps, expiry_step, -1):
        bond = bond + strike * (m in coupon_steps)
        bond = 0.5 * (bond[1:] + bond[:-1]) * discounts[m - 1]

    payoff = 1.0 - bond if leg == PAY else bond - 1.0
    return 1e6 * states[expiry_step] @ np.maximum(payoff, 0.0)


def test_worked_example_one_swaption():
    # One year into one year at the money, flat 3% annual, Black volatility
    # 20%: 0.942596 * 0.03 * (2 N(0.1) - 1) * 1,000,000 = 2,252.49
    curve = FlatDiscountCurve(VALUE_DT, 0.03, FrequencyTypes.ANNUAL)
    option = swaption(1, 2)
    quote = option.value(VALUE_DT, curve, Black(0.20))
    assert quote == pytest.approx(2252.49, abs=0.02)

    fit = calibrate([option], [quote], curve)
    assert fit.model_prices[0] == pytest.approx(quote, rel=1e-8)
    assert reference_price(fit.params["sigma"], curve, 1, 2, PAY, 0.03, 100) == pytest.approx(quote, abs=0.01)

    # sigma is the volatility of the continuous short rate R = log(1.03). The
    # swap rate exp(R) - 1 is R exp(R) / (exp(R) - 1) = 1.0149 times as volatile.
    assert fit.params["sigma"] * np.log(1.03) * 1.03 / 0.03 == pytest.approx(0.20, rel=5e-3)


@pytest.mark.parametrize("leg", [PAY, RECEIVE])
@pytest.mark.parametrize("expiry,maturity,sigma", [
    *[(e, m, s) for e, m in [(1, 2), (1, 6), (5, 10), (10, 20)] for s in (0.02, 0.10, 0.35, 0.80)],
    (1, 2, 1.50),
])
def test_one_swaption_gives_its_volatility_back(expiry, maturity, sigma, leg):
    option = swaption(expiry, maturity, leg)
    quote = option.value(VALUE_DT, CURVE, BDTTree(sigma, **STEPS))
    fit = calibrate([option], [quote], model_kwargs=STEPS)
    assert fit.params["sigma"] == pytest.approx(sigma, rel=1e-6)


@pytest.mark.parametrize("rate,shift,strike", [
    (0.03, 0.0, 0.03),
    (0.03, 0.02, 0.035),
    (-0.005, 0.03, -0.005),
])
def test_several_swaptions_with_and_without_shift(rate, shift, strike):
    curve = FlatDiscountCurve(VALUE_DT, rate)
    options = [swaption(e, m, leg, strike) for e, m in [(1, 3), (2, 7), (5, 10)] for leg in (PAY, RECEIVE)]
    kwargs = {"num_time_steps": 40, "shift": shift}
    quotes = [option.value(VALUE_DT, curve, BDTTree(0.22, **kwargs)) for option in options]

    for extra in ({}, {"initial_params": {"sigma": 0.6}, "weights": np.ones(6)}):
        fit = calibrate(options, quotes, curve, model_kwargs=kwargs, **extra)
        assert isinstance(fit.model, BDTTree)
        assert (fit.model.num_time_steps, fit.model.shift) == (40, shift)
        assert fit.params == {"sigma": fit.model.sigma}
        assert fit.model.sigma == pytest.approx(0.22, rel=1e-7)
        assert fit.check_calibration(verbose=False) < 1e-7


@pytest.mark.parametrize("leg", [PAY, RECEIVE])
@pytest.mark.parametrize("expiry,maturity", [(1, 2), (1, 3), (2, 3)])
@pytest.mark.parametrize("curve,shift,strike", [
    (STEEP_CURVE, 0.0, 0.03),
    (STEEP_CURVE, 0.02, 0.045),
    (FlatDiscountCurve(VALUE_DT, -0.005), 0.03, -0.005),
    (FlatDiscountCurve(VALUE_DT, -0.005), 0.03, 0.002),
])
def test_tree_price_agrees_with_independent_tree(curve, shift, strike, expiry, maturity, leg):
    price = swaption(expiry, maturity, leg, strike).value(VALUE_DT, curve, BDTTree(0.35, 60, shift))
    expected = reference_price(0.35, curve, expiry, maturity, leg, strike, 60, shift)
    assert expected > 1.0
    assert price == pytest.approx(expected, abs=0.01)


def test_fitted_tree_reprices_the_curve():
    options = [swaption(1, 2), swaption(1, 3), swaption(2, 3)]
    quotes = [option.value(VALUE_DT, STEEP_CURVE, Black(0.3)) for option in options]
    model = calibrate(options, quotes, STEEP_CURVE, model_kwargs={"num_time_steps": 60}).model
    times = 3.0 / 60 * np.arange(62)
    np.testing.assert_allclose(model.qq.sum(axis=1), STEEP_CURVE.df_t(times), rtol=0.0, atol=1e-9)


def test_errors_of_a_poor_fit_are_reported():
    # Black volatilities that fall with expiry. One constant volatility has to
    # price the first swaption too low and the last one too high.
    options = [swaption(1, 3), swaption(2, 7), swaption(5, 10)]
    quotes = np.array([o.value(VALUE_DT, CURVE, Black(v)) for o, v in zip(options, (0.35, 0.28, 0.20))])
    fit = calibrate(options, quotes, model_kwargs=STEPS)

    def relative_errors(sigma):
        prices = [o.value(VALUE_DT, CURVE, BDTTree(sigma, **STEPS)) for o in options]
        return np.array(prices) / quotes - 1.0

    sigma = fit.params["sigma"]
    errors = relative_errors(sigma)
    assert errors[0] < -0.1 and errors[2] > 0.1
    np.testing.assert_allclose(fit.price_errors / quotes, errors, rtol=1e-9)
    assert fit.check_calibration(verbose=False) == pytest.approx(np.max(np.abs(errors)))
    assert fit.rms_weighted_error == pytest.approx(np.sqrt(np.mean(errors**2)))
    for other in (sigma - 1e-3, sigma + 1e-3):
        assert np.sum(relative_errors(other) ** 2) > np.sum(errors**2)


def test_price_out_of_reach_leaves_an_error():
    option = swaption(5, 10)
    highest = option.value(VALUE_DT, CURVE, BDTTree(2.0, **STEPS))
    fit = calibrate([option], [2.0 * highest], model_kwargs=STEPS)
    assert fit.model_prices[0] == pytest.approx(highest, rel=0.05)
    assert fit.check_calibration(verbose=False) == pytest.approx(0.5, abs=0.03)


def test_bad_inputs_raise():
    option = swaption(1, 3)
    with pytest.raises(FinError, match="Unknown fixed parameter 'a'"):
        calibrate([option], [5000.0], fixed_params={"a": 0.05})
    with pytest.raises(FinError, match="nothing to calibrate"):
        calibrate([option], [5000.0], fixed_params={"sigma": 0.2})
    for sigma in (-0.1, 2.1):
        with pytest.raises(FinError, match="within the bounds"):
            calibrate([option], [5000.0], initial_params={"sigma": sigma})
    with pytest.raises(FinError, match="Short rate plus shift must be positive"):
        calibrate([option], [5000.0], FlatDiscountCurve(VALUE_DT, -0.005))
