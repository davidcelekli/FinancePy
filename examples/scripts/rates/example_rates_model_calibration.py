# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

# Calibrate the Hull-White model to the prices of European swaptions quoted
# as Black volatilities, then fit the volatility only with the mean reversion
# fixed, as is common practice.

from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import SwapTypes
from financepy.products.rates.ibor_swaption import IborSwaption
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.bdt_tree import BDTTree
from financepy.models.black import Black
from financepy.models.bk_tree import BKTree
from financepy.models.hw_tree import HWTree
from financepy.market.volatility.rates_model_calibration import RatesModelCalibration

########################################################################################

value_dt = Date(1, 1, 2020)
discount_curve = FlatDiscountCurve(value_dt, 0.03)

# Co-terminal payer swaptions into a swap ending in 10 years, struck at 3%,
# with their market Black volatilities.
expiry_years = [1, 2, 3, 5, 7]
black_vols = [0.275, 0.272, 0.270, 0.271, 0.276]

swaptions = []
market_prices = []

for years, vol in zip(expiry_years, black_vols):
    swaption = IborSwaption(
        value_dt,
        value_dt.add_years(years),
        value_dt.add_years(10),
        SwapTypes.PAY,
        0.03,
        FrequencyTypes.ANNUAL,
        DayCountTypes.ACT_365F,
    )
    swaptions.append(swaption)
    market_prices.append(swaption.value(value_dt, discount_curve, Black(vol)))

########################################################################################

calibration = RatesModelCalibration(value_dt, discount_curve, swaptions, market_prices, HWTree)
print(calibration)
calibration.check_calibration(verbose=True)

print()

fixed_a = RatesModelCalibration(value_dt, discount_curve, swaptions, market_prices, HWTree, fixed_params={"a": 0.05})
fixed_a.check_calibration(verbose=True)

print()

# BK fits the volatility of log(r + shift). Its tree is rebuilt for
# each swaption, so use the same grid for quoting, calibration and repricing.
bk = RatesModelCalibration(
    value_dt,
    discount_curve,
    swaptions,
    market_prices,
    BKTree,
    fixed_params={"a": 0.05},
    model_kwargs={"num_time_steps": 100, "shift": 0.0},
)
bk.check_calibration(verbose=True)

print()

# BDT with constant volatility has sigma as its only parameter, so it cannot
# match all five prices. The relative errors show how good the compromise is.
# Choose the number of steps so that the expiry dates fall close to a step.
bdt = RatesModelCalibration(
    value_dt,
    discount_curve,
    swaptions,
    market_prices,
    BDTTree,
    model_kwargs={"num_time_steps": 100, "shift": 0.0},
)
bdt.check_calibration(verbose=True)
