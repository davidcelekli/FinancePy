import numpy as np
import pytest

from financepy.market.curves.composite_discount_curve import CompositeDiscountCurve
from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.curves.interpolator import InterpTypes
from financepy.market.curves.ns_discount_curve import NSDiscountCurve
from financepy.market.curves.nss_discount_curve import NSSDiscountCurve
from financepy.market.curves.poly_discount_curve import PolyDiscountCurve
from financepy.market.curves.pwf_discount_curve import PWFDiscountCurve
from financepy.market.curves.pwf_onf_discount_curve import PWFONFDiscountCurve
from financepy.market.curves.pwl_discount_curve import PWLDiscountCurve
from financepy.models.bdt_tree import BDTTree
from financepy.models.bk_tree import BKTree
from financepy.models.hw_tree import HWTree
from financepy.products.bonds.bond import Bond
from financepy.products.bonds.bond_embedded_option import BondEmbeddedOption
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes

VALUE_DT = Date(15, 3, 2024)
KNOT_DTS = [VALUE_DT.add_tenor(t) for t in ["1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "15Y"]]
RATES = np.array([0.030, 0.034, 0.036, 0.040, 0.041, 0.043, 0.044])
KNOT_DFS = np.exp(-RATES * np.array([1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0]))

NS_CURVE = NSDiscountCurve(VALUE_DT, 0.05, -0.03, 0.02, 3.0)

CURVES = {
    "ns": NS_CURVE,
    "nss": NSSDiscountCurve(VALUE_DT, 0.05, -0.03, 0.02, 0.01, 3.0, 5.0),
    "poly": PolyDiscountCurve(VALUE_DT, [0.03, 0.002, -0.00005]),
    "pwf": PWFDiscountCurve(VALUE_DT, KNOT_DTS, RATES),
    "pwf_onf": PWFONFDiscountCurve(VALUE_DT, KNOT_DTS, RATES),
    "pwl": PWLDiscountCurve(VALUE_DT, KNOT_DTS, RATES),
    "composite": CompositeDiscountCurve([NS_CURVE, FlatDiscountCurve(VALUE_DT, 0.01)]),
    "linear_zero": DiscountCurve(VALUE_DT, KNOT_DTS, KNOT_DFS, InterpTypes.LINEAR_ZERO_RATES),
}

MODELS = [HWTree(0.01, 0.05, 100), BKTree(0.2, 0.05, 100), BDTTree(0.2, 100)]


@pytest.mark.parametrize("model", MODELS, ids=lambda m: type(m).__name__)
@pytest.mark.parametrize("curve_name", CURVES)
def test_tree_reprices_the_bond_without_option(curve_name, model):
    """The trees are fitted to the curve, so the price they give to the bond
    without its options has to be the price from the curve itself."""

    curve = CURVES[curve_name]

    bond_args = (
        Date(15, 3, 2023),
        Date(15, 3, 2044),
        0.05,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
    )

    callable_bond = BondEmbeddedOption(*bond_args, [Date(15, 3, 2029)], np.array([100.0]), [], np.array([]))
    _, pure_price = callable_bond.value(VALUE_DT, curve, model)

    expected = Bond(*bond_args).clean_price_from_discount_curve(VALUE_DT, curve)
    assert pure_price == pytest.approx(expected, abs=0.01)


def test_flat_forward_curve_gives_its_own_times():

    curve = DiscountCurve(VALUE_DT, KNOT_DTS, KNOT_DFS)
    times, dfs = curve.tree_dfs(20.0)

    assert np.array_equal(times, curve._times)
    assert np.array_equal(dfs, curve._dfs)
