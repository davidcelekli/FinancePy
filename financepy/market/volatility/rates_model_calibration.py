##############################################################################
# Copyright (C) 2018, 2019, 2020 Dominic O'Kane
##############################################################################

"""Calibration of interest rate models to the market prices of interest rate
options, such as European swaptions and caps and floors.

The structure is generic. A ModelCalibrationSpec describes a family of
models: the model class, which of its constructor arguments are fitted, their
bounds and a default starting point. RatesModelCalibration then chooses the
free parameters p that minimise the weighted sum of squared price errors

    sum_i ( w_i * (V_i(p) - V_i^mkt) )^2

with scipy's bounded least squares (trust region reflective). Each instrument
is valued by its own value(value_dt, discount_curve, model) method, so any
product whose value method accepts the model can be used, and the model
prices are exactly the prices a user gets from that product.

By default w_i = 1 / V_i^mkt, so each residual is a relative price error and
cheap and expensive options count equally.

A spec for the Hull-White model (HWTree) is provided in CALIBRATION_SPECS.
Its swaption prices use Jamshidian's decomposition and its caplet prices
use zero coupon bond options, both analytic, so each evaluation is cheap.
Black-Karasinski (BKTree) is also registered for European swaptions.
Its numerical tree is rebuilt for each swaption; use a fixed step count
throughout calibration. Caps and floors currently do not accept BKTree.
Black-Derman-Toy (BDTTree) is registered for European swaptions as well, and
the same applies to its tree. Its constant volatility sigma is the only fitted
parameter, so it can match one swaption but is a compromise for several, see
price_errors for how far off each one is.
Other models are added with a new entry or by passing a spec directly."""

from typing import Sequence, Union

import numpy as np
from scipy.optimize import least_squares

from ...utils.error import FinError
from ...utils.date import Date
from ...utils.helpers import check_argument_types, label_to_string
from ...market.curves.discount_curve import DiscountCurve
from ...models.bdt_tree import BDTTree
from ...models.bk_tree import BKTree
from ...models.hw_tree import HWTree

########################################################################################


class ModelCalibrationSpec:
    """Describes how a family of models is calibrated: the model class, the
    names of the constructor arguments that are fitted, their lower and upper
    bounds and a default starting point. The model is built by calling
    model_class with these arguments as keywords."""

    def __init__(
        self,
        model_class: type,
        param_names: Sequence[str],
        lower_bounds: Sequence[float],
        upper_bounds: Sequence[float],
        initial_values: Sequence[float],
    ) -> None:

        num_params = len(param_names)

        if num_params == 0:
            raise FinError("A calibration spec needs at least one parameter.")

        if len(set(param_names)) != num_params:
            raise FinError("Parameter names must be unique.")

        if not len(lower_bounds) == len(upper_bounds) == len(initial_values) == num_params:
            raise FinError("Bounds and initial values must have one entry per parameter.")

        lower = np.array(lower_bounds, dtype=float)
        upper = np.array(upper_bounds, dtype=float)
        initial = np.array(initial_values, dtype=float)

        if np.any(lower >= upper):
            raise FinError("Each lower bound must be below its upper bound.")

        if np.any(initial < lower) or np.any(initial > upper):
            raise FinError("Initial values must lie within the bounds.")

        self.model_class = model_class
        self.param_names = tuple(param_names)
        self.lower_bounds = lower
        self.upper_bounds = upper
        self.initial_values = initial

    ####################################################################################

    def __repr__(self) -> str:
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("MODEL", self.model_class.__name__)
        for i, name in enumerate(self.param_names):
            bounds = f"[{self.lower_bounds[i]}, {self.upper_bounds[i]}]"
            s += label_to_string(name.upper(), f"{self.initial_values[i]} in {bounds}")
        return s


########################################################################################

# Hull-White: dr = (theta(t) - a r) dt + sigma dW. HWTree requires sigma >= 0
# and a >= 0, and handles a close to zero (the Ho-Lee limit).

CALIBRATION_SPECS = {
    HWTree: ModelCalibrationSpec(
        HWTree,
        param_names=("sigma", "a"),
        lower_bounds=(0.0, 0.0),
        upper_bounds=(np.inf, np.inf),
        initial_values=(0.01, 0.05),
    ),
    # BK fits log-short-rate volatility rather than absolute rate volatility.
    # Restrict the default search to practically sized parameters. Users with
    # a suitable tree can specify different bounds with ModelCalibrationSpec.
    BKTree: ModelCalibrationSpec(
        BKTree,
        param_names=("sigma", "a"),
        lower_bounds=(0.0, 0.0),
        upper_bounds=(2.0, 1.0),
        initial_values=(0.20, 0.05),
    ),
    # BDT with constant volatility: d(log(r + shift)) = theta(t) dt + sigma dW.
    # For long expiries the swaption price stops rising with sigma around one,
    # so two values can fit a high price. Starting low finds the lower one.
    BDTTree: ModelCalibrationSpec(
        BDTTree,
        param_names=("sigma",),
        lower_bounds=(0.0,),
        upper_bounds=(2.0,),
        initial_values=(0.20,),
    ),
}

########################################################################################


class RatesModelCalibration:
    """Calibrates an interest rate model to the market prices of a set of
    interest rate options, such as European swaptions (IborSwaption) or caps
    and floors (IborCapFloor). The model is either a model class with a spec
    in CALIBRATION_SPECS, such as HWTree, or a ModelCalibrationSpec. The fit
    is done when the object is created; the calibrated model is in .model."""

    def __init__(
        self,
        value_dt: Date,
        discount_curve: DiscountCurve,
        instruments: list,
        market_prices: Union[list, np.ndarray],
        model: Union[type, ModelCalibrationSpec],
        initial_params: Union[dict, None] = None,
        fixed_params: Union[dict, None] = None,
        weights: Union[list, np.ndarray, None] = None,
        model_kwargs: Union[dict, None] = None,
    ) -> None:
        """Fit the free model parameters to the market prices of the
        instruments. Parameters in fixed_params keep the given value and
        initial_params overrides the spec's starting point for free ones.
        The weights multiply the price errors and default to one over the
        market price. model_kwargs are passed to the model constructor and
        are not fitted, for example num_time_steps."""

        check_argument_types(self.__init__, locals())

        if isinstance(model, ModelCalibrationSpec):
            spec = model
        elif model in CALIBRATION_SPECS:
            spec = CALIBRATION_SPECS[model]
        else:
            supported = ", ".join(cls.__name__ for cls in CALIBRATION_SPECS)
            raise FinError(f"No calibration spec for {model!r}. Supported: {supported}.")

        fixed_params = dict(fixed_params or {})
        initial_params = dict(initial_params or {})

        for name in fixed_params:
            if name not in spec.param_names:
                raise FinError(f"Unknown fixed parameter '{name}'.")

        free = [i for i, name in enumerate(spec.param_names) if name not in fixed_params]

        if not free:
            raise FinError("All parameters are fixed so there is nothing to calibrate.")

        free_names = [spec.param_names[i] for i in free]

        for name in initial_params:
            if name not in free_names:
                raise FinError(f"Initial value given for '{name}', which is not a free parameter.")

        market_prices = np.array(market_prices, dtype=float)
        num_instruments = len(instruments)

        if market_prices.shape != (num_instruments,):
            raise FinError("Need one market price per instrument.")

        if num_instruments < len(free):
            raise FinError("Need at least as many instruments as free parameters.")

        if not np.all(np.isfinite(market_prices)) or np.any(market_prices <= 0.0):
            raise FinError("Market prices must be finite and positive.")

        if weights is None:
            weights = 1.0 / market_prices
        else:
            weights = np.array(weights, dtype=float)
            if weights.shape != (num_instruments,):
                raise FinError("Need one weight per instrument.")
            if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
                raise FinError("Weights must be finite and positive.")

        lower = spec.lower_bounds[free]
        upper = spec.upper_bounds[free]
        guess = spec.initial_values[free].copy()

        for j, name in enumerate(free_names):
            if name in initial_params:
                guess[j] = float(initial_params[name])

        if np.any(guess < lower) or np.any(guess > upper):
            raise FinError("Initial values must lie within the bounds.")

        self.value_dt = value_dt
        self.discount_curve = discount_curve
        self.instruments = list(instruments)
        self.market_prices = market_prices
        self.weights = weights
        self.spec = spec
        self.free_names = free_names
        self.fixed_params = fixed_params
        self.model_kwargs = dict(model_kwargs or {})

        self._calibrate(guess, lower, upper)

    ####################################################################################

    def _build_model(self, free_values: np.ndarray):
        """Create the model with the given free parameters and the fixed ones."""

        params = dict(self.fixed_params)
        params.update(zip(self.free_names, (float(x) for x in free_values)))
        return self.spec.model_class(**params, **self.model_kwargs)

    ####################################################################################

    def _model_prices(self, model) -> np.ndarray:
        """Value every instrument with the model."""

        return np.array([inst.value(self.value_dt, self.discount_curve, model) for inst in self.instruments])

    ####################################################################################

    def _calibrate(self, guess: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> None:
        """Minimise the weighted price errors over the free parameters."""

        def residuals(free_values):
            model = self._build_model(free_values)
            return self.weights * (self._model_prices(model) - self.market_prices)

        fit = least_squares(
            residuals,
            guess,
            bounds=(lower, upper),
            x_scale="jac",
            xtol=1e-12,
            ftol=1e-12,
            gtol=1e-12,
            max_nfev=1000,
        )

        if not fit.success:
            raise FinError(f"Calibration did not converge: {fit.message}")

        self.model = self._build_model(fit.x)
        self.params = dict(self.fixed_params)
        self.params.update(zip(self.free_names, (float(x) for x in fit.x)))
        self.model_prices = self._model_prices(self.model)
        self.price_errors = self.model_prices - self.market_prices
        self.rms_weighted_error = float(np.sqrt(np.mean((self.weights * self.price_errors) ** 2)))
        self.num_evaluations = fit.nfev

    ####################################################################################

    def check_calibration(self, verbose: bool = True) -> float:
        """Return the largest relative price error over the instruments and,
        if verbose, print the market and model price of each instrument."""

        relative_errors = self.price_errors / self.market_prices

        if verbose:
            print(f"MODEL: {self.spec.model_class.__name__}")
            for name, value in self.params.items():
                fixed = " (fixed)" if name in self.fixed_params else ""
                print(f"{name}: {value:.8f}{fixed}")
            print(f"{'#':>3} {'MARKET':>16} {'MODEL':>16} {'REL ERROR':>12}")
            for i in range(len(self.instruments)):
                print(
                    f"{i:>3} {self.market_prices[i]:16.6f} {self.model_prices[i]:16.6f} "
                    f"{relative_errors[i]:12.3e}"
                )

        return float(np.max(np.abs(relative_errors)))

    ####################################################################################

    def __repr__(self) -> str:
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("VALUE DATE", self.value_dt)
        s += label_to_string("MODEL", self.spec.model_class.__name__)
        s += label_to_string("NUM INSTRUMENTS", len(self.instruments))
        for name, value in self.params.items():
            s += label_to_string(name.upper(), value)
        s += label_to_string("RMS WEIGHTED ERROR", self.rms_weighted_error)
        s += label_to_string("NUM EVALUATIONS", self.num_evaluations)
        return s

    ####################################################################################

    def _print(self) -> None:
        print(self)


########################################################################################
