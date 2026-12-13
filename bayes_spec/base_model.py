"""
base_model.py - BaseModel definition

Copyright(C) 2024 by
Trey V. Wenger; tvwenger@gmail.com
This code is licensed under MIT license (see LICENSE for details)
"""

from abc import ABC, abstractmethod
from typing import Optional, Iterable

import pymc as pm
from pymc.variational import Approximation
from pymc.variational.callbacks import CheckParametersConvergence, Tracker
from pymc.model.transform.optimization import freeze_dims_and_data
from pymc.step_methods.hmc import quadpotential

import pytensor.tensor as pt

import nutpie

import arviz as az
import graphviz
import xarray as xr

import numpy as np
from numpy.polynomial import Polynomial

from scipy.stats import norm

from bayes_spec import SpecData
from bayes_spec.cluster_posterior import cluster_posterior


class BaseModel(ABC):
    """
    BaseModel defines functions and attributes common to all model definitions.
    """

    def __init__(
        self,
        data: dict[str, SpecData],
        n_clouds: int,
        baseline_degree: int = 0,
        ripples: bool = False,
        seed: int = 1234,
        verbose: bool = False,
    ):
        """Initialize a new BaseModel

        :param data: Spectral data sets, where the "key" defines the name of the dataset
        :type data: dict[str, SpecData]
        :param n_clouds: Number of cloud components
        :type n_clouds: int
        :param baseline_degree: Polynomial baseline degree, defaults to 0
        :type baseline_degree: int, optional
        :param ripples: If True, include ripples in the model, defaults to False
        :type ripples: bool, optional
        :param seed: Random seed, defaults to 1234
        :type seed: int, optional
        :param verbose: Print verbose output, defaults to False
        :type verbose: bool, optional
        """
        self.n_clouds = n_clouds
        self.baseline_degree = baseline_degree
        self.ripples = ripples
        self.seed = seed
        self.verbose = verbose
        self.data = data

        # Initialize the model
        coords = {
            "baseline_coeff": range(self.baseline_degree + 1),
            "cloud": range(self.n_clouds),
        }
        self._n_data = 0
        for _, dataset in self.data.items():
            self._n_data += len(dataset.spectral)
        self.model = pm.Model(coords=coords)

        # Parameters used for posterior clustering
        self._cluster_features = []

        # Arviz labeller map
        self.var_name_map = {
            f"baseline_{key}_norm": r"$\beta_{\rm " + key + r"}$"
            for key in self.data.keys()
        }
        if self.ripples:
            for key in self.data.keys():
                self.var_name_map[f"ripple_{key}_weight"] = r"$w_{\rm " + key + r"}$"
                self.var_name_map[f"ripple_{key}_amplitude_norm"] = (
                    r"$A_{\rm " + key + r"}$"
                )
                self.var_name_map[f"ripple_{key}_wavenumber"] = (
                    r"$k_{\rm " + key + r"}$"
                )
                self.var_name_map[f"ripple_{key}_phase_norm"] = (
                    r"$\phi_{\rm " + key + r"}$"
                )

        # set results and convergence checks
        self.mean_field = None
        self.approx = None
        self.fit_tracker = None
        self.fit_mean = None
        self.fit_std = None
        self.trace: Optional[xr.DataTree] = None
        self.solutions: list = []
        self._chains_converged: bool = None

    @abstractmethod
    def add_priors(self, *args, **kwargs):  # pragma: no cover
        """Must be defined in inhereted class."""
        pass

    @abstractmethod
    def add_likelihood(self, *args, **kwargs):  # pragma: no cover
        """Must be defined in inhereted class."""
        pass

    def _get_param_names(
        self, dim: Optional[str] = None, deterministics: bool = False
    ) -> Iterable[str]:
        """Get a subset of the model parameter names.

        :param dims: Select only parameters with this dimension name. If None, select dimensionless
            parameters, defaults to None
        :type dims: Optional[str], optional
        :param deterministics: If True, select deterministic parameters, otherwise free
            parameters, defaults to False
        :type deterministics: bool, optional
        :return: Parameter names matching selection
        :rtype: Iterable[str]
        """
        all_params = (
            self.model.deterministics if deterministics else self.model.free_RVs
        )
        if dim is None:
            return [
                param.name
                for param in all_params
                if param.name not in self.model.named_vars_to_dims
            ]
        return [
            param.name
            for param in all_params
            if dim in self.model.named_vars_to_dims.get(param.name, [])
        ]

    @property
    def baseline_freeRVs(self) -> Iterable[str]:
        """Get the free baseline parameter names.

        :return: Free baseline parameter names
        :rtype: Iterable[str]
        """
        freeRVs = self._get_param_names("baseline_coeff", deterministics=False)
        return freeRVs

    @property
    def baseline_deterministics(self) -> Iterable[str]:
        """Get the deterministic baseline parameter names.

        :return: Deterministic baseline parameter names
        :rtype: Iterable[str]
        """
        freeRVs = self._get_param_names("baseline_coeff", deterministics=True)
        return freeRVs

    @property
    def cloud_freeRVs(self) -> Iterable[str]:
        """Get the free cloud parameter names.

        :return: Free cloud parameter names
        :rtype: Iterable[str]
        """
        return self._get_param_names("cloud", deterministics=False)

    @property
    def cloud_deterministics(self) -> Iterable[str]:
        """Get the deterministic cloud parameter names.

        :return: Deterministic cloud parameter names
        :rtype: Iterable[str]
        """
        return self._get_param_names("cloud", deterministics=True)

    @property
    def hyper_freeRVs(self) -> Iterable[str]:
        """Get the free hyper parameter names.

        :return: Free hyper parameter names
        :rtype: Iterable[str]
        """
        return self._get_param_names(deterministics=False)

    @property
    def hyper_deterministics(self) -> Iterable[str]:
        """Get the deterministic hyper parameter names.

        :return: Deterministic hyper parameter names
        :rtype: Iterable[str]
        """
        return self._get_param_names(deterministics=True)

    @property
    def _n_params(self) -> int:
        """Determine the number of free model parameters.

        :return: Number of free model parameters
        :rtype: int
        """
        return np.sum([param.size.eval().prod() for param in self.model.free_RVs])

    @property
    def _get_unique_solution(self) -> int:
        """Return the unique solution index (0) if there is a unique solution, otherwise raise an exception.

        :raises ValueError: No unique solution
        :return: Unique solution index (`0`)
        :rtype: int
        """
        if not self.unique_solution:  # pragma: no cover
            raise ValueError("There is not a unique solution. Must supply solution.")
        return 0

    @property
    def unique_solution(self) -> bool:
        """Check if posterior samples suggest a unique solution.

        :raises ValueError: No solutions
        :return: True if there is a unique solution, False otherwise
        :rtype: bool
        """
        return len(self.solutions) == 1

    @property
    def labeller(self) -> az.labels.MapLabeller:
        """Get the arviz labeller.

        :return: Arviz labeller
        :rtype: arviz.labels.MapLabeller
        """
        return az.labels.MapLabeller(var_name_map=self.var_name_map)

    def _validate(self) -> bool:
        """Validate the model by checking the log probability at the initial point.

        :raises ValueError: Model does not contain likelihood
        :raises ValueError: Model likelihood fails to evaluate at the initial point
        :return: True
        :rtype: bool
        """
        # check that likelihood has been added
        if len(self.model.observed_RVs) == 0:
            raise ValueError("No observed variables found! Did you add_likelihood()?")

        # check that model can be evaluated
        if not np.isfinite(
            self.model.logp().eval(self.model.initial_point())
        ):  # pragma: no cover
            raise ValueError(
                "Model initial point is not finite! Mis-specified model or bad priors?"
            )

        return True

    def graph(self) -> graphviz.sources.Source:
        """Generate visualization of the model graph. The output can be displayed in-line in a Jupyter notebook,
        or rendered with `graph().render('filename')`.

        :return: Graph visualization
        :rtype: graphviz.sources.Source
        """
        gviz = pm.model_to_graphviz(self.model)
        gviz.graph_attr["rankdir"] = "TB"
        gviz.graph_attr["splines"] = "ortho"
        gviz.graph_attr["newrank"] = "false"
        source = gviz.unflatten(stagger=3)
        return source

    def null_bic(self) -> float:
        """Evaluate the Bayesian Information Criterion for the null hypothesis (baseline only, no clouds)

        :return: Null hypothesis BIC
        :rtype: float
        """
        lnlike = 0.0
        for _, dataset in self.data.items():
            # fit polynomial baseline to un-normalized spectral data
            baseline = Polynomial.fit(
                dataset.spectral, dataset.brightness, self.baseline_degree
            )(dataset.spectral)

            # evaluate likelihood
            lnlike += norm.logpdf(
                dataset.brightness - baseline, scale=dataset.noise
            ).sum()

        n_params = len(self.data) * (self.baseline_degree + 1)
        return n_params * np.log(self._n_data) - 2.0 * lnlike

    def mean_lnlike(
        self, chain: Optional[int] = None, solution: Optional[int] = None
    ) -> float:
        """Evaluate mean log-likelihood over posterior samples.

        :param chain: Evaluate mean log-likelihood for this chain using un-clustered posterior samples.
            If `None` evaluate across all chains using clustered posterior samples, defaults to None
        :type chain: Optional[int], optional
        :param solution: Evaluate mean log-likelihood for this solution. If `None` use the unique solution if any.
            If :param:chain is not None, this parameter has no effect, defaults to None
        :type solution: Optional[int], optional
        :return: Mean log-likelihood over posterior samples
        :rtype: float
        """
        if chain is None and solution is None:
            solution = self._get_unique_solution

        # likelihood samples
        if chain is None:
            chain = self.trace[f"solution_{solution}"]["chain"].values
        lnlike = self.trace["log_likelihood"].to_dataset().sel(chain=chain)

        # sum log-likelihood over the spectral axis of each dataset, then over datasets
        sum_lnlike = 0.0
        for key in self.data.keys():
            spec_dims = [
                dim for dim in lnlike[key].dims if dim not in ["chain", "draw"]
            ]
            sum_lnlike = sum_lnlike + lnlike[key].sum(dim=spec_dims).values
        return np.mean(sum_lnlike)

    def bic(self, chain: Optional[int] = None, solution: Optional[int] = None) -> float:
        """Calculate the Bayesian information criterion at the mean point estimate.

        :param chain: Evaluate BIC for this chain using un-clustered posterior samples. If `None` evaluate across all
            chains using clustered posterior samples, defaults to None
        :type chain: Optional[int], optional
        :param solution: Evaluate BIC for this solution. If `None` use the unique solution if any. If :param:chain
            is not None, this parameter has no effect, defaults to None
        :type solution: Optional[int], optional
        :return: Bayesian information criterion
        :rtype: float
        """
        try:
            lnlike = self.mean_lnlike(chain=chain, solution=solution)
            return self._n_params * np.log(self._n_data) - 2.0 * lnlike
        except ValueError as e:  # pragma: no cover
            print(e)
            return np.inf

    def add_baseline_priors(
        self,
        prior_baseline_coeffs: Optional[dict[str, list[float]]] = None,
        prior_ripple_amplitude: Optional[dict[str, float]] = None,
        prior_ripple_wavenumber: Optional[dict[str, float]] = None,
    ):
        """Add baseline priors to the model.
        The polynomial baseline is evaluated on the normalized data like:
        `baseline_norm = sum_i(coeff[i]/(i+1)**i * spectral_norm**i)`
        The sinusoidal baseline is evaluated on the normalized data like:
        `ripple_norm = amplitude * sin(pi*spectral_norm*wavenumber + phase)`

        :param prior_baseline_coeffs: Width of normal prior distribution on the normalized baseline polynomial
            coefficients. Keys are dataset names and values are lists of length `baseline_degree+1`. If None,
            use `[1.0]*(baseline_degree+1)` for each dataset, defaults to None
        :type prior_baseline_coeffs: Optional[dict[str, list[float]]], optional
        :param prior_ripple_amplitude: Width of the prior distribution on the normalized ripple amplitude. The cosine
            and sine components of the ripple each have a normal prior with width `prior_ripple_amplitude/sqrt(2)`,
            so the amplitude has a Rayleigh prior distribution. Keys are dataset names and values are floats.
            If None, use `1.0` for each dataset, defaults to None
        :type prior_ripple_amplitude: Optional[dict[str, float]], optional
        :param prior_ripple_wavenumber: Lower and upper bounds of the prior distribution on the ripple wavenumber, where
            wavenumber ~ prior_ripple_wavenumber[0] + (prior_ripple_wavenumber[1]-prior_ripple_wavenumber[0])*Beta(alpha=2, beta=2).
            Keys are dataset names and values are lists of length 2. If None, use `[1.0, 10.0]` for each dataset, defaults to None
        :type prior_ripple_wavenumber: Optional[dict[str, list[float]]], optional
        """
        if prior_baseline_coeffs is None:
            prior_baseline_coeffs = {
                key: [1.0] * (self.baseline_degree + 1) for key in self.data.keys()
            }
        if prior_ripple_amplitude is None:
            prior_ripple_amplitude = {key: 1.0 for key in self.data.keys()}
        if prior_ripple_wavenumber is None:
            prior_ripple_wavenumber = {key: [1.0, 10.0] for key in self.data.keys()}

        for key, coeffs in prior_baseline_coeffs.items():
            if len(coeffs) != self.baseline_degree + 1:
                raise ValueError(
                    f"{key} baseline coefficient prior must have length "
                    + f"`baseline_degree+1` = {self.baseline_degree + 1}"
                )

        with self.model:
            for key in self.data.keys():
                # add the normalized prior
                _ = pm.Normal(
                    f"baseline_{key}_norm",
                    mu=0.0,
                    sigma=prior_baseline_coeffs[key],
                    dims="baseline_coeff",
                )
            if self.ripples:
                for key in self.data.keys():
                    _ = pm.Dirichlet(f"ripple_{key}_weight", a=np.ones(2), shape=(2,))
                    cos_amp = pm.Normal(
                        f"ripple_{key}_cos_amplitude_norm",
                        mu=0.0,
                        sigma=prior_ripple_amplitude[key] / np.sqrt(2.0),
                    )
                    sin_amp = pm.Normal(
                        f"ripple_{key}_sin_amplitude_norm",
                        mu=0.0,
                        sigma=prior_ripple_amplitude[key] / np.sqrt(2.0),
                    )
                    wavenumber_norm = pm.Beta(
                        f"ripple_{key}_wavenumber_norm",
                        alpha=2.0,
                        beta=2.0,
                    )
                    _ = pm.Deterministic(
                        f"ripple_{key}_wavenumber",
                        prior_ripple_wavenumber[key][0]
                        + (
                            prior_ripple_wavenumber[key][1]
                            - prior_ripple_wavenumber[key][0]
                        )
                        * wavenumber_norm,
                    )
                    _ = pm.Deterministic(
                        f"ripple_{key}_amplitude_norm",
                        pt.sqrt(cos_amp**2.0 + sin_amp**2.0),
                    )
                    _ = pm.Deterministic(
                        f"ripple_{key}_phase_norm", pt.arctan2(cos_amp, sin_amp)
                    )

    def predict_baseline(
        self, baseline_params: Optional[dict[str, list[float]]] = None
    ) -> dict[str, list[float]]:
        """Predict the un-normalized baseline model.

        :param baseline_params: Dictionary of baseline parameters with which to evaluate the baseline model.
            Keys are the same as in the model: "baseline_{key}_norm", where {key} are the supplied datasets. The
            values are lists of length `baseline_degree+1`. If None, evaluate the baseline model using the current
            model state, defaults to None
        :type baseline_params: Optional[dict[str, list[float]]], optional
        :return: Un-normalized polynomial baseline models for each dataset. Keys are dataset names and values are
            the un-normalized baseline models.
        :return: Un-normalized ripple baseline models for each dataset. Keys are dataset names and values are
            the un-normalized baseline models.
        :rtype: dict[str, list[float]], dict[str, list[float]]
        """

        if baseline_params is None:
            baseline_params = self.model
        baseline_model = {}
        ripple_model = {}
        for key, dataset in self.data.items():
            # evaluate the baseline
            baseline_norm = pt.sum(
                [
                    baseline_params[f"baseline_{key}_norm"][i]
                    / (i + 1.0) ** i
                    * dataset.spectral_norm**i
                    for i in range(self.baseline_degree + 1)
                ],
                axis=0,
            )
            baseline_model[key] = dataset.unnormalize_brightness(baseline_norm)

            if self.ripples:
                ripples_norm = baseline_params[f"ripple_{key}_amplitude_norm"] * pt.sin(
                    np.pi
                    * dataset.spectral_norm
                    * baseline_params[f"ripple_{key}_wavenumber"]
                    + baseline_params[f"ripple_{key}_phase_norm"]
                )
                ripple_model[key] = dataset.unnormalize_brightness(ripples_norm)

        return baseline_model, ripple_model

    def sample_prior_predictive(self, samples: int = 50) -> xr.DataTree:
        """Generate prior predictive samples

        :param samples: Number of prior predictive samples to draw, defaults to 50
        :type samples: int, optional
        :return: Prior and prior predictive samples (``prior`` and ``prior_predictive`` groups)
        :rtype: xr.DataTree
        """
        # validate
        assert self._validate()

        with self.model:
            trace = pm.sample_prior_predictive(draws=samples, random_seed=self.seed)

        return trace

    def sample_posterior_predictive(
        self,
        solution: Optional[int] = None,
        thin: int = 100,
    ) -> xr.DataTree:
        """Generate posterior predictive samples

        :param solution: Draw posterior predictive samples from this solution index. If None, draw samples from
            the un-clustered posterior samples, defaults to None
        :type solution: Optional[int], optional
        :param thin: Thin posterior samples by keeping one in :param:thin, defaults to 100
        :type thin: int, optional
        :raises ValueError: No posterior samples
        :return: Posterior predictive samples (``posterior_predictive`` and ``observed_data`` groups)
        :rtype: xr.DataTree
        """
        # validate
        assert self._validate()

        if self.trace is None:
            raise ValueError("Model has no posterior samples. Try fit() or sample().")

        group = "posterior" if solution is None else f"solution_{solution}"
        posterior = self.trace[group].to_dataset().sel(draw=slice(None, None, thin))
        with self.model:
            trace = pm.sample_posterior_predictive(
                posterior,
                random_seed=self.seed,
            )

        return trace

    def fit(
        self,
        n: int = 20_000,
        draws: int = 1_000,
        rel_tolerance: float = 0.01,
        abs_tolerance: float = 0.01,
        learning_rate: float = 0.01,
        obj_n_mc: int = 1,
        total_grad_norm_constraint: float = 10.0,
        start: Optional[dict] = None,
        compute_log_likelihood: bool = True,
        **kwargs,
    ):
        """Approximate posterior distribution using Variational Inference (VI).

        :param n: Number of VI iterations, defaults to 20_000
        :type n: int, optional
        :param draws: Number of posterior samples to draw, defaults to 1_000
        :type draws: int, optional
        :param rel_tolerance: Relative parameter tolerance for VI convergence, defaults to 0.01
        :type rel_tolerance: float, optional
        :param abs_tolerance: Absolute parameter tolerance for VI convergence, defaults to 0.01
        :type abs_tolerance: float, optional
        :param learning_rate: VI learning rate, defaults to 0.01
        :type learning_rate: float, optional
        :param obj_n_mc: Number of Monte Carlo gradient samples, defaults to 1
        :type obj_n_mc: int, optional
        :param total_grad_norm_constraint: Normalized gradient threshold, defaults to 10.0
        :type total_grad_norm_constraint: float, optional
        :param start: Starting point, defaults to None
        :type start: Optional[dict], optional
        :param compute_log_likelihood: If True, compute log-likelihood for posterior samples, defaults to True
        :type compute_log_likelihood: bool, optional
        :param `**kwargs`: Additional arguments passed to :func:`advi.fit`
        """

        # validate
        assert self._validate()

        # discard any previous result, so a failure does not leave a stale trace
        self.trace = None

        with self.model:
            self.mean_field = pm.ADVI(
                random_seed=self.seed,
                start=start,
            )
            self.fit_tracker = Tracker(
                mean=self.mean_field.approx.mean.eval,
                std=self.mean_field.approx.std.eval,
            )
            callbacks = [
                self.fit_tracker,
                CheckParametersConvergence(tolerance=rel_tolerance, diff="relative"),
                CheckParametersConvergence(tolerance=abs_tolerance, diff="absolute"),
            ]
            self.approx: Approximation = self.mean_field.fit(
                n=n,
                progressbar=self.verbose,
                callbacks=callbacks,
                obj_n_mc=obj_n_mc,
                obj_optimizer=pm.adam(learning_rate=learning_rate),
                total_grad_norm_constraint=total_grad_norm_constraint,
                **kwargs,
            )
            self.fit_mean = np.array(self.fit_tracker["mean"])
            self.fit_std = np.array(self.fit_tracker["std"])
            trace = self.approx.sample(draws, random_seed=self.seed)
            if compute_log_likelihood:
                if self.verbose:
                    print("Adding log-likelihood to trace")
                pm.compute_log_likelihood(trace, progressbar=self.verbose)
        self.trace = trace

    def sample(
        self,
        init: str = "custom",
        n_init: int = 20_000,
        init_kwargs: Optional[dict] = None,
        nuts_sampler: Optional[str] = "nutpie",
        chains: int = 4,
        nuts_kwargs: Optional[dict] = None,
        nutpie_kwargs: Optional[dict] = None,
        **kwargs,
    ):
        """Sample posterior distribution using MCMC.

        :param init: Initialization strategy. If "custom", start each chain from a different sample of a
            variational inference approximation (see :func:`fit`), and, for `nuts_sampler="pymc"`, also
            initialize the NUTS mass matrix from the approximation. Otherwise, the strategy is passed to
            :func:`pymc.sample` (it is ignored by nutpie, which uses its own initialization), defaults to "custom"
        :type init: str, optional
        :param n_init: Number of initialization iterations, defaults to 20_000
        :type n_init: int, optional
        :param init_kwargs: Keyword arguments passed to :func:`fit`, defaults to None
        :type init_kwargs: Optional[dict], optional
        :param nuts_sampler: NUTS sampler, one of "pymc", "nutpie", "numpyro", or "blackjax", defaults to "nutpie"
        :type nuts_sampler: Optional[str], optional
        :param chains: Number of independent Markov chains, defaults to 4
        :type chains: int, optional
        :param nuts_kwargs: Keyword arguments passed to the NUTS sampler (e.g., `target_accept`). For the "pymc"
            sampler these go to :func:`pymc.NUTS`, for "numpyro" and "blackjax" they go to :func:`pymc.sample` as
            `nuts={...}`, and for "nutpie" they go to :func:`nutpie.sample`, defaults to None
        :type nuts_kwargs: Optional[dict], optional
        :param nutpie_kwargs: Keyword arguments passed to :func:`compile_pymc_model`, defaults to None
        :type nutpie_kwargs: Optional[dict], optional
        :param `**kwargs`: Additional arguments passed to :func:`pymc.sample` (or :func:`nutpie.sample`)
        """

        # validate
        assert self._validate()

        if init_kwargs is None:
            init_kwargs = {}
        if nuts_kwargs is None:
            nuts_kwargs = {}
        if nutpie_kwargs is None:
            nutpie_kwargs = {}

        # freeze model for JAX samplers
        frozen_model = self.model
        if nuts_sampler in ["numpyro", "blackjax"]:
            frozen_model = freeze_dims_and_data(self.model)

        # discard any previous result, so a failure does not leave a stale trace
        self.trace = None

        initial_points = None
        step = None
        if init == "custom":
            # we only need the approximation, so skip the log-likelihood
            fit_kwargs = {"compute_log_likelihood": False, **init_kwargs}
            self.fit(n=n_init, draws=chains, **fit_kwargs)
            # The VI draws are not the result of sample(). Drop them, so that a failure
            # below does not leave a single-chain trace without a log-likelihood.
            self.trace = None

            # Initialize the NUTS mass matrix from the VI approximation
            if nuts_sampler == "pymc":
                std_apoint = self.fit_std[-1]
                cov = std_apoint**2
                mean = self.fit_mean[-1]
                n = len(cov)
                potential = quadpotential.QuadPotentialDiagAdapt(n, mean, cov, 50)
                with self.model:
                    step = pm.NUTS(potential=potential, **nuts_kwargs)

            # Draw one starting point per chain from the VI approximation, keeping
            # only the free (value) variables. Transformed names (e.g., "x_log__")
            # are accepted by the pymc, nutpie, and JAX initial point functions.
            vi_draws = self.approx.sample(
                draws=chains, random_seed=self.seed, return_inferencedata=False
            )
            value_var_names = set(var.name for var in self.model.value_vars)
            initial_points = [
                {
                    name: value
                    for name, value in vi_draws.point(i).items()
                    if name in value_var_names
                }
                for i in range(chains)
            ]

        if nuts_sampler == "nutpie":
            compile_kwargs = dict(nutpie_kwargs)
            compiled = nutpie.compile_pymc_model(frozen_model, **compile_kwargs)
            if initial_points is not None:
                compiled = compiled.with_init_point_fn(
                    lambda model, rng, c: initial_points[c]
                )
            trace = nutpie.sample(
                compiled,
                chains=chains,
                progress_bar=self.verbose,
                save_warmup=True,
                seed=self.seed,
                **nuts_kwargs,
                **kwargs,
            )

        else:
            # PyMC >= 6 takes NUTS arguments via `nuts={...}`. If we already built
            # the NUTS step (custom initialization), they were passed there.
            nuts = {} if step is not None else dict(nuts_kwargs)
            if nuts_sampler in ["numpyro", "blackjax"] and initial_points is not None:
                # do not jitter the VI starting points
                nuts.setdefault("jitter", False)
            sample_kwargs = dict(kwargs)
            if nuts:
                sample_kwargs["nuts"] = nuts

            with frozen_model:
                trace = pm.sample(
                    # "custom" is a bayes_spec strategy, which pymc does not know
                    init="auto" if init == "custom" else init,
                    initvals=initial_points,
                    step=step,
                    chains=chains,
                    progressbar=self.verbose,
                    discard_tuned_samples=False,
                    compute_convergence_checks=False,
                    random_seed=self.seed,
                    nuts_sampler=nuts_sampler,
                    **sample_kwargs,
                )

        with frozen_model:
            if self.verbose:
                print("Adding log-likelihood to trace")
            pm.compute_log_likelihood(trace, progressbar=self.verbose)
        self.trace = trace

        # diagnostics
        if self.verbose:
            # divergences
            num_divergences = self.trace.sample_stats.diverging.data.sum()
            if num_divergences > 0:  # pragma: no cover
                print(f"There were {num_divergences} divergences.")

    def sample_smc(
        self,
        **kwargs,
    ):
        """Sample posterior distribution using Sequential Monte Carlo.

        :param `**kwargs`: Additional arguments passed to :func:`pymc.sample_smc`
        """

        # validate
        assert self._validate()

        # discard any previous result, so a failure does not leave a stale trace
        self.trace = None

        with self.model:
            trace = pm.sample_smc(
                progressbar=self.verbose,
                compute_convergence_checks=False,
                **kwargs,
            )
            if self.verbose:
                print("Adding log-likelihood to trace")
            pm.compute_log_likelihood(trace, progressbar=self.verbose)
        self.trace = trace

    def solve(self, **kwargs):
        """Identify unique solutions and break the labeling degeneracy.
        Adds new groups to the `trace` called `solution_{idx}` with the label-corrected posterior
        samples of each unique solution. Access them like `model.trace["solution_0"]` or
        `model.trace.solution_0`. Note that ArviZ functions select a group with the `group` argument,
        e.g., `arviz.summary(model.trace, group="solution_0")`.

        :param kwargs: Keyword arguments passed to :func:`cluster_posterior`
        """
        # Drop solutions if they already exist in trace
        for group in list(self.trace.children):
            if group.startswith("solution_"):  # pragma: no cover
                del self.trace[group]

        self.solutions = []
        posterior = self.trace["posterior"].to_dataset()
        solutions = cluster_posterior(
            posterior,
            self.n_clouds,
            self._cluster_features,
            seed=self.seed,
            **kwargs,
        )
        if len(solutions) < 1 and self.verbose:  # pragma: no cover
            print("No solution found!")

        # convergence checks
        if self.verbose:
            if len(solutions) == 1:
                print("GMM converged to unique solution")
            elif len(solutions) > 1:  # pragma: no cover
                print(f"GMM found {len(solutions)} unique solutions")
                for solution_idx, solution in enumerate(solutions):
                    print(
                        f"Solution {solution_idx}: chains {list(solution['label_orders'].keys())}"
                    )

        assigned_chains = []
        for solution in solutions:
            assigned_chains += list(solution["label_orders"].keys())
        num_chains = len(posterior.chain)
        if self.verbose and len(assigned_chains) < num_chains:  # pragma: no cover
            print(f"{len(assigned_chains)} of {num_chains} chains appear converged.")

        for solution_idx, solution in enumerate(solutions):
            # report labeling degeneracy
            label_orders = np.array(
                [label_order for label_order in solution["label_orders"].values()]
            )
            if self.verbose and not np.all(
                label_orders == label_orders[0]
            ):  # pragma: no cover
                print(f"Label order mismatch in solution {solution_idx}")
                for chain, label_order in solution["label_orders"].items():
                    print(f"Chain {chain} order: {label_order}")
                print(f"Adopting (first) most common order: {solution['label_order']}")

            # Add solution to the trace as a new group
            self.trace[f"solution_{solution_idx}"] = xr.DataTree(
                xr.Dataset(solution["posterior_clustered"], attrs=posterior.attrs)
            )
            self.solutions.append(solution_idx)
