"""
optimize.py - Fit spectra with MCMC and determine optimal number of
spectral components.

Copyright(C) 2024 by
Trey V. Wenger; tvwenger@gmail.com
This code is licensed under MIT license (see LICENSE for details)
"""

from typing import Type, Optional, Iterable

import numpy as np

from bayes_spec.base_model import BaseModel, check_chains_per_order


class Optimize:
    """
    Optimize class definition
    """

    def __init__(
        self,
        model_type: Type[BaseModel],
        *args,
        max_n_clouds: int = 5,
        verbose: bool = False,
        **kwargs,
    ):
        """Initialize a new Optimize instance.

        :param model_type: Model to optimize
        :type model_type: Type[BaseModel]
        :param `**args`: Additional arguments passed to :param:`model` initialization
        :param max_n_clouds: Maximum number of clouds to fit, defaults to 5
        :type max_n_clouds: int, optional
        :param verbose: Verbose output, defaults to False
        :type verbose: bool, optional
        :param `**kwargs`: Additional keyword arguments passed to :param:`model` initialization
        """
        self.model_type = model_type
        self.max_n_clouds = max_n_clouds
        self.verbose = verbose
        self.n_clouds = [i for i in range(1, self.max_n_clouds + 1)]

        # Initialize models
        self.models: dict[int, Type[BaseModel]] = {}
        for n_cloud in self.n_clouds:
            self.models[n_cloud] = model_type(
                *args,
                n_clouds=n_cloud,
                verbose=self.verbose,
                **kwargs,
            )
        self.best_model = None

    @property
    def null_bic(self) -> float:
        """Evaluate the Bayesian Information Criterion for the null hypothesis (baseline only, no clouds)

        :return: Null hypothesis BIC
        :rtype: float
        """
        return self.models[1].null_bic()

    @property
    def bics(self) -> dict[int, float]:
        """Return the Bayesian Information Criteria for the best solution of each model.

        :return: BIC for each model, indexed by the number of clouds
        :rtype: dict[int, float]
        """
        model_bics = {0: self.null_bic}
        for n_cloud, model in self.models.items():
            best_solution_bic = np.inf
            # Check that model has been sampled
            if model.trace is not None:
                # VI does not have solution, only single "chain"
                if len(model.trace.posterior.chain) == 1:
                    best_solution_bic = model.bic(chain=[0])
                else:
                    for solution in model.solutions:
                        solution_bic = model.bic(solution=solution)
                        if solution_bic < best_solution_bic:
                            best_solution_bic = solution_bic
            model_bics[n_cloud] = best_solution_bic
        return model_bics

    def _check_stop(self, n_cloud: int, bic_threshold: float = 10.0):
        """Check if any of the stopping criteria are met. Stopping criteria are:
        1. Model did not converge
        2. BIC did not improve by more than bic_threshold over previous model

        :param `n_cloud`: model to check
        :type n_cloud: int
        :param bic_threshold: The `best_model` is the first with BIC within `min(BIC)+bic_threshold`, defaults to 10.0
        :type bic_threshold: float, optional

        :return: True if any stopping criteria are met
        :rtype: bool
        """
        # Check there's a trace
        if self.models[n_cloud].trace is None:  # pragma: no cover
            return True

        # Check if there are no solutions
        if len(self.models[n_cloud].trace.posterior.chain) > 1:
            if len(self.models[n_cloud].solutions) == 0:  # pragma: no cover
                return True

        # Get last non-inf BIC
        bics = self.bics
        last_bic = bics[0]
        for n in range(1, n_cloud):
            model_bic = bics[n]
            if not np.isinf(model_bic):
                last_bic = model_bic

        # Check BIC
        this_bic = bics[n_cloud]
        if this_bic + bic_threshold >= last_bic:
            return True

        # No stopping criteria are met
        return False

    def add_priors(self, *args, **kwargs):
        """Add priors to the models

        :param `*args`: Arguments passed to :func:`model.add_priors`
        :param `**kwargs`: Keyword arguments passed to :func:`model.add_priors`
        """
        for n_cloud in self.n_clouds:
            self.models[n_cloud].add_priors(*args, **kwargs)

    def add_likelihood(self, *args, **kwargs):
        """Add likelihood to the models

        :param `*args`: Arguments passed to :func:`model.add_likelihood`
        :param `**kwargs`: Keyword arguments passed to :func:`model.add_likelihood`
        """
        for n_cloud in self.n_clouds:
            self.models[n_cloud].add_likelihood(*args, **kwargs)

    def _check_chains(self, sample_kwargs: dict):
        """Warn if there are too few chains for every order of up to `max_n_clouds` clouds to start
        at least two chains (see `permute_start` in :func:`BaseModel.sample`).

        :param sample_kwargs: Keyword arguments passed to :func:`sample`
        :type sample_kwargs: dict
        """
        if (
            sample_kwargs.get("init", "custom") == "custom"
            and sample_kwargs.get("permute_start", True)
            and self.max_n_clouds > 1
        ):
            check_chains_per_order(sample_kwargs.get("chains", 4), self.max_n_clouds)

    def fit_all(
        self,
        start_spread: Optional[dict[str, Iterable[float]]] = None,
        **kwargs,
    ):
        """Fit all models using variational inference.

        :param `start_spread`: Keys are parameter names and values are lower and upper limits. The VI fit
            of each model starts the clouds equally spaced between the limits, defaults to None
        :type start_spread: Optional[dict[str, Iterable[float]]], optional
        :param `**kwargs`: Keyword arguments passed to :func:`model.fit`
        """
        if self.verbose:
            print(f"Null hypothesis BIC = {self.models[1].null_bic():.3e}")
        if start_spread is not None and "start" not in kwargs:
            kwargs["start"] = {}

        for n_cloud in self.n_clouds:
            if self.verbose:
                print(f"Approximating n_cloud = {n_cloud} posterior...")

            if start_spread is not None:
                for key, value in start_spread.items():
                    kwargs["start"][key] = np.linspace(value[0], value[1], n_cloud)

            try:
                self.models[n_cloud].fit(**kwargs)
                if self.verbose:
                    bic = self.models[n_cloud].bic(chain=[0])
                    print(f"n_cloud = {n_cloud} BIC = {bic:.3e}")
            except Exception as ex:  # pragma: no cover
                print(f"!!! EXCEPTION n_cloud = {n_cloud} !!!: {ex}")

    def sample_all(
        self,
        start_spread: Optional[dict[str, Iterable[float]]] = None,
        sample_kwargs: Optional[dict] = None,
        solve_kwargs: Optional[dict] = None,
    ):
        """Sample posterior distribution of all models using MCMC.

        :param `start_spread`: Keys are parameter names and values are lower and upper limits. Each chain
            starts one cloud at a random value in each of `n_clouds` equal sub-ranges between the limits,
            with the clouds in a different order in each chain (see `start_spread` and `permute_start` in
            :func:`sample`), defaults to None
        :type start_spread: Optional[dict[str, Iterable[float]]], optional
        :param sample_kwargs: Keyword arguments passed to :func:`sample`, defaults to None
        :type sample_kwargs: Optional[dict], optional
        :param solve_kwargs: Keyword arguments passed to :func:`solve`, defaults to None
        :type solve_kwargs: Optional[dict], optional
        """
        if sample_kwargs is None:  # pragma: no cover
            sample_kwargs = {}
        if solve_kwargs is None:  # pragma: no cover
            solve_kwargs = {}

        if self.verbose:
            print(f"Null hypothesis BIC = {self.models[1].null_bic():.3e}")
        self._check_chains(sample_kwargs)

        for n_cloud in self.n_clouds:
            if self.verbose:
                print(f"Sampling n_cloud = {n_cloud} posterior...")

            try:
                self.models[n_cloud].sample(start_spread=start_spread, **sample_kwargs)
                self.models[n_cloud].solve(**solve_kwargs)
                if self.verbose:  # pragma: no cover
                    for solution in self.models[n_cloud].solutions:
                        print(
                            f"n_cloud = {n_cloud} "
                            + f"solution = {solution} "
                            + f"BIC = {self.models[n_cloud].bic(solution=solution):.3e}"
                        )
                    print()
            except Exception as ex:  # pragma: no cover
                print(f"!!! EXCEPTION n_cloud = {n_cloud} !!!: {ex}")
                print()

    def sample_smc_all(
        self,
        sample_kwargs: Optional[dict] = None,
        solve_kwargs: Optional[dict] = None,
    ):
        """Sample posterior distribution of all models using sequential Monte Carlo.

        :param sample_kwargs: Keyword arguments passed to :func:`sample_smc`, defaults to None
        :type sample_kwargs: Optional[dict], optional
        :param solve_kwargs: Keyword arguments passed to :func:`solve`, defaults to None
        :type solve_kwargs: Optional[dict], optional
        """
        if sample_kwargs is None:  # pragma: no cover
            sample_kwargs = {}
        if solve_kwargs is None:  # pragma: no cover
            solve_kwargs = {}

        if self.verbose:
            print(f"Null hypothesis BIC = {self.models[1].null_bic():.3e}")

        for n_cloud in self.n_clouds:
            if self.verbose:
                print(f"Sampling n_cloud = {n_cloud} posterior...")

            try:
                self.models[n_cloud].sample_smc(**sample_kwargs)
                self.models[n_cloud].solve(**solve_kwargs)
                if self.verbose:  # pragma: no cover
                    for solution in self.models[n_cloud].solutions:
                        print(
                            f"n_cloud = {n_cloud} "
                            + f"solution = {solution} "
                            + f"BIC = {self.models[n_cloud].bic(solution=solution):.3e}"
                        )
                    print()
            except Exception as ex:  # pragma: no cover
                print(f"!!! EXCEPTION n_cloud = {n_cloud} !!!: {ex}")
                print()

    def optimize(
        self,
        bic_threshold: float = 10.0,
        fit_kwargs: Optional[dict] = None,
        sample_kwargs: Optional[dict] = None,
        solve_kwargs: Optional[dict] = None,
        start_spread: Optional[dict[str, Iterable[float]]] = None,
        smc: bool = False,
        approx: bool = True,
    ):
        """Determine optimal number of clouds by minimizing the Bayesian Information Criterion
        using MCMC, Sequntial Monte Carlo, or Variational Inference. Models are sampled in sequential
        order starting with n_clouds = 1 until the stopping criteria are met twice in succession.
        Then, if approx=True, sample the best model using MCMC or SMC and solve the labeling degeneracy.
        Stopping criteria are:
        1. Model did not converge
        2. Model has multiple solutions (excludeing VI results, which only have one chain)
        3. BIC did not improve by more than bic_threshold over previous model

        :param bic_threshold: The `best_model` is the first with BIC within `min(BIC)+bic_threshold`, defaults to 10.0
        :type bic_threshold: float, optional
        :param fit_kwargs: Keyword arguments passed to :func:`fit`, defaults to None
        :type fit_kwargs: Optional[dict], optional
        :param sample_kwargs: Keyword arguments passed to :func:`sample`, defaults to None
        :type sample_kwargs: Optional[dict], optional
        :param solve_kwargs: Keyword arguments passed to :func:`solve`, defaults to None
        :type solve_kwargs: Optional[dict], optional
        :param `start_spread`: Keys are parameter names and values are lower and upper limits. The VI fits
            start equally spaced between the limits. The MCMC chains start one cloud at a random value in
            each of `n_clouds` equal sub-ranges between the limits, with the clouds in a different order in
            each chain (see `start_spread` and `permute_start` in :func:`sample`), defaults to None
        :type start_spread: Optional[dict[str, Iterable[float]]], optional
        :param smc: If True, sample all models using SMC, defaults to False
        :type smc: bool, optional
        :param approx: If True, approximate all models using VI, defaults to True
        :type approx: bool, optional
        """
        if self.verbose:
            print(f"Null hypothesis BIC = {self.models[1].null_bic():.3e}")
        if fit_kwargs is None:  # pragma: no cover
            fit_kwargs = {}
        if sample_kwargs is None:  # pragma: no cover
            sample_kwargs = {}
        if solve_kwargs is None:  # pragma: no cover
            solve_kwargs = {}

        if start_spread is not None and "start" not in fit_kwargs:  # pragma: no cover
            fit_kwargs["start"] = {}
        if not smc:
            self._check_chains(sample_kwargs)

        stop = False
        for n_cloud in self.n_clouds:
            try:
                if approx:
                    # fit with VI
                    if self.verbose:
                        print(f"Approximating n_cloud = {n_cloud} posterior...")

                    if start_spread is not None:
                        for key, value in start_spread.items():
                            fit_kwargs["start"][key] = np.linspace(
                                value[0], value[1], n_cloud
                            )

                    self.models[n_cloud].fit(**fit_kwargs)
                    if self.verbose:
                        bic = self.models[n_cloud].bic(chain=[0])
                        print(f"n_cloud = {n_cloud} BIC = {bic:.3e}")
                        print()

                else:
                    if self.verbose:
                        print(f"Sampling n_cloud = {n_cloud} posterior...")
                    if smc:
                        # sample with SMC
                        self.models[n_cloud].sample_smc(**sample_kwargs)
                    else:
                        # sample with MCMC
                        self.models[n_cloud].sample(
                            start_spread=start_spread, **sample_kwargs
                        )
                    self.models[n_cloud].solve(**solve_kwargs)
                    if self.verbose:
                        for solution in self.models[n_cloud].solutions:
                            print(
                                f"n_cloud = {n_cloud} "
                                + f"solution = {solution} "
                                + f"BIC = {self.models[n_cloud].bic(solution=solution):.3e}"
                            )
                        print()
            except Exception as ex:  # pragma: no cover
                print(f"!!! EXCEPTION n_cloud = {n_cloud} !!!: {ex}")
                print()

            # check stopping criteria
            if self._check_stop(n_cloud, bic_threshold=bic_threshold):
                if self.verbose:
                    print("Stopping criteria met.")
                # stop if we met criteria twice
                if stop:
                    if self.verbose:
                        print("Stopping early.")
                    break
                stop = True
            else:
                stop = False

        # get best model
        bics = self.bics
        n_clouds = np.array(list(bics.keys()))
        model_bics = np.array(list(bics.values()))
        best_idx = np.where(model_bics < (np.nanmin(model_bics) + bic_threshold))[0]
        if len(best_idx) == 0:
            if self.verbose:  # pragma: no cover
                print("No good models found!")
        else:
            best_n_clouds = n_clouds[best_idx[0]]
            if best_n_clouds > 0:
                self.best_model = self.models[best_n_clouds]

                if approx:
                    try:
                        # sample best
                        if self.verbose:
                            print(f"Sampling best model (n_cloud = {best_n_clouds})...")
                        if smc:
                            self.best_model.sample_smc(**sample_kwargs)
                        else:
                            self.best_model.sample(
                                start_spread=start_spread, **sample_kwargs
                            )
                        self.best_model.solve(**solve_kwargs)
                    except Exception as ex:  # pragma: no cover
                        print(f"!!! EXCEPTION n_cloud = {best_n_clouds} !!!: {ex}")
                        print()
