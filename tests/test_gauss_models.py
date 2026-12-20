"""
test_gauss_models.py - Unit tests for GaussModel and
bayes_spec sampling functions

Copyright(C) 2024 by
Trey V. Wenger; tvwenger@gmail.com
This code is licensed under MIT license (see LICENSE for details)
"""

import warnings

import pytest

import numpy as np

import graphviz
import xarray as xr

from bayes_spec import SpecData
from bayes_spec.models import GaussModel

import jax
import numpyro

jax.config.update("jax_platform_name", "cpu")
numpyro.set_platform("cpu")
numpyro.set_host_device_count(4)

_RNG = np.random.RandomState(seed=1234)

noise = 1.0
spectral = np.linspace(-100.0, 100.0, 1000)
dummy_brightness = noise * _RNG.randn(1000)
params = {
    "line_area": [150.0],
    "fwhm": [25.0],
    "velocity": [10.0],
    "baseline_observation_norm": [0.0],
}

# Simulate single-component model
dummy_data = {"observation": SpecData(spectral, dummy_brightness, noise)}
_MODEL = GaussModel(dummy_data, 1, baseline_degree=0, seed=1234, verbose=True)
_MODEL.add_priors()
_MODEL.add_likelihood()
sim_brightness = _MODEL.model["observation"].eval(params)
_DATA = {"observation": SpecData(spectral, sim_brightness, noise)}
_MODEL = GaussModel(_DATA, 1, baseline_degree=0, seed=1234, verbose=True)
_MODEL.add_priors()
_MODEL.add_likelihood()


def test_gauss_model():
    assert isinstance(_MODEL.graph(), graphviz.sources.Source)
    prior = _MODEL.sample_prior_predictive(samples=10)
    assert isinstance(prior, xr.DataTree)
    assert prior.prior_predictive["observation"].sizes["draw"] == 10
    with pytest.raises(ValueError):
        _MODEL.sample_posterior_predictive()


def test_gauss_model_nan():
    # Model with NaN data
    data = {"observation": SpecData(spectral, sim_brightness * np.nan, noise)}
    model = GaussModel(
        data, 1, baseline_degree=0, seed=1234, ripples=True, verbose=True
    )
    model.add_priors(
        prior_baseline_coeffs=[1.0],
        prior_ripple_amplitude=1.0,
        prior_ripple_wavenumber=[1.0, 10.0],
    )
    model.add_likelihood()
    model._validate()


def test_gauss_model_ripples_sample():
    # Sample single-component model with ripples
    model = GaussModel(
        _DATA, 1, baseline_degree=0, seed=1234, ripples=True, verbose=True
    )
    model.add_priors(
        prior_ripple_amplitude=1.0,
        prior_ripple_wavenumber=[1.0, 10.0],
    )
    model.add_likelihood()
    model.sample(init="auto", tune=100, draws=100, chains=2, cores=2)
    model.solve()
    assert "ripple_observation_weight" in model.trace.posterior


def test_gauss_model_vi():
    # Fit single-component model with VI
    model = GaussModel(_DATA, 1, baseline_degree=0, seed=1234, verbose=True)
    model.add_priors()
    model.add_likelihood()
    model.fit(n=1000, rel_tolerance=0.01, abs_tolerance=0.1, learning_rate=1e-2)


def test_gauss_model_sample():
    # Sample single-component model
    model = GaussModel(_DATA, 1, baseline_degree=0, seed=1234, verbose=True)
    model.add_priors(prior_baseline_coeffs=[1.0])
    model.add_likelihood()
    model.sample(
        n_init=10_000,
        tune=500,
        draws=500,
        chains=2,
        cores=2,
        init_kwargs={
            "rel_tolerance": 0.01,
            "abs_tolerance": 0.1,
            "learning_rate": 1e-2,
            "start": {"velocity_norm": [0.5]},
        },
    )
    model.solve()
    assert model.unique_solution
    assert np.isclose(model.solution_bics[0], model.bic())
    assert model.bic() < model.null_bic()
    assert model.bic(chain=0) < model.null_bic()
    assert isinstance(model.sample_posterior_predictive(), xr.DataTree)
    assert isinstance(model.sample_posterior_predictive(solution=0), xr.DataTree)
    # solutions are stored as DataTree groups
    assert "solution_0" in model.trace.children
    solution_chains = set(model.trace.solution_0.chain.values)
    assert solution_chains <= set(model.trace.posterior.chain.values)
    # re-solving replaces existing solutions
    model.solve()
    assert model.solutions == [0]


def test_gauss_model_sample_auto():
    # Test "auto" initialization strategy
    _MODEL.sample(init="auto", n_init=1000, tune=100, draws=100, chains=2, cores=2)


def test_gauss_model_sample_smc():
    # Sample with SMC
    _MODEL.sample_smc(chains=2, draws=100)


def test_gauss_model_sample_auto_nuts_kwargs():
    # NUTS arguments are passed via pm.sample(nuts={...}) in pymc >= 6
    _MODEL.sample(
        init="auto",
        nuts_sampler="pymc",
        tune=100,
        draws=100,
        chains=2,
        cores=2,
        nuts_kwargs={"target_accept": 0.9},
    )


def test_gauss_model_nutpie():
    # Sample with nutpie
    _MODEL.sample(nuts_sampler="nutpie", tune=100, draws=100)
    assert isinstance(_MODEL.trace, xr.DataTree)
    assert "log_likelihood" in _MODEL.trace.children


def test_gauss_model_nutpie_auto():
    # Sample with nutpie without custom initialization
    _MODEL.sample(init="auto", nuts_sampler="nutpie", tune=100, draws=100)


def test_gauss_model_numpyro():
    # Sample with numpyro
    _MODEL.sample(
        nuts_sampler="numpyro",
        tune=100,
        draws=100,
        nuts_kwargs={"target_accept": 0.9},
    )


def test_gauss_model_blackjax():
    _MODEL.sample(nuts_sampler="blackjax", tune=100, draws=100)


def test_gauss_model_prior_shape():
    # Regression tests for https://github.com/tvwenger/bayes_spec/issues/43
    model = GaussModel(_DATA, 1, baseline_degree=0, seed=1234, verbose=True)
    with pytest.raises(ValueError):
        model.add_priors(prior_line_area=[1.0, 1.0])
    with pytest.raises(ValueError):
        model.add_priors(prior_fwhm=[1.0, 1.0])
    with pytest.raises(ValueError):
        model.add_priors(prior_velocity=10.0)
    with pytest.raises(ValueError):
        model.add_priors(prior_velocity=[10.0])
    with pytest.raises(ValueError):
        model.add_priors(prior_baseline_coeffs=0.0)
    with pytest.raises(ValueError):
        model.add_priors(prior_baseline_coeffs={"observation": [1.0, 2.0, 3.0]})


def test_gauss_model_pymc():
    _MODEL.sample(nuts_sampler="pymc", tune=100, draws=100)


def test_start_permutations():
    from bayes_spec.base_model import _start_permutations

    rng = np.random.default_rng(1234)
    # fewer permutations than chains: use them all, first one unchanged
    perms = _start_permutations(3, 8, rng)
    assert len(perms) == 8
    assert perms[0] == (0, 1, 2)
    assert len(set(perms)) == 6
    # more permutations than chains: all different, first one unchanged
    perms = _start_permutations(4, 3, rng)
    assert len(perms) == 3
    assert perms[0] == (0, 1, 2, 3)
    assert len(set(perms)) == 3
    # a single cloud has a single permutation
    assert _start_permutations(1, 4, rng) == [(0,)] * 4


@pytest.mark.parametrize("init_cores", [1, 2])
def test_gauss_model_sample_vi_inits(init_cores):
    # Custom initialization with one VI fit per chain and permuted starting velocities
    model = GaussModel(_DATA, 2, baseline_degree=0, seed=1234, verbose=True)
    model.add_priors()
    model.add_likelihood()
    # two chains are too few for both orders of two clouds to start two chains
    with pytest.warns(UserWarning, match="too few"):
        model.sample(
            n_init=1000,
            tune=100,
            draws=100,
            chains=2,
            cores=2,
            init_cores=init_cores,
            init_kwargs={
                "rel_tolerance": 0.01,
                "abs_tolerance": 0.1,
                "learning_rate": 1e-2,
                "start": {"velocity_norm": [0.25, 0.75]},
                "compute_log_likelihood": True,  # ignored
            },
        )
    assert len(model.init_fits) == 2
    assert np.allclose(model.init_fits[0]["start"]["velocity_norm"], [0.25, 0.75])
    assert np.allclose(model.init_fits[1]["start"]["velocity_norm"], [0.75, 0.25])
    assert model.init_fits[0]["seed"] != model.init_fits[1]["seed"]
    for init_fit in model.init_fits:
        assert "velocity_norm_logodds__" in init_fit["point"]
        assert init_fit["n_iter"] > 0
    assert model.trace.posterior.sizes["chain"] == 2

    # the chains started with the clouds in opposite orders, so (with min_chains = 1)
    # they can be different solutions, sorted by BIC
    model.solve(min_chains=1)
    assert len(model.solution_bics) == len(model.solutions)
    assert np.all(np.diff(model.solution_bics) >= 0.0)
    for solution in model.solutions:
        assert np.isclose(model.solution_bics[solution], model.bic(solution=solution))
    # without splitting by label order (merging is tested in test_cluster_posterior.py). With
    # so few draws, the two chains can still find different modes, so do not require one solution.
    model.solve(split_label_orders=False, min_chains=1)
    assert len(model.solutions) >= 1
    assert len(model.solution_bics) == len(model.solutions)
    assert np.all(np.diff(model.solution_bics) >= 0.0)


def test_gauss_model_sample_vi_inits_no_permute():
    # Same starting point for every chain
    model = GaussModel(_DATA, 2, baseline_degree=0, seed=1234, verbose=True)
    model.add_priors()
    model.add_likelihood()
    model.sample(
        n_init=1000,
        tune=100,
        draws=100,
        chains=2,
        cores=2,
        init_cores=1,
        permute_start=False,
        nuts_sampler="pymc",
        init_kwargs={"start": {"velocity_norm": [0.25, 0.75]}},
    )
    for init_fit in model.init_fits:
        assert np.allclose(init_fit["start"]["velocity_norm"], [0.25, 0.75])


def test_gauss_model_sample_start_spread():
    # Random starting velocities, with the clouds in a different order in each chain
    model = GaussModel(_DATA, 2, baseline_degree=0, seed=1234, verbose=True)
    model.add_priors()
    model.add_likelihood()
    with warnings.catch_warnings():
        # four chains are enough for both orders of two clouds to start two chains
        warnings.simplefilter("error", UserWarning)
        model.sample(
            n_init=1000,
            tune=100,
            draws=100,
            chains=4,
            cores=2,
            init_cores=1,
            start_spread={"velocity_norm": [0.2, 0.8]},
            init_kwargs={"rel_tolerance": 0.01, "abs_tolerance": 0.1},
        )
    starts = [init_fit["start"]["velocity_norm"] for init_fit in model.init_fits]
    for start in starts:
        # one cloud in each half of the range
        assert np.sum((start >= 0.2) & (start <= 0.5)) == 1
        assert np.sum((start >= 0.5) & (start <= 0.8)) == 1
    # every order of the clouds starts two chains
    increasing = [bool(start[0] < start[1]) for start in starts]
    assert sum(increasing) == 2
    # the starting values differ between chains
    assert len(set(float(start[0]) for start in starts)) == 4
