"""
test_optimize.py - Unit tests for Optimize functionality

Copyright(C) 2024 by
Trey V. Wenger; tvwenger@gmail.com
This code is licensed under MIT license (see LICENSE for details)
"""

import warnings

import numpy as np
import pytest

import bayes_spec.base_model
from bayes_spec import SpecData, Optimize
from bayes_spec.models import GaussModel

_RNG = np.random.RandomState(seed=1234)

noise = 1.0
spectral = np.linspace(-100.0, 100.0, 1000)
dummy_brightness = noise * _RNG.randn(1000)
dummy_data = {"observation": SpecData(spectral, dummy_brightness, noise)}
params = {
    "line_area": [150.0],
    "fwhm": [25.0],
    "velocity": [10.0],
    "baseline_observation_norm": [0.0],
}
_MODEL = GaussModel(dummy_data, 1, baseline_degree=0, seed=1234, verbose=True)
_MODEL.add_priors()
_MODEL.add_likelihood()
brightness = _MODEL.model["observation"].eval(params)
_DATA = {"observation": SpecData(spectral, brightness, noise)}


def test_fit_all():
    # Test Optimize.fit_all
    opt = Optimize(GaussModel, _DATA, max_n_clouds=1, verbose=True)
    opt.add_priors()
    opt.add_likelihood()
    start_spread = {"velocity_norm": [0.1, 0.9]}
    opt.fit_all(
        start_spread=start_spread,
        **{
            "n": 1000,
            "rel_tolerance": 0.01,
            "abs_tolerance": 0.1,
            "learning_rate": 1e-2,
        },
    )


def test_sample_all():
    # Test Optimize.sample_all
    opt = Optimize(GaussModel, _DATA, max_n_clouds=1, verbose=True)
    opt.add_priors()
    opt.add_likelihood()
    start_spread = {"velocity_norm": [0.1, 0.9]}
    fit_kwargs = {
        "rel_tolerance": 0.01,
        "abs_tolerance": 0.1,
        "learning_rate": 1e-2,
    }
    opt.sample_all(
        start_spread=start_spread,
        sample_kwargs={
            "tune": 100,
            "draws": 100,
            "chains": 2,
            "cores": 2,
            "n_init": 1000,
            "init_kwargs": fit_kwargs,
        },
    )


def test_sample_smc_all():
    # Test Optimize.sample_smc_all
    opt = Optimize(GaussModel, _DATA, max_n_clouds=1, verbose=True)
    opt.add_priors()
    opt.add_likelihood()
    opt.sample_smc_all(sample_kwargs={"chains": 2, "draws": 100})


def test_optimize_vi_mcmc():
    # Test Optimize with VI + MCMC
    opt = Optimize(GaussModel, _DATA, max_n_clouds=5, verbose=True)
    opt.add_priors()
    opt.add_likelihood()
    start_spread = {"velocity_norm": [0.1, 0.9]}
    fit_kwargs = {
        "rel_tolerance": 0.1,
        "abs_tolerance": 0.1,
        "learning_rate": 0.01,
    }
    opt.optimize(
        start_spread=start_spread,
        approx=True,
        smc=False,
        fit_kwargs=fit_kwargs,
        sample_kwargs={
            "n_init": 10_000,
            "init_kwargs": fit_kwargs,
            "chains": 2,
            "tune": 100,
            "draws": 100,
        },
    )
    assert opt.null_bic == opt.models[1].null_bic()
    assert len(opt.bics) == 6


def test_optimize_mcmc():
    # MCMC only
    opt = Optimize(GaussModel, _DATA, max_n_clouds=1, verbose=True)
    opt.add_priors()
    opt.add_likelihood()
    start_spread = {"velocity_norm": [0.1, 0.9]}
    fit_kwargs = {
        "rel_tolerance": 0.01,
        "abs_tolerance": 0.1,
        "learning_rate": 1e-2,
    }
    opt.optimize(
        start_spread=start_spread,
        approx=False,
        smc=False,
        sample_kwargs={
            "n_init": 10_000,
            "init_kwargs": fit_kwargs,
            "chains": 2,
            "tune": 500,
            "draws": 500,
        },
    )


def test_optimize_mcmc_failure(monkeypatch):
    # If sampling fails, the model has no trace (rather than the VI draws used to
    # initialize the chains), and Optimize treats it as a failed model.
    def failed_sample(*args, **kwargs):
        raise RuntimeError("sampling failed")

    monkeypatch.setattr(bayes_spec.base_model.nutpie, "sample", failed_sample)
    opt = Optimize(GaussModel, _DATA, max_n_clouds=2, verbose=True)
    opt.add_priors()
    opt.add_likelihood()
    opt.optimize(
        approx=False,
        smc=False,
        sample_kwargs={
            "n_init": 1_000,
            "init_kwargs": {
                "rel_tolerance": 0.01,
                "abs_tolerance": 0.1,
                "learning_rate": 1e-2,
            },
            "chains": 2,
            "tune": 100,
            "draws": 100,
        },
    )
    assert all(model.trace is None for model in opt.models.values())
    assert all(np.isinf(opt.bics[n_cloud]) for n_cloud in opt.models)
    assert opt.best_model is None


def test_optimize_vi_smc():
    # VI + SMC
    opt = Optimize(GaussModel, _DATA, max_n_clouds=1, verbose=True)
    opt.add_priors()
    opt.add_likelihood()
    sample_kwargs = {
        "chains": 2,
        "draws": 100,
    }
    opt.optimize(
        sample_kwargs=sample_kwargs,
        approx=True,
        smc=True,
        fit_kwargs={
            "n": 10_000,
            "rel_tolerance": 0.01,
            "abs_tolerance": 0.01,
            "learning_rate": 1e-2,
        },
    )


def test_optimize_smc():
    # SMC only
    opt = Optimize(GaussModel, _DATA, max_n_clouds=1, verbose=True)
    opt.add_priors()
    opt.add_likelihood()
    sample_kwargs = {
        "chains": 2,
        "draws": 100,
    }
    opt.optimize(
        sample_kwargs=sample_kwargs,
        approx=False,
        smc=True,
    )


def test_check_chains():
    # every order of up to max_n_clouds clouds should start at least two chains
    opt = Optimize(GaussModel, _DATA, max_n_clouds=3, verbose=True)
    with pytest.warns(UserWarning, match="Use at least 12 chains"):
        opt._check_chains({"chains": 8})
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        opt._check_chains({"chains": 12})
        opt._check_chains({"chains": 8, "permute_start": False})
        opt._check_chains({"chains": 8, "init": "auto"})
