"""
test_plots.py - Unit tests for bayes_spec plotting
functions

Copyright(C) 2024 by
Trey V. Wenger; tvwenger@gmail.com
This code is licensed under MIT license (see LICENSE for details)
"""

import numpy as np
import arviz as az
import pytest

from matplotlib.axes import Axes

from bayes_spec import SpecData
from bayes_spec.plots import plot_predictive, plot_pair, plot_traces, plot_ranks
from bayes_spec.models import GaussModel

_RNG = np.random.RandomState(seed=1234)


def test_plots():
    # Simulate single-component model
    noise = 1.0
    spectral = np.linspace(-100.0, 100.0, 1000)
    brightness = noise * _RNG.randn(1000)
    data = {"observation": SpecData(spectral, brightness, noise)}
    params = {
        "line_area": [1000.0],
        "fwhm": [25.0],
        "velocity": [10.0],
        "baseline_observation_norm": [0.0],
    }
    model = GaussModel(data, 1, baseline_degree=0, seed=1234, verbose=True)
    model.add_priors()
    model.add_likelihood()
    brightness = model.model["observation"].eval(params)

    # Test plotting functions
    data = {"observation": SpecData(spectral, brightness, noise)}
    model = GaussModel(data, 1, baseline_degree=0, seed=1234, verbose=True)
    model.add_priors()
    model.add_likelihood()
    model.sample(
        chains=2,
        cores=2,
        init_kwargs={
            "rel_tolerance": 0.01,
            "abs_tolerance": 0.1,
            "learning_rate": 1e-2,
        },
    )
    model.solve()
    posterior = model.sample_posterior_predictive()
    assert isinstance(
        plot_predictive(model.data, posterior.posterior_predictive).ravel()[0], Axes
    )
    assert isinstance(
        plot_pair(
            model.trace.solution_0,
            model.cloud_deterministics,
            combine_dims=["cloud"],
            labeller=model.labeller,
            kind="kde",
            reference_values={"fwhm": [25.0], "velocity": 10.0},
        ),
        az.PlotMatrix,
    )
    assert isinstance(
        plot_pair(
            model.trace.solution_0,
            model.cloud_deterministics,
            combine_dims=["cloud"],
            labeller=model.labeller,
            kind="scatter",
            reference_values={"fwhm": [25.0], "velocity": 10.0},
        ),
        az.PlotMatrix,
    )
    # user-defined contour levels
    assert isinstance(
        plot_pair(
            model.trace.solution_0,
            ["fwhm", "velocity"],
            combine_dims=["cloud"],
            kind="kde",
            levels=[0.94, 0.5, 0.8],
        ),
        az.PlotMatrix,
    )
    # samples outside of the outermost contour
    assert isinstance(
        plot_pair(
            model.trace.solution_0,
            ["fwhm", "velocity"],
            combine_dims=["cloud"],
            kind="kde",
            outliers=True,
            outlier_kwargs={"color": "b"},
        ),
        az.PlotMatrix,
    )
    with pytest.raises(ValueError):
        plot_pair(
            model.trace.solution_0, ["fwhm", "velocity"], kind="kde", levels=[0.5, 1.2]
        )
    # figure size follows the number of panels, not the dimensions of unplotted variables
    pc = plot_pair(model.trace.solution_0, ["fwhm", "velocity"], combine_dims=["cloud"])
    assert np.allclose(pc.get_viz("figure").get_size_inches(), [4.0, 4.0])
    pc = plot_pair(
        model.trace.solution_0, ["fwhm", "velocity", "baseline_observation_norm"]
    )
    assert np.allclose(pc.get_viz("figure").get_size_inches(), [6.0, 6.0])
    assert isinstance(
        plot_traces(model.trace.solution_0, model.cloud_deterministics),
        az.PlotCollection,
    )
    assert isinstance(
        plot_ranks(model.trace.solution_0, model.cloud_deterministics),
        az.PlotCollection,
    )
