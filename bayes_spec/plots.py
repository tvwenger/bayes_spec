"""
plots.py - Plotting helper utilities.

Copyright(C) 2024 by
Trey V. Wenger; tvwenger@gmail.com
This code is licensed under MIT license (see LICENSE for details)
"""

from typing import Optional, Iterable

import arviz as az

from matplotlib.axes import Axes
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from bayes_spec import SpecData


def plot_traces(posterior: xr.DataTree, var_names: list[str]) -> az.PlotCollection:
    """Helper function to generate trace plots of posterior samples

    :param posterior: Posterior samples (e.g., `model.trace.solution_0`)
    :type posterior: xr.DataTree
    :param var_names: Parameters to plot
    :type var_names: list[str]
    :return: ArviZ plot collection
    :rtype: az.PlotCollection
    """
    with az.rc_context(rc={"plot.max_subplots": None}):
        pc = az.plot_trace_dist(
            posterior, var_names=var_names, group=posterior.name
        )
    return pc


def plot_predictive(
    data: dict[str, SpecData],
    predictive: xr.DataTree,
) -> Iterable[Axes]:
    """Helper function to generate posterior predictive check plots.

    :param data: Data sets, where the key defines the name of the dataset.
    :type data: dict[str, SpecData]
    :param predictive: Predictive samples (e.g., `posterior.posterior_predictive`)
    :type predictive: xr.DataTree
    :return: `matplotlib` `Axes`
    :rtype: Axes
    """
    fig, axes = plt.subplots(len(data), squeeze=False, layout="constrained")
    num_chains = len(predictive.chain)

    # Loop over datasets
    for idx, (key, dataset) in enumerate(data.items()):
        color = iter(plt.cm.rainbow(np.linspace(0, 1, num_chains)))
        # Loop over chains
        for chain in predictive.chain:
            c = next(color)
            # plot predictives
            outcomes = predictive[key].sel(chain=chain).data
            axes[idx][0].step(
                dataset.spectral,
                outcomes.T,
                where="mid",
                linestyle="-",
                color=c,
                alpha=0.5,
                linewidth=2,
            )

        # plot data
        axes[idx][0].step(
            dataset.spectral,
            dataset.brightness,
            where="mid",
            color="k",
            linestyle="-",
        )
        axes[idx][0].set_xlabel(dataset.xlabel)
        axes[idx][0].set_ylabel(dataset.ylabel)
    return axes


def plot_pair(
    trace: xr.DataTree,
    var_names: list[str],
    combine_dims: Optional[list[str]] = None,
    labeller: Optional[az.labels.MapLabeller] = None,
    kind: str = "scatter",
    reference_values: Optional[dict] = None,
    **kwargs,
) -> az.PlotMatrix:
    """Helper function to generate sample pair plots.

    :param trace: Samples (e.g., `model.trace.solution_0`)
    :type trace: xr.DataTree
    :param var_names: Parameter names to plot
    :type var_names: list[str]
    :param combine_dims: Dimensions to combine, by default None == []
    :type combine_dims: Optional[list[str]]
    :param labeller: `arviz` labeller, defaults to None
    :type labeller: Optional[az.labels.MapLabeller], optional
    :param kind: plot kind, one of "scatter" or "kde", defaults to "scatter"
    :type kind: str
    :param reference_values: highlight reference values, defaults to None
    :type reference_values: Optional[dict], optional
    :param `**kwargs`: Additional arguments passed to :func:`arviz.plot_pair`
    :return: ArviZ plot matrix
    :rtype: az.PlotMatrix
    """
    visuals = {"dist": {"color": "k"}}
    if kind == "scatter":
        visuals["scatter"] = {"color": "k", "alpha": 0.1, "marker": "."}
    elif kind == "kde":
        visuals["scatter"] = False
        visuals["contourf"] = {"cmap": "Grays"}
        visuals["contour"] = {"color": "k"}
    else:
        raise ValueError(f"kind must be 'scatter' or 'kde', not {kind}")
    combine_dims = [] if combine_dims is None else list(combine_dims)

    with az.rc_context(rc={"plot.max_subplots": None}):
        pc = az.plot_pair(
            trace,
            var_names=var_names,
            group=trace.name,
            sample_dims=["chain", "draw"] + combine_dims,
            labeller=labeller,
            levels=[0.3, 0.6, 0.9],  # 30%, 60%, and 90% contours
            visuals=visuals,
            **kwargs,
        )

    # reference values with the same shape as the samples, in var_names order
    refs = xr.Dataset(
        {
            name: xr.zeros_like(trace[name].isel(chain=0, draw=0, drop=True))
            + reference_values[name]
            for name in var_names
            if reference_values is not None and name in reference_values
        }
    )
    if len(refs.data_vars) > 0:
        pc.map_triangle(
            _plot_reference,
            data=refs,
            triangle="lower",
            ignore_aes=pc.aes_set,
            store_artist=False,
        )
    return pc


def _plot_reference(da_x, da_y, target):
    """Plot reference values on a pair plot panel."""
    da_x, da_y = xr.broadcast(
        da_x.reset_coords(drop=True), da_y.reset_coords(drop=True)
    )
    x = da_x.values.ravel()
    y = da_y.transpose(*da_x.dims).values.ravel()
    target.plot(x, y, "ro", markersize=10)
