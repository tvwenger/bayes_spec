"""
plots.py - Plotting helper utilities.

Copyright(C) 2024 by
Trey V. Wenger; tvwenger@gmail.com
This code is licensed under MIT license (see LICENSE for details)
"""

from typing import Optional, Iterable

import arviz as az
from arviz_plots.visuals import labelled_x
from arviz_stats import kde2d
from arviz_base.labels import BaseLabeller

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
    with plt.rc_context({"figure.constrained_layout.use": True}):
        with az.rc_context(rc={"plot.max_subplots": None}):
            pc = az.plot_trace_dist(
                posterior,
                var_names=var_names,
                group=posterior.name,
                visuals={"label": False},
            )
            pc.map(
                labelled_x,
                "xlabel_dist",
                coords={"column": "dist"},
                subset_info=True,
                labeller=BaseLabeller(),
                ignore_aes=pc.aes_set,
            )
    return pc


def plot_ranks(posterior: xr.DataTree, var_names: list[str]) -> az.PlotCollection:
    """Helper function to generate rank plots of posterior samples

    :param posterior: Posterior samples (e.g., `model.trace.solution_0`)
    :type posterior: xr.DataTree
    :param var_names: Parameters to plot
    :type var_names: list[str]
    :return: ArviZ plot collection
    :rtype: az.PlotCollection
    """
    with plt.rc_context(
        {
            "figure.constrained_layout.use": True,
            "text.usetex": False,
        }
    ):
        with az.rc_context(rc={"plot.max_subplots": None}):
            pc = az.plot_rank_dist(
                posterior.to_dataset().assign_coords(
                    chain=np.arange(posterior.sizes["chain"])
                ),
                var_names=var_names,
                group=posterior.name,
                visuals={"label": False},
                compact=False,
            )
            pc.map(
                labelled_x,
                "xlabel_dist",
                coords={"column": "dist"},
                subset_info=True,
                labeller=BaseLabeller(),
                ignore_aes=pc.aes_set,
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
    levels: Iterable[float] = (0.3, 0.6, 0.9),
    outliers: bool = False,
    outlier_kwargs: Optional[dict] = None,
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
    :param levels: Probability levels of the contours when `kind="kde"`, each between
        0 and 1, defaults to (0.3, 0.6, 0.9) (30%, 60%, and 90% contours)
    :type levels: Iterable[float], optional
    :param outliers: If True and `kind="kde"`, plot the samples that fall outside of the
        outermost contour as points, defaults to False
    :type outliers: bool, optional
    :param outlier_kwargs: Keyword arguments passed to :func:`matplotlib.axes.Axes.plot`
        for the outlier points, defaults to None (small, rasterized black points)
    :type outlier_kwargs: Optional[dict], optional
    :param `**kwargs`: Additional arguments passed to :func:`arviz.plot_pair`
    :return: ArviZ plot matrix
    :rtype: az.PlotMatrix
    """
    visuals = {"dist": {"color": "k"}, "label": False}
    if kind == "scatter":
        visuals["scatter"] = {"color": "k", "alpha": 0.1, "marker": "."}
    elif kind == "kde":
        visuals["scatter"] = False
        visuals["contourf"] = {"cmap": "Grays"}
        visuals["contour"] = {"color": "k"}
    else:  # pragma: no cover
        raise ValueError(f"kind must be 'scatter' or 'kde', not {kind}")
    levels = sorted(float(level) for level in levels)
    if len(levels) == 0 or not all(0.0 < level < 1.0 for level in levels):
        raise ValueError(f"levels must be between 0 and 1, not {levels}")
    combine_dims = [] if combine_dims is None else list(combine_dims)

    # one row/column per element of each variable along its non-sample dimensions
    # (e.g., one per cloud when the cloud dimension is not combined)
    sample_dims = ["chain", "draw"] + combine_dims
    n_panels = sum(
        int(
            np.prod(
                [
                    length
                    for dim, length in trace[name].sizes.items()
                    if dim not in sample_dims
                ]
            )
        )
        for name in var_names
    )
    size = int(1.5 * (n_panels + 1))
    textsize = int(np.sqrt(size)) + 8

    with plt.rc_context(
        {
            "figure.constrained_layout.use": True,
            "axes.grid": False,
            "axes.xmargin": 0,
            "axes.ymargin": 0,
            "font.size": textsize,
            "xtick.labelsize": textsize,
            "ytick.labelsize": textsize,
        }
    ):
        with az.rc_context(rc={"plot.max_subplots": None}):
            pc = az.plot_pair(
                trace,
                var_names=var_names,
                group=trace.name,
                sample_dims=sample_dims,
                labeller=labeller,
                levels=levels,
                visuals=visuals,
                marginal=False,
                figure_kwargs={"figsize": (size, size)},
                **kwargs,
            )

    # hide the empty diagonal panels
    pc.map(
        lambda da, target: target.set_axis_off(),
        ignore_aes=pc.aes_set,
        store_artist=False,
    )
    # collapse the top row and right column, which only hold diagonal panels
    fig = pc.get_viz("figure")
    gridspec = fig.axes[0].get_subplotspec().get_gridspec()
    n = gridspec.nrows
    gridspec.set_height_ratios([0.001] + [1] * (n - 1))
    gridspec.set_width_ratios([1] * (n - 1) + [0.001])

    # axis labels on the bottom row and left column
    pc.map_triangle(
        _label_axes,
        triangle="lower",
        subset_info=True,
        labeller=az.labels.BaseLabeller() if labeller is None else labeller,
        ignore_aes=pc.aes_set,
        store_artist=False,
    )

    # samples outside of the outermost contour
    if outliers and kind == "kde":
        pc.map_triangle(
            _plot_outliers,
            triangle="lower",
            sample_dims=sample_dims,
            level=max(levels),
            ignore_aes=pc.aes_set,
            store_artist=False,
            **({} if outlier_kwargs is None else outlier_kwargs),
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


def _label_axes(
    da_x, da_y, target, var_name_x, sel_x, isel_x, var_name_y, sel_y, isel_y, labeller
):
    """Label both axes, then keep only the labels on the outer edge of the grid."""
    target.set_xlabel(labeller.make_label_flat(var_name_x, sel_x, isel_x))
    target.set_ylabel(labeller.make_label_flat(var_name_y, sel_y, isel_y))
    target.label_outer()


def _plot_outliers(da_x, da_y, target, sample_dims=None, level=0.9, **kwargs):
    """Plot the samples outside of the outermost KDE contour on a pair plot panel.

    The KDE and contour level are computed exactly as :func:`arviz.plot_pair` does, and
    the density at each sample is bilinearly interpolated from the KDE grid.
    """
    result = kde2d(da_x, da_y, dim=sample_dims, hdi_probs=[level])
    density = np.asarray(result["density"].values, dtype=float)
    x_coords = np.asarray(result["x_coords"].values, dtype=float)
    y_coords = np.asarray(result["y_coords"].values, dtype=float)
    threshold = float(np.ravel(result["contours"].values)[0])
    dx = x_coords[1] - x_coords[0]
    dy = y_coords[1] - y_coords[0]
    if not (dx > 0.0 and dy > 0.0):  # pragma: no cover
        return  # degenerate samples

    da_x, da_y = xr.broadcast(
        da_x.reset_coords(drop=True), da_y.reset_coords(drop=True)
    )
    x = da_x.values.ravel()
    y = da_y.transpose(*da_x.dims).values.ravel()
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]

    # bilinear interpolation of the density at each sample
    fx = np.clip((x - x_coords[0]) / dx, 0.0, len(x_coords) - 1.0)
    fy = np.clip((y - y_coords[0]) / dy, 0.0, len(y_coords) - 1.0)
    ix = np.minimum(fx.astype(int), len(x_coords) - 2)
    iy = np.minimum(fy.astype(int), len(y_coords) - 2)
    tx, ty = fx - ix, fy - iy
    sample_density = (
        (1.0 - tx) * (1.0 - ty) * density[ix, iy]
        + tx * (1.0 - ty) * density[ix + 1, iy]
        + (1.0 - tx) * ty * density[ix, iy + 1]
        + tx * ty * density[ix + 1, iy + 1]
    )
    outside = sample_density < threshold

    plot_kwargs = {
        "color": "k",
        "marker": ".",
        "markersize": 2,
        "alpha": 0.5,
        "linestyle": "none",
        "rasterized": True,
        "zorder": 0,
    }
    plot_kwargs.update(kwargs)
    target.plot(x[outside], y[outside], **plot_kwargs)


def _plot_reference(da_x, da_y, target):
    """Plot reference values on a pair plot panel."""
    da_x, da_y = xr.broadcast(
        da_x.reset_coords(drop=True), da_y.reset_coords(drop=True)
    )
    x = da_x.values.ravel()
    y = da_y.transpose(*da_x.dims).values.ravel()
    target.plot(x, y, "ro", markersize=10, markeredgecolor="k")
