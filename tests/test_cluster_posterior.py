"""
test_cluster_posterior.py - tests for cluster_posterior.py

Copyright(C) 2024 by
Trey V. Wenger; tvwenger@gmail.com
This code is licensed under MIT license (see LICENSE for details)
"""

import numpy as np
import xarray as xr

from bayes_spec.cluster_posterior import cluster_posterior


def _trace(cloud_orders, n_draws=500, seed=1234):
    """Posterior samples of two clouds (velocity -5 and 5) with the clouds of each chain in the given order."""
    rng = np.random.default_rng(seed)
    clouds = {
        "velocity": np.array([-5.0, 5.0]),
        "fwhm": np.array([2.0, 3.0]),
        "amplitude": np.array([1.0, 0.5]),
    }
    data = {}
    for name, values in clouds.items():
        samples = np.array(
            [
                values[list(order)] + 0.1 * rng.normal(size=(n_draws, 2))
                for order in cloud_orders
            ]
        )
        data[name] = (("chain", "draw", "cloud"), samples)
    data["baseline"] = (
        ("chain", "draw"),
        rng.normal(size=(len(cloud_orders), n_draws)),
    )
    return xr.Dataset(
        data,
        coords={
            "chain": np.arange(len(cloud_orders)),
            "draw": np.arange(n_draws),
            "cloud": np.arange(2),
        },
    )


def test_split_label_orders():
    # chains 0-2 have the cloud at -5 km/s first, chains 3-5 have it second
    cloud_orders = [(0, 1)] * 3 + [(1, 0)] * 3
    trace = _trace(cloud_orders)
    solutions = cluster_posterior(trace, 2, ["velocity", "fwhm"], n_init=2)
    assert len(solutions) == 2
    chains = [sorted(solution["label_orders"].keys()) for solution in solutions]
    assert chains == [[0, 1, 2], [3, 4, 5]]
    for solution in solutions:
        # every chain in a solution has the same label order, so no chain is reordered
        for cloud_order in solution["cloud_orders"].values():
            assert np.all(cloud_order == np.arange(2))
    # the two solutions have the clouds in opposite orders
    for solution, first_velocity in zip(solutions, [-5.0, 5.0]):
        velocity = solution["posterior_clustered"]["velocity"]
        assert np.allclose(
            velocity.sel(cloud=0).mean().item(), first_velocity, atol=0.1
        )


def test_merge_label_orders():
    # without splitting, the clouds of every chain are reordered to the most common order
    cloud_orders = [(0, 1)] * 4 + [(1, 0)] * 2
    trace = _trace(cloud_orders)
    solutions = cluster_posterior(
        trace, 2, ["velocity", "fwhm"], n_init=2, split_label_orders=False
    )
    assert len(solutions) == 1
    velocity = solutions[0]["posterior_clustered"]["velocity"]
    assert velocity.sizes["chain"] == 6
    assert np.allclose(velocity.sel(cloud=0).mean("draw"), -5.0, atol=0.1)
    assert np.allclose(velocity.sel(cloud=1).mean("draw"), 5.0, atol=0.1)


def test_min_chains():
    # a single chain with a different order is dropped unless min_chains = 1
    cloud_orders = [(0, 1)] * 3 + [(1, 0)]
    trace = _trace(cloud_orders)
    solutions = cluster_posterior(trace, 2, ["velocity", "fwhm"], n_init=2)
    assert len(solutions) == 1
    assert sorted(solutions[0]["label_orders"].keys()) == [0, 1, 2]
    solutions = cluster_posterior(
        trace, 2, ["velocity", "fwhm"], n_init=2, min_chains=1
    )
    assert len(solutions) == 2
    assert list(solutions[1]["label_orders"].keys()) == [3]


def test_merge_equivalent_label_orders():
    # chains 0-2 and 3-5 have the clouds in opposite orders
    cloud_orders = [(0, 1)] * 3 + [(1, 0)] * 3
    trace = _trace(cloud_orders)

    # the same fit (BIC difference 0.6): the order does not matter, so one solution, with the
    # clouds in the most common order (a tie, so the order of the lower-BIC chains 0-2)
    chain_lnlike = {0: -100.0, 1: -100.0, 2: -100.0, 3: -100.3, 4: -100.3, 5: -100.3}
    solutions = cluster_posterior(
        trace, 2, ["velocity", "fwhm"], n_init=2, chain_lnlike=chain_lnlike
    )
    assert len(solutions) == 1
    velocity = solutions[0]["posterior_clustered"]["velocity"]
    assert velocity.sizes["chain"] == 6
    assert np.allclose(velocity.sel(cloud=0).mean("draw"), -5.0, atol=0.1)

    # now chains 3-5 have the lower BIC, so their order wins the tie
    chain_lnlike = {0: -100.3, 1: -100.3, 2: -100.3, 3: -100.0, 4: -100.0, 5: -100.0}
    solutions = cluster_posterior(
        trace, 2, ["velocity", "fwhm"], n_init=2, chain_lnlike=chain_lnlike
    )
    assert len(solutions) == 1
    velocity = solutions[0]["posterior_clustered"]["velocity"]
    assert np.allclose(velocity.sel(cloud=0).mean("draw"), 5.0, atol=0.1)

    # a different fit (BIC difference 20): the order matters, so two solutions
    chain_lnlike = {0: -100.0, 1: -100.0, 2: -100.0, 3: -110.0, 4: -110.0, 5: -110.0}
    solutions = cluster_posterior(
        trace, 2, ["velocity", "fwhm"], n_init=2, chain_lnlike=chain_lnlike
    )
    assert len(solutions) == 2

    # a larger threshold merges them
    solutions = cluster_posterior(
        trace,
        2,
        ["velocity", "fwhm"],
        n_init=2,
        chain_lnlike=chain_lnlike,
        bic_threshold=30.0,
    )
    assert len(solutions) == 1


def test_merge_adopts_most_common_label_order():
    # chains 0-1 have the lower BIC, but chains 2-5 (the other order) are more common, and the
    # orders fit equally well (BIC difference 0.6), so the most common order is adopted
    cloud_orders = [(0, 1)] * 2 + [(1, 0)] * 4
    trace = _trace(cloud_orders)
    chain_lnlike = {0: -100.0, 1: -100.0, 2: -100.3, 3: -100.3, 4: -100.3, 5: -100.3}
    solutions = cluster_posterior(
        trace, 2, ["velocity", "fwhm"], n_init=2, chain_lnlike=chain_lnlike
    )
    assert len(solutions) == 1
    assert tuple(solutions[0]["label_order"]) == tuple(solutions[0]["label_orders"][2])
    velocity = solutions[0]["posterior_clustered"]["velocity"]
    assert velocity.sizes["chain"] == 6
    assert np.allclose(velocity.sel(cloud=0).mean("draw"), 5.0, atol=0.1)


def test_merge_equivalent_label_orders_groups():
    from bayes_spec.cluster_posterior import merge_equivalent_label_orders

    a, b, c = np.array([0, 1, 2]), np.array([1, 0, 2]), np.array([2, 1, 0])
    groups = [{0: a, 1: a}, {2: b, 3: b}, {4: c, 5: c}]
    # groups 0 and 2 fit the same, group 1 is worse
    chain_lnlike = {0: -50.0, 1: -50.0, 2: -60.0, 3: -60.0, 4: -50.5, 5: -50.5}
    merged = merge_equivalent_label_orders(groups, chain_lnlike, bic_threshold=2.0)
    assert len(merged) == 2
    group, preferred = merged[0]
    assert sorted(group.keys()) == [0, 1, 4, 5]
    assert preferred == (0, 1, 2)
    group, preferred = merged[1]
    assert sorted(group.keys()) == [2, 3]
    assert preferred == (1, 0, 2)

    # with more chains in the order of group 2, its order is adopted
    groups = [{0: a, 1: a}, {2: b, 3: b}, {4: c, 5: c, 6: c}]
    chain_lnlike[6] = -50.5
    merged = merge_equivalent_label_orders(groups, chain_lnlike, bic_threshold=2.0)
    group, preferred = merged[0]
    assert sorted(group.keys()) == [0, 1, 4, 5, 6]
    assert preferred == (2, 1, 0)
