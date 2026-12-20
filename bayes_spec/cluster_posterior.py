"""
cluster_posterior.py - Utilities for clustering posterior samples with
Gaussian Mixture Models.

Copyright(C) 2024 by
Trey V. Wenger; tvwenger@gmail.com
This code is licensed under MIT license (see LICENSE for details)
"""

from typing import Iterable, Optional

import numpy as np
import xarray
from scipy.stats import mode
from sklearn.mixture import GaussianMixture


def merge_equivalent_label_orders(
    groups: list[dict], chain_lnlike: dict, bic_threshold: float = 2.0
) -> list[tuple[dict, tuple]]:
    """Merge groups of chains with different label orders if their BICs are the same within
    `bic_threshold`, since then the order of the clouds does not change how well the model fits
    the data (e.g., the clouds do not overlap, so the order is only a relabeling). All groups are
    samples of the same model, so the BIC difference is -2 times the difference of the mean
    log-likelihoods. Starting from the group with the lowest BIC, every group within `bic_threshold`
    of it is merged into it, and so on for the remaining groups. Since the merged label orders fit
    the data equally well, each merged group adopts the most common label order among its chains
    (ties go to the order with the lowest BIC).

    :param groups: Groups of chains, each a dictionary mapping a chain to its label order. Every chain
        in a group has the same label order.
    :type groups: list[dict]
    :param chain_lnlike: Mean log-likelihood of each chain
    :type chain_lnlike: dict
    :param bic_threshold: Groups whose BICs differ by less than this are merged, defaults to 2.0
    :type bic_threshold: float, optional
    :return: Merged groups, each with its adopted label order, sorted by increasing BIC
    :rtype: list[tuple[dict, tuple]]
    """
    bics = np.array(
        [-2.0 * np.mean([chain_lnlike[chain] for chain in group]) for group in groups]
    )
    merged = []
    used = set()
    for idx in np.argsort(bics, kind="stable"):
        if idx in used:
            continue
        group = dict(groups[idx])
        members = [idx]
        used.add(idx)
        for other in np.argsort(bics, kind="stable"):
            if other not in used and np.abs(bics[other] - bics[idx]) < bic_threshold:
                group.update(groups[other])
                members.append(other)
                used.add(other)
        # the most common label order (members are in increasing BIC order, so max() keeps
        # the lowest-BIC order in a tie)
        most_common = max(members, key=lambda member: len(groups[member]))
        preferred_label_order = tuple(next(iter(groups[most_common].values())))
        merged.append((group, preferred_label_order))
    return merged


def cluster_posterior(
    trace: xarray.Dataset,
    n_clusters: int,
    cluster_features: Iterable[str],
    num_gmm_samples: int = 10_000,
    max_iter: int = 1_000,
    init_params: str = "random",
    n_init: int = 10,
    kl_div_threshold: float = 0.1,
    seed: int = 1234,
    split_label_orders: bool = True,
    chain_lnlike: Optional[dict] = None,
    bic_threshold: float = 2.0,
    min_chains: int = 2,
) -> list:
    """Identify unique solutions and break the labeling degeneracy. To do so, we
    (1) fit a Gaussian Mixture Model (GMM) to the posterior samples of each chain individually.
    (2) calculate the Kullback–Leibler (KL) divergence (mean log-likelihood ratio) between
    chains. If the KD divergence is smaller than the given threshold, then both chains are
    part of the same solution. Otherwise, then each chain belongs to a different solution.
    The KL divergence is calculated from samples drawn from the fitted GMMs following the
    Monte Carlo procedure of Hershey & Olson (2007)
    (3) determine the order of the components (clouds) in each chain relative to the GMM clusters
    (the label order). If `split_label_orders` is True, chains with different label orders belong
    to different solutions, since the order of the clouds (e.g., along the line of sight) can
    change the model, unless `chain_lnlike` is given and their BICs are the same within
    `bic_threshold` (then the order does not matter, so the chains are merged into one solution).
    Otherwise, solve the labeling degeneracy by identifying the most common label order among
    chains in each solution and reordering the clouds of the other chains.

    :param trace: Posterior samples (e.g., `model.trace["posterior"].to_dataset()`)
    :type trace: xarray.Dataset
    :param n_clusters: Number of GMM clusters
    :type n_clusters: int
    :param cluster_features: Parameter names to use for clustering
    :type cluster_features: Iterable[str]
    :param num_gmm_samples: Number of samples to generate from Gaussian Mixture Model (GMM), defaults to 10_000
    :type num_gmm_samples: int, optional
    :param max_iter: Maximum number of GMM iterations, defaults to 1_000
    :type max_iter: int, optional
    :param init_params: GMM initialization strategy, defaults to "random"
    :type init_params: str, optional
    :param n_init: Number of GMM initializations, defaults to 10
    :type n_init: int, optional
    :param kl_div_threshold: Kullback-Liebler (KL) divergence threshold, defaults to 0.1
    :type kl_div_threshold: float, optional
    :param seed: Random seed, defaults to 1234
    :type seed: int, optional
    :param split_label_orders: If True, chains with different label orders belong to different
        solutions. If False, the clouds of chains with a different label order are reordered to match
        the most common label order, which assumes that the order of the clouds does not matter,
        defaults to True
    :type split_label_orders: bool, optional
    :param chain_lnlike: Mean log-likelihood of each chain (keys are the chain coordinates). If given
        and `split_label_orders` is True, groups of chains with different label orders whose BICs
        differ by less than `bic_threshold` are merged into one solution
        (see :func:`merge_equivalent_label_orders`), defaults to None
    :type chain_lnlike: Optional[dict], optional
    :param bic_threshold: BIC difference below which different label orders are equivalent, defaults to 2.0
    :type bic_threshold: float, optional
    :param min_chains: Minimum number of chains in a solution, defaults to 2
    :type min_chains: int, optional
    :return: Solutions, where each element is a dictionary containing posterior samples and other statistics
    :rtype: list
    """
    # Fit GMMs to posterior samples of each chain, generate samples from GMMs
    gmm_results = {}
    for chain in trace.chain.data:
        features = np.array(
            [trace[param].sel(chain=chain).data.flatten() for param in cluster_features]
        ).T
        gmm = GaussianMixture(
            n_components=n_clusters,
            max_iter=max_iter,
            init_params=init_params,
            n_init=n_init,
            verbose=False,
            random_state=seed,
        )
        gmm.fit(features)
        gmm_results[chain] = {"gmm": gmm, "samples": gmm.sample(num_gmm_samples)[0]}

    # Evaluate pair-wise KL divergence
    for chain1 in trace.chain.data:
        gmm_results[chain1]["kl_div"] = {}
        samples = gmm_results[chain1]["samples"]
        lnlike1 = gmm_results[chain1]["gmm"].score(samples)
        for chain2 in trace.chain.data:
            lnlike2 = gmm_results[chain2]["gmm"].score(samples)
            gmm_results[chain1]["kl_div"][chain2] = np.mean(lnlike1 - lnlike2)

    # Group unique solutions based on KL divergence
    solutions = []
    assigned_chains = []
    for chain1 in trace.chain.data:
        # skip if this chain is already assigned
        if chain1 in assigned_chains:
            continue

        # identify chains within KL divergence threshold
        good_kl_div_chains = [
            ch
            for ch, kl_div in gmm_results[chain1]["kl_div"].items()
            if kl_div < kl_div_threshold and ch not in assigned_chains
        ]

        # skip if too few chains are assigned to this solution
        if len(good_kl_div_chains) < min_chains:  # pragma: no cover
            continue

        # get label order of each chain based on this chain's GMM
        label_orders = {}
        for chain2 in good_kl_div_chains:
            features = np.array(
                [
                    trace[param].sel(chain=chain2).data.flatten()
                    for param in cluster_features
                ]
            ).T
            labels = (
                gmm_results[chain1]["gmm"].predict(features).reshape(-1, n_clusters)
            )
            label_order = mode(labels, axis=0).mode

            # ensure all labels present
            if len(np.unique(label_order)) == len(label_order):
                label_orders[chain2] = label_order

        # Chains with different label orders have the clouds in a different order.
        # Split them into different solutions, or keep them together.
        if split_label_orders:
            groups = {}
            for chain2, label_order in label_orders.items():
                groups.setdefault(tuple(label_order), {})[chain2] = label_order
            groups = list(groups.values())
            if chain_lnlike is not None and len(groups) > 1:
                # keep different label orders apart only if they fit the data differently
                groups = merge_equivalent_label_orders(
                    groups, chain_lnlike, bic_threshold=bic_threshold
                )
            else:
                groups = [(group, None) for group in groups]
        else:
            groups = [(label_orders, None)]

        for group, preferred_label_order in groups:
            # save solution only if enough chains have all labels present
            if len(group) >= min_chains:
                solution = {"label_orders": group}
                if preferred_label_order is not None:
                    solution["preferred_label_order"] = np.array(preferred_label_order)
                solutions.append(solution)

                # these chains are now assigned
                assigned_chains += list(group.keys())

    # Each solution now has the labeling degeneracy broken, in that
    # each cloud has been assigned to a unique GMM cluster. We must
    # now determine which order of GMM clusters is preferred
    good_solutions = []
    for solution in solutions:
        label_orders = np.array(
            [label_order for label_order in solution["label_orders"].values()]
        )
        unique_label_orders, counts = np.unique(
            label_orders,
            axis=0,
            return_counts=True,
        )
        if "preferred_label_order" in solution:
            # the most common label order among merged label orders that fit equally well
            solution["label_order"] = solution["preferred_label_order"]
        else:
            solution["label_order"] = unique_label_orders[np.argmax(counts)]

        # Determine the order of clouds needed to match the adopted label order.
        solution["cloud_orders"] = {}
        for chain, label_order in solution["label_orders"].items():
            xorder = np.argsort(label_order)
            solution["cloud_orders"][chain] = xorder[
                np.searchsorted(label_order[xorder], solution["label_order"])
            ]

        # Add solutions to the trace
        coords = trace.coords.copy()
        coords["chain"] = list(solution["cloud_orders"].keys())
        dims = {}
        posterior_clustered = {}
        for param, samples in trace.data_vars.items():
            if "cloud" in samples.coords:
                # break labeling degeneracy
                posterior_clustered[param] = xarray.concat(
                    [
                        samples.sel(chain=chain, cloud=cloud_order).assign_coords(
                            cloud=range(n_clusters)
                        )
                        for chain, cloud_order in solution["cloud_orders"].items()
                    ],
                    dim="chain",
                )
            else:
                posterior_clustered[param] = xarray.concat(
                    [
                        samples.sel(chain=chain)
                        for chain in solution["cloud_orders"].keys()
                    ],
                    dim="chain",
                )
            dims[param] = list(samples.dims)
        solution["posterior_clustered"] = posterior_clustered
        solution["coords"] = coords
        solution["dims"] = dims
        good_solutions.append(solution)
    return good_solutions
