from __future__ import annotations

from copy import deepcopy
from typing import Dict, List


def build_standard_ablation_methods(base_method: Dict[str, object]) -> List[Dict[str, object]]:
    methods: List[Dict[str, object]] = []

    no_accept = deepcopy(base_method)
    no_accept["name"] = f"{base_method['name']}_no_accept_filter"
    no_accept["accept_if_improves"] = False
    methods.append(no_accept)

    no_rollout = deepcopy(base_method)
    no_rollout["name"] = f"{base_method['name']}_single_rollout"
    no_rollout.setdefault("rollout", {})["num_rollouts"] = 1
    methods.append(no_rollout)

    l2_norm = deepcopy(base_method)
    l2_norm["name"] = f"{base_method['name']}_l2_norm"
    l2_norm.setdefault("vector", {})["scaling_method"] = "l2_norm"
    methods.append(l2_norm)

    last_n = deepcopy(base_method)
    last_n["name"] = f"{base_method['name']}_last_n"
    last_n.setdefault("vector", {})["layer_scope"] = "last_n"
    methods.append(last_n)

    no_group = deepcopy(base_method)
    no_group["name"] = f"{base_method['name']}_no_grouped_norm"
    no_group.setdefault("vector", {})["grouped_normalization"] = False
    methods.append(no_group)

    low_retrieval = deepcopy(base_method)
    low_retrieval["name"] = f"{base_method['name']}_top1"
    low_retrieval["retrieval_top_k"] = 1
    methods.append(low_retrieval)

    return methods
