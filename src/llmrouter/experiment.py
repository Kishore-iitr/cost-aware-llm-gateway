"""Shared setup of the routing experiments (train_router, eval_routing, replay): items, labels,
features, correctness and cost matrices per split, in the tier order of configs/models.yaml."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import CONFIGS, DATA, ROOT, load_yaml
from .cost import load_rates
from .data import load_frozen
from .embed import cached_encode, features
from .evaluate import escalation_matrices, sample_systems
from .labels import Labels, load_labels
from .prompts import render
from .tiers import load_systems, tier_ids

ROUTER_FILE = ROOT / "results" / "router" / "router.json"
CACHE_FILE = ROOT / "results" / "router" / "cache.json"


def gateway_config() -> dict:
    return load_yaml("gateway.yaml")


@dataclass
class Setup:
    tiers: list[str]
    think: dict[str, bool]
    top: str
    n_samples: int
    labels: Labels
    rates: dict

    @property
    def k_top(self) -> int:
        return self.tiers.index(self.top)

    def seed_systems(self) -> list[str]:
        out = []
        for t in self.tiers:
            if not self.think[t]:
                out += sample_systems(t, self.n_samples)[1:]
        return out

    @property
    def has_escalation_labels(self) -> bool:
        return all(self.labels.has(s) for s in self.seed_systems())


def load_setup() -> Setup:
    cfg = gateway_config()
    systems = load_systems()
    tiers = tier_ids()
    think = {t: systems[t].think for t in tiers}
    top = cfg["reference_tier"]
    n_samples = int(cfg["escalation"]["n_samples"])
    seeds = [s for t in tiers if not think[t] for s in sample_systems(t, n_samples)[1:]]
    labels = load_labels(tiers)
    extra = load_labels(seeds, required=False)
    labels.rows.update(extra.rows)
    labels.run_ids.update(extra.run_ids)
    if cfg["escalation"]["escalate_to"] != top:
        raise ValueError("escalation.escalate_to must be the reference tier")
    return Setup(tiers, think, top, n_samples, labels, load_rates())


@dataclass
class SplitData:
    name: str
    items: list[dict]
    prompts: list[str]
    X: np.ndarray
    correct: np.ndarray  # (n, K) bool, seed-0 reply of each tier
    cost: np.ndarray  # (n, K) GPU-seconds
    eff_correct: np.ndarray | None = None  # with the 3-sample check (R+E)
    eff_cost: np.ndarray | None = None
    escalated: np.ndarray | None = None

    @property
    def ids(self) -> list[str]:
        return [it["id"] for it in self.items]


def load_split(name: str, setup: Setup, embedder) -> SplitData:
    items = load_frozen(name, DATA, CONFIGS / "splits.lock.json")
    ids = [it["id"] for it in items]
    prompts = [render(it) for it in items]
    X = features(cached_encode(embedder, prompts), prompts)
    correct = setup.labels.correct(setup.tiers, ids)
    cost = setup.labels.gpu_seconds(setup.tiers, ids, setup.rates)
    d = SplitData(name, items, prompts, X, correct, cost)
    if setup.has_escalation_labels:
        d.eff_correct, d.eff_cost, d.escalated = escalation_matrices(
            setup.labels,
            items,
            setup.tiers,
            setup.think,
            setup.top,
            setup.rates,
            correct,
            cost,
            setup.n_samples,
        )
    return d
