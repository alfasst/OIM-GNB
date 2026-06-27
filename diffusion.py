# diffusion.py
# ---------------------------------------------------------------------------
# Independent Cascade (IC) simulator for OIM experiments.
#
# Two distinct roles:
#
#   1. ONLINE  — run_ic_cascade(sim_graph, seed_set)
#                Called once per round during simulation.
#                Returns the activated set A_t that the agent observes.
#                Single deterministic cascade draw (one MC sample).
#
#   2. OFFLINE — estimate_spread(sim_graph, seed_set, n_samples)
#                Called for evaluation only — never seen by the agent.
#                Averages influence spread over n_samples MC draws.
#                Used to compute ground-truth reward for regret calculation.
#
# IC model recap:
#   - Each directed edge (u->v) carries activation probability p(u,v).
#   - A seed node is active from round 0.
#   - Each active node u gets exactly ONE attempt to activate each
#     inactive neighbour v: succeeds with probability p(u,v).
#   - Cascade terminates when no new activations occur.
#   - Fully observable: the entire activated set A_t is returned.
# ---------------------------------------------------------------------------

import numpy as np
from collections import deque
from typing import List, Set


# ---------------------------------------------------------------------------
# Core: single IC cascade
# ---------------------------------------------------------------------------

def run_ic_cascade(sim_graph: dict, seed_set: List[int]) -> Set[int]:
    """
    Run one Independent Cascade starting from seed_set.

    Parameters
    ----------
    sim_graph : dict
        Unified sim_graph produced by network_loader.build_sim_graph().
        Must contain 'adj_lists' and 'weight_matrix'.
    seed_set : list[int]
        Node indices to activate at time 0.

    Returns
    -------
    activated : set[int]
        All nodes activated during the cascade, INCLUDING the seed nodes.
        This is the fully-observable signal returned to the agent each round.
    """
    adj_lists     = sim_graph['adj_lists']
    weight_matrix = sim_graph['weight_matrix']

    activated = set(seed_set)
    frontier  = deque(seed_set)   # nodes that were just activated; need to attempt spread

    while frontier:
        u = frontier.popleft()
        for v in adj_lists[u]:
            if v in activated:
                continue
            p = weight_matrix.get((u, v), 0.0)
            if np.random.random() < p:
                activated.add(v)
                frontier.append(v)

    return activated


# ---------------------------------------------------------------------------
# Offline oracle: Monte Carlo spread estimation
# ---------------------------------------------------------------------------

def estimate_spread(sim_graph: dict,
                    seed_set: List[int],
                    n_samples: int = None) -> float:
    """
    Estimate the expected influence spread of seed_set via Monte Carlo.

    This is the EVALUATION oracle — it is NEVER called by the agent during
    online learning. Used in simulation.py to compute the ground-truth
    spread for regret calculation.

    Parameters
    ----------
    sim_graph : dict
    seed_set  : list[int]
    n_samples : int
        Number of MC cascade draws. Defaults to config.IC_MC_SAMPLES.
        Higher = more accurate but slower. 1000 for dev, 10000 for paper results.

    Returns
    -------
    float
        Mean number of activated nodes across n_samples cascades,
        including seeds.
    """
    import config
    if n_samples is None:
        n_samples = config.IC_MC_SAMPLES

    if not seed_set:
        return 0.0

    total = 0
    for _ in range(n_samples):
        total += len(run_ic_cascade(sim_graph, seed_set))
    return total / n_samples


# ---------------------------------------------------------------------------
# Reward attribution: per-seed contribution
# ---------------------------------------------------------------------------

def attribute_spread(sim_graph: dict,
                     seed_set: List[int],
                     activated: Set[int]) -> dict:
    """
    Attribute the observed activation A_t back to individual seed nodes.
    Used by gnb.py to compute per-node (success, failure) bandit feedback.

    Attribution rule (marginal contribution proxy):
        For each seed u, count the nodes in A_t reachable from u
        through the subgraph of A_t — i.e. nodes that u could have
        causally reached given what actually activated.

    This is a proxy, not the true Shapley value, but it is:
        - O(|A_t| * k) — fast enough for online use
        - Unbiased in the sense that high-yield seeds consistently
          score higher than low-yield ones across rounds
        - Consistent with node-level semi-bandit feedback literature

    Parameters
    ----------
    sim_graph : dict
    seed_set  : list[int]
    activated : set[int]
        The activated set returned by run_ic_cascade().

    Returns
    -------
    dict[int -> dict]
        {
          node_id: {
            'successes': int,   # nodes in A_t reachable from this seed
            'failures' : int,   # (|A_t| - 1) - successes  [max possible - reached]
          }
        }

    Notes
    -----
    'failures' is defined as (|A_t| - 1) - successes rather than
    (n_nodes - |A_t|) because the agent only "failed" to reach nodes
    that *did* activate under some other path — it had no chance at
    nodes that simply weren't activated at all this round.
    This keeps the Beta distribution well-calibrated across sparse cascades.
    """
    adj_lists = sim_graph['adj_lists']
    activated_frozen = frozenset(activated)
    attribution = {}

    for u in seed_set:
        reachable = _bfs_within_activated(u, adj_lists, activated_frozen)
        reachable.discard(u)            # don't count seed itself
        successes = len(reachable)
        failures  = max((len(activated) - 1) - successes, 0)
        attribution[u] = {
            'successes': successes,
            'failures' : failures,
        }

    return attribution


def _bfs_within_activated(start: int,
                           adj_lists: list,
                           activated: frozenset) -> Set[int]:
    """
    BFS from `start` restricted to nodes in `activated`.
    Returns all reachable nodes including `start`.
    """
    visited = {start}
    queue   = deque([start])
    while queue:
        u = queue.popleft()
        for v in adj_lists[u]:
            if v in activated and v not in visited:
                visited.add(v)
                queue.append(v)
    return visited


# ---------------------------------------------------------------------------
# Regret helpers
# ---------------------------------------------------------------------------

def compute_round_regret(optimal_spread: float, actual_spread: float) -> float:
    """
    Instantaneous regret for one round.
    optimal_spread: E[sigma(S*)]  — from offline oracle on best known seed set
    actual_spread : E[sigma(S_t)] — MC estimate for the agent's chosen seed set
    """
    return max(optimal_spread - actual_spread, 0.0)


def compute_optimal_spread_greedy(sim_graph: dict,
                                  k: int,
                                  n_samples: int = None) -> float:
    """
    Greedy approximation of optimal spread (the 1 - 1/e oracle).
    Used ONCE at experiment start to set the regret baseline.

    Greedy IM: at each step, add the node with highest marginal
    spread gain to the seed set. Guaranteed (1-1/e) ≈ 0.63 approximation.

    For large graphs (NetPHY, DBLP) this is slow — consider running once
    and caching the result. For NetHEPT-scale this is fast enough.

    Parameters
    ----------
    sim_graph : dict
    k         : int — budget (seed set size)
    n_samples : int — MC samples per candidate evaluation

    Returns
    -------
    float — estimated optimal influence spread
    """
    import config
    if n_samples is None:
        n_samples = config.IC_MC_SAMPLES

    n_nodes  = sim_graph['n_nodes']
    seed_set = []
    current_spread = 0.0

    for _ in range(k):
        best_gain = -1.0
        best_node = -1

        candidates = [v for v in range(n_nodes) if v not in seed_set]

        for v in candidates:
            trial_set   = seed_set + [v]
            trial_spread = estimate_spread(sim_graph, trial_set, n_samples)
            gain = trial_spread - current_spread
            if gain > best_gain:
                best_gain = gain
                best_node = v

        seed_set.append(best_node)
        current_spread += best_gain
        print(f"  Greedy oracle: added node {best_node} "
              f"(marginal gain={best_gain:.2f}, total={current_spread:.2f})")

    return current_spread


# ---------------------------------------------------------------------------
# CLI — quick sanity check
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    import config
    from network_loader import build_sim_graph

    print("=== diffusion.py sanity check ===\n")

    net_cfg  = config.SYNTHETIC_NETWORKS[0]   # ER-300
    sg       = build_sim_graph(net_cfg)
    n        = sg['n_nodes']

    # Pick 5 random seeds
    seeds = list(np.random.choice(n, size=5, replace=False))
    print(f"Seed set: {seeds}")

    # Single cascade
    activated = run_ic_cascade(sg, seeds)
    print(f"Single cascade spread : {len(activated)} / {n} nodes")

    # MC estimate
    mean_spread = estimate_spread(sg, seeds, n_samples=500)
    print(f"MC spread (500 draws) : {mean_spread:.2f}")

    # Attribution
    attr = attribute_spread(sg, seeds, activated)
    print("\nPer-seed attribution:")
    for node, counts in attr.items():
        print(f"  node {node:3d} -> successes={counts['successes']:3d}  "
              f"failures={counts['failures']:3d}")

    # Greedy oracle (small graph, fast)
    print("\nGreedy oracle (k=5, 200 samples):")
    opt = compute_optimal_spread_greedy(sg, k=5, n_samples=200)
    print(f"Oracle spread: {opt:.2f}")
