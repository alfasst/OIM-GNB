# diffusion.py
# ---------------------------------------------------------------------------
# Independent Cascade (IC) simulator for OIM experiments.
#
# Three roles:
#
#   1. ONLINE  — run_ic_cascade(sim_graph, seed_set)
#                Single stochastic cascade draw per round.
#                Returns the activated set A_t the agent observes.
#
#   2. OFFLINE — estimate_spread(sim_graph, seed_set, n_samples)
#                MC average over n_samples draws. Evaluation only.
#                Never called by the agent during learning.
#
#   3. ORACLE  — compute_optimal_spread_greedy(sim_graph, k, n_samples)
#                CELF-accelerated greedy IM oracle.
#                Called once per (network, k) pair; result cached by main.py.
#
# CELF (Cost-Effective Lazy Forward)
# -----------------------------------
# Standard greedy IM re-evaluates every candidate at every step: O(k*N*MC).
# For ER-300, k=10, N=300, MC=1000 that is 3M cascade simulations.
#
# CELF exploits submodularity: if a node's marginal gain at step i-1
# is less than the current best candidate's gain at step i, it cannot
# be the best at step i either (gains can only decrease). So we skip
# re-evaluating it until it becomes relevant again.
#
# In practice CELF evaluates ~2-5% of candidates instead of 100%,
# giving a 20-50x speedup with identical output to standard greedy.
#
# Reference: Leskovec et al., "Cost-effective outbreak detection in
# networks", KDD 2007.
# ---------------------------------------------------------------------------

import numpy as np
import heapq
from collections import deque
from typing import List, Set, Tuple


# ---------------------------------------------------------------------------
# 1. Online: single IC cascade
# ---------------------------------------------------------------------------

def run_ic_cascade(sim_graph: dict, seed_set: List[int]) -> Set[int]:
    """
    Run one Independent Cascade from seed_set.

    Uses pre-built adj_lists and weight_matrix from sim_graph for
    fast traversal — no dict key construction in the hot path.

    Returns
    -------
    set[int] — all activated nodes including seeds.
    """
    adj_lists     = sim_graph['adj_lists']
    weight_matrix = sim_graph['weight_matrix']

    activated = set(seed_set)
    frontier  = deque(seed_set)

    while frontier:
        u = frontier.popleft()
        for v in adj_lists[u]:
            if v in activated:
                continue
            if np.random.random() < weight_matrix.get((u, v), 0.0):
                activated.add(v)
                frontier.append(v)

    return activated


# ---------------------------------------------------------------------------
# 2. Offline: MC spread estimation
# ---------------------------------------------------------------------------

def estimate_spread(sim_graph: dict,
                    seed_set:  List[int],
                    n_samples: int = None) -> float:
    """
    MC estimate of expected influence spread E[|A_t|] for seed_set.
    Evaluation oracle only — never called by the agent.

    n_samples defaults to config.IC_MC_SAMPLES.
    Use 100-200 for dev speed, 1000+ for paper results.
    """
    import config
    if n_samples is None:
        n_samples = config.IC_MC_SAMPLES

    if not seed_set:
        return 0.0

    total = sum(len(run_ic_cascade(sim_graph, seed_set))
                for _ in range(n_samples))
    return total / n_samples


# ---------------------------------------------------------------------------
# 3. Oracle: CELF-accelerated greedy IM
# ---------------------------------------------------------------------------

def compute_optimal_spread_greedy(sim_graph: dict,
                                  k:         int,
                                  n_samples: int = None) -> float:
    """
    CELF-accelerated greedy approximation of optimal influence spread.

    Produces the same (1-1/e) approximation as standard greedy but
    evaluates only ~2-5% of candidates per step instead of all N,
    giving a 20-50x speedup.

    CELF algorithm
    --------------
    Maintain a max-heap keyed by marginal gain. Each entry stores
    (gain, node, last_updated_step). At each greedy step:
      1. Pop the top entry.
      2. If last_updated == current_step: it is "fresh" — select it.
      3. Otherwise: re-evaluate its marginal gain against the current
         seed set and push it back. Its gain can only have decreased
         (submodularity), so it will naturally sink in the heap if
         something else is better.

    Parameters
    ----------
    sim_graph : dict
    k         : int  — seed budget
    n_samples : int  — MC samples per marginal gain evaluation
                       Use 100-200 for oracle during dev; 500+ for paper.

    Returns
    -------
    float — estimated optimal spread of the greedy seed set
    """
    import config
    if n_samples is None:
        n_samples = config.IC_MC_SAMPLES

    n_nodes = sim_graph['n_nodes']
    seed_set: List[int] = []
    current_spread = 0.0
    n_evals = 0   # track total MC evaluations for diagnostics

    # --- Initialisation: evaluate all candidates once (unavoidable) ---
    # We use negated gain because heapq is a min-heap
    print(f"  CELF oracle: initial evaluation of {n_nodes} candidates "
          f"(n_samples={n_samples})...")

    heap: List[Tuple[float, int, int]] = []   # (-gain, node, last_updated_step)

    for v in range(n_nodes):
        gain = estimate_spread(sim_graph, [v], n_samples)
        heapq.heappush(heap, (-gain, v, 0))
        n_evals += 1

    # --- Greedy selection with lazy re-evaluation ---
    for step in range(k):
        while True:
            neg_gain, node, last_updated = heapq.heappop(heap)

            if last_updated == step:
                # Fresh: this gain was computed against the current seed set
                best_node = node
                best_gain = -neg_gain
                break

            # Stale: re-evaluate marginal gain against current seed set
            trial_spread = estimate_spread(
                sim_graph, seed_set + [node], n_samples
            )
            fresh_gain = trial_spread - current_spread
            n_evals += 1

            # Push back with updated gain and current step marker
            heapq.heappush(heap, (-fresh_gain, node, step))

        seed_set.append(best_node)
        current_spread += best_gain

        print(f"  CELF step {step+1}/{k}: node={best_node}  "
              f"gain={best_gain:.2f}  total={current_spread:.2f}  "
              f"evals_so_far={n_evals}")

    print(f"  CELF done: {n_evals} total MC evaluations "
          f"vs {k * n_nodes} for standard greedy "
          f"({100*n_evals/(k*n_nodes):.1f}% of candidates evaluated)")

    return current_spread


# ---------------------------------------------------------------------------
# Reward attribution: per-seed contribution
# ---------------------------------------------------------------------------

def attribute_spread(sim_graph: dict,
                     seed_set:  List[int],
                     activated: Set[int]) -> dict:
    """
    Attribute activated nodes back to individual seeds via BFS
    restricted to the activated subgraph.

    For each seed u:
        successes = nodes reachable from u within A_t (excluding u itself)
        failures  = (|A_t| - 1) - successes

    failures is bounded by |A_t| not N, because a seed only "failed"
    relative to what actually activated — not relative to the whole graph.
    This keeps Beta posteriors well-calibrated in sparse cascades.
    """
    adj_lists        = sim_graph['adj_lists']
    activated_frozen = frozenset(activated)
    n_activated      = len(activated)
    attribution      = {}

    for u in seed_set:
        reachable = _bfs_within_activated(u, adj_lists, activated_frozen)
        reachable.discard(u)
        successes = len(reachable)
        failures  = max((n_activated - 1) - successes, 0)
        attribution[u] = {'successes': successes, 'failures': failures}

    return attribution


def _bfs_within_activated(start:     int,
                           adj_lists: list,
                           activated: frozenset) -> Set[int]:
    """BFS from start restricted to nodes in activated."""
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
    """Instantaneous regret = oracle_spread - agent_spread, clipped at 0."""
    return max(optimal_spread - actual_spread, 0.0)


# ---------------------------------------------------------------------------
# CLI — sanity check
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import sys, time
    sys.path.insert(0, '.')
    import config
    from network_loader import build_sim_graph

    print("=== diffusion.py sanity check ===\n")

    net_cfg = config.SYNTHETIC_NETWORKS[0]   # ER-300
    sg      = build_sim_graph(net_cfg)
    n       = sg['n_nodes']
    k       = 5

    seeds = list(np.random.choice(n, size=k, replace=False))
    print(f"Seed set : {seeds}")

    activated = run_ic_cascade(sg, seeds)
    print(f"Spread   : {len(activated)} / {n} nodes")

    mean_spread = estimate_spread(sg, seeds, n_samples=200)
    print(f"MC (200) : {mean_spread:.2f}")

    attr = attribute_spread(sg, seeds, activated)
    print("\nAttribution:")
    for node, counts in attr.items():
        print(f"  node {node:3d}  succ={counts['successes']}  fail={counts['failures']}")

    print(f"\nCELF oracle (k={k}, 100 samples):")
    t0  = time.time()
    opt = compute_optimal_spread_greedy(sg, k=k, n_samples=100)
    print(f"Oracle spread : {opt:.2f}  ({time.time()-t0:.1f}s)")
