# simulation.py
# ---------------------------------------------------------------------------
# One complete OIM experiment episode.
#
# run_simulation(strategy_name, sim_graph, k, total_rounds, pretrained_gnb)
#   → metrics dict
#
# Episode structure (per round t):
#   1. Agent selects seed set S_t  via get_seed_set()
#   2. IC cascade runs             via diffusion.run_ic_cascade()
#   3. Spread estimated (eval)     via diffusion.estimate_spread()
#   4. Reward attributed per seed  via diffusion.attribute_spread()
#   5. History entry appended
#   6. Agent updated               via agent.update()
#   7. Metrics logged
#
# Separation of concerns
# ----------------------
#   - This file knows nothing about neural network internals.
#   - diffusion.py owns all cascade logic.
#   - gnb.py / strategies.py own all learning logic.
#   - simulation.py only moves data between them and accumulates metrics.
#
# Metrics returned
# ----------------
#   per_round : list[dict]  — one entry per round, for regret curves
#   summary   : dict        — aggregated scalars for CSV export
# ---------------------------------------------------------------------------

import copy
import numpy as np
from typing import List, Optional

import config
from diffusion import (
    run_ic_cascade,
    estimate_spread,
    attribute_spread,
    compute_round_regret,
)
from gnb import NodeGNB
from strategies import build_agent


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_simulation(strategy_name:   str,
                   sim_graph:       dict,
                   k:               int               = None,
                   total_rounds:    int               = None,
                   pretrained_gnb:  Optional[NodeGNB] = None,
                   optimal_spread:  Optional[float]   = None,
                   eval_every:      int               = 1,
                   verbose:         bool              = False) -> dict:
    """
    Run one complete OIM episode for the given strategy.

    Parameters
    ----------
    strategy_name  : str
        One of config.STRATEGIES. 'GNB' uses NodeGNB; others use strategies.py.
    sim_graph      : dict
        Unified sim_graph from network_loader.build_sim_graph().
    k              : int
        Seed budget per round. Defaults to config.K_PRIMARY.
    total_rounds   : int
        Number of online rounds. Defaults to config.N_TRAINING_ROUNDS.
    pretrained_gnb : NodeGNB or None
        If provided, used as the starting point for GNB (deep copy).
        If None and strategy is GNB, a fresh agent is created.
    optimal_spread : float or None
        Ground-truth oracle spread for regret computation.
        If None, per-round regret is logged as None (skipped in summaries).
    eval_every     : int
        Run MC spread estimation every this many rounds.
        eval_every=1  : evaluate every round  (paper results — most precise)
        eval_every=5  : evaluate every 5th    (development — good balance)
        eval_every=10 : evaluate every 10th   (fastest, coarser curves)
        On skipped rounds, eval_spread = observed_spread (single cascade draw).
        This keeps cumulative metrics consistent without silent gaps.
    verbose        : bool
        Print per-round progress.

    Returns
    -------
    dict with keys:
        'per_round' : list[dict]  — per-round metrics
        'summary'   : dict        — episode-level aggregates
        'agent'     : agent       — trained agent (for model averaging)
    """
    k             = k            or config.K_PRIMARY
    total_rounds  = total_rounds or config.N_TRAINING_ROUNDS

    # ---- Agent construction --------------------------------------------
    agent = _build_agent(strategy_name, sim_graph, k, pretrained_gnb)

    # ---- Episode state -------------------------------------------------
    history    = []
    per_round  = []

    cumulative_spread = 0.0
    cumulative_regret = 0.0

    # Track convergence: window of recent seed sets for stability check
    recent_seed_sets = []
    convergence_round = None

    # ---- Round loop ----------------------------------------------------
    for t in range(total_rounds):

        # 1. Seed selection
        seed_set = agent.get_seed_set(
            history      = history,
            round_num    = t,
            total_rounds = total_rounds,
        )

        # 2. IC cascade — single draw (the online observation)
        activated = run_ic_cascade(sim_graph, seed_set)
        observed_spread = len(activated)

        # 3. Spread estimate — MC average for evaluation
        #    Only run full MC estimation on eval rounds; on skipped rounds
        #    use the single observed cascade spread as a cheap proxy.
        #    The agent never sees this value — it is evaluation only.
        if t % eval_every == 0:
            eval_spread = estimate_spread(
                sim_graph, seed_set, n_samples=config.IC_MC_SAMPLES
            )
        else:
            eval_spread = float(observed_spread)

        # 4. Attribution — per-seed (successes, failures)
        attribution = attribute_spread(sim_graph, seed_set, activated)

        # 5. Append history entry BEFORE update so the agent sees it
        entry = {
            'round':       t,
            'seed_set':    seed_set,
            'activated':   activated,
            'attribution': attribution,
            'spread':      observed_spread,
            'eval_spread': eval_spread,
        }
        history.append(entry)

        # 6. Agent update
        agent.update(
            seed_set     = seed_set,
            attribution  = attribution,
            history      = history,
            round_num    = t,
            total_rounds = total_rounds,
        )

        # 7. Metrics
        cumulative_spread += eval_spread

        round_regret = None
        if optimal_spread is not None:
            round_regret = compute_round_regret(optimal_spread, eval_spread)
            cumulative_regret += round_regret

        # Convergence detection: seed set stabilises over a window
        convergence_round = _check_convergence(
            recent_seed_sets, seed_set, t, convergence_round
        )

        round_metrics = {
            'round':              t,
            'seed_set':           seed_set,
            'observed_spread':    observed_spread,
            'eval_spread':        eval_spread,
            'cumulative_spread':  cumulative_spread,
            'round_regret':       round_regret,
            'cumulative_regret':  cumulative_regret if optimal_spread else None,
            'convergence_round':  convergence_round,
        }
        per_round.append(round_metrics)

        if verbose:
            _log_round(strategy_name, t, seed_set, observed_spread,
                       eval_spread, round_regret)

    # ---- Episode summary -----------------------------------------------
    spreads = [r['eval_spread'] for r in per_round]
    summary = _compute_summary(
        strategy_name     = strategy_name,
        per_round         = per_round,
        spreads           = spreads,
        cumulative_spread = cumulative_spread,
        cumulative_regret = cumulative_regret if optimal_spread else None,
        convergence_round = convergence_round,
        total_rounds      = total_rounds,
        k                 = k,
    )

    return {
        'per_round' : per_round,
        'summary'   : summary,
        'agent'     : agent,
    }


# ---------------------------------------------------------------------------
# Agent construction
# ---------------------------------------------------------------------------

def _build_agent(strategy_name: str,
                 sim_graph:     dict,
                 k:             int,
                 pretrained_gnb: Optional[NodeGNB]):
    """
    Construct the agent for this episode.
    GNB gets a deep copy of pretrained weights if provided.
    All baselines are freshly constructed each episode.
    """
    if strategy_name == 'GNB':
        if pretrained_gnb is not None:
            # Deep copy so this episode doesn't mutate the master agent
            agent = copy.deepcopy(pretrained_gnb)
        else:
            agent = NodeGNB(sim_graph=sim_graph, k=k)
        return agent

    return build_agent(strategy_name, sim_graph, k)


# ---------------------------------------------------------------------------
# Convergence detection
# ---------------------------------------------------------------------------

_CONVERGENCE_WINDOW = 10    # rounds over which seed set must be stable
_CONVERGENCE_OVERLAP = 0.8  # fraction of k that must overlap between rounds

def _check_convergence(recent_seed_sets: list,
                       seed_set:         List[int],
                       t:                int,
                       current_convergence: Optional[int]) -> Optional[int]:
    """
    Detect when the agent's seed set has stabilised.

    Convergence criterion: over the last CONVERGENCE_WINDOW rounds,
    the Jaccard similarity of consecutive seed sets exceeds
    CONVERGENCE_OVERLAP on average.

    Once convergence is detected it is not reset — first convergence
    round is recorded and kept.

    Returns the convergence round index, or None if not yet converged.
    """
    if current_convergence is not None:
        return current_convergence   # already converged

    recent_seed_sets.append(set(seed_set))
    if len(recent_seed_sets) > _CONVERGENCE_WINDOW:
        recent_seed_sets.pop(0)

    if len(recent_seed_sets) < _CONVERGENCE_WINDOW:
        return None

    # Compute mean pairwise Jaccard over consecutive pairs in window
    jaccard_scores = []
    for i in range(1, len(recent_seed_sets)):
        a = recent_seed_sets[i - 1]
        b = recent_seed_sets[i]
        intersection = len(a & b)
        union        = len(a | b)
        jaccard_scores.append(intersection / max(union, 1))

    if np.mean(jaccard_scores) >= _CONVERGENCE_OVERLAP:
        return t   # first round where stability criterion is met

    return None


# ---------------------------------------------------------------------------
# Summary computation
# ---------------------------------------------------------------------------

def _compute_summary(strategy_name:     str,
                     per_round:         list,
                     spreads:           list,
                     cumulative_spread: float,
                     cumulative_regret: Optional[float],
                     convergence_round: Optional[int],
                     total_rounds:      int,
                     k:                 int) -> dict:
    """
    Aggregate episode metrics into a flat dict for CSV export.

    Metrics
    -------
    mean_spread         : average influence spread per round
    final_spread        : mean spread over last 10 rounds (exploitation phase)
    max_spread          : best single-round spread
    cumulative_spread   : total spread accumulated over all rounds
    cumulative_regret   : total regret vs oracle (None if no oracle provided)
    time_avg_regret     : cumulative_regret / T (the standard OIM paper metric)
    convergence_round   : first round where seed set stabilised (None if never)
    spread_at_conv      : eval_spread at convergence round (None if never)
    early_spread        : mean spread over first 20% of rounds (exploration)
    late_spread         : mean spread over last 20% of rounds (exploitation)
    learning_gain       : late_spread - early_spread (learning improvement)
    """
    spreads_arr   = np.array(spreads, dtype=np.float64)
    n             = len(spreads_arr)
    tail          = max(1, n // 10)      # last 10% of rounds
    early_cut     = max(1, n // 5)       # first 20%
    late_cut      = max(1, n - n // 5)  # last 20%

    early_spread  = float(np.mean(spreads_arr[:early_cut]))
    late_spread   = float(np.mean(spreads_arr[late_cut:]))
    final_spread  = float(np.mean(spreads_arr[-tail:]))

    spread_at_conv = None
    if convergence_round is not None:
        spread_at_conv = per_round[convergence_round]['eval_spread']

    time_avg_regret = None
    if cumulative_regret is not None:
        time_avg_regret = cumulative_regret / max(total_rounds, 1)

    return {
        'strategy':          strategy_name,
        'total_rounds':      total_rounds,
        'k':                 k,
        'mean_spread':       float(np.mean(spreads_arr)),
        'final_spread':      final_spread,
        'max_spread':        float(np.max(spreads_arr)),
        'cumulative_spread': cumulative_spread,
        'cumulative_regret': cumulative_regret,
        'time_avg_regret':   time_avg_regret,
        'convergence_round': convergence_round,
        'spread_at_conv':    spread_at_conv,
        'early_spread':      early_spread,
        'late_spread':       late_spread,
        'learning_gain':     late_spread - early_spread,
    }


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def _log_round(strategy_name: str, t: int, seed_set: List[int],
               observed_spread: int, eval_spread: float,
               round_regret: Optional[float]):
    regret_str = f"  regret={round_regret:.2f}" if round_regret is not None else ""
    print(f"  [{strategy_name}] t={t:3d} | "
          f"seeds={seed_set[:3]}{'...' if len(seed_set) > 3 else ''} | "
          f"observed={observed_spread:4d} | "
          f"eval={eval_spread:6.1f}"
          f"{regret_str}")


# ---------------------------------------------------------------------------
# CLI — sanity check
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    import config
    from network_loader import build_sim_graph
    from diffusion import compute_optimal_spread_greedy

    net_cfg = config.SYNTHETIC_NETWORKS[0]   # ER-300
    sg      = build_sim_graph(net_cfg)
    k       = config.K_PRIMARY
    T       = 15   # short run for sanity check

    print("Computing greedy oracle spread (small MC for speed)...")
    optimal = compute_optimal_spread_greedy(sg, k=k, n_samples=100)
    print(f"Oracle spread: {optimal:.2f}\n")

    for strategy in ['Random', 'MaxDegree', 'CUCB', 'GNB']:
        print(f"\n{'='*50}")
        print(f"Strategy: {strategy}")
        print(f"{'='*50}")
        result = run_simulation(
            strategy_name  = strategy,
            sim_graph      = sg,
            k              = k,
            total_rounds   = T,
            optimal_spread = optimal,
            eval_every     = 5,
            verbose        = True,
        )
        s = result['summary']
        print(f"\n  mean_spread    = {s['mean_spread']:.2f}")
        print(f"  learning_gain  = {s['learning_gain']:.2f}")
        print(f"  time_avg_regret= {s['time_avg_regret']:.2f}" if s['time_avg_regret'] else "")
        print(f"  convergence_t  = {s['convergence_round']}")

    print("\n✅ simulation.py sanity check passed.")
