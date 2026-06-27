# main.py
# ---------------------------------------------------------------------------
# Experiment orchestration for GNB vs baselines on OIM.
#
# Execution modes (set via CLI flags):
#
#   python main.py                   # full experiment: all networks, all strategies
#   python main.py --dev             # quick dev run: ER-300 only, T=20, 3 runs
#   python main.py --network ER-300  # single network, all strategies
#   python main.py --ablation-k      # budget sensitivity sweep (Phase 5.3)
#   python main.py --rebuild-graphs  # force re-build all network pickles
#
# Workflow per network
# --------------------
#   1. Load (or build+cache) sim_graph
#   2. Compute greedy oracle spread  (once, cached to disk)
#   3. For each strategy:
#        a. GNB:      N_TRAINING_RUNS independent episodes → average weights
#                     → N_TESTING_RUNS evaluation episodes
#        b. Baselines: N_TESTING_RUNS evaluation episodes (no pre-training)
#   4. Aggregate per-round metrics across runs → mean ± std
#   5. Export per-round CSV + summary CSV
#
# Why GNB needs training runs but baselines do not
# -------------------------------------------------
# GNB's GNN weights need to be pre-trained via model averaging before the
# "real" evaluation episodes begin. This mirrors the epidemic GNTS workflow.
# Baselines (UCB variants, degree heuristics) have no learnable weights —
# each evaluation episode IS their complete learning trajectory.
# Their N_TESTING_RUNS are independent seeds, used purely for variance
# estimation on the regret/spread curves.
#
# Output files
# ------------
#   results/csv/{network_name}_per_round.csv   — full per-round curves (all strategies)
#   results/csv/{network_name}_summary.csv     — episode-level aggregates
#   results/csv/ablation_k.csv                 — budget sensitivity (if --ablation-k)
#   results/models/{network_name}_gnb_master.pt — saved GNB master weights
# ---------------------------------------------------------------------------

import os
import sys
import csv
import json
import time
import copy
import argparse
import pickle
import numpy as np
import torch

import config
from network_loader import build_sim_graph
from diffusion import compute_optimal_spread_greedy
from gnb import NodeGNB, average_gnb_agents
from simulation import run_simulation


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='GNB OIM Experiments')
    p.add_argument('--dev',            action='store_true',
                   help='Quick dev run: ER-300 only, T=20, 3 runs')
    p.add_argument('--network',        type=str, default=None,
                   help='Run on a single named network (e.g. ER-300, NetHEPT)')
    p.add_argument('--ablation-k',     action='store_true',
                   help='Budget sensitivity sweep over K_ABLATION values')
    p.add_argument('--rebuild-graphs', action='store_true',
                   help='Force re-build all network pickles, ignoring cache')
    p.add_argument('--eval-every',     type=int, default=1,
                   help='MC spread evaluation interval (default=1 for paper, 5 for dev)')
    p.add_argument('--strategies',     type=str, nargs='+', default=None,
                   help='Subset of strategies to run (default: all in config.STRATEGIES)')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    os.makedirs(config.CSV_DIR,    exist_ok=True)
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.GRAPHS_DIR, exist_ok=True)

    # ---- Dev mode overrides --------------------------------------------
    if args.dev:
        print("🛠  DEV MODE: short run on ER-300 only")
        n_training_rounds = 20
        n_training_runs   = 3
        n_testing_runs    = 2
        eval_every        = 5
        networks          = [config.SYNTHETIC_NETWORKS[0]]   # ER-300
        strategies        = args.strategies or config.STRATEGIES
    else:
        n_training_rounds = config.N_TRAINING_ROUNDS
        n_training_runs   = config.N_TRAINING_RUNS
        n_testing_runs    = config.N_TESTING_RUNS
        eval_every        = args.eval_every
        networks          = _select_networks(args.network)
        strategies        = args.strategies or config.STRATEGIES

    print(f"\n{'='*60}")
    print(f"  GNB OIM Experiments")
    print(f"  Networks   : {[n['name'] for n in networks]}")
    print(f"  Strategies : {strategies}")
    print(f"  T={n_training_rounds}  train_runs={n_training_runs}  "
          f"test_runs={n_testing_runs}  eval_every={eval_every}")
    print(f"{'='*60}\n")

    # ---- Network loop --------------------------------------------------
    for net_cfg in networks:
        print(f"\n{'#'*60}")
        print(f"  Network: {net_cfg['name']}")
        print(f"{'#'*60}")

        # 1. Load or build sim_graph
        sim_graph = build_sim_graph(net_cfg, force_rebuild=args.rebuild_graphs)
        k         = config.K_PRIMARY

        # 2. Oracle spread (cached to disk)
        optimal_spread = _get_oracle_spread(sim_graph, k, net_cfg['name'])

        # 3. Run all strategies
        if args.ablation_k:
            _run_ablation_k(
                sim_graph, net_cfg['name'], optimal_spread,
                n_training_rounds, n_training_runs, n_testing_runs,
                eval_every, strategies,
            )
        else:
            _run_strategies(
                sim_graph, net_cfg['name'], k, optimal_spread,
                n_training_rounds, n_training_runs, n_testing_runs,
                eval_every, strategies,
            )

    print("\n✅ All experiments complete.")


# ---------------------------------------------------------------------------
# Core experiment runner for one network + one k value
# ---------------------------------------------------------------------------

def _run_strategies(sim_graph:         dict,
                    network_name:      str,
                    k:                 int,
                    optimal_spread:    float,
                    n_training_rounds: int,
                    n_training_runs:   int,
                    n_testing_runs:    int,
                    eval_every:        int,
                    strategies:        list):
    """
    Run all strategies on one network at budget k.
    Exports per-round CSV and summary CSV.
    """
    all_per_round = []    # flat list of dicts — one per (strategy, run, round)
    all_summaries = []    # flat list of dicts — one per (strategy, run)

    for strategy in strategies:
        print(f"\n  ── Strategy: {strategy} ──")
        t0 = time.time()

        if strategy == 'GNB':
            per_round_rows, summary_rows = _run_gnb(
                sim_graph, network_name, k, optimal_spread,
                n_training_rounds, n_training_runs, n_testing_runs,
                eval_every,
            )
        else:
            per_round_rows, summary_rows = _run_baseline(
                strategy, sim_graph, network_name, k, optimal_spread,
                n_training_rounds, n_testing_runs, eval_every,
            )

        elapsed = time.time() - t0
        print(f"     done in {elapsed:.1f}s")

        # Attach network metadata
        for row in per_round_rows + summary_rows:
            row['network'] = network_name
            row['k']       = k

        all_per_round.extend(per_round_rows)
        all_summaries.extend(summary_rows)

        # Print quick summary
        _print_strategy_summary(summary_rows)

    # Export CSVs
    _export_csv(
        rows     = all_per_round,
        filepath = os.path.join(config.CSV_DIR, f"{network_name}_per_round.csv"),
    )
    _export_csv(
        rows     = all_summaries,
        filepath = os.path.join(config.CSV_DIR, f"{network_name}_summary.csv"),
    )
    print(f"\n  📄 CSVs written to {config.CSV_DIR}/")


# ---------------------------------------------------------------------------
# GNB: training runs → model averaging → testing runs
# ---------------------------------------------------------------------------

def _run_gnb(sim_graph:         dict,
             network_name:      str,
             k:                 int,
             optimal_spread:    float,
             n_training_rounds: int,
             n_training_runs:   int,
             n_testing_runs:    int,
             eval_every:        int):
    """
    GNB workflow:
      Phase A — Training: N_TRAINING_RUNS independent online episodes.
                Each produces a trained NodeGNB agent.
      Phase B — Averaging: Neural weights averaged into a master agent.
                hist_alpha/hist_beta reset to uniform (episode-specific stats
                should not bleed into test episodes).
      Phase C — Testing: N_TESTING_RUNS episodes starting from master weights.
                These are the reported results.

    Only Phase C results appear in the output CSVs.
    Phase A is purely for learning the GNN inductive bias.
    """
    print(f"     Phase A: {n_training_runs} training runs (T={n_training_rounds})...")
    trained_agents = []

    for run_idx in range(n_training_runs):
        result = run_simulation(
            strategy_name  = 'GNB',
            sim_graph      = sim_graph,
            k              = k,
            total_rounds   = n_training_rounds,
            optimal_spread = None,        # no regret tracking during training
            eval_every     = 10,          # fast during training — spread not reported
            verbose        = False,
        )
        trained_agents.append(result['agent'])
        if (run_idx + 1) % 10 == 0:
            print(f"       training run {run_idx + 1}/{n_training_runs}")

    print(f"     Phase B: averaging {n_training_runs} agents...")
    master_gnb = NodeGNB(sim_graph=sim_graph, k=k)
    master_gnb = average_gnb_agents(trained_agents, master_gnb)

    # Save master weights
    model_path = os.path.join(
        config.MODELS_DIR, f"{network_name}_k{k}_gnb_master.pt"
    )
    torch.save(master_gnb.state_dict_payload(), model_path)
    print(f"     💾 Master GNB saved: {model_path}")

    print(f"     Phase C: {n_testing_runs} testing runs (T={n_training_rounds})...")
    per_round_rows = []
    summary_rows   = []

    for run_idx in range(n_testing_runs):
        result = run_simulation(
            strategy_name  = 'GNB',
            sim_graph      = sim_graph,
            k              = k,
            total_rounds   = n_training_rounds,
            pretrained_gnb = master_gnb,
            optimal_spread = optimal_spread,
            eval_every     = eval_every,
            verbose        = False,
        )

        # Tag each round row with run index
        for r in result['per_round']:
            r['run']      = run_idx
            r['strategy'] = 'GNB'
            per_round_rows.append(_flatten_round(r))

        s = result['summary']
        s['run'] = run_idx
        summary_rows.append(s)

    return per_round_rows, summary_rows


# ---------------------------------------------------------------------------
# Baselines: N_TESTING_RUNS independent episodes (no pre-training)
# ---------------------------------------------------------------------------

def _run_baseline(strategy:          str,
                  sim_graph:         dict,
                  network_name:      str,
                  k:                 int,
                  optimal_spread:    float,
                  n_training_rounds: int,
                  n_testing_runs:    int,
                  eval_every:        int):
    """
    Baselines have no pre-training phase. Each of the N_TESTING_RUNS episodes
    is an independent complete online learning trajectory from scratch.
    Multiple runs exist purely for variance estimation on reported metrics.
    """
    per_round_rows = []
    summary_rows   = []

    for run_idx in range(n_testing_runs):
        result = run_simulation(
            strategy_name  = strategy,
            sim_graph      = sim_graph,
            k              = k,
            total_rounds   = n_training_rounds,
            optimal_spread = optimal_spread,
            eval_every     = eval_every,
            verbose        = False,
        )

        for r in result['per_round']:
            r['run']      = run_idx
            r['strategy'] = strategy
            per_round_rows.append(_flatten_round(r))

        s = result['summary']
        s['run'] = run_idx
        summary_rows.append(s)

    return per_round_rows, summary_rows


# ---------------------------------------------------------------------------
# Ablation: budget sensitivity sweep
# ---------------------------------------------------------------------------

def _run_ablation_k(sim_graph:         dict,
                    network_name:      str,
                    optimal_spread:    float,
                    n_training_rounds: int,
                    n_training_runs:   int,
                    n_testing_runs:    int,
                    eval_every:        int,
                    strategies:        list):
    """
    Phase 5.3 of the plan: sweep k over K_ABLATION values.
    Reports mean_spread and time_avg_regret for each (strategy, k) pair.
    """
    print(f"\n  📊 Budget ablation sweep: k ∈ {config.K_ABLATION}")
    ablation_rows = []

    for k in config.K_ABLATION:
        print(f"\n  k={k}")
        # Recompute oracle for this k (cached separately per k)
        oracle = _get_oracle_spread(sim_graph, k, network_name, k_tag=f"k{k}")

        for strategy in strategies:
            print(f"    strategy={strategy}")
            if strategy == 'GNB':
                _, summary_rows = _run_gnb(
                    sim_graph, network_name, k, oracle,
                    n_training_rounds, n_training_runs, n_testing_runs, eval_every,
                )
            else:
                _, summary_rows = _run_baseline(
                    strategy, sim_graph, network_name, k, oracle,
                    n_training_rounds, n_testing_runs, eval_every,
                )

            # Aggregate across runs: mean ± std
            mean_spread = np.mean([r['mean_spread']     for r in summary_rows])
            std_spread  = np.std( [r['mean_spread']     for r in summary_rows])
            mean_regret = np.mean([r['time_avg_regret'] for r in summary_rows
                                   if r['time_avg_regret'] is not None] or [0])
            mean_conv   = np.mean([r['convergence_round'] for r in summary_rows
                                   if r['convergence_round'] is not None] or [np.nan])

            ablation_rows.append({
                'network':          network_name,
                'strategy':         strategy,
                'k':                k,
                'mean_spread':      mean_spread,
                'std_spread':       std_spread,
                'time_avg_regret':  mean_regret,
                'mean_conv_round':  mean_conv,
            })

    _export_csv(
        rows     = ablation_rows,
        filepath = os.path.join(config.CSV_DIR, f"{network_name}_ablation_k.csv"),
    )
    print(f"  📄 Ablation CSV written.")


# ---------------------------------------------------------------------------
# Oracle spread: compute once, cache to disk
# ---------------------------------------------------------------------------

def _get_oracle_spread(sim_graph:    dict,
                       k:            int,
                       network_name: str,
                       k_tag:        str = None) -> float:
    """
    Compute the greedy oracle spread for (network, k).
    Result is cached as a JSON file so it is only computed once.

    The oracle is the (1-1/e) greedy approximation — the standard upper
    bound used for regret computation in OIM papers.
    """
    k_tag      = k_tag or f"k{k}"
    cache_path = os.path.join(
        config.GRAPHS_DIR, f"{network_name}_{k_tag}_oracle.json"
    )

    if os.path.exists(cache_path):
        with open(cache_path) as f:
            data = json.load(f)
        print(f"  📦 Loaded cached oracle: {data['oracle_spread']:.2f} "
              f"(from {cache_path})")
        return data['oracle_spread']

    print(f"  🔨 Computing greedy oracle spread (k={k}, "
          f"n_samples={config.IC_MC_SAMPLES})...")
    t0 = time.time()
    oracle = compute_optimal_spread_greedy(
        sim_graph, k=k, n_samples=config.IC_MC_SAMPLES
    )
    elapsed = time.time() - t0
    print(f"  ✅ Oracle spread: {oracle:.2f}  ({elapsed:.1f}s)")

    with open(cache_path, 'w') as f:
        json.dump({'oracle_spread': oracle, 'k': k,
                   'network': network_name}, f, indent=2)

    return oracle


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def _flatten_round(r: dict) -> dict:
    """
    Convert a per-round dict to a flat CSV-safe row.
    Sets are converted to sorted lists then to strings.
    seed_set and activated are stored as pipe-separated node IDs.
    """
    return {
        'run':               r.get('run',      ''),
        'strategy':          r.get('strategy', ''),
        'round':             r['round'],
        'observed_spread':   r['observed_spread'],
        'eval_spread':       r['eval_spread'],
        'cumulative_spread': r['cumulative_spread'],
        'round_regret':      r.get('round_regret',      ''),
        'cumulative_regret': r.get('cumulative_regret', ''),
        'convergence_round': r.get('convergence_round', ''),
        'seed_set':          '|'.join(str(v) for v in sorted(r['seed_set'])),
        'n_activated':       len(r.get('activated', [])),
    }


def _print_strategy_summary(summary_rows: list):
    """Print mean ± std of key metrics across runs for a strategy."""
    if not summary_rows:
        return
    strat = summary_rows[0].get('strategy', '?')
    ms    = np.mean([r['mean_spread']   for r in summary_rows])
    ls    = np.mean([r['late_spread']   for r in summary_rows])
    lg    = np.mean([r['learning_gain'] for r in summary_rows])
    cr_vals = [r['convergence_round'] for r in summary_rows
               if r['convergence_round'] is not None]
    cr = f"{np.mean(cr_vals):.1f}" if cr_vals else "never"

    regret_vals = [r['time_avg_regret'] for r in summary_rows
                   if r.get('time_avg_regret') is not None]
    regret_str = f"  regret={np.mean(regret_vals):.2f}" if regret_vals else ""

    print(f"     [{strat:12s}]  mean_spread={ms:.1f}  "
          f"late_spread={ls:.1f}  gain={lg:.1f}  "
          f"conv_t={cr}{regret_str}")


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def _export_csv(rows: list, filepath: str):
    """Write a list of flat dicts to a CSV file."""
    if not rows:
        return
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Network selection helper
# ---------------------------------------------------------------------------

def _select_networks(name_filter: str) -> list:
    """
    Return the list of network configs to run.
    If name_filter is given, return only the matching network.
    Otherwise return all synthetic + available real-world networks.
    """
    all_nets = config.SYNTHETIC_NETWORKS + config.REAL_NETWORKS

    if name_filter:
        matched = [n for n in all_nets if n['name'] == name_filter]
        if not matched:
            available = [n['name'] for n in all_nets]
            raise ValueError(
                f"Network '{name_filter}' not found. "
                f"Available: {available}"
            )
        return matched

    # Filter out real-world networks whose edge-list files don't exist
    available = []
    for net in all_nets:
        if net['type'] == 'edgelist':
            if not os.path.exists(net.get('path', '')):
                print(f"  ⚠️  Skipping '{net['name']}' — "
                      f"file not found: {net['path']}")
                continue
        available.append(net)

    return available


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    main()
