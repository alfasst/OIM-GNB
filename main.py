# main.py
# ---------------------------------------------------------------------------
# Experiment orchestration for GNB vs baselines on OIM.
# Designed to run cell-by-cell in a Kaggle notebook.
#
# Typical notebook usage:
# -----------------------
#   # Cell 1 — setup
#   from main import setup, ExperimentConfig
#   cfg = ExperimentConfig()           # full run
#   cfg = ExperimentConfig.dev()       # quick dev run
#   setup(cfg)
#
#   # Cell 2 — build/load networks
#   from main import load_networks
#   graphs = load_networks(cfg)
#
#   # Cell 3 — run experiments
#   from main import run_all
#   results = run_all(cfg, graphs)
#
#   # Cell 4 — ablation (optional)
#   from main import run_ablation_k
#   run_ablation_k(cfg, graphs['ER-300'])
#
# All outputs are written to /kaggle/working/ by default.
# Change ExperimentConfig.base_dir for local runs.
#
# Workflow per network
# --------------------
#   1. Load (or build+cache) sim_graph          — network_loader.py
#   2. Compute greedy oracle spread (once)      — diffusion.py, cached as JSON
#   3. GNB: N_TRAINING_RUNS episodes            → average weights → master agent
#      Baselines: no pre-training
#   4. N_TESTING_RUNS evaluation episodes each
#   5. Export per-round CSV + summary CSV
# ---------------------------------------------------------------------------

import os
import csv
import json
import time
import copy
import dataclasses
import numpy as np
import torch
from typing import Optional, List, Dict

import config
from network_loader import build_sim_graph
from diffusion import compute_optimal_spread_greedy
from gnb import NodeGNB, average_gnb_agents
from simulation import run_simulation


# ---------------------------------------------------------------------------
# ExperimentConfig — replaces CLI args for notebook use
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class ExperimentConfig:
    """
    All experiment settings in one place.
    Edit fields directly in the notebook before calling setup().

    Example
    -------
        cfg = ExperimentConfig()
        cfg.networks        = ['ER-300', 'NetHEPT']
        cfg.strategies      = ['GNB', 'CUCB', 'MaxDegree']
        cfg.n_training_runs = 10      # fewer runs for faster iteration
        cfg.eval_every      = 5       # MC every 5 rounds during dev
    """

    # --- Directories (Kaggle working dir by default) ---
    base_dir:         str  = '/kaggle/working'

    # --- Run scale ---
    n_training_rounds: int = config.N_TRAINING_ROUNDS   # 200
    n_training_runs:   int = config.N_TRAINING_RUNS     # 50
    n_testing_runs:    int = config.N_TESTING_RUNS      # 10
    eval_every:        int = 1    # 1=paper quality, 5=dev speed

    # --- Experiment scope ---
    # None means "all available". Set to a list of names to restrict.
    # e.g. networks = ['ER-300', 'NetHEPT']
    networks:    Optional[List[str]] = None
    strategies:  Optional[List[str]] = None

    # --- Budget ---
    k: int = config.K_PRIMARY   # 10

    # --- Misc ---
    rebuild_graphs:   bool = False  # force re-build network pickles
    verbose:          bool = False  # per-round print in simulation
    # Kaggle: path to graphs/ folder from a prior session's output dataset.
    # Example: '/kaggle/input/gnb-graphs/graphs'
    # Leave empty on the first run.
    input_graphs_dir: str  = '/kaggle/input/datasets/alfasst/gnbgrafs'

    # ---- Derived paths (set by setup()) ----
    graphs_dir: str = dataclasses.field(init=False, default='')
    csv_dir:    str = dataclasses.field(init=False, default='')
    models_dir: str = dataclasses.field(init=False, default='')
    plots_dir:  str = dataclasses.field(init=False, default='')

    def __post_init__(self):
        self._set_dirs()

    def _set_dirs(self):
        self.graphs_dir = os.path.join(self.base_dir, 'graphs')
        self.csv_dir    = os.path.join(self.base_dir, 'csv')
        self.models_dir = os.path.join(self.base_dir, 'models')
        self.plots_dir  = os.path.join(self.base_dir, 'plots')

    @classmethod
    def dev(cls) -> 'ExperimentConfig':
        """
        Quick dev configuration: ER-300 only, short runs, fast eval.
        Use this for initial testing in the notebook.
        """
        return cls(
            n_training_rounds = 20,
            n_training_runs   = 3,
            n_testing_runs    = 2,
            eval_every        = 5,
            networks          = ['ER-300'],
            strategies        = ['GNB', 'CUCB', 'MaxDegree', 'Random'],
        )

    @classmethod
    def single(cls, network: str, strategies: List[str] = None) -> 'ExperimentConfig':
        """Run one specific network with default full settings."""
        return cls(
            networks   = [network],
            strategies = strategies,
        )


# ---------------------------------------------------------------------------
# setup() — call once at start of notebook
# ---------------------------------------------------------------------------

def setup(cfg: ExperimentConfig):
    """
    Create all output directories and print experiment summary.
    Call this in the first notebook cell after imports.
    """
    for d in [cfg.graphs_dir, cfg.csv_dir, cfg.models_dir, cfg.plots_dir]:
        os.makedirs(d, exist_ok=True)

    # Patch config paths to point to cfg dirs
    # (network_loader and diffusion read from config, so we redirect them)
    config.GRAPHS_DIR = cfg.graphs_dir
    config.CSV_DIR    = cfg.csv_dir
    config.MODELS_DIR = cfg.models_dir
    config.PLOTS_DIR  = cfg.plots_dir

    strats = cfg.strategies or config.STRATEGIES
    nets   = cfg.networks   or ['(all available)']

    print(f"{'='*60}")
    print(f"  GNB OIM — Kaggle Notebook")
    print(f"  base_dir      : {cfg.base_dir}")
    print(f"  Networks      : {nets}")
    print(f"  Strategies    : {strats}")
    print(f"  T             : {cfg.n_training_rounds}")
    print(f"  train_runs    : {cfg.n_training_runs}")
    print(f"  test_runs     : {cfg.n_testing_runs}")
    print(f"  k (budget)    : {cfg.k}")
    print(f"  eval_every    : {cfg.eval_every}")
    print(f"{'='*60}")
    print(f"  graphs  → {cfg.graphs_dir}")
    print(f"  csv     → {cfg.csv_dir}")
    print(f"  models  → {cfg.models_dir}")
    print(f"  plots   → {cfg.plots_dir}")
    print(f"{'='*60}\n")


# ---------------------------------------------------------------------------
# load_networks() — Cell 2
# ---------------------------------------------------------------------------

def load_networks(cfg: ExperimentConfig) -> Dict[str, dict]:
    """
    Load (or build+cache) all sim_graphs specified in cfg.networks.
    Returns a dict: { network_name -> sim_graph }

    Graphs are pickled on first build and reloaded on subsequent calls.
    Set cfg.rebuild_graphs=True to force a fresh build.

    Example
    -------
        graphs = load_networks(cfg)
        sg = graphs['ER-300']
    """
    _ensure_dirs(cfg)   # safe to call even if setup() was already called
    all_net_cfgs = _select_network_configs(cfg)
    graphs = {}

    for net_cfg in all_net_cfgs:
        print(f"\nLoading network: {net_cfg['name']}")
        sg = build_sim_graph(net_cfg, force_rebuild=cfg.rebuild_graphs)
        graphs[net_cfg['name']] = sg

    print(f"\n✅ {len(graphs)} network(s) ready: {list(graphs.keys())}")
    return graphs


# ---------------------------------------------------------------------------
# run_all() — Cell 3
# ---------------------------------------------------------------------------

def run_all(cfg: ExperimentConfig,
            graphs: Dict[str, dict]) -> Dict[str, dict]:
    """
    Run all strategies on all loaded networks.
    Returns results dict: { network_name -> { 'per_round': [...], 'summaries': [...] } }

    CSVs are written after each network completes so partial results
    are not lost if the notebook times out on large networks.

    Example
    -------
        results = run_all(cfg, graphs)
        # Access summary rows for ER-300:
        results['ER-300']['summaries']
    """
    _ensure_dirs(cfg)
    strategies = cfg.strategies or config.STRATEGIES
    all_results = {}

    for network_name, sim_graph in graphs.items():
        print(f"\n{'#'*60}")
        print(f"  Network: {network_name}")
        print(f"{'#'*60}")

        oracle = _get_oracle_spread(sim_graph, cfg.k, network_name, cfg)

        per_round_rows, summary_rows = _run_strategies(
            cfg           = cfg,
            sim_graph     = sim_graph,
            network_name  = network_name,
            k             = cfg.k,
            optimal_spread= oracle,
            strategies    = strategies,
        )

        # Tag rows with network name
        for row in per_round_rows + summary_rows:
            row['network'] = network_name

        # Write CSVs immediately after each network
        _export_csv(
            rows     = per_round_rows,
            filepath = os.path.join(cfg.csv_dir, f"{network_name}_per_round.csv"),
        )
        _export_csv(
            rows     = summary_rows,
            filepath = os.path.join(cfg.csv_dir, f"{network_name}_summary.csv"),
        )
        print(f"\n  📄 CSVs saved → {cfg.csv_dir}/")

        all_results[network_name] = {
            'per_round' : per_round_rows,
            'summaries' : summary_rows,
            'oracle'    : oracle,
        }

    print("\n✅ All experiments complete.")
    return all_results


# ---------------------------------------------------------------------------
# run_ablation_k() — optional Cell 4
# ---------------------------------------------------------------------------

def run_ablation_k(cfg:        ExperimentConfig,
                   sim_graph:  dict,
                   network_name: str = None) -> List[dict]:
    """
    Phase 5.3: budget sensitivity sweep over config.K_ABLATION.
    Runs all strategies at each k value and exports ablation CSV.

    Example
    -------
        run_ablation_k(cfg, graphs['NetHEPT'], 'NetHEPT')
    """
    network_name = network_name or sim_graph.get('name', 'unknown')
    strategies   = cfg.strategies or config.STRATEGIES
    _ensure_dirs(cfg)

    print(f"\n📊 Budget ablation: k ∈ {config.K_ABLATION}  network={network_name}")
    ablation_rows = []

    for k in config.K_ABLATION:
        print(f"\n  k={k}")
        oracle = _get_oracle_spread(sim_graph, k, network_name, cfg,
                                    k_tag=f"k{k}")

        for strategy in strategies:
            print(f"    strategy={strategy}")
            if strategy == 'GNB':
                _, summary_rows = _run_gnb(
                    cfg, sim_graph, network_name, k, oracle,
                )
            else:
                _, summary_rows = _run_baseline(
                    cfg, strategy, sim_graph, network_name, k, oracle,
                )

            mean_spread = np.mean([r['mean_spread']     for r in summary_rows])
            std_spread  = np.std( [r['mean_spread']     for r in summary_rows])
            mean_regret = np.mean(
                [r['time_avg_regret'] for r in summary_rows
                 if r.get('time_avg_regret') is not None] or [0]
            )
            conv_vals   = [r['convergence_round'] for r in summary_rows
                           if r.get('convergence_round') is not None]
            mean_conv   = float(np.mean(conv_vals)) if conv_vals else None

            ablation_rows.append({
                'network':         network_name,
                'strategy':        strategy,
                'k':               k,
                'mean_spread':     mean_spread,
                'std_spread':      std_spread,
                'time_avg_regret': mean_regret,
                'mean_conv_round': mean_conv,
            })

    _export_csv(
        rows     = ablation_rows,
        filepath = os.path.join(cfg.csv_dir, f"{network_name}_ablation_k.csv"),
    )
    print(f"\n  📄 Ablation CSV saved → {cfg.csv_dir}/")
    return ablation_rows


# ---------------------------------------------------------------------------
# Core: run all strategies for one (network, k)
# ---------------------------------------------------------------------------

def _run_strategies(cfg:            ExperimentConfig,
                    sim_graph:      dict,
                    network_name:   str,
                    k:              int,
                    optimal_spread: float,
                    strategies:     list):
    all_per_round = []
    all_summaries = []

    for strategy in strategies:
        print(f"\n  ── Strategy: {strategy} ──")
        t0 = time.time()

        if strategy == 'GNB':
            per_round_rows, summary_rows = _run_gnb(
                cfg, sim_graph, network_name, k, optimal_spread,
            )
        else:
            per_round_rows, summary_rows = _run_baseline(
                cfg, strategy, sim_graph, network_name, k, optimal_spread,
            )

        elapsed = time.time() - t0
        print(f"     done in {elapsed:.1f}s")

        for row in per_round_rows + summary_rows:
            row['network'] = network_name
            row['k']       = k

        all_per_round.extend(per_round_rows)
        all_summaries.extend(summary_rows)

        _print_strategy_summary(summary_rows)

    return all_per_round, all_summaries


# ---------------------------------------------------------------------------
# GNB: training runs → average → testing runs
# ---------------------------------------------------------------------------

def _run_gnb(cfg:            ExperimentConfig,
             sim_graph:      dict,
             network_name:   str,
             k:              int,
             optimal_spread: float):
    """
    Phase A: N_TRAINING_RUNS independent episodes → collect trained agents.
    Phase B: Average neural weights → master agent → save to disk.
    Phase C: N_TESTING_RUNS episodes from master → reported results.
    """
    # Phase A
    print(f"     Phase A: {cfg.n_training_runs} training runs "
          f"(T={cfg.n_training_rounds})...")
    trained_agents = []

    for run_idx in range(cfg.n_training_runs):
        result = run_simulation(
            strategy_name  = 'GNB',
            sim_graph      = sim_graph,
            k              = k,
            total_rounds   = cfg.n_training_rounds,
            optimal_spread = None,
            eval_every     = 10,       # fast during training
            verbose        = False,
        )
        trained_agents.append(result['agent'])
        if (run_idx + 1) % max(cfg.n_training_runs // 5, 1) == 0:
            print(f"       training run {run_idx + 1}/{cfg.n_training_runs}")

    # Phase B
    print(f"     Phase B: averaging {cfg.n_training_runs} agents...")
    master_gnb = NodeGNB(sim_graph=sim_graph, k=k)
    master_gnb = average_gnb_agents(trained_agents, master_gnb)

    model_path = os.path.join(
        cfg.models_dir, f"{network_name}_k{k}_gnb_master.pt"
    )
    torch.save(master_gnb.state_dict_payload(), model_path)
    print(f"     💾 Master saved → {model_path}")

    # Phase C
    print(f"     Phase C: {cfg.n_testing_runs} testing runs...")
    per_round_rows = []
    summary_rows   = []

    for run_idx in range(cfg.n_testing_runs):
        result = run_simulation(
            strategy_name  = 'GNB',
            sim_graph      = sim_graph,
            k              = k,
            total_rounds   = cfg.n_training_rounds,
            pretrained_gnb = master_gnb,
            optimal_spread = optimal_spread,
            eval_every     = cfg.eval_every,
            verbose        = cfg.verbose,
        )

        for r in result['per_round']:
            r['run']      = run_idx
            r['strategy'] = 'GNB'
            per_round_rows.append(_flatten_round(r))

        s = result['summary']
        s['run']      = run_idx
        s['strategy'] = 'GNB'
        summary_rows.append(s)

    return per_round_rows, summary_rows


# ---------------------------------------------------------------------------
# Baselines: N_TESTING_RUNS independent episodes
# ---------------------------------------------------------------------------

def _run_baseline(cfg:            ExperimentConfig,
                  strategy:       str,
                  sim_graph:      dict,
                  network_name:   str,
                  k:              int,
                  optimal_spread: float):
    per_round_rows = []
    summary_rows   = []

    for run_idx in range(cfg.n_testing_runs):
        result = run_simulation(
            strategy_name  = strategy,
            sim_graph      = sim_graph,
            k              = k,
            total_rounds   = cfg.n_training_rounds,
            optimal_spread = optimal_spread,
            eval_every     = cfg.eval_every,
            verbose        = cfg.verbose,
        )

        for r in result['per_round']:
            r['run']      = run_idx
            r['strategy'] = strategy
            per_round_rows.append(_flatten_round(r))

        s = result['summary']
        s['run']      = run_idx
        s['strategy'] = strategy
        summary_rows.append(s)

    return per_round_rows, summary_rows


# ---------------------------------------------------------------------------
# Oracle spread: compute once, cache as JSON
# ---------------------------------------------------------------------------

def _get_oracle_spread(sim_graph:    dict,
                       k:            int,
                       network_name: str,
                       cfg:          ExperimentConfig,
                       k_tag:        str = None) -> float:
    k_tag      = k_tag or f"k{k}"
    cache_path = os.path.join(
        cfg.graphs_dir, f"{network_name}_{k_tag}_oracle.json"
    )

    if os.path.exists(cache_path):
        with open(cache_path) as f:
            data = json.load(f)
        print(f"  📦 Oracle loaded from cache: {data['oracle_spread']:.2f}")
        return data['oracle_spread']

    print(f"  🔨 Computing greedy oracle (k={k}, "
          f"n_samples={config.IC_MC_SAMPLES})...")
    t0     = time.time()
    oracle = compute_optimal_spread_greedy(
        sim_graph, k=k, n_samples=config.IC_MC_SAMPLES
    )
    print(f"  ✅ Oracle spread: {oracle:.2f}  ({time.time()-t0:.1f}s)")

    with open(cache_path, 'w') as f:
        json.dump({'oracle_spread': oracle, 'k': k,
                   'network': network_name}, f, indent=2)

    return oracle


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ensure_dirs(cfg: ExperimentConfig):
    """
    Create all output directories. Safe to call multiple times (exist_ok=True).
    Also patches config module paths so network_loader and diffusion
    write to the correct locations even if setup() was skipped.
    """
    for d in [cfg.graphs_dir, cfg.csv_dir, cfg.models_dir, cfg.plots_dir]:
        os.makedirs(d, exist_ok=True)
    config.GRAPHS_DIR       = cfg.graphs_dir
    config.INPUT_GRAPHS_DIR = cfg.input_graphs_dir
    config.CSV_DIR          = cfg.csv_dir
    config.MODELS_DIR       = cfg.models_dir
    config.PLOTS_DIR        = cfg.plots_dir


def _select_network_configs(cfg: ExperimentConfig) -> list:
    """
    Return net_config dicts matching cfg.networks filter.
    Silently skips real-world networks whose edge-list files don't exist.
    """
    all_cfgs = config.SYNTHETIC_NETWORKS + config.REAL_NETWORKS

    if cfg.networks:
        selected = []
        for name in cfg.networks:
            match = next((n for n in all_cfgs if n['name'] == name), None)
            if match is None:
                available = [n['name'] for n in all_cfgs]
                raise ValueError(
                    f"Network '{name}' not found. Available: {available}"
                )
            selected.append(match)
        return selected

    # No filter — return all that exist on disk
    available = []
    for net in all_cfgs:
        if net['type'] == 'edgelist' and not os.path.exists(net.get('path', '')):
            print(f"  ⚠️  Skipping '{net['name']}' — file not found: {net['path']}")
            continue
        available.append(net)
    return available


def _flatten_round(r: dict) -> dict:
    """Convert a per-round dict to a flat CSV-safe row."""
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
    if not summary_rows:
        return
    strat = summary_rows[0].get('strategy', '?')
    ms    = np.mean([r['mean_spread']   for r in summary_rows])
    ls    = np.mean([r['late_spread']   for r in summary_rows])
    lg    = np.mean([r['learning_gain'] for r in summary_rows])

    cr_vals = [r['convergence_round'] for r in summary_rows
               if r.get('convergence_round') is not None]
    cr = f"{np.mean(cr_vals):.1f}" if cr_vals else "never"

    reg_vals = [r['time_avg_regret'] for r in summary_rows
                if r.get('time_avg_regret') is not None]
    reg_str = f"  regret={np.mean(reg_vals):.2f}" if reg_vals else ""

    print(f"     [{strat:12s}]  mean_spread={ms:.1f}  "
          f"late_spread={ls:.1f}  gain={lg:.1f}  "
          f"conv_t={cr}{reg_str}")


def _export_csv(rows: list, filepath: str):
    if not rows:
        return
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
