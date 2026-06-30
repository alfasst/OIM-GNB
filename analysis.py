# analysis.py
# ---------------------------------------------------------------------------
# Post-experiment analysis and plotting for GNB OIM results.
# Designed to run in Kaggle notebook cells after main.run_all() completes.
#
# All functions accept either:
#   - The results dict returned by run_all()
#   - A path to a CSV file written by main.py
#
# Plots written to cfg.plots_dir as .png files (300 dpi).
#
# Usage in notebook
# -----------------
#   from analysis import (
#       plot_spread_curves,
#       plot_regret_curves,
#       plot_convergence_comparison,
#       plot_ablation_k,
#       print_summary_table,
#   )
#
#   plot_spread_curves(results, cfg, network='ER-300')
#   plot_regret_curves(results, cfg, network='ER-300')
#   plot_convergence_comparison(results, cfg, network='ER-300')
#   plot_ablation_k(cfg, network='ER-300')
#   print_summary_table(results, network='ER-300')
# ---------------------------------------------------------------------------

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from typing import Optional, List, Dict

import config


# ---------------------------------------------------------------------------
# Plot style
# ---------------------------------------------------------------------------

STRATEGY_COLORS = {
    'GNB'       : '#E63946',   # red    — proposed method, stands out
    'DILinUCB'  : '#457B9D',   # blue
    'IMLinUCB'  : '#1D3557',   # dark blue
    'CUCB'      : '#2A9D8F',   # teal
    'UCB'       : '#52B788',   # green
    'MaxDegree' : '#F4A261',   # orange
    'Random'    : '#ADB5BD',   # grey
}

STRATEGY_MARKERS = {
    'GNB'       : 'o',
    'DILinUCB'  : 's',
    'IMLinUCB'  : '^',
    'CUCB'      : 'D',
    'UCB'       : 'v',
    'MaxDegree' : 'P',
    'Random'    : 'x',
}

LINE_STYLES = {
    'GNB'       : '-',
    'DILinUCB'  : '--',
    'IMLinUCB'  : '--',
    'CUCB'      : '-.',
    'UCB'       : '-.',
    'MaxDegree' : ':',
    'Random'    : ':',
}

def _style(strategy: str):
    return dict(
        color     = STRATEGY_COLORS.get(strategy, '#888888'),
        linestyle = LINE_STYLES.get(strategy, '-'),
        marker    = STRATEGY_MARKERS.get(strategy, 'o'),
        markevery = 20,
        linewidth = 2.2 if strategy == 'GNB' else 1.5,
        zorder    = 10 if strategy == 'GNB' else 5,
    )

def _save(fig, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    print(f"  📊 Saved → {path}")
    plt.show()


# ---------------------------------------------------------------------------
# 1. Influence spread curves
# ---------------------------------------------------------------------------

def plot_spread_curves(results:  dict,
                       cfg,
                       network:  str,
                       smooth:   int = 5):
    """
    Per-round eval_spread for each strategy, averaged across test runs.
    Shaded band = ±1 std across runs.

    Parameters
    ----------
    results : dict returned by main.run_all()
    cfg     : ExperimentConfig
    network : network name string
    smooth  : rolling window for smoothing (rounds). Set to 1 to disable.
    """
    df = _load_per_round(results, cfg, network)
    strategies = df['strategy'].unique()

    fig, ax = plt.subplots(figsize=(9, 5))

    for strategy in strategies:
        sdf   = df[df['strategy'] == strategy]
        pivot = sdf.pivot_table(index='round', columns='run',
                                values='eval_spread', aggfunc='mean')
        mean  = pivot.mean(axis=1).rolling(smooth, min_periods=1).mean()
        std   = pivot.std(axis=1).rolling(smooth, min_periods=1).mean()

        ax.plot(mean.index, mean.values, label=strategy, **_style(strategy))
        ax.fill_between(mean.index,
                        mean.values - std.values,
                        mean.values + std.values,
                        alpha=0.12,
                        color=STRATEGY_COLORS.get(strategy, '#888888'))

    ax.set_xlabel('Round', fontsize=12)
    ax.set_ylabel('Influence Spread (MC estimate)', fontsize=12)
    ax.set_title(f'Influence Spread over Rounds — {network}', fontsize=13)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    _save(fig, os.path.join(cfg.plots_dir, f"{network}_spread_curves.png"))


# ---------------------------------------------------------------------------
# 2. Cumulative regret curves
# ---------------------------------------------------------------------------

def plot_regret_curves(results: dict,
                       cfg,
                       network: str,
                       smooth:  int = 5):
    """
    Cumulative regret R(t) = Σ_{i=1}^{t} (oracle_spread - eval_spread_i).
    Lower is better. GNB should flatten earliest.
    """
    df = _load_per_round(results, cfg, network)
    if 'cumulative_regret' not in df.columns or df['cumulative_regret'].isna().all():
        print(f"  ⚠️  No regret data for {network} — was optimal_spread provided?")
        return

    strategies = df['strategy'].unique()
    fig, ax = plt.subplots(figsize=(9, 5))

    for strategy in strategies:
        sdf   = df[df['strategy'] == strategy]
        pivot = sdf.pivot_table(index='round', columns='run',
                                values='cumulative_regret', aggfunc='mean')
        mean  = pivot.mean(axis=1)
        std   = pivot.std(axis=1)

        ax.plot(mean.index, mean.values, label=strategy, **_style(strategy))
        ax.fill_between(mean.index,
                        mean.values - std.values,
                        mean.values + std.values,
                        alpha=0.12,
                        color=STRATEGY_COLORS.get(strategy, '#888888'))

    ax.set_xlabel('Round', fontsize=12)
    ax.set_ylabel('Cumulative Regret R(T)', fontsize=12)
    ax.set_title(f'Cumulative Regret — {network}', fontsize=13)
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    _save(fig, os.path.join(cfg.plots_dir, f"{network}_regret_curves.png"))


# ---------------------------------------------------------------------------
# 3. Convergence comparison
# ---------------------------------------------------------------------------

def plot_convergence_comparison(results: dict,
                                cfg,
                                network: str):
    """
    Bar chart: mean convergence round per strategy.
    Convergence round = first round where seed set stabilises (Jaccard criterion).
    Missing bars = strategy never converged within T rounds.
    """
    df = _load_summaries(results, cfg, network)

    conv = (df.groupby('strategy')['convergence_round']
              .agg(['mean', 'std'])
              .reset_index()
              .rename(columns={'mean': 'mean_conv', 'std': 'std_conv'}))

    conv = conv.dropna(subset=['mean_conv'])
    conv = conv.sort_values('mean_conv')

    if conv.empty:
        print(f"  ⚠️  No strategies converged on {network}.")
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = [STRATEGY_COLORS.get(s, '#888') for s in conv['strategy']]

    bars = ax.bar(conv['strategy'], conv['mean_conv'],
                  yerr=conv['std_conv'].fillna(0),
                  color=colors, alpha=0.85, capsize=4, edgecolor='white')

    # Highlight GNB bar with a border
    for bar, strat in zip(bars, conv['strategy']):
        if strat == 'GNB':
            bar.set_edgecolor('#333333')
            bar.set_linewidth(2)

    ax.set_xlabel('Strategy', fontsize=12)
    ax.set_ylabel('Convergence Round', fontsize=12)
    ax.set_title(f'Rounds to Convergence — {network}', fontsize=13)
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()

    _save(fig, os.path.join(cfg.plots_dir, f"{network}_convergence.png"))


# ---------------------------------------------------------------------------
# 4. Budget sensitivity (ablation k)
# ---------------------------------------------------------------------------

def plot_ablation_k(cfg,
                    network:    str,
                    metric:     str = 'mean_spread'):
    """
    Line plot: mean_spread or time_avg_regret vs k for each strategy.
    Reads from the ablation CSV written by main.run_ablation_k().

    Parameters
    ----------
    metric : 'mean_spread' or 'time_avg_regret'
    """
    csv_path = os.path.join(cfg.csv_dir, f"{network}_ablation_k.csv")
    if not os.path.exists(csv_path):
        print(f"  ⚠️  Ablation CSV not found: {csv_path}")
        print(f"       Run main.run_ablation_k(cfg, graphs['{network}']) first.")
        return

    df = pd.read_csv(csv_path)
    strategies = df['strategy'].unique()

    fig, ax = plt.subplots(figsize=(8, 5))

    for strategy in strategies:
        sdf = df[df['strategy'] == strategy].sort_values('k')
        ax.plot(sdf['k'], sdf[metric], label=strategy,
                **_style(strategy))
        if metric == 'mean_spread' and 'std_spread' in sdf.columns:
            ax.fill_between(sdf['k'],
                            sdf[metric] - sdf['std_spread'],
                            sdf[metric] + sdf['std_spread'],
                            alpha=0.1,
                            color=STRATEGY_COLORS.get(strategy, '#888'))

    ylabel = ('Mean Influence Spread' if metric == 'mean_spread'
              else 'Time-Averaged Regret')
    ax.set_xlabel('Budget k (seed set size)', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(f'Budget Sensitivity — {network}', fontsize=13)
    ax.set_xticks(config.K_ABLATION)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    _save(fig, os.path.join(cfg.plots_dir, f"{network}_ablation_k_{metric}.png"))


# ---------------------------------------------------------------------------
# 5. Exploration vs exploitation ratio over time
# ---------------------------------------------------------------------------

def plot_exploration_ratio(results: dict,
                           cfg,
                           network: str,
                           window:  int = 10):
    """
    Phase 5.5 of the plan: fraction of seed set that overlaps with the
    previous round's seed set, per strategy over time.

    High overlap = exploitation (agent keeps re-seeding same nodes).
    Low overlap  = exploration (agent tries different nodes).

    Only meaningful for GNB and UCB variants; MaxDegree/Random are constant.
    """
    df = _load_per_round(results, cfg, network)
    strategies = [s for s in df['strategy'].unique()
                  if s not in ('MaxDegree', 'Random')]

    fig, ax = plt.subplots(figsize=(9, 5))

    for strategy in strategies:
        sdf = (df[df['strategy'] == strategy]
               .sort_values(['run', 'round']))

        # Compute overlap between consecutive rounds within each run
        overlap_by_round = []
        for run_id, rdf in sdf.groupby('run'):
            seeds_list = [_parse_seed_set(s) for s in rdf['seed_set'].values]
            overlaps   = [np.nan]
            for i in range(1, len(seeds_list)):
                a = seeds_list[i - 1]
                b = seeds_list[i]
                jaccard = len(a & b) / max(len(a | b), 1)
                overlaps.append(jaccard)
            overlap_by_round.append(overlaps)

        arr  = np.array(overlap_by_round)     # (n_runs, T)
        mean = np.nanmean(arr, axis=0)
        mean_smooth = pd.Series(mean).rolling(window, min_periods=1).mean()

        rounds = sdf['round'].unique()
        ax.plot(sorted(rounds), mean_smooth.values[:len(rounds)],
                label=strategy, **_style(strategy))

    ax.set_xlabel('Round', fontsize=12)
    ax.set_ylabel('Seed Set Jaccard vs Previous Round', fontsize=12)
    ax.set_title(f'Exploration–Exploitation Ratio — {network}', fontsize=13)
    ax.set_ylim(0, 1)
    ax.axhline(0.8, color='grey', linestyle=':', alpha=0.5,
               label='Convergence threshold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    _save(fig, os.path.join(cfg.plots_dir, f"{network}_exploration_ratio.png"))


# ---------------------------------------------------------------------------
# 6. Summary table
# ---------------------------------------------------------------------------

def print_summary_table(results: dict,
                        cfg,
                        network: str):
    """
    Print a formatted summary table for a given network.
    Columns: strategy | mean_spread | late_spread | learning_gain |
             time_avg_regret | convergence_round
    """
    df = _load_summaries(results, cfg, network)

    agg = df.groupby('strategy').agg(
        mean_spread     = ('mean_spread',     'mean'),
        late_spread     = ('late_spread',     'mean'),
        learning_gain   = ('learning_gain',   'mean'),
        time_avg_regret = ('time_avg_regret', 'mean'),
        conv_round      = ('convergence_round', lambda x:
                           f"{x.dropna().mean():.1f}" if x.notna().any() else 'never'),
    ).reset_index()

    agg = agg.sort_values('mean_spread', ascending=False)

    print(f"\n{'='*80}")
    print(f"  Summary — {network}")
    print(f"{'='*80}")
    print(f"  {'Strategy':<14} {'MeanSpread':>11} {'LateSpread':>11} "
          f"{'Gain':>8} {'AvgRegret':>10} {'ConvRound':>10}")
    print(f"  {'-'*74}")
    for _, row in agg.iterrows():
        regret_str = (f"{row['time_avg_regret']:>10.2f}"
                      if pd.notna(row['time_avg_regret']) else f"{'N/A':>10}")
        marker = " ◄" if row['strategy'] == 'GNB' else ""
        print(f"  {row['strategy']:<14} "
              f"{row['mean_spread']:>11.2f} "
              f"{row['late_spread']:>11.2f} "
              f"{row['learning_gain']:>8.2f} "
              f"{regret_str} "
              f"{str(row['conv_round']):>10}"
              f"{marker}")
    print(f"{'='*80}\n")

    return agg


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def _load_per_round(results: dict, cfg, network: str) -> pd.DataFrame:
    """
    Load per-round data from results dict or CSV file.
    Prefers the in-memory results dict if available.
    """
    if results and network in results:
        return pd.DataFrame(results[network]['per_round'])

    csv_path = os.path.join(cfg.csv_dir, f"{network}_per_round.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Per-round CSV not found: {csv_path}\n"
            f"Run main.run_all() first."
        )
    return pd.read_csv(csv_path)


def _load_summaries(results: dict, cfg, network: str) -> pd.DataFrame:
    """Load summary data from results dict or CSV file."""
    if results and network in results:
        return pd.DataFrame(results[network]['summaries'])

    csv_path = os.path.join(cfg.csv_dir, f"{network}_summary.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Summary CSV not found: {csv_path}\n"
            f"Run main.run_all() first."
        )
    return pd.read_csv(csv_path)


def _parse_seed_set(seed_str: str) -> set:
    """Parse '3|17|42' back into {3, 17, 42}."""
    if pd.isna(seed_str) or seed_str == '':
        return set()
    return set(int(v) for v in str(seed_str).split('|') if v)
