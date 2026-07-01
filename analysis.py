# analysis.py
# Post-experiment analysis and plotting for GNB OIM results.
# Reads from CSV files written by main.py.
# Run locally: python analysis.py --base-dir /path/to/results

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Optional

import config


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

STRATEGY_COLORS = {
    'GNB'       : '#E63946',
    'DILinUCB'  : '#457B9D',
    'IMLinUCB'  : '#1D3557',
    'CUCB'      : '#2A9D8F',
    'UCB'       : '#52B788',
    'MaxDegree' : '#F4A261',
    'Random'    : '#ADB5BD',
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
    print(f"  saved → {path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_spread_curves(csv_dir: str, plots_dir: str, network: str, smooth: int = 5):
    df = _load_per_round(csv_dir, network)
    fig, ax = plt.subplots(figsize=(9, 5))

    for strategy in df['strategy'].unique():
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
    ax.set_title(f'Influence Spread — {network}', fontsize=13)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, os.path.join(plots_dir, f"{network}_spread_curves.png"))


def plot_regret_curves(csv_dir: str, plots_dir: str, network: str, smooth: int = 5):
    df = _load_per_round(csv_dir, network)
    if 'cumulative_regret' not in df.columns or df['cumulative_regret'].isna().all():
        print(f"  skipping regret curves for {network} — no oracle data")
        return

    fig, ax = plt.subplots(figsize=(9, 5))

    for strategy in df['strategy'].unique():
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
    ax.set_ylabel('Cumulative Regret', fontsize=12)
    ax.set_title(f'Cumulative Regret — {network}', fontsize=13)
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, os.path.join(plots_dir, f"{network}_regret_curves.png"))


def plot_convergence_comparison(csv_dir: str, plots_dir: str, network: str):
    df   = _load_summaries(csv_dir, network)
    conv = (df.groupby('strategy')['convergence_round']
              .agg(['mean', 'std'])
              .reset_index()
              .rename(columns={'mean': 'mean_conv', 'std': 'std_conv'})
              .dropna(subset=['mean_conv'])
              .sort_values('mean_conv'))

    if conv.empty:
        print(f"  skipping convergence chart for {network} — no strategy converged")
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    colors  = [STRATEGY_COLORS.get(s, '#888') for s in conv['strategy']]
    bars    = ax.bar(conv['strategy'], conv['mean_conv'],
                     yerr=conv['std_conv'].fillna(0),
                     color=colors, alpha=0.85, capsize=4, edgecolor='white')

    for bar, strat in zip(bars, conv['strategy']):
        if strat == 'GNB':
            bar.set_edgecolor('#333333')
            bar.set_linewidth(2)

    ax.set_xlabel('Strategy', fontsize=12)
    ax.set_ylabel('Convergence Round', fontsize=12)
    ax.set_title(f'Rounds to Convergence — {network}', fontsize=13)
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    _save(fig, os.path.join(plots_dir, f"{network}_convergence.png"))


def plot_ablation_k(csv_dir: str, plots_dir: str, network: str,
                    metric: str = 'mean_spread'):
    path = os.path.join(csv_dir, f"{network}_ablation_k.csv")
    if not os.path.exists(path):
        print(f"  skipping ablation_k for {network} — file not found")
        return

    df  = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(8, 5))

    for strategy in df['strategy'].unique():
        sdf = df[df['strategy'] == strategy].sort_values('k')
        ax.plot(sdf['k'], sdf[metric], label=strategy, **_style(strategy))
        if metric == 'mean_spread' and 'std_spread' in sdf.columns:
            ax.fill_between(sdf['k'],
                            sdf[metric] - sdf['std_spread'],
                            sdf[metric] + sdf['std_spread'],
                            alpha=0.1,
                            color=STRATEGY_COLORS.get(strategy, '#888'))

    ax.set_xlabel('Budget k', fontsize=12)
    ax.set_ylabel('Mean Influence Spread' if metric == 'mean_spread'
                  else 'Time-Averaged Regret', fontsize=12)
    ax.set_title(f'Budget Sensitivity — {network}', fontsize=13)
    ax.set_xticks(config.K_ABLATION)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, os.path.join(plots_dir, f"{network}_ablation_k_{metric}.png"))


def plot_exploration_ratio(csv_dir: str, plots_dir: str, network: str, window: int = 10):
    df = _load_per_round(csv_dir, network)
    strategies = [s for s in df['strategy'].unique()
                  if s not in ('MaxDegree', 'Random')]

    fig, ax = plt.subplots(figsize=(9, 5))

    for strategy in strategies:
        sdf = df[df['strategy'] == strategy].sort_values(['run', 'round'])
        overlap_by_run = []

        for _, rdf in sdf.groupby('run'):
            seeds_list = [_parse_seed_set(s) for s in rdf['seed_set'].values]
            overlaps   = [np.nan]
            for i in range(1, len(seeds_list)):
                a, b = seeds_list[i - 1], seeds_list[i]
                overlaps.append(len(a & b) / max(len(a | b), 1))
            overlap_by_run.append(overlaps)

        arr  = np.array(overlap_by_run)
        mean = pd.Series(np.nanmean(arr, axis=0)).rolling(window, min_periods=1).mean()
        rounds = sorted(sdf['round'].unique())
        ax.plot(rounds, mean.values[:len(rounds)], label=strategy, **_style(strategy))

    ax.set_xlabel('Round', fontsize=12)
    ax.set_ylabel('Seed Set Jaccard vs Previous Round', fontsize=12)
    ax.set_title(f'Exploration–Exploitation Ratio — {network}', fontsize=13)
    ax.set_ylim(0, 1)
    ax.axhline(0.8, color='grey', linestyle=':', alpha=0.5, label='Convergence threshold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, os.path.join(plots_dir, f"{network}_exploration_ratio.png"))


def print_summary_table(csv_dir: str, network: str):
    df  = _load_summaries(csv_dir, network)
    agg = df.groupby('strategy').agg(
        mean_spread     = ('mean_spread',       'mean'),
        late_spread     = ('late_spread',       'mean'),
        learning_gain   = ('learning_gain',     'mean'),
        time_avg_regret = ('time_avg_regret',   'mean'),
        conv_round      = ('convergence_round', lambda x:
                           f"{x.dropna().mean():.1f}" if x.notna().any() else 'never'),
    ).reset_index().sort_values('mean_spread', ascending=False)

    print(f"\n{'='*80}")
    print(f"  {network}")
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
              f"{str(row['conv_round']):>10}{marker}")
    print(f"{'='*80}\n")
    return agg


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_per_round(csv_dir: str, network: str) -> pd.DataFrame:
    path = os.path.join(csv_dir, f"{network}_per_round.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Not found: {path}")
    return pd.read_csv(path)


def _load_summaries(csv_dir: str, network: str) -> pd.DataFrame:
    path = os.path.join(csv_dir, f"{network}_summary.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Not found: {path}")
    return pd.read_csv(path)


def _parse_seed_set(seed_str: str) -> set:
    if pd.isna(seed_str) or seed_str == '':
        return set()
    return set(int(v) for v in str(seed_str).split('|') if v)


# ---------------------------------------------------------------------------
# __main__
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-dir', type=str, default='.',
                        help='Base directory containing csv/ and plots/ folders')
    args = parser.parse_args()

    csv_dir   = os.path.join(args.base_dir, 'csv')
    plots_dir = os.path.join(args.base_dir, 'plots')

    all_networks = (
        [n['name'] for n in config.SYNTHETIC_NETWORKS] +
        [n['name'] for n in config.REAL_NETWORKS]
    )

    available = [
        name for name in all_networks
        if os.path.exists(os.path.join(csv_dir, f"{name}_per_round.csv"))
    ]
    skipped = set(all_networks) - set(available)
    for name in skipped:
        print(f"  skipping '{name}' — no results in {csv_dir}")

    if not available:
        print("No results found. Exiting.")
        raise SystemExit(0)

    print(f"\nPlotting: {available}")
    os.makedirs(plots_dir, exist_ok=True)

    for network in available:
        print(f"\n{network}")
        summary_path  = os.path.join(csv_dir, f"{network}_summary.csv")
        has_summary   = os.path.exists(summary_path)

        try:
            plot_spread_curves(csv_dir, plots_dir, network)
        except Exception as e:
            print(f"  spread_curves: {e}")

        try:
            plot_regret_curves(csv_dir, plots_dir, network)
        except Exception as e:
            print(f"  regret_curves: {e}")

        if has_summary:
            try:
                plot_convergence_comparison(csv_dir, plots_dir, network)
            except Exception as e:
                print(f"  convergence: {e}")

            try:
                print_summary_table(csv_dir, network)
            except Exception as e:
                print(f"  summary_table: {e}")

        try:
            plot_exploration_ratio(csv_dir, plots_dir, network)
        except Exception as e:
            print(f"  exploration_ratio: {e}")

        try:
            plot_ablation_k(csv_dir, plots_dir, network, metric='mean_spread')
            plot_ablation_k(csv_dir, plots_dir, network, metric='time_avg_regret')
        except Exception as e:
            print(f"  ablation_k: {e}")

    print(f"\ndone → {plots_dir}")
