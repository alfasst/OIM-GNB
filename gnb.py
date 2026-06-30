# gnb.py
# ---------------------------------------------------------------------------
# Graph Neural Bandit (GNB) for Online Influence Maximization.
#
# Architecture
# ------------
#   GraphSAGEEncoder   — two-layer GraphSAGE over the full graph.
#                        Per-node embeddings Z ∈ R^(N x gnn_out_dim).
#
#   SharedPriorBooster — shared MLP over all nodes simultaneously.
#                        Output: (Δα_v, Δβ_v) per node via softplus.
#
# Thompson Sampling (node-level)
# ------------------------------
#   α_v = 1 + Δα_v + hist_successes_v
#   β_v = 1 + Δβ_v + hist_failures_v
#   θ_v ~ Beta(α_v, β_v)
#   S_t = top-k nodes by θ_v
#
# GPU support
# -----------
#   DEVICE is resolved once at import time: CUDA > MPS > CPU.
#   All model parameters and graph tensors live on DEVICE.
#   hist_alpha / hist_beta stay on CPU (numpy) — they are small and
#   only involved in scalar arithmetic, not batch GPU ops.
#   The edge_index tensor is moved to DEVICE once at agent construction
#   and reused every round (topology never changes).
# ---------------------------------------------------------------------------

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from collections import OrderedDict
from typing import List, Dict

import config


# ---------------------------------------------------------------------------
# Device resolution — GPU with CPU fallback
# ---------------------------------------------------------------------------

def _resolve_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():   # Apple Silicon fallback
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"  🖥  GNB device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == 'cuda' else ""))
    return device

DEVICE = _resolve_device()


# ---------------------------------------------------------------------------
# Neural network modules
# ---------------------------------------------------------------------------

class GraphSAGEEncoder(nn.Module):
    """
    Two-layer GraphSAGE encoder.
    Returns per-node embeddings Z of shape (N, output_dim).
    Dropout applied between layers during training only.
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.conv1 = SAGEConv(input_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.3, training=self.training)
        x = self.conv2(x, edge_index)
        return x   # (N, output_dim)


class SharedPriorBooster(nn.Module):
    """
    Shared MLP: node context → (Δα, Δβ), both strictly positive via softplus.
    Input  shape: (N, context_dim)
    Output shape: (N, 2)
    """
    def __init__(self, context_dim: int):
        super().__init__()
        self.fc1  = nn.Linear(context_dim, 64)
        self.fc2  = nn.Linear(64, 32)
        self.head = nn.Linear(32, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return F.softplus(self.head(h))   # (N, 2), both > 0


# ---------------------------------------------------------------------------
# Node feature builder
# ---------------------------------------------------------------------------

def _build_node_features(sim_graph: dict,
                         history:      list,
                         round_num:    int,
                         total_rounds: int) -> torch.Tensor:
    """
    Build (N, GNN_INPUT_DIM) node feature matrix and return as a CPU tensor.
    The caller moves it to DEVICE before the GNN forward pass.

    Features (all in [0, 1]):
        0: activated_last_round  — 1 if node was in A_{t-1}
        1: degree_norm           — out_degree / max_out_degree (static)
        2: times_seeded_norm     — times seeded / round_num
        3: cumulative_hit_rate   — successes / max(times_seeded, 1)
        4: time_fraction         — round_num / total_rounds

    Built entirely in numpy (fast), converted to tensor at the end.
    History iteration is O(T * k) — acceptable for T=200, k=10.
    """
    n           = sim_graph['n_nodes']
    degree_norm = sim_graph['degree_norm']
    time_frac   = round_num / max(total_rounds, 1)

    times_seeded   = np.zeros(n, dtype=np.float32)
    total_hits     = np.zeros(n, dtype=np.float32)
    activated_last = np.zeros(n, dtype=np.float32)

    if history:
        for v in history[-1]['activated']:
            activated_last[v] = 1.0

        for entry in history:
            for v in entry['seed_set']:
                times_seeded[v] += 1.0
            if 'attribution' in entry:
                for v, counts in entry['attribution'].items():
                    total_hits[v] += counts['successes']

    times_seeded_norm = times_seeded / max(round_num, 1)
    hit_rate          = total_hits / np.maximum(times_seeded, 1.0)

    feats = np.stack([
        activated_last,
        degree_norm.astype(np.float32),
        times_seeded_norm,
        hit_rate,
        np.full(n, time_frac, dtype=np.float32),
    ], axis=1)   # (N, 5)

    return torch.tensor(feats, dtype=torch.float32)   # CPU tensor; moved to DEVICE in caller


# ---------------------------------------------------------------------------
# Beta-Binomial NLL
# ---------------------------------------------------------------------------

def _beta_binomial_nll(alpha:     torch.Tensor,
                       beta:      torch.Tensor,
                       successes: torch.Tensor,
                       failures:  torch.Tensor) -> torch.Tensor:
    """
    NLL of Beta-Binomial model. All tensors must be on the same device.
    log P(s,f|α,β) = logΓ(α+s) + logΓ(β+f) - logΓ(α+β+s+f)
                   - logΓ(α)   - logΓ(β)   + logΓ(α+β)
    """
    log_post  = (torch.lgamma(alpha + successes)
                 + torch.lgamma(beta  + failures)
                 - torch.lgamma(alpha + beta + successes + failures))
    log_prior = (torch.lgamma(alpha)
                 + torch.lgamma(beta)
                 - torch.lgamma(alpha + beta))
    return -(log_post - log_prior)


# ---------------------------------------------------------------------------
# NodeGNB — main agent class
# ---------------------------------------------------------------------------

class NodeGNB:
    """
    Graph Neural Bandit for Online Influence Maximization.

    All neural network parameters and the edge_index tensor live on DEVICE.
    hist_alpha / hist_beta are numpy arrays on CPU — they are never involved
    in GPU ops, only in the final Beta sampling step (numpy).
    """

    def __init__(self,
                 sim_graph:    dict,
                 k:            int,
                 gnn_out_dim:  int   = None,
                 weight_decay: float = None,
                 device:       torch.device = None):

        self.device      = device or DEVICE
        self.sim_graph   = sim_graph
        self.k           = k
        self.n_nodes     = sim_graph['n_nodes']
        gnn_out_dim      = gnn_out_dim  or config.GNN_OUTPUT_DIM
        weight_decay     = weight_decay or config.WEIGHT_DECAY

        # Move edge_index to device once — reused every round
        self.edge_index = sim_graph['edge_index'].to(self.device)

        # Models on device
        self.encoder = GraphSAGEEncoder(
            input_dim  = config.GNN_INPUT_DIM,
            hidden_dim = config.GNN_HIDDEN_DIM,
            output_dim = gnn_out_dim,
        ).to(self.device)

        self.prior_booster = SharedPriorBooster(
            context_dim = gnn_out_dim,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) +
            list(self.prior_booster.parameters()),
            lr           = config.LR,
            weight_decay = weight_decay,
        )

        # Historical bandit stats — CPU numpy, never on GPU
        self.hist_alpha = np.ones(self.n_nodes, dtype=np.float32)
        self.hist_beta  = np.ones(self.n_nodes, dtype=np.float32)

        n_params = (sum(p.numel() for p in self.encoder.parameters()) +
                    sum(p.numel() for p in self.prior_booster.parameters()))
        print(f"  🎯 NodeGNB | n={self.n_nodes:,}  k={k}  "
              f"gnn_out={gnn_out_dim}  params={n_params:,}  "
              f"device={self.device}")

    # ------------------------------------------------------------------
    # Internal: GNN forward pass
    # ------------------------------------------------------------------

    def _get_embeddings(self,
                        history:      list,
                        round_num:    int,
                        total_rounds: int) -> torch.Tensor:
        """
        Build node features (CPU numpy → tensor) → move to device → GNN forward.
        Returns Z of shape (N, gnn_out_dim) on DEVICE.
        """
        x = _build_node_features(
            self.sim_graph, history, round_num, total_rounds
        ).to(self.device)                             # (N, 5) on DEVICE

        return self.encoder(x, self.edge_index)       # (N, gnn_out_dim) on DEVICE

    # ------------------------------------------------------------------
    # Public: seed set selection
    # ------------------------------------------------------------------

    def get_seed_set(self,
                     history:      list,
                     round_num:    int,
                     total_rounds: int) -> List[int]:
        """
        Thompson Sampling → top-k nodes by sampled θ.
        Warm-start: top-k by degree for the first WARMUP_ROUNDS rounds.
        """
        if round_num < config.WARMUP_ROUNDS:
            return self._warmstart_seeds()

        self.encoder.eval()
        self.prior_booster.eval()

        with torch.no_grad():
            Z      = self._get_embeddings(history, round_num, total_rounds)
            boosts = self.prior_booster(Z)                  # (N, 2) on DEVICE
            boosts_cpu = boosts.cpu().numpy()               # move to CPU for numpy Beta

        delta_alpha = boosts_cpu[:, 0]   # (N,)
        delta_beta  = boosts_cpu[:, 1]   # (N,)

        final_alpha = self.hist_alpha + delta_alpha
        final_beta  = self.hist_beta  + delta_beta

        # Beta sampling is numpy — always on CPU
        theta    = np.random.beta(final_alpha, final_beta)
        seed_set = np.argsort(theta)[-self.k:][::-1].tolist()

        return seed_set

    def _warmstart_seeds(self) -> List[int]:
        out_deg = self.sim_graph['out_deg']
        return np.argsort(out_deg)[-self.k:][::-1].tolist()

    # ------------------------------------------------------------------
    # Public: model update
    # ------------------------------------------------------------------

    def update(self,
               seed_set:     List[int],
               attribution:  Dict[int, Dict[str, int]],
               history:      list,
               round_num:    int,
               total_rounds: int):
        """
        Backpropagate Beta-Binomial NLL through encoder + prior_booster.
        Only seeded nodes receive gradient (semi-bandit feedback).

        All loss tensors are built on DEVICE. hist_alpha/hist_beta scalars
        are converted to device tensors inline for the NLL computation,
        then immediately discarded — they are never stored on GPU.
        """
        if not seed_set:
            return

        if round_num < config.WARMUP_ROUNDS:
            self._update_hist_stats(attribution)
            return

        self.encoder.train()
        self.prior_booster.train()
        self.optimizer.zero_grad()

        Z      = self._get_embeddings(history, round_num, total_rounds)  # on DEVICE
        boosts = self.prior_booster(Z)                                    # (N, 2) on DEVICE

        total_loss   = torch.tensor(0.0, device=self.device)
        n_supervised = 0

        for v in seed_set:
            if v not in attribution:
                continue

            s = float(attribution[v]['successes'])
            f = float(attribution[v]['failures'])

            # hist scalars → device tensors (no_grad; just numeric values)
            alpha_v = (torch.tensor(self.hist_alpha[v], device=self.device)
                       + boosts[v, 0])
            beta_v  = (torch.tensor(self.hist_beta[v],  device=self.device)
                       + boosts[v, 1])

            total_loss = total_loss + _beta_binomial_nll(
                alpha_v, beta_v,
                torch.tensor(s, device=self.device),
                torch.tensor(f, device=self.device),
            )
            n_supervised += 1

        if n_supervised > 0 and not torch.isnan(total_loss):
            (total_loss / n_supervised).backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.encoder.parameters()) +
                list(self.prior_booster.parameters()),
                max_norm=1.0,
            )
            self.optimizer.step()

        self._update_hist_stats(attribution)

    def _update_hist_stats(self, attribution: Dict[int, Dict[str, int]]):
        for v, counts in attribution.items():
            self.hist_alpha[v] += counts['successes']
            self.hist_beta[v]  += counts['failures']

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def state_dict_payload(self) -> dict:
        """
        Returns CPU state dict for safe cross-device saving.
        Always saves to CPU regardless of training device so the checkpoint
        can be loaded on a CPU-only machine without modification.
        """
        return {
            'encoder':       {k: v.cpu() for k, v in self.encoder.state_dict().items()},
            'prior_booster': {k: v.cpu() for k, v in self.prior_booster.state_dict().items()},
            'hist_alpha':    self.hist_alpha.copy(),
            'hist_beta':     self.hist_beta.copy(),
        }

    def load_state_dict_payload(self, payload: dict):
        """Load checkpoint. Tensors are moved to self.device after loading."""
        self.encoder.load_state_dict(
            {k: v.to(self.device) for k, v in payload['encoder'].items()}
        )
        self.prior_booster.load_state_dict(
            {k: v.to(self.device) for k, v in payload['prior_booster'].items()}
        )
        self.hist_alpha = payload['hist_alpha'].copy()
        self.hist_beta  = payload['hist_beta'].copy()


# ---------------------------------------------------------------------------
# Model averaging
# ---------------------------------------------------------------------------

def average_gnb_agents(agents: list, master: 'NodeGNB') -> 'NodeGNB':
    """
    Average neural weights from independently trained agents into master.
    All averaging is done in float32 on CPU to avoid device mismatches.
    Averaged weights are then moved to master.device.
    hist_alpha / hist_beta are reset to uniform — episode-specific stats
    must not carry over into test episodes.
    """
    print(f"  Averaging {len(agents)} agents → master (device={master.device})...")

    for module_name in ('encoder', 'prior_booster'):
        ref_state = getattr(agents[0], module_name).state_dict()
        avg_state = OrderedDict()

        for key in ref_state.keys():
            # Pull all to CPU float32, stack, mean, move to master device
            stacked = torch.stack([
                getattr(a, module_name).state_dict()[key].cpu().float()
                for a in agents
            ])
            avg_state[key] = stacked.mean(dim=0).to(master.device)

        getattr(master, module_name).load_state_dict(avg_state)

    master.hist_alpha = np.ones(master.n_nodes, dtype=np.float32)
    master.hist_beta  = np.ones(master.n_nodes, dtype=np.float32)

    print("  ✅ Master GNB ready.")
    return master


# ---------------------------------------------------------------------------
# CLI — sanity check
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    import config
    from network_loader import build_sim_graph
    from diffusion import run_ic_cascade, attribute_spread

    print("=== gnb.py sanity check ===\n")
    print(f"PyTorch version : {torch.__version__}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU             : {torch.cuda.get_device_name(0)}")

    net_cfg      = config.SYNTHETIC_NETWORKS[0]
    sg           = build_sim_graph(net_cfg)
    k            = config.K_PRIMARY
    total_rounds = 20

    agent   = NodeGNB(sim_graph=sg, k=k)
    history = []

    for t in range(total_rounds):
        seeds       = agent.get_seed_set(history, round_num=t, total_rounds=total_rounds)
        activated   = run_ic_cascade(sg, seeds)
        attribution = attribute_spread(sg, seeds, activated)

        history.append({
            'seed_set':    seeds,
            'activated':   activated,
            'attribution': attribution,
            'spread':      len(activated),
        })

        agent.update(seeds, attribution, history, round_num=t, total_rounds=total_rounds)
        print(f"  t={t:2d} | spread={len(activated):3d} | "
              f"α_mean={agent.hist_alpha.mean():.2f}")

    print(f"\n✅ gnb.py sanity check passed on {DEVICE}.")
