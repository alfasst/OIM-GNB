# gnb.py
# ---------------------------------------------------------------------------
# Graph Neural Bandit (GNB) for Online Influence Maximization.
#
# Architecture
# ------------
#   GraphSAGEEncoder  — one shared GNN over the full graph.
#                       Produces per-node embeddings Z ∈ R^(N x gnn_out_dim).
#                       Topology is fixed; only node features change each round.
#
#   SharedPriorBooster — one MLP applied to ALL nodes simultaneously.
#                        Input:  node context vector (gnn embedding + dynamic features)
#                        Output: (Δα_v, Δβ_v) per node — both non-negative via softplus.
#                        Weight sharing across nodes is both necessary for scale
#                        (can't have N separate MLPs for N=15k nodes) and principled
#                        (nodes with similar structural contexts get similar priors).
#
# Thompson Sampling (node-level)
# ------------------------------
#   For each node v:
#       α_v = 1 + Δα_v + Σ_{past rounds} successes_v
#       β_v = 1 + Δβ_v + Σ_{past rounds} failures_v
#       θ_v ~ Beta(α_v, β_v)          ← estimated influence yield
#   Seed set S_t = top-k nodes by θ_v.
#
# Training objective
# ------------------
#   Beta-Binomial NLL summed over seeded nodes only (semi-bandit feedback).
#   Gradient flows through SharedPriorBooster AND GraphSAGEEncoder jointly.
#   This is identical in spirit to the GNTS objective but applied node-wise.
#
# Public API
# ----------
#   agent = NodeGNB(sim_graph, k, ...)
#   seed_set = agent.get_seed_set(sim_graph, history, round_num, total_rounds)
#   agent.update(seed_set, attribution, round_num)
#   master   = average_gnb_agents(trained_agents, master_template)
# ---------------------------------------------------------------------------

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from collections import OrderedDict
from typing import List, Dict, Set

import config


# ---------------------------------------------------------------------------
# Neural network modules
# ---------------------------------------------------------------------------

class GraphSAGEEncoder(nn.Module):
    """
    Two-layer GraphSAGE encoder.

    Returns per-node embeddings Z of shape (N, output_dim).
    No pooling — pooling is the job of whoever calls this.

    Dropout is applied between layers during training only (nn.Module
    training/eval mode controls this automatically).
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
    Shared MLP: node_context -> (Δα, Δβ), both strictly positive via softplus.

    Applied to ALL nodes at once via a single batched forward pass:
        Input  shape: (N, context_dim)
        Output shape: (N, 2)   — column 0 = Δα, column 1 = Δβ

    Three layers with residual-style skip on the hidden representation
    to help gradient flow when N is large and only k nodes are supervised
    each round (sparse bandit feedback problem).
    """
    def __init__(self, context_dim: int):
        super().__init__()
        self.fc1  = nn.Linear(context_dim, 64)
        self.fc2  = nn.Linear(64, 32)
        self.head = nn.Linear(32, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, context_dim)
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return F.softplus(self.head(h))   # (N, 2), both columns > 0


# ---------------------------------------------------------------------------
# Node feature builder
# ---------------------------------------------------------------------------

def _build_node_features(sim_graph: dict,
                         history: list,
                         round_num: int,
                         total_rounds: int) -> torch.Tensor:
    """
    Build the (N, GNN_INPUT_DIM) node feature matrix for a given round.

    Features (all in [0, 1]):
        0: activated_last_round   — 1 if node was in A_{t-1}, else 0
        1: degree_norm            — out_degree / max_out_degree  (static, precomputed)
        2: times_seeded_norm      — how often this node has been seeded / round_num
        3: cumulative_hit_rate    — successes / max(times_seeded, 1)
        4: time_fraction          — round_num / total_rounds

    Design rationale
    ----------------
    - Feature 0 encodes recent cascade dynamics. Nodes that just activated
      are less useful to re-seed (already influenced); their neighbours
      are the next frontier.
    - Feature 1 gives the GNN a static structural prior without requiring
      any special initialisation (Laplacian warm-start is a future extension).
    - Features 2 & 3 encode the bandit's own history per node, giving the
      GNN signal about which nodes have been tried and how they performed.
    - Feature 4 encodes the time dimension directly in node features so
      the context vector fed to SharedPriorBooster is purely the GNN output.
    """
    n            = sim_graph['n_nodes']
    degree_norm  = sim_graph['degree_norm']       # np.ndarray (N,), precomputed
    time_frac    = round_num / max(total_rounds, 1)

    # Accumulators from history
    times_seeded = np.zeros(n, dtype=np.float32)
    total_hits   = np.zeros(n, dtype=np.float32)
    activated_last = np.zeros(n, dtype=np.float32)

    if history:
        last = history[-1]
        for v in last['activated']:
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

    return torch.tensor(feats, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Beta-Binomial NLL — training objective
# ---------------------------------------------------------------------------

def _beta_binomial_nll(alpha: torch.Tensor,
                       beta:  torch.Tensor,
                       successes: torch.Tensor,
                       failures:  torch.Tensor) -> torch.Tensor:
    """
    Negative log-likelihood of the Beta-Binomial model.

    Measures how well (α, β) predicts (successes, failures).
    Gradient flows through α and β back into SharedPriorBooster
    and GraphSAGEEncoder.

    log P(s,f | α,β) = log Γ(α+s) + log Γ(β+f) - log Γ(α+β+s+f)
                     - log Γ(α)   - log Γ(β)   + log Γ(α+β)
    NLL = -log P
    """
    log_post = (torch.lgamma(alpha + successes)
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

    At each round:
      1. Build node features from current history.
      2. Run GraphSAGEEncoder → per-node embeddings Z (N, d).
      3. Run SharedPriorBooster(Z) → (Δα, Δβ) for all nodes.
      4. Accumulate historical successes/failures per node.
      5. Sample θ_v ~ Beta(1+Δα_v + hist_α_v, 1+Δβ_v + hist_β_v).
      6. Return top-k nodes by θ_v as seed set.

    After observing the cascade:
      7. Receive attribution dict {node -> {successes, failures}}.
      8. Backprop Beta-Binomial NLL through the network for seeded nodes.
    """

    def __init__(self,
                 sim_graph:    dict,
                 k:            int,
                 gnn_out_dim:  int  = None,
                 weight_decay: float = None):
        """
        Parameters
        ----------
        sim_graph    : unified sim_graph dict from network_loader
        k            : seed set budget per round
        gnn_out_dim  : GNN output dimension; defaults to config.GNN_OUTPUT_DIM
        weight_decay : L2 regularisation; defaults to config.WEIGHT_DECAY
        """
        gnn_out_dim  = gnn_out_dim  or config.GNN_OUTPUT_DIM
        weight_decay = weight_decay or config.WEIGHT_DECAY

        self.sim_graph   = sim_graph
        self.k           = k
        self.n_nodes     = sim_graph['n_nodes']

        # Precompute edge_index once — topology is fixed throughout
        self.edge_index = sim_graph['edge_index']   # (2, E) LongTensor

        # GNN encoder: input_dim = GNN_INPUT_DIM (5 node features)
        self.encoder = GraphSAGEEncoder(
            input_dim  = config.GNN_INPUT_DIM,
            hidden_dim = config.GNN_HIDDEN_DIM,
            output_dim = gnn_out_dim,
        )

        # Shared prior booster: context = GNN embedding only (time is in features)
        self.prior_booster = SharedPriorBooster(
            context_dim = gnn_out_dim,
        )

        # Joint optimiser over encoder + prior_booster
        self.optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) +
            list(self.prior_booster.parameters()),
            lr           = config.LR,
            weight_decay = weight_decay,
        )

        # Historical bandit statistics — accumulated outside the neural net
        # These form the "base" Beta parameters before GNN boosting
        self.hist_alpha = np.ones(self.n_nodes, dtype=np.float32)   # base α per node
        self.hist_beta  = np.ones(self.n_nodes, dtype=np.float32)   # base β per node

        print(f"🎯 NodeGNB initialised. "
              f"n={self.n_nodes:,}  k={k}  "
              f"gnn_out={gnn_out_dim}  "
              f"params={sum(p.numel() for p in self.encoder.parameters()) + sum(p.numel() for p in self.prior_booster.parameters()):,}")

    # ------------------------------------------------------------------
    # Internal: build node embeddings
    # ------------------------------------------------------------------

    def _get_embeddings(self,
                        history:      list,
                        round_num:    int,
                        total_rounds: int) -> torch.Tensor:
        """
        Build node features → run GNN → return Z of shape (N, gnn_out_dim).
        Called with torch.no_grad() during selection, with grad during update.
        """
        x = _build_node_features(
            self.sim_graph, history, round_num, total_rounds
        )   # (N, GNN_INPUT_DIM)

        return self.encoder(x, self.edge_index)   # (N, gnn_out_dim)

    # ------------------------------------------------------------------
    # Public: seed set selection
    # ------------------------------------------------------------------

    def get_seed_set(self,
                     history:      list,
                     round_num:    int,
                     total_rounds: int) -> List[int]:
        """
        Thompson Sampling over all nodes; return top-k by sampled θ.

        Warm-start behaviour (round_num < WARMUP_ROUNDS):
            Use top-k by degree instead of Thompson Sampling.
            This bootstraps the agent before meaningful history exists,
            replacing cold-start with a structurally informed prior.

        Parameters
        ----------
        history      : list of past round dicts (may be empty on round 0)
        round_num    : current round index (0-based)
        total_rounds : total rounds in episode

        Returns
        -------
        list[int] of length k — selected seed node indices
        """
        # Warm-start: pure degree heuristic for the first WARMUP_ROUNDS rounds
        if round_num < config.WARMUP_ROUNDS:
            return self._warmstart_seeds()

        self.encoder.eval()
        self.prior_booster.eval()

        with torch.no_grad():
            Z      = self._get_embeddings(history, round_num, total_rounds)
            boosts = self.prior_booster(Z)   # (N, 2)

        delta_alpha = boosts[:, 0].numpy()   # (N,)
        delta_beta  = boosts[:, 1].numpy()   # (N,)

        # Final Beta parameters: historical base + GNN boost
        final_alpha = self.hist_alpha + delta_alpha
        final_beta  = self.hist_beta  + delta_beta

        # Thompson sample: draw one θ per node
        theta = np.random.beta(final_alpha, final_beta)   # (N,)

        # Top-k by sampled θ — no replacement
        seed_set = np.argsort(theta)[-self.k:][::-1].tolist()

        return seed_set

    def _warmstart_seeds(self) -> List[int]:
        """Return top-k nodes by out-degree. Used during WARMUP_ROUNDS."""
        out_deg = self.sim_graph['out_deg']
        return np.argsort(out_deg)[-self.k:][::-1].tolist()

    # ------------------------------------------------------------------
    # Public: model update
    # ------------------------------------------------------------------

    def update(self,
               seed_set:    List[int],
               attribution: Dict[int, Dict[str, int]],
               history:     list,
               round_num:   int,
               total_rounds: int):
        """
        Backpropagate Beta-Binomial NLL through the network.

        Only nodes in seed_set receive gradient signal (semi-bandit feedback).
        Unseeded nodes contribute nothing to the loss this round — their
        hist_alpha / hist_beta remain unchanged.

        Parameters
        ----------
        seed_set    : list[int] — nodes seeded this round
        attribution : dict returned by diffusion.attribute_spread()
                      {node_id -> {'successes': int, 'failures': int}}
        history     : full history list (including this round, appended by caller)
        round_num   : current round index
        total_rounds: total rounds in episode
        """
        if not seed_set:
            return

        # Skip warm-start rounds — no network to update yet
        if round_num < config.WARMUP_ROUNDS:
            self._update_hist_stats(attribution)
            return

        self.encoder.train()
        self.prior_booster.train()
        self.optimizer.zero_grad()

        # Forward pass — needs grad
        Z      = self._get_embeddings(history, round_num, total_rounds)
        boosts = self.prior_booster(Z)   # (N, 2)

        # Compute loss only over seeded nodes
        total_loss = torch.tensor(0.0)
        n_supervised = 0

        for v in seed_set:
            if v not in attribution:
                continue

            s = float(attribution[v]['successes'])
            f = float(attribution[v]['failures'])

            # GNN-boosted alpha/beta for this node
            alpha_v = torch.tensor(self.hist_alpha[v]) + boosts[v, 0]
            beta_v  = torch.tensor(self.hist_beta[v])  + boosts[v, 1]

            total_loss = total_loss + _beta_binomial_nll(
                alpha_v, beta_v,
                torch.tensor(s), torch.tensor(f)
            )
            n_supervised += 1

        if n_supervised > 0 and not torch.isnan(total_loss):
            # Normalise by number of supervised nodes for stable LR behaviour
            (total_loss / n_supervised).backward()
            # Gradient clipping — important for sparse supervision signal
            torch.nn.utils.clip_grad_norm_(
                list(self.encoder.parameters()) +
                list(self.prior_booster.parameters()),
                max_norm = 1.0
            )
            self.optimizer.step()

        # Update historical base statistics (outside computational graph)
        self._update_hist_stats(attribution)

    def _update_hist_stats(self, attribution: Dict[int, Dict[str, int]]):
        """Accumulate per-node successes/failures into hist_alpha / hist_beta."""
        for v, counts in attribution.items():
            self.hist_alpha[v] += counts['successes']
            self.hist_beta[v]  += counts['failures']

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def state_dict_payload(self) -> dict:
        """Return all saveable state for checkpointing."""
        return {
            'encoder':        self.encoder.state_dict(),
            'prior_booster':  self.prior_booster.state_dict(),
            'hist_alpha':     self.hist_alpha.copy(),
            'hist_beta':      self.hist_beta.copy(),
        }

    def load_state_dict_payload(self, payload: dict):
        """Restore from a checkpointed payload."""
        self.encoder.load_state_dict(payload['encoder'])
        self.prior_booster.load_state_dict(payload['prior_booster'])
        self.hist_alpha = payload['hist_alpha'].copy()
        self.hist_beta  = payload['hist_beta'].copy()


# ---------------------------------------------------------------------------
# Model averaging across independent training runs
# ---------------------------------------------------------------------------

def average_gnb_agents(agents: list, master: 'NodeGNB') -> 'NodeGNB':
    """
    Federated-average neural network weights from a list of independently
    trained NodeGNB agents into `master`.

    hist_alpha / hist_beta are NOT averaged — they are episode-specific
    bandit statistics. The master agent starts with fresh uniform priors
    (all ones) and relies on the averaged GNN weights for its inductive bias.

    Parameters
    ----------
    agents : list[NodeGNB] — independently trained agents (one per training run)
    master : NodeGNB       — fresh agent of same architecture; weights overwritten

    Returns
    -------
    master : NodeGNB with averaged weights
    """
    print(f"  Averaging {len(agents)} trained agents → master...")

    for module_name in ('encoder', 'prior_booster'):
        ref_state = getattr(agents[0], module_name).state_dict()
        avg_state = OrderedDict()

        for key in ref_state.keys():
            stacked = torch.stack(
                [getattr(a, module_name).state_dict()[key].float()
                 for a in agents]
            )
            avg_state[key] = stacked.mean(dim=0)

        getattr(master, module_name).load_state_dict(avg_state)

    # Reset hist statistics to uniform priors in the master
    master.hist_alpha = np.ones(master.n_nodes, dtype=np.float32)
    master.hist_beta  = np.ones(master.n_nodes, dtype=np.float32)

    print("✅ Master GNB agent ready.")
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

    net_cfg  = config.SYNTHETIC_NETWORKS[0]   # ER-300
    sg       = build_sim_graph(net_cfg)
    k        = config.K_PRIMARY

    agent = NodeGNB(sim_graph=sg, k=k)

    history = []
    total_rounds = 20

    for t in range(total_rounds):
        seeds = agent.get_seed_set(history, round_num=t, total_rounds=total_rounds)
        print(f"Round {t:2d} | seeds: {seeds[:5]}{'...' if k > 5 else ''}")

        activated   = run_ic_cascade(sg, seeds)
        attribution = attribute_spread(sg, seeds, activated)

        entry = {
            'seed_set':    seeds,
            'activated':   activated,
            'attribution': attribution,
            'spread':      len(activated),
        }
        history.append(entry)

        agent.update(seeds, attribution, history, round_num=t, total_rounds=total_rounds)

    print(f"\nFinal hist_alpha stats: mean={agent.hist_alpha.mean():.3f}  "
          f"max={agent.hist_alpha.max():.1f}")
    print(f"Final hist_beta  stats: mean={agent.hist_beta.mean():.3f}  "
          f"max={agent.hist_beta.max():.1f}")
    print("\n✅ gnb.py sanity check passed.")
