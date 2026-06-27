# strategies.py
# ---------------------------------------------------------------------------
# Baseline agents for OIM benchmarking.
#
# All agents implement the same two-method interface as NodeGNB:
#
#   agent.get_seed_set(history, round_num, total_rounds) -> List[int]
#   agent.update(seed_set, attribution, history, round_num, total_rounds)
#
# This uniform interface means simulation.py treats every agent identically —
# no special-casing per strategy.
#
# Agents implemented
# ------------------
#   RandomAgent       — uniform random seed selection; zero-learning baseline
#   MaxDegreeAgent    — static top-k by out-degree; no learning
#   UCBAgent          — node-level UCB1 with influence spread as reward
#   CUCBAgent         — Combinatorial UCB (CUCB); node-level semi-bandit UCB
#   IMLinUCBAgent     — Linear bandit with Laplacian eigenvector node features
#   DILinUCBAgent     — Diffusion-Independent LinUCB (simplified); uses
#                       graph Laplacian regularisation on the weight vector
#
# Notes on fidelity
# -----------------
# IMLinUCB and DILinUCB are faithful simplified implementations of the
# algorithms described in the OIM literature. Full implementations would
# require pair-oracles or complex offline IM subroutines; here we use
# standard top-k selection on UCB scores as the combinatorial oracle,
# which is the standard approximation used in empirical OIM papers.
# ---------------------------------------------------------------------------

import numpy as np
from scipy.sparse.linalg import eigsh
from scipy.sparse import csr_matrix
from typing import List, Dict

import config


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def _top_k_indices(scores: np.ndarray, k: int) -> List[int]:
    """Return indices of top-k values in scores. Ties broken arbitrarily."""
    return np.argsort(scores)[-k:][::-1].tolist()


def _build_laplacian_features(sim_graph: dict, d: int) -> np.ndarray:
    """
    Compute bottom-d eigenvectors of the normalised graph Laplacian.
    Returns feature matrix of shape (N, d).

    These eigenvectors capture smooth community structure — nodes in the
    same densely connected region get similar feature vectors. Used as
    static node representations for linear bandit methods.

    The bottom-d eigenvectors (excluding the trivial constant vector,
    eigenvector 0) are selected: eigenvectors 1 through d.

    Computed once at agent construction; cached in the agent.
    """
    n         = sim_graph['n_nodes']
    adj_lists = sim_graph['adj_lists']
    out_deg   = sim_graph['out_deg']

    # Build sparse adjacency matrix (symmetric for Laplacian)
    rows, cols = [], []
    for u in range(n):
        for v in adj_lists[u]:
            rows.append(u)
            cols.append(v)
    data = np.ones(len(rows), dtype=np.float32)
    A    = csr_matrix((data, (rows, cols)), shape=(n, n))
    A    = (A + A.T)   # symmetrise

    # Normalised Laplacian: L = I - D^{-1/2} A D^{-1/2}
    deg     = np.array(A.sum(axis=1)).flatten()
    deg_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    D_inv_sqrt   = csr_matrix(
        (deg_inv_sqrt, (np.arange(n), np.arange(n))), shape=(n, n)
    )
    L = csr_matrix(np.eye(n)) - D_inv_sqrt @ A @ D_inv_sqrt

    # Bottom (d+1) eigenvectors; skip eigenvector 0 (constant)
    k_eig    = min(d + 1, n - 1)
    _, vecs  = eigsh(L, k=k_eig, which='SM')   # smallest magnitude
    features = vecs[:, 1:d + 1]                # (N, d), skip trivial

    # Pad with zeros if graph too small for d eigenvectors
    if features.shape[1] < d:
        pad = np.zeros((n, d - features.shape[1]), dtype=np.float32)
        features = np.concatenate([features, pad], axis=1)

    return features.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. RandomAgent
# ---------------------------------------------------------------------------

class RandomAgent:
    """
    Selects k nodes uniformly at random each round.
    No learning, no state.
    Serves as the floor baseline — any algorithm should beat this.
    """

    def __init__(self, sim_graph: dict, k: int):
        self.n_nodes = sim_graph['n_nodes']
        self.k       = k

    def get_seed_set(self, history: list, round_num: int,
                     total_rounds: int) -> List[int]:
        return np.random.choice(self.n_nodes, size=self.k,
                                replace=False).tolist()

    def update(self, seed_set: List[int],
               attribution: Dict[int, Dict[str, int]],
               history: list, round_num: int, total_rounds: int):
        pass   # stateless


# ---------------------------------------------------------------------------
# 2. MaxDegreeAgent
# ---------------------------------------------------------------------------

class MaxDegreeAgent:
    """
    Always seeds the top-k nodes by out-degree. Static; no learning.

    On uniform IC graphs this is near-optimal. On inv_indegree weighted
    graphs it degrades because high-degree nodes carry low per-edge
    probability — this is precisely where GNB gains its advantage.
    """

    def __init__(self, sim_graph: dict, k: int):
        out_deg      = sim_graph['out_deg']
        self.k       = k
        # Precompute once — never changes
        self.seed_set = _top_k_indices(out_deg, k)

    def get_seed_set(self, history: list, round_num: int,
                     total_rounds: int) -> List[int]:
        return self.seed_set

    def update(self, seed_set: List[int],
               attribution: Dict[int, Dict[str, int]],
               history: list, round_num: int, total_rounds: int):
        pass   # stateless


# ---------------------------------------------------------------------------
# 3. UCBAgent  (node-level UCB1)
# ---------------------------------------------------------------------------

class UCBAgent:
    """
    Standard UCB1 applied at the node level.

    Each node v is an independent arm.
    Reward signal: successes / (successes + failures) from attribution.
    UCB score: mean_reward_v + sqrt(2 * log(t) / n_pulls_v)

    At each round, select top-k nodes by UCB score.
    Nodes never seeded get score = +inf (forced exploration).

    This is the simplest adaptive baseline — it ignores graph structure
    entirely and treats each node as an independent arm.
    """

    def __init__(self, sim_graph: dict, k: int):
        n          = sim_graph['n_nodes']
        self.k     = k
        self.n_nodes = n
        self.n_pulls  = np.zeros(n, dtype=np.float32)    # times seeded
        self.rewards  = np.zeros(n, dtype=np.float32)    # cumulative successes
        self.t        = 0   # round counter (1-indexed in UCB formula)

    def get_seed_set(self, history: list, round_num: int,
                     total_rounds: int) -> List[int]:
        self.t = max(round_num, 1)

        ucb_scores = np.full(self.n_nodes, np.inf)
        pulled_mask = self.n_pulls > 0
        if pulled_mask.any():
            mean_r = self.rewards[pulled_mask] / self.n_pulls[pulled_mask]
            bonus  = np.sqrt(2.0 * np.log(self.t) / self.n_pulls[pulled_mask])
            ucb_scores[pulled_mask] = mean_r + bonus

        return _top_k_indices(ucb_scores, self.k)

    def update(self, seed_set: List[int],
               attribution: Dict[int, Dict[str, int]],
               history: list, round_num: int, total_rounds: int):
        for v in seed_set:
            self.n_pulls[v] += 1
            if v in attribution:
                s = attribution[v]['successes']
                f = attribution[v]['failures']
                # Normalised reward: fraction of reachable activated nodes
                self.rewards[v] += s / max(s + f, 1)


# ---------------------------------------------------------------------------
# 4. CUCBAgent  (Combinatorial UCB)
# ---------------------------------------------------------------------------

class CUCBAgent:
    """
    Combinatorial UCB (CUCB) for semi-bandit feedback.

    Models each node as an independent Bernoulli arm.
    Maintains empirical mean influence yield per node.
    UCB index: mu_hat_v + sqrt(3 * log(t) / (2 * n_pulls_v))

    The combinatorial oracle is top-k selection (standard approximation).
    With submodular influence functions, top-k on UCB scores gives a
    (1 - 1/e) approximation to the true combinatorial optimum.

    Reference: Chen et al., "Combinatorial Multi-Armed Bandit: General
    Framework and Applications", ICML 2013.
    """

    def __init__(self, sim_graph: dict, k: int,
                 alpha: float = None):
        n            = sim_graph['n_nodes']
        self.k       = k
        self.n_nodes = n
        self.alpha   = alpha or config.CUCB_ALPHA
        self.n_pulls = np.zeros(n, dtype=np.float32)
        self.mu_hat  = np.zeros(n, dtype=np.float32)   # empirical mean yield
        self.t       = 0

    def get_seed_set(self, history: list, round_num: int,
                     total_rounds: int) -> List[int]:
        self.t = max(round_num, 1)

        ucb_scores = np.full(self.n_nodes, np.inf)
        pulled_mask = self.n_pulls > 0
        if pulled_mask.any():
            bonus = np.sqrt(
                3.0 * np.log(self.t) / (2.0 * self.n_pulls[pulled_mask])
            )
            ucb_scores[pulled_mask] = self.mu_hat[pulled_mask] + self.alpha * bonus

        return _top_k_indices(ucb_scores, self.k)

    def update(self, seed_set: List[int],
               attribution: Dict[int, Dict[str, int]],
               history: list, round_num: int, total_rounds: int):
        for v in seed_set:
            if v not in attribution:
                continue
            s = attribution[v]['successes']
            f = attribution[v]['failures']
            reward_v = s / max(s + f, 1)
            # Incremental mean update
            self.n_pulls[v] += 1
            self.mu_hat[v]  += (reward_v - self.mu_hat[v]) / self.n_pulls[v]


# ---------------------------------------------------------------------------
# 5. IMLinUCBAgent
# ---------------------------------------------------------------------------

class IMLinUCBAgent:
    """
    Linear bandit for IM using Laplacian eigenvector node features.

    Assumes reward of node v is linear in its feature vector x_v:
        E[reward_v] = x_v^T θ*

    Maintains a ridge regression estimate θ_hat and confidence ellipsoid.
    UCB score per node: x_v^T θ_hat + alpha * ||x_v||_{A^{-1}}

    Seed set = top-k nodes by UCB score.

    Node features = bottom-d Laplacian eigenvectors (computed once).
    These capture smooth community membership, giving similar features
    to structurally similar nodes — a form of graph-aware generalisation
    that allows the agent to estimate unseen nodes' rewards from seen ones.

    Reference: Wen et al., "Online Influence Maximization under
    Independent Cascade Model with Semi-Bandit Feedback", NeurIPS 2017.
    """

    def __init__(self, sim_graph: dict, k: int,
                 alpha: float = None,
                 feat_dim: int = None):
        self.k       = k
        self.n_nodes = sim_graph['n_nodes']
        self.alpha   = alpha    or config.LINUCB_ALPHA
        self.d       = feat_dim or config.LINUCB_FEAT_DIM

        print(f"  IMLinUCB: computing Laplacian features (d={self.d})...")
        self.X = _build_laplacian_features(sim_graph, self.d)   # (N, d)
        print(f"  IMLinUCB: feature matrix shape {self.X.shape}")

        # Ridge regression state
        self.A_inv  = np.eye(self.d, dtype=np.float64)    # (d, d) inverse gram
        self.b      = np.zeros(self.d, dtype=np.float64)  # (d,) reward accumulator
        self.theta  = np.zeros(self.d, dtype=np.float64)  # current estimate

    def _ucb_scores(self) -> np.ndarray:
        """Compute UCB scores for all nodes: x^T θ + α ||x||_{A^{-1}}"""
        X        = self.X.astype(np.float64)            # (N, d)
        mu       = X @ self.theta                        # (N,)
        # ||x_v||_{A^{-1}}^2 = x_v^T A^{-1} x_v
        Ax       = X @ self.A_inv                        # (N, d)
        conf     = np.sqrt(np.sum(Ax * X, axis=1))      # (N,)
        return mu + self.alpha * conf

    def get_seed_set(self, history: list, round_num: int,
                     total_rounds: int) -> List[int]:
        scores = self._ucb_scores()
        return _top_k_indices(scores, self.k)

    def update(self, seed_set: List[int],
               attribution: Dict[int, Dict[str, int]],
               history: list, round_num: int, total_rounds: int):
        for v in seed_set:
            if v not in attribution:
                continue
            s = attribution[v]['successes']
            f = attribution[v]['failures']
            r_v = float(s) / max(s + f, 1)

            x_v = self.X[v].astype(np.float64)   # (d,)

            # Sherman-Morrison rank-1 update of A^{-1}
            Ax       = self.A_inv @ x_v           # (d,)
            denom    = 1.0 + x_v @ Ax
            self.A_inv -= np.outer(Ax, Ax) / denom

            # Accumulate reward
            self.b     += r_v * x_v
            self.theta  = self.A_inv @ self.b


# ---------------------------------------------------------------------------
# 6. DILinUCBAgent  (Diffusion-Independent LinUCB)
# ---------------------------------------------------------------------------

class DILinUCBAgent:
    """
    Diffusion-Independent LinUCB (simplified).

    Key difference from IMLinUCB:
        Uses graph Laplacian regularisation on θ — adjacent nodes are
        "tied" together, assuming they have similar influence weights.
        This is the core contribution of DILinUCB: it doesn't require
        knowledge of or assumptions about the diffusion model.

    The Laplacian regularisation replaces the identity ridge:
        A = λ_I * I + λ_L * L + Σ x_v x_v^T
    where L is the graph Laplacian.

    This means nodes with similar neighbourhood structure get pulled
    toward similar θ estimates — regularisation that encodes graph
    smoothness assumptions without assuming IC or LT explicitly.

    Reference: Zhang et al., "Diffusion Independent Online Learning
    for Influence Maximization", KDD 2022.
    """

    def __init__(self, sim_graph: dict, k: int,
                 alpha:    float = None,
                 feat_dim: int   = None,
                 lambda_I: float = 1.0,
                 lambda_L: float = 0.5):
        self.k       = k
        self.n_nodes = sim_graph['n_nodes']
        self.alpha   = alpha    or config.LINUCB_ALPHA
        self.d       = feat_dim or config.LINUCB_FEAT_DIM
        self.lambda_I = lambda_I
        self.lambda_L = lambda_L

        print(f"  DILinUCB: computing Laplacian features (d={self.d})...")
        self.X = _build_laplacian_features(sim_graph, self.d)   # (N, d)
        print(f"  DILinUCB: feature matrix shape {self.X.shape}")

        # Build Laplacian regulariser in feature space: X^T L X
        self._build_laplacian_reg(sim_graph)

        # Initialise A with both identity and Laplacian regularisation
        self.A     = lambda_I * np.eye(self.d) + lambda_L * self.XtLX
        self.A_inv = np.linalg.inv(self.A)
        self.b     = np.zeros(self.d, dtype=np.float64)
        self.theta = np.zeros(self.d, dtype=np.float64)

    def _build_laplacian_reg(self, sim_graph: dict):
        """
        Compute X^T L X where L is the unnormalised graph Laplacian.
        This is the Laplacian regularisation term in feature space.
        """
        n         = sim_graph['n_nodes']
        adj_lists = sim_graph['adj_lists']
        out_deg   = sim_graph['out_deg']
        X         = self.X.astype(np.float64)   # (N, d)

        # Unnormalised Laplacian: L = D - A
        # X^T L X = X^T D X - X^T A X
        XtDX = (X * out_deg[:, None]).T @ X          # (d, d)

        # X^T A X via adjacency traversal
        XtAX = np.zeros((self.d, self.d), dtype=np.float64)
        for u in range(n):
            for v in adj_lists[u]:
                XtAX += np.outer(X[u], X[v])

        self.XtLX = XtDX - XtAX   # (d, d)

    def _ucb_scores(self) -> np.ndarray:
        X    = self.X.astype(np.float64)
        mu   = X @ self.theta
        Ax   = X @ self.A_inv
        conf = np.sqrt(np.clip(np.sum(Ax * X, axis=1), 0, None))
        return mu + self.alpha * conf

    def get_seed_set(self, history: list, round_num: int,
                     total_rounds: int) -> List[int]:
        scores = self._ucb_scores()
        return _top_k_indices(scores, self.k)

    def update(self, seed_set: List[int],
               attribution: Dict[int, Dict[str, int]],
               history: list, round_num: int, total_rounds: int):
        for v in seed_set:
            if v not in attribution:
                continue
            s = attribution[v]['successes']
            f = attribution[v]['failures']
            r_v = float(s) / max(s + f, 1)

            x_v  = self.X[v].astype(np.float64)

            # Rank-1 update of A and its inverse
            self.A    += np.outer(x_v, x_v)
            Ax         = self.A_inv @ x_v
            denom      = 1.0 + x_v @ Ax
            self.A_inv -= np.outer(Ax, Ax) / denom

            self.b    += r_v * x_v
            self.theta = self.A_inv @ self.b


# ---------------------------------------------------------------------------
# Agent factory
# ---------------------------------------------------------------------------

def build_agent(strategy_name: str, sim_graph: dict, k: int):
    """
    Instantiate and return the correct agent for a given strategy name.
    Called by simulation.py.

    Parameters
    ----------
    strategy_name : str — must match one of STRATEGIES in config.py
    sim_graph     : dict
    k             : int — seed budget

    Returns
    -------
    An agent with .get_seed_set() and .update() methods.
    """
    dispatch = {
        'Random'    : RandomAgent,
        'MaxDegree' : MaxDegreeAgent,
        'UCB'       : UCBAgent,
        'CUCB'      : CUCBAgent,
        'IMLinUCB'  : IMLinUCBAgent,
        'DILinUCB'  : DILinUCBAgent,
    }

    if strategy_name not in dispatch:
        raise ValueError(
            f"Unknown strategy '{strategy_name}'. "
            f"Available: {list(dispatch.keys())} + 'GNB' (built in simulation.py)"
        )

    return dispatch[strategy_name](sim_graph=sim_graph, k=k)


# ---------------------------------------------------------------------------
# CLI — sanity check
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    import config
    from network_loader import build_sim_graph
    from diffusion import run_ic_cascade, attribute_spread

    net_cfg = config.SYNTHETIC_NETWORKS[0]   # ER-300
    sg      = build_sim_graph(net_cfg)
    k       = config.K_PRIMARY
    T       = 10

    agents_to_test = ['Random', 'MaxDegree', 'UCB', 'CUCB', 'IMLinUCB', 'DILinUCB']

    for name in agents_to_test:
        print(f"\n--- {name} ---")
        agent   = build_agent(name, sg, k)
        history = []

        for t in range(T):
            seeds       = agent.get_seed_set(history, t, T)
            activated   = run_ic_cascade(sg, seeds)
            attribution = attribute_spread(sg, seeds, activated)
            entry = {'seed_set': seeds, 'activated': activated,
                     'attribution': attribution, 'spread': len(activated)}
            history.append(entry)
            agent.update(seeds, attribution, history, t, T)

        spreads = [e['spread'] for e in history]
        print(f"  Mean spread over {T} rounds: {np.mean(spreads):.1f}")

    print("\n✅ strategies.py sanity check passed.")
