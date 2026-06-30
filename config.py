# config.py
# ---------------------------------------------------------------------------
# Central configuration for the GNB (Graph Neural Bandit) OIM experiments.
# All hyperparameters, network definitions, and experiment settings live here.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Run Control
# ---------------------------------------------------------------------------
N_TRAINING_ROUNDS = 200        # Online rounds per training episode
N_TRAINING_RUNS   = 50         # Independent episodes for model averaging
N_TESTING_RUNS    = 10         # Episodes for final evaluation (fixed trained agent)

# ---------------------------------------------------------------------------
# Budget (seed set size k)
# Primary experiments run at K_PRIMARY; ablation sweeps K_ABLATION.
# Chosen to cover the range used across the OIM literature:
#   - Small k (5, 10): Facebook subgraph, Kronecker, NetHEPT comparisons
#   - Medium k (20, 50): NetHEPT vs IMFB, NetPHY scalability
# ---------------------------------------------------------------------------
K_PRIMARY  = 10
K_ABLATION = [5, 10, 20, 50]

# ---------------------------------------------------------------------------
# Diffusion Model
# ---------------------------------------------------------------------------
# IC edge weight scheme per network type:
#   'inv_indegree' : p(u,v) = 1 / in_degree(v)  — standard for real-world nets
#   'uniform'      : p(u,v) = IC_UNIFORM_PROB    — used for synthetic nets
IC_WEIGHT_SCHEME_REAL      = 'inv_indegree'
IC_WEIGHT_SCHEME_SYNTHETIC = 'uniform'
IC_UNIFORM_PROB            = 0.1

# Monte Carlo samples for ground-truth influence spread estimation (evaluation only)
IC_MC_SAMPLES = 1000   # 10k is ideal but slow; tune based on graph size

# ---------------------------------------------------------------------------
# Synthetic Networks
# ---------------------------------------------------------------------------
SYNTHETIC_NETWORKS = [
    {
        "name":    "ER-300",
        "type":    "erdos_renyi",
        "n":       300,
        "p":       0.05,          # avg degree ~15; comparable to Facebook-300 papers
        "weight_scheme": IC_WEIGHT_SCHEME_SYNTHETIC,
    },
    {
        "name":    "ER-50",
        "type":    "erdos_renyi",
        "n":       50,
        "p":       0.1,           # small graph; used in corruption/robustness baselines
        "weight_scheme": IC_WEIGHT_SCHEME_SYNTHETIC,
    },
    {
        "name":    "Kronecker-256",
        "type":    "kronecker",
        "n":       256,           # must be a power of 2 for standard Kronecker construction
        "initiator": [[0.9, 0.5], [0.5, 0.3]],   # standard 'core-periphery' initiator
        "weight_scheme": IC_WEIGHT_SCHEME_SYNTHETIC,
    },
    {
        "name":    "Kronecker-1024",
        "type":    "kronecker",
        "n":       1024,
        "initiator": [[0.9, 0.5], [0.5, 0.3]],
        "weight_scheme": IC_WEIGHT_SCHEME_SYNTHETIC,
    },
]

# ---------------------------------------------------------------------------
# Real-World Networks
# Raw edge-list files expected at the paths below (SNAP format: one 'u v' per line,
# lines starting with '#' are comments).
# Download from: https://snap.stanford.edu/data/
# ---------------------------------------------------------------------------
REAL_NETWORKS = [
    {
        "name":         "Facebook-4k",
        "type":         "url",
        "url":          "http://snap.stanford.edu/data/facebook_combined.txt.gz",
        "sep":          " ",
        "directed":     False,
        "weight_scheme": IC_WEIGHT_SCHEME_REAL,
    },
    # NetHEPT / NetPHY have no single public SNAP URL — they originate from
    # the IM literature (CA-HepPh / CA-AstroPh on SNAP are close substitutes).
    # Until a URL source is confirmed, keep these as local-file entries.
    # Upload as a Kaggle Dataset and update 'path' if needed, or replace
    # with a 'url' entry once a direct download link is confirmed.
    {
        "name":         "NetHEPT",
        "type":         "edgelist",
        "path":         "data/hep.txt",
        "directed":     True,
        "weight_scheme": IC_WEIGHT_SCHEME_REAL,
    },
    {
        "name":         "NetPHY",
        "type":         "edgelist",
        "path":         "data/phy.txt",
        "directed":     True,
        "weight_scheme": IC_WEIGHT_SCHEME_REAL,
    },
]

# ---------------------------------------------------------------------------
# GNB Agent Hyperparameters
# ---------------------------------------------------------------------------

# GNN
GNN_INPUT_DIM  = 5     # node feature dimension (see gnb.py: _build_node_features)
                        # [activated_last_round, degree_norm, times_seeded_norm,
                        #  cumulative_activation_rate, time_fraction]
GNN_HIDDEN_DIM = 32
GNN_OUTPUT_DIM = 16    # per-node embedding dimension

# Context fed to SharedPriorBooster: GNN embedding + time fraction
# time_fraction is already baked into node features, so context = GNN output only
GNB_CONTEXT_DIM = GNN_OUTPUT_DIM

# Optimiser
LR           = 0.005
WEIGHT_DECAY = 1e-4

# Thompson Sampling history window
# None = use full history; int = use last N rounds (sliding window)
HISTORY_WINDOW = None

# Warm-start: seed PriorBooster with top-degree nodes for the first WARMUP_ROUNDS
# rounds before Thompson Sampling kicks in (contingency from Plan.md)
WARMUP_ROUNDS = 5

# ---------------------------------------------------------------------------
# Baseline Hyperparameters
# ---------------------------------------------------------------------------

# IMLinUCB / DILinUCB
LINUCB_ALPHA = 1.0          # exploration coefficient
LINUCB_FEAT_DIM = 16        # Laplacian eigenvector embedding dimension

# CUCB
CUCB_ALPHA = 1.0

# ---------------------------------------------------------------------------
# Experiment Output
# ---------------------------------------------------------------------------
GRAPHS_DIR       = "results/graphs"   # pickled sim_graph dicts — built once, reused
INPUT_GRAPHS_DIR = ""                  # set to "/kaggle/input/<dataset>/graphs" on 2nd+ runs
CSV_DIR    = "results/csv"
MODELS_DIR = "results/models"
PLOTS_DIR  = "results/plots"

# Strategies to run in main experiment loop
# GNB is the proposed method; rest are baselines
STRATEGIES = [
    "GNB",
    "CUCB",
    "IMLinUCB",
    "DILinUCB",
    "MaxDegree",
    "Random",
]
