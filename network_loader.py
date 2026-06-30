# network_loader.py
# ---------------------------------------------------------------------------
# Builds the unified sim_graph dict consumed by all downstream modules.
#
# Supports three graph sources:
#   1. Erdős-Rényi          (synthetic, uniform IC weights)
#   2. Kronecker            (synthetic, uniform IC weights)
#   3. Edge-list files      (real-world SNAP graphs, 1/in_degree IC weights)
#
# Every source produces the same sim_graph dict:
#   {
#     'name'          : str
#     'n_nodes'       : int
#     'directed'      : bool
#     'adj_lists'     : list[np.ndarray]        — out-neighbours per node
#     'in_deg'        : np.ndarray[int32]       — in-degree per node
#     'out_deg'       : np.ndarray[int32]       — out-degree per node
#     'edge_index'    : torch.LongTensor (2,E)  — COO format for GNN
#     'edge_weights'  : np.ndarray (E,)         — IC propagation prob per edge
#     'weight_matrix' : dict[(u,v)->float]      — O(1) lookup during cascade
#     'degree_norm'   : np.ndarray (N,)         — out_deg / max_deg, node feature
#   }
#
# Pickle caching
# --------------
# Graphs are built once, pickled to config.GRAPHS_DIR, and reloaded on all
# subsequent calls. This matters for synthetic graphs (ER, Kronecker) whose
# topology is stochastic — pickling ensures every experiment run uses the
# exact same graph.
#
# Kaggle session persistence
# --------------------------
# /kaggle/working/ is wiped between sessions. To reuse graphs across
# sessions, copy the graphs/ folder to a Kaggle Dataset after the first run,
# mount it as input on subsequent runs, and set:
#
#   cfg.input_graphs_dir = '/kaggle/input/<your-dataset-name>/graphs'
#
# build_sim_graph() checks cfg.input_graphs_dir (via config.INPUT_GRAPHS_DIR)
# before rebuilding. If the pickle is found there it is copied to
# config.GRAPHS_DIR (working dir) and returned — no rebuild needed.
#
# Public API:
#   build_sim_graph(net_config, force_rebuild=False) -> sim_graph
#   print_sim_graph_summary(sim_graph)
# ---------------------------------------------------------------------------

import os
import shutil
import pickle
import hashlib
import json
import numpy as np
import pandas as pd
import torch
import networkx as nx

import config


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def build_sim_graph(net_config: dict, force_rebuild: bool = False) -> dict:
    """
    Load or build a sim_graph for the given network config.

    Search order:
      1. config.GRAPHS_DIR (working dir)     — fastest, same session
      2. config.INPUT_GRAPHS_DIR (input dir) — Kaggle dataset from prior session
      3. Build from scratch                  — first run or force_rebuild=True

    When a pickle is found in INPUT_GRAPHS_DIR, it is copied to GRAPHS_DIR
    so future calls in the same session use the faster working-dir path.

    Parameters
    ----------
    net_config    : one entry from config.SYNTHETIC_NETWORKS or REAL_NETWORKS
    force_rebuild : ignore all cached pickles and rebuild from scratch
    """
    os.makedirs(config.GRAPHS_DIR, exist_ok=True)

    filename    = _pickle_filename(net_config)
    working_pkl = os.path.join(config.GRAPHS_DIR, filename)

    # 1. Check working dir
    if not force_rebuild and os.path.exists(working_pkl):
        return _load_pickle(working_pkl)

    # 2. Check Kaggle input dir (prior session's output)
    input_dir = getattr(config, 'INPUT_GRAPHS_DIR', '')
    if not force_rebuild and input_dir:
        input_pkl = os.path.join(input_dir, filename)
        if os.path.exists(input_pkl):
            print(f"  📥 Found in input dir, copying → working dir...")
            shutil.copy2(input_pkl, working_pkl)
            return _load_pickle(working_pkl)

    # 3. Build from scratch
    print(f"  🔨 Building sim_graph: '{net_config['name']}' ...")
    kind = net_config['type']

    if kind == 'erdos_renyi':
        G = _build_erdos_renyi(net_config)
    elif kind == 'kronecker':
        G = _build_kronecker(net_config)
    elif kind == 'edgelist':
        G = _build_from_edgelist(net_config)
    elif kind == 'url':
        G = _build_from_url(net_config)
    else:
        raise ValueError(f"Unknown network type: '{kind}'. "
                         f"Expected: erdos_renyi, kronecker, edgelist, url.")

    sim_graph = _networkx_to_sim_graph(
        G,
        name          = net_config['name'],
        weight_scheme = net_config['weight_scheme'],
        directed      = net_config.get('directed', False),
    )

    with open(working_pkl, 'wb') as f:
        pickle.dump(sim_graph, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  💾 Saved → {working_pkl}")

    print_sim_graph_summary(sim_graph)
    return sim_graph


# ---------------------------------------------------------------------------
# Pickle path helpers
# ---------------------------------------------------------------------------

def _pickle_filename(net_config: dict) -> str:
    """
    Deterministic filename from net_config contents via MD5 hash.
    Any change to n, p, weight_scheme, initiator, seed etc. produces
    a different filename — stale caches are never silently reused.

    Example: ER-300_b3d2f9.pkl
    """
    config_str  = json.dumps(net_config, sort_keys=True, default=str)
    config_hash = hashlib.md5(config_str.encode()).hexdigest()[:6]
    safe_name   = net_config['name'].replace('/', '_').replace(' ', '_')
    return f"{safe_name}_{config_hash}.pkl"


def _load_pickle(path: str) -> dict:
    print(f"  📦 Loading pickle: {path}")
    with open(path, 'rb') as f:
        sim_graph = pickle.load(f)
    print_sim_graph_summary(sim_graph)
    return sim_graph


# ---------------------------------------------------------------------------
# Graph builders — each returns a NetworkX DiGraph
# ---------------------------------------------------------------------------

def _build_erdos_renyi(net_config: dict) -> nx.DiGraph:
    """
    ER undirected graph → directed by adding both arcs per undirected edge.
    Isolated nodes get one random out-edge added.
    """
    n    = net_config['n']
    p    = net_config['p']
    seed = net_config.get('seed', 42)

    G_undirected = nx.erdos_renyi_graph(n=n, p=p, seed=seed)

    for node in list(nx.isolates(G_undirected)):
        target = np.random.randint(0, n)
        while target == node:
            target = np.random.randint(0, n)
        G_undirected.add_edge(node, target)

    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for u, v in G_undirected.edges():
        G.add_edge(u, v)
        G.add_edge(v, u)

    print(f"  [ER] n={n}, p={p}, edges={G.number_of_edges()}")
    return G


def _build_kronecker(net_config: dict) -> nx.DiGraph:
    """
    Probabilistic Fast Kronecker graph (Leskovec et al.).
    n must be a power of 2. Uses a 2×2 stochastic initiator matrix.
    For each potential edge (u,v), edge probability is the product of
    initiator entries along the bit decomposition of u and v.
    """
    initiator = np.array(net_config['initiator'], dtype=np.float64)
    n         = net_config['n']
    seed      = net_config.get('seed', 42)
    np.random.seed(seed)

    k = int(np.log2(n))
    assert 2 ** k == n,          f"Kronecker n must be a power of 2, got {n}"
    assert initiator.shape == (2, 2), "Only 2×2 initiator supported."

    G = nx.DiGraph()
    G.add_nodes_from(range(n))

    for u in range(n):
        for v in range(n):
            if u == v:
                continue
            prob = 1.0
            ub, vb = u, v
            for _ in range(k):
                prob *= initiator[ub & 1, vb & 1]
                ub >>= 1
                vb >>= 1
            if np.random.random() < prob:
                G.add_edge(u, v)

    for node in list(nx.isolates(G)):
        target = np.random.randint(0, n)
        while target == node:
            target = np.random.randint(0, n)
        G.add_edge(node, target)

    print(f"  [Kronecker] n={n}, k_iter={k}, edges={G.number_of_edges()}")
    return G


def _build_from_edgelist(net_config: dict) -> nx.DiGraph:
    """
    Load SNAP-format edge-list (# comment lines skipped).
    Nodes remapped to contiguous 0..N-1 integers.
    Undirected graphs get both arcs per edge.
    Self-loops removed.
    """
    path     = net_config['path']
    directed = net_config.get('directed', False)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Edge-list not found: '{path}'\n"
            f"Download from https://snap.stanford.edu/data/ and place at that path."
        )

    G_raw = nx.DiGraph() if directed else nx.Graph()
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 2:
                G_raw.add_edge(int(parts[0]), int(parts[1]))

    mapping  = {old: new for new, old in enumerate(sorted(G_raw.nodes()))}
    G_mapped = nx.relabel_nodes(G_raw, mapping)

    if not directed:
        G_dir = nx.DiGraph()
        G_dir.add_nodes_from(G_mapped.nodes())
        for u, v in G_mapped.edges():
            G_dir.add_edge(u, v)
            G_dir.add_edge(v, u)
    else:
        G_dir = nx.DiGraph(G_mapped)

    G_dir.remove_edges_from(nx.selfloop_edges(G_dir))

    for node in list(nx.isolates(G_dir)):
        candidates = [v for v in G_dir.nodes() if v != node]
        if candidates:
            G_dir.add_edge(node, np.random.choice(candidates))

    print(f"  [EdgeList] path={path}, directed={directed}, "
          f"n={G_dir.number_of_nodes()}, edges={G_dir.number_of_edges()}")
    return G_dir


def _build_from_url(net_config: dict) -> nx.DiGraph:
    """
    Download an edge-list directly from a URL on first run (no local file
    needed — works on Kaggle without uploading datasets).

    Uses pandas.read_csv which transparently handles gzip compression
    when the URL ends in .gz (via compression="infer").

    net_config fields
    -----------------
    url       : str  — e.g. "http://snap.stanford.edu/data/facebook_combined.txt.gz"
    sep       : str  — column separator, default " "
    directed  : bool — if False, both arcs are added per edge

    The downloaded graph is converted exactly like _build_from_edgelist:
    nodes remapped to contiguous 0..N-1, self-loops removed, isolates fixed.

    Note: this requires internet access enabled in the Kaggle notebook
    settings (Settings → Internet → On). If access is blocked, this will
    raise a clear connection error.
    """
    url      = net_config['url']
    sep      = net_config.get('sep', ' ')
    directed = net_config.get('directed', False)

    print(f"  🌐 Downloading edge-list from: {url}")
    df = pd.read_csv(
        url,
        compression='infer',     # auto-detects .gz from the URL extension
        sep=sep,
        names=['start_node', 'end_node'],
        comment='#',
    )
    print(f"  🌐 Downloaded {len(df):,} edges")

    G_raw = nx.from_pandas_edgelist(df, 'start_node', 'end_node',
                                    create_using=nx.DiGraph() if directed else nx.Graph())

    # Remap to contiguous node IDs
    mapping  = {old: new for new, old in enumerate(sorted(G_raw.nodes()))}
    G_mapped = nx.relabel_nodes(G_raw, mapping)

    if not directed:
        G_dir = nx.DiGraph()
        G_dir.add_nodes_from(G_mapped.nodes())
        for u, v in G_mapped.edges():
            G_dir.add_edge(u, v)
            G_dir.add_edge(v, u)
    else:
        G_dir = nx.DiGraph(G_mapped)

    G_dir.remove_edges_from(nx.selfloop_edges(G_dir))

    for node in list(nx.isolates(G_dir)):
        candidates = [v for v in G_dir.nodes() if v != node]
        if candidates:
            G_dir.add_edge(node, np.random.choice(candidates))

    print(f"  [URL] n={G_dir.number_of_nodes()}, edges={G_dir.number_of_edges()}")
    return G_dir


# ---------------------------------------------------------------------------
# NetworkX DiGraph → sim_graph dict
# ---------------------------------------------------------------------------

def _networkx_to_sim_graph(G:             nx.DiGraph,
                            name:          str,
                            weight_scheme: str,
                            directed:      bool) -> dict:
    """
    Extract all arrays / tensors from a NetworkX DiGraph.

    Weight schemes
    --------------
    'inv_indegree' : p(u→v) = 1/in_degree(v)
                     Standard for real-world OIM. Non-linear reward surface
                     where GNB's GNN has advantage over linear methods.
    'uniform'      : p(u→v) = config.IC_UNIFORM_PROB (default 0.1)
                     Used for synthetic graphs.
    """
    n     = G.number_of_nodes()
    nodes = list(range(n))

    in_deg  = np.array([G.in_degree(v)  for v in nodes], dtype=np.int32)
    out_deg = np.array([G.out_degree(v) for v in nodes], dtype=np.int32)

    adj_lists = [np.array(list(G.successors(v)), dtype=np.int32) for v in nodes]

    edges = list(G.edges())
    if edges:
        src = np.array([e[0] for e in edges], dtype=np.int64)
        dst = np.array([e[1] for e in edges], dtype=np.int64)
    else:
        src = np.array([], dtype=np.int64)
        dst = np.array([], dtype=np.int64)

    edge_index = torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long)

    if weight_scheme == 'inv_indegree':
        edge_weights = np.array(
            [1.0 / max(in_deg[v], 1) for (_, v) in edges], dtype=np.float32
        )
    elif weight_scheme == 'uniform':
        edge_weights = np.full(len(edges), config.IC_UNIFORM_PROB, dtype=np.float32)
    else:
        raise ValueError(f"Unknown weight_scheme: '{weight_scheme}'.")

    weight_matrix = {
        (int(src[i]), int(dst[i])): float(edge_weights[i])
        for i in range(len(edges))
    }

    max_deg     = max(int(out_deg.max()), 1)
    degree_norm = out_deg.astype(np.float32) / max_deg

    return {
        'name'         : name,
        'n_nodes'      : n,
        'directed'     : directed,
        'adj_lists'    : adj_lists,
        'in_deg'       : in_deg,
        'out_deg'      : out_deg,
        'edge_index'   : edge_index,
        'edge_weights' : edge_weights,
        'weight_matrix': weight_matrix,
        'degree_norm'  : degree_norm,
    }


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_sim_graph_summary(sim_graph: dict):
    n    = sim_graph['n_nodes']
    E    = len(sim_graph['edge_weights'])
    w    = sim_graph['edge_weights']
    d_in = sim_graph['in_deg']
    d_out= sim_graph['out_deg']

    print(f"\n  📊 '{sim_graph['name']}'  "
          f"n={n:,}  E={E:,}  directed={sim_graph['directed']}")
    print(f"     in_deg  avg={d_in.mean():.1f}  max={d_in.max()}")
    print(f"     out_deg avg={d_out.mean():.1f}  max={d_out.max()}")
    print(f"     IC weight  mean={w.mean():.4f}  "
          f"min={w.min():.4f}  max={w.max():.4f}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import sys
    force = '--rebuild' in sys.argv

    print("=== Synthetic networks ===")
    for net_cfg in config.SYNTHETIC_NETWORKS:
        build_sim_graph(net_cfg, force_rebuild=force)

    print("\n=== Real-world networks ===")
    for net_cfg in config.REAL_NETWORKS:
        try:
            build_sim_graph(net_cfg, force_rebuild=force)
        except FileNotFoundError as e:
            print(f"  SKIP: {e}")
