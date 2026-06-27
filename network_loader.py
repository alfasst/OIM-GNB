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
#
#   {
#     'name'          : str
#     'n_nodes'       : int
#     'directed'      : bool
#     'adj_lists'     : list[np.ndarray]         # out-neighbours per node
#     'in_deg'        : np.ndarray[int32]        # in-degree per node
#     'out_deg'       : np.ndarray[int32]        # out-degree per node
#     'edge_index'    : torch.LongTensor (2, E)  # COO format, for GNN
#     'edge_weights'  : np.ndarray (E,)          # IC propagation prob per edge
#     'weight_matrix' : dict[(u,v) -> float]     # fast lookup during IC cascade
#     'degree_norm'   : np.ndarray (N,)          # degree / max_degree, node feature
#   }
#
# Public API:
#   build_sim_graph(net_config) -> sim_graph
#   print_sim_graph_summary(sim_graph)
# ---------------------------------------------------------------------------

import os
import pickle
import hashlib
import json
import numpy as np
import torch
import networkx as nx

import config


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def build_sim_graph(net_config: dict, force_rebuild: bool = False) -> dict:
    """
    Build or load a sim_graph for the given network config.

    On first call: builds the graph from scratch, saves it as a pickle
    under config.GRAPHS_DIR, then returns it.

    On subsequent calls: loads and returns the cached pickle directly,
    skipping all NetworkX construction and weight computation.
    This is important for reproducibility — synthetic graphs (ER, Kronecker)
    are stochastic; pickling ensures every experiment run uses the exact
    same graph topology and edge weights.

    Parameters
    ----------
    net_config    : one entry from config.SYNTHETIC_NETWORKS or REAL_NETWORKS
    force_rebuild : if True, ignore any existing pickle and rebuild from scratch

    Returns
    -------
    sim_graph dict (see module docstring)
    """
    os.makedirs(config.GRAPHS_DIR, exist_ok=True)

    pickle_path = _pickle_path(net_config)

    if not force_rebuild and os.path.exists(pickle_path):
        print(f"  📦 Loading cached sim_graph: {pickle_path}")
        with open(pickle_path, 'rb') as f:
            sim_graph = pickle.load(f)
        print_sim_graph_summary(sim_graph)
        return sim_graph

    # Build from scratch
    print(f"  🔨 Building sim_graph: '{net_config['name']}' ...")
    kind = net_config['type']
    if kind == 'erdos_renyi':
        G = _build_erdos_renyi(net_config)
    elif kind == 'kronecker':
        G = _build_kronecker(net_config)
    elif kind == 'edgelist':
        G = _build_from_edgelist(net_config)
    else:
        raise ValueError(f"Unknown network type: '{kind}'. "
                         f"Expected one of: erdos_renyi, kronecker, edgelist.")

    sim_graph = _networkx_to_sim_graph(
        G,
        name          = net_config['name'],
        weight_scheme = net_config['weight_scheme'],
        directed      = net_config.get('directed', False),
    )

    # Save pickle
    with open(pickle_path, 'wb') as f:
        pickle.dump(sim_graph, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  💾 Saved sim_graph to: {pickle_path}")

    print_sim_graph_summary(sim_graph)
    return sim_graph


def _pickle_path(net_config: dict) -> str:
    """
    Deterministic pickle filename derived from the net_config contents.

    A hash of the config dict (excluding mutable runtime fields) ensures
    that changing any parameter (n, p, weight_scheme, etc.) produces a
    different filename and triggers a fresh build rather than silently
    reusing a stale cache.

    Example filenames:
        results/graphs/ER-300_a3f2c1.pkl
        results/graphs/NetHEPT_9b4e21.pkl
    """
    # Serialise config to a stable string (sorted keys, no floats that round)
    # Exclude fields that don't affect graph structure
    relevant = {k: v for k, v in net_config.items()
                if k not in ('seed',)}   # seed changes graph; keep it
    config_str  = json.dumps(relevant, sort_keys=True, default=str)
    config_hash = hashlib.md5(config_str.encode()).hexdigest()[:6]
    safe_name   = net_config['name'].replace('/', '_').replace(' ', '_')
    filename    = f"{safe_name}_{config_hash}.pkl"
    return os.path.join(config.GRAPHS_DIR, filename)


# ---------------------------------------------------------------------------
# Graph builders — each returns a NetworkX DiGraph
# ---------------------------------------------------------------------------

def _build_erdos_renyi(net_config: dict) -> nx.DiGraph:
    """
    Create an ER random graph and convert to directed by replacing each
    undirected edge {u,v} with two directed arcs u->v and v->u.
    This preserves the undirected structure while enabling directed IC.
    """
    n = net_config['n']
    p = net_config['p']
    seed = net_config.get('seed', 42)

    G_undirected = nx.erdos_renyi_graph(n=n, p=p, seed=seed)

    # Ensure connectivity: add edges to any isolated nodes
    isolated = list(nx.isolates(G_undirected))
    for node in isolated:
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
    Build a Kronecker graph via iterated tensor products of the initiator matrix.
    n must be a power of 2; the number of Kronecker iterations k = log2(n).

    The initiator is treated as a stochastic adjacency: entry [i,j] is the
    probability of an edge existing between the i-th and j-th partition.

    Implementation: probabilistic Kronecker (Fast Kronecker from Leskovec et al.):
      - For each potential edge (u,v), compute product of initiator entries
        along the bit decomposition of (u,v). Add edge if uniform() < product.
    """
    initiator = np.array(net_config['initiator'], dtype=np.float64)   # (2,2)
    n         = net_config['n']
    seed      = net_config.get('seed', 42)
    np.random.seed(seed)

    k = int(np.log2(n))
    assert 2 ** k == n, f"Kronecker n must be a power of 2, got {n}"
    assert initiator.shape == (2, 2), "Only 2x2 initiator supported."

    G = nx.DiGraph()
    G.add_nodes_from(range(n))

    # Fast Kronecker: iterate over all node pairs
    # For large n this is O(n^2); acceptable for n<=1024
    for u in range(n):
        for v in range(n):
            if u == v:
                continue
            prob = 1.0
            ub, vb = u, v
            for _ in range(k):
                ui = ub & 1
                vi = vb & 1
                prob *= initiator[ui, vi]
                ub >>= 1
                vb >>= 1
            if np.random.random() < prob:
                G.add_edge(u, v)

    # Ensure no isolates
    for node in list(nx.isolates(G)):
        target = np.random.randint(0, n)
        while target == node:
            target = np.random.randint(0, n)
        G.add_edge(node, target)

    print(f"  [Kronecker] n={n}, k={k}, edges={G.number_of_edges()}")
    return G


def _build_from_edgelist(net_config: dict) -> nx.DiGraph:
    """
    Load a real-world graph from a SNAP-format edge-list file.
    Lines starting with '#' are skipped.
    If directed=False, each undirected edge is converted to two directed arcs.

    Nodes are remapped to contiguous 0..N-1 integers regardless of original IDs.
    """
    path     = net_config['path']
    directed = net_config.get('directed', False)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Edge-list file not found: '{path}'\n"
            f"Download from https://snap.stanford.edu/data/ and place at that path."
        )

    G_raw = nx.DiGraph() if directed else nx.Graph()

    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            u, v = int(parts[0]), int(parts[1])
            G_raw.add_edge(u, v)

    # Remap to contiguous node IDs
    mapping = {old: new for new, old in enumerate(sorted(G_raw.nodes()))}
    G_mapped = nx.relabel_nodes(G_raw, mapping)

    # Convert undirected to directed
    if not directed:
        G_dir = nx.DiGraph()
        G_dir.add_nodes_from(G_mapped.nodes())
        for u, v in G_mapped.edges():
            G_dir.add_edge(u, v)
            G_dir.add_edge(v, u)
    else:
        G_dir = nx.DiGraph(G_mapped)

    # Remove self-loops
    G_dir.remove_edges_from(nx.selfloop_edges(G_dir))

    # Ensure no isolates
    for node in list(nx.isolates(G_dir)):
        candidates = [n for n in G_dir.nodes() if n != node]
        if candidates:
            target = np.random.choice(candidates)
            G_dir.add_edge(node, target)

    print(f"  [EdgeList] path={path}, directed={directed}, "
          f"n={G_dir.number_of_nodes()}, edges={G_dir.number_of_edges()}")
    return G_dir


# ---------------------------------------------------------------------------
# Core converter: NetworkX DiGraph → sim_graph dict
# ---------------------------------------------------------------------------

def _networkx_to_sim_graph(G: nx.DiGraph,
                            name: str,
                            weight_scheme: str,
                            directed: bool) -> dict:
    """
    Extract all arrays and tensors needed by diffusion.py, gnb.py,
    strategies.py, and simulation.py from a NetworkX DiGraph.

    Weight schemes
    --------------
    'inv_indegree' : p(u->v) = 1 / in_degree(v)
                     Standard for real-world OIM papers (NetHEPT, Facebook).
                     Penalises high-degree nodes as targets — reward surface
                     becomes non-linear, which is where GNB gains over heuristics.

    'uniform'      : p(u->v) = config.IC_UNIFORM_PROB  (default 0.1)
                     Used for synthetic graphs (ER, Kronecker) as sanity checks.
    """
    n = G.number_of_nodes()
    nodes = list(range(n))

    # ---- Degree arrays ------------------------------------------------
    in_deg  = np.array([G.in_degree(v)  for v in nodes], dtype=np.int32)
    out_deg = np.array([G.out_degree(v) for v in nodes], dtype=np.int32)

    # ---- Adjacency lists (out-neighbours only) -------------------------
    # Stored as list of np.ndarray for fast IC traversal
    adj_lists = [
        np.array(list(G.successors(v)), dtype=np.int32) for v in nodes
    ]

    # ---- Edge arrays (COO for PyG) ------------------------------------
    edges = list(G.edges())   # list of (u, v) tuples
    if edges:
        src = np.array([e[0] for e in edges], dtype=np.int64)
        dst = np.array([e[1] for e in edges], dtype=np.int64)
    else:
        src = np.array([], dtype=np.int64)
        dst = np.array([], dtype=np.int64)

    edge_index = torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long)

    # ---- IC edge weights ----------------------------------------------
    if weight_scheme == 'inv_indegree':
        # p(u->v) = 1 / in_degree(v); guard against div/0 for isolates
        edge_weights = np.array(
            [1.0 / max(in_deg[v], 1) for (u, v) in edges],
            dtype=np.float32
        )
    elif weight_scheme == 'uniform':
        edge_weights = np.full(len(edges), config.IC_UNIFORM_PROB, dtype=np.float32)
    else:
        raise ValueError(f"Unknown weight_scheme: '{weight_scheme}'. "
                         f"Expected 'inv_indegree' or 'uniform'.")

    # ---- Weight matrix: (u,v) -> p  for O(1) cascade lookup ----------
    weight_matrix = {
        (int(src[i]), int(dst[i])): float(edge_weights[i])
        for i in range(len(edges))
    }

    # ---- Node feature: degree_norm ------------------------------------
    # max(out_deg, 1) guards against all-zero graphs
    max_deg = max(int(out_deg.max()), 1)
    degree_norm = out_deg.astype(np.float32) / max_deg   # (N,)  in [0, 1]

    return {
        'name'          : name,
        'n_nodes'       : n,
        'directed'      : directed,
        'adj_lists'     : adj_lists,       # list[np.ndarray]    — out-neighbours
        'in_deg'        : in_deg,          # np.ndarray (N,)
        'out_deg'       : out_deg,         # np.ndarray (N,)
        'edge_index'    : edge_index,      # torch.LongTensor (2, E)
        'edge_weights'  : edge_weights,    # np.ndarray (E,)
        'weight_matrix' : weight_matrix,   # dict (u,v)->float
        'degree_norm'   : degree_norm,     # np.ndarray (N,) — precomputed feature
    }


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def print_sim_graph_summary(sim_graph: dict):
    n     = sim_graph['n_nodes']
    E     = len(sim_graph['edge_weights'])
    w     = sim_graph['edge_weights']
    d_in  = sim_graph['in_deg']
    d_out = sim_graph['out_deg']

    print(f"\n📊 sim_graph summary — '{sim_graph['name']}'")
    print(f"   Nodes          : {n:,}")
    print(f"   Edges          : {E:,}")
    print(f"   Directed       : {sim_graph['directed']}")
    print(f"   Avg in-degree  : {d_in.mean():.2f}  (max {d_in.max()})")
    print(f"   Avg out-degree : {d_out.mean():.2f}  (max {d_out.max()})")
    print(f"   IC weight      : mean={w.mean():.4f}  "
          f"min={w.min():.4f}  max={w.max():.4f}")
    print()


# ---------------------------------------------------------------------------
# CLI convenience — run directly to verify a network loads cleanly
# Use --rebuild flag to ignore cache and rebuild all graphs from scratch
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import sys
    force = '--rebuild' in sys.argv

    print("=== Synthetic networks ===")
    for net_cfg in config.SYNTHETIC_NETWORKS:
        sg = build_sim_graph(net_cfg, force_rebuild=force)

    print("\n=== Real-world networks (skipped if files absent) ===")
    for net_cfg in config.REAL_NETWORKS:
        try:
            sg = build_sim_graph(net_cfg, force_rebuild=force)
        except FileNotFoundError as e:
            print(f"  SKIP: {e}")
