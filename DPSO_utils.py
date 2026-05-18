import numpy as np
import community
import pickle
from collections import Counter
from tqdm import tqdm

# ==========================
# 1. IO & Serialization
# ==========================

def save_dict_to_pickle(data_dict, file_path):
    """Serialize and save a dictionary to a pickle file."""
    try:
        with open(file_path, 'wb') as f:
            pickle.dump(data_dict, f)
        print(f"[IO] Saved to: {file_path}")
    except Exception as e:
        print(f"[Error] Failed to save: {e}")

def load_dict_from_pickle(file_path):
    """Load and deserialize a pickle file into a dictionary."""
    with open(file_path, 'rb') as f:
        return pickle.load(f)

# ==========================
# 2. Membership & Similarity
# ==========================

def hypergraph_node_similarity_matrix(hyperedges_dict, all_nodes):
    """
    Calculate the node similarity matrix S using the Jaccard index.
    S(v, v') = |E(v) ∩ E(v')| / |E(v) ∪ E(v')|
    """
    node_incident_edges = {v: set() for v in all_nodes}
    for e, nodes in hyperedges_dict.items():
        for v in nodes:
            if v in node_incident_edges:
                node_incident_edges[v].add(e)

    S = {v: {} for v in all_nodes}
    for v in tqdm(all_nodes, desc="Computing S Matrix"):
        edges_v = node_incident_edges[v]
        for vp in all_nodes:
            edges_vp = node_incident_edges[vp]
            union_size = len(edges_v | edges_vp)
            S[v][vp] = len(edges_v & edges_vp) / union_size if union_size > 0 else 0.0
    return S

def node_membership_to_hyperedge(hyperedges_dict, all_nodes, S):
    """
    Calculate the node-hyperedge membership matrix U.
    U(v, e) = (1/|e|) * Σ_{v' ∈ e} S(v, v')
    """
    U = {v: {} for v in all_nodes}
    for v in tqdm(all_nodes, desc="Computing U Matrix"):
        for e, nodes_in_e in hyperedges_dict.items():
            if v not in nodes_in_e or not nodes_in_e:
                U[v][e] = 0.0
                continue
            U[v][e] = sum(S[v].get(vp, 0.0) for vp in nodes_in_e) / len(nodes_in_e)
    return U

# ==========================
# 3. Modularity (PSO Evaluation)
# ==========================

def calculate_modularity_with_B(B_hyp, two_m, community_labels):
    """Calculate hypergraph modularity Q using the precomputed matrix B."""
    if B_hyp.shape[0] != len(community_labels):
        raise ValueError("Dimension mismatch between B matrix and labels.")
    if two_m == 0:
        return 0.0

    labels_array = np.array(community_labels)
    delta_matrix = (labels_array[:, None] == labels_array[None, :]).astype(int)
    return (1.0 / two_m) * np.sum(B_hyp * delta_matrix)

def preprocess_hypergraph(hyperedges_dict):
    """Precompute the modularity matrix B_hyp and the normalization factor 2m."""
    all_nodes = sorted(list(set(n for nodes in hyperedges_dict.values() for n in nodes)))
    N, M_total = len(all_nodes), len(hyperedges_dict)
    node_to_idx = {node: i for i, node in enumerate(all_nodes)}

    H = np.zeros((N, M_total))
    for j, (edge_id, nodes) in enumerate(hyperedges_dict.items()):
        for node_id in nodes:
            if node_id in node_to_idx:
                H[node_to_idx[node_id], j] = 1

    delta_e = np.sum(H, axis=0)
    valid_mask = delta_e > 1
    H, delta_e = H[:, valid_mask], delta_e[valid_mask]

    # Adjacency matrix and Null model
    A_hyp = H @ np.diag(1.0 / (delta_e - 1)) @ H.T
    np.fill_diagonal(A_hyp, 0)
    
    d_i = np.sum(H, axis=1)
    two_m = np.sum(d_i)
    if two_m == 0: 
        return np.zeros_like(A_hyp), 0.0
    
    P_hyp = (d_i[:, None] @ d_i[None, :]) / two_m
    return A_hyp - P_hyp, two_m

# ==========================
# 4. Topology & Propagation Operators
# ==========================

def merge_community_gain_q(best_particle, B_hyp, two_m):
    """Find the community pair merger that yields the maximum Q gain."""
    position = np.array(best_particle.position)
    comm_list = np.unique(position)
    Q_old = calculate_modularity_with_B(B_hyp, two_m, position)
    
    best_gain, best_pair, best_new_pos = 0.0, None, None
    for i in range(len(comm_list)):
        for j in range(i + 1, len(comm_list)):
            c1, c2 = comm_list[i], comm_list[j]
            new_pos = position.copy()
            new_pos[new_pos == c2] = c1
            gain = calculate_modularity_with_B(B_hyp, two_m, new_pos) - Q_old
            if gain > best_gain:
                best_gain, best_pair, best_new_pos = gain, (c1, c2), new_pos
    return best_new_pos, best_pair, best_gain

def precalculate_hyperedge_memberships(hyperedges_dict, position):
    """Precompute the distribution of communities within each hyperedge."""
    cache = {}
    for e_id, nodes in hyperedges_dict.items():
        valid_comms = [position[v] for v in nodes if v < len(position)]
        if not valid_comms:
            cache[e_id] = {}
            continue
        counts = Counter(valid_comms)
        cache[e_id] = {C: cnt / len(valid_comms) for C, cnt in counts.items()}
    return cache

def detect_bridge_nodes_and_incident_edges(hyperedges_dict, position):
    """Identify bridge nodes spanning multiple communities."""
    node_incident_edges, node_community_sets = {}, {}
    for e_id, nodes in hyperedges_dict.items():
        e_comms = set(position[n] for n in nodes if n < len(position))
        for n in nodes:
            node_incident_edges.setdefault(n, set()).add(e_id)
            node_community_sets.setdefault(n, set()).update(e_comms)
    
    bridge_nodes = [n for n, comms in node_community_sets.items() if len(comms) > 1]
    bridge_comms = {n: node_community_sets[n] for n in bridge_nodes}
    return bridge_nodes, bridge_comms, node_incident_edges

def node_membership_to_community_single_optimized(node_v, U_matrix, ue_C_cache, incident_edges, neighbor_comms):
    """Calculate the fuzzy membership of node v to neighboring communities."""
    attr_v_C = {
        Ck: sum(U_matrix.get(node_v, {}).get(e, 0.0) * ue_C_cache.get(e, {}).get(Ck, 0.0)
               for e in incident_edges if e in U_matrix.get(node_v, {}))
        for Ck in neighbor_comms
    }
    total = sum(attr_v_C.values())
    return {C: v / total for C, v in attr_v_C.items()} if total > 0 else {}

def louvain_partition_and_map_to_nodes(graph, hyperedges_dict, all_nodes_sorted):
    """Map Louvain partitions from the line graph back to hypergraph nodes via majority voting."""
    partition = community.best_partition(graph)
    edge_to_label = {eid: partition.get(eid, -1) for eid in hyperedges_dict.keys()}

    node_labels = []
    for node_id in all_nodes_sorted:
        relevant_labels = [edge_to_label[eid] for eid, nodes in hyperedges_dict.items() 
                           if node_id in nodes and eid in edge_to_label]
        if not relevant_labels:
            node_labels.append(-1)
        else:
            counts = Counter(relevant_labels)
            max_count = max(counts.values())
            # Tie-break using the smallest label ID
            node_labels.append(min(l for l, c in counts.items() if c == max_count))
    return node_labels