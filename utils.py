import os
import pickle
import networkx as nx
import community
from collections import Counter

# ==========================
# 1. Data Loading Utilities
# ==========================

def read_hyperedges_txt(file_path: str) -> dict:
    """
    Read hyperedges from a text file.
    Expects each line to contain comma-separated node IDs.
    Returns: {edge_index: [node_ids]}
    """
    hyperedges = {}
    with open(file_path, "r") as f:
        for idx, line in enumerate(f):
            nodes = [int(x) for x in line.strip().split(",") if x]
            if nodes:
                hyperedges[idx] = nodes
    return hyperedges

def read_hyperedges_label_txt(file_path: str) -> dict:
    """
    Read ground-truth labels for hyperedges from a text file.
    Returns: {edge_index: label_id}
    """
    labels = {}
    with open(file_path, "r") as f:
        for idx, line in enumerate(f):
            labels[idx] = int(line.strip())
    return labels

def load_dict_from_pickle(file_path: str):
    """Load a serialized dictionary from a pickle file."""
    with open(file_path, 'rb') as f:
        return pickle.load(f)

# ==========================
# 2. Graph Construction
# ==========================

def load_line_graph_pickle(file_path: str) -> nx.Graph:
    """
    Load a weighted line graph from a pickle dictionary.
    Expects dictionary format: {(u, v): weight}
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Line graph file not found: {file_path}")

    with open(file_path, "rb") as f:
        edge_dict = pickle.load(f)

    graph = nx.Graph()
    for (u, v), weight in edge_dict.items():
        graph.add_edge(u, v, weight=weight)
    return graph

# ==========================
# 3. Partitioning & Mapping
# ==========================

def louvain_partition_and_map_to_nodes(graph, hyperedges_dict, all_nodes_sorted):
    """
    Perform Louvain community detection on the line graph (hyperedges)
    and map labels back to hypergraph nodes using majority voting.
    """
    # 1. Detect communities of hyperedges (nodes in the line graph)
    partition = community.best_partition(graph, weight='weight')
    
    # Map each hyperedge ID to its detected label
    edge_id_to_label = {
        eid: partition.get(eid, -1) 
        for eid in hyperedges_dict.keys()
    }

    # 2. Map labels to nodes based on incident hyperedges
    node_labels = {}
    for node_id in all_nodes_sorted:
        # Collect labels of all hyperedges that contain this node
        incident_labels = [
            edge_id_to_label[eid]
            for eid, nodes in hyperedges_dict.items()
            if node_id in nodes and eid in edge_id_to_label
        ]
        
        if not incident_labels:
            node_labels[node_id] = -1
            continue
        
        # Determine node label by majority vote (tie-break with smallest ID)
        counts = Counter(incident_labels)
        max_freq = max(counts.values())
        node_labels[node_id] = min(label for label, freq in counts.items() if freq == max_freq)

    return [node_labels[node] for node in all_nodes_sorted]