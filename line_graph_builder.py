# -*- coding: utf-8 -*-
import pickle
import argparse
import os
from tqdm import tqdm
from collections import defaultdict
from utils import read_hyperedges_txt

def parse_args():
    """Configures command-line arguments for the line graph construction."""
    parser = argparse.ArgumentParser(description="Hypergraph Line Graph Builder")
    
    # Dataset path configurations
    parser.add_argument("--dataset", type=str, default="contact_high_school", help="Name of the dataset")
    parser.add_argument("--base_dir", type=str, default="data", help="Base directory for datasets")
    
    # Algorithm hyper-parameters
    parser.add_argument("--gamma", type=float, default=0.5, help="Weight balance between node sim and degree sim")
    
    return parser.parse_args()

def find_overlapping_hyperedge_pairs(hyperedges):
    sets = {i: set(nodes) for i, nodes in hyperedges.items()}
    overlapping_pairs = []
    keys = list(sets.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if sets[keys[i]] & sets[keys[j]]:
                overlapping_pairs.append((keys[i], keys[j]))
    return overlapping_pairs

def node_degree_in_hypergraph(hyperedges):
    deg = defaultdict(int)
    for nodes in hyperedges.values():
        for v in nodes:
            deg[v] += 1
    return dict(deg)

def build_node_to_hyperedges_map(hyperedges):
    node_to_he = defaultdict(set)
    for eid, nodes in hyperedges.items():
        for node in nodes:
            node_to_he[node].add(eid)
    return dict(node_to_he)

def compute_line_graph_weights(hyperedges, pairs, node_to_he, node_deg, gamma):
    sets = {i: set(nodes) for i, nodes in hyperedges.items()}
    weights = {}

    for ea, eb in tqdm(pairs, desc="Computing weights"):
        A, B = sets[ea], sets[eb]
        inter, union = A & B, A | B
        
        # Part 1: Node Similarity
        sum_s = 0
        for vi in A:
            Ha = node_to_he.get(vi, set())
            for vj in B:
                Hb = node_to_he.get(vj, set())
                u_len = len(Ha | Hb)
                sum_s += (len(Ha & Hb) / u_len) if u_len > 0 else 0
        
        part1 = gamma * (sum_s / (len(A) * len(B)))

        # Part 2: Degree-Weighted Similarity
        if not inter:
            part2 = 0
        else:
            term1_den = sum(node_deg.get(v, 0) for v in inter)
            term2_den = sum(node_deg.get(v, 0) for v in union)
            part2 = (1 - gamma) * (2 * len(inter) / term1_den) * (2 * len(inter) / term2_den) if term1_den * term2_den > 0 else 0

        weights[(ea, eb)] = part1 + part2
    return weights

def main():
    args = parse_args()
    
    # Path construction
    data_path = os.path.join(args.base_dir, args.dataset, f"{args.dataset}_hyperedges.txt")
    save_path = os.path.join(args.base_dir, args.dataset, f"{args.dataset}_line_graph_weights.pkl")

    if not os.path.exists(data_path):
        print(f"[Error] Data file not found: {data_path}")
        return

    print(f"[*] Task: {args.dataset} | Gamma: {args.gamma}")
    
    hyperedges = read_hyperedges_txt(data_path)
    node_to_he = build_node_to_hyperedges_map(hyperedges)
    node_deg = node_degree_in_hypergraph(hyperedges)
    pairs = find_overlapping_hyperedge_pairs(hyperedges)
    
    weights = compute_line_graph_weights(hyperedges, pairs, node_to_he, node_deg, args.gamma)
    
    with open(save_path, "wb") as f:
        pickle.dump(weights, f)
    
    print(f"[Done] Line graph saved to {save_path}")

if __name__ == "__main__":
    main()