# -*- coding: utf-8 -*-
"""
Membership Preprocessing Script
Calculates:
1. Node Similarity Matrix (S)
2. Node-Hyperedge Membership Matrix (U)
"""

import argparse
import os
from utils import read_hyperedges_txt, read_hyperedges_label_txt
from DPSO_utils import (
    hypergraph_node_similarity_matrix,
    node_membership_to_hyperedge,
    save_dict_to_pickle
)

def parse_args():
    """Command-line arguments for membership preprocessing."""
    parser = argparse.ArgumentParser(description="Hypergraph Membership Preprocessing")
    
    # Dataset arguments
    parser.add_argument("--dataset", type=str, default="contact_high_school", 
                        help="Dataset name (e.g., cora, pubmed, habcd_N1000_xi0.5)")
    parser.add_argument("--base_dir", type=str, default="data", 
                        help="Root directory of datasets")
    
    # Optional flags
    parser.add_argument("--skip_s", action="store_true", 
                        help="Skip S matrix calculation if already exists")
    
    return parser.parse_args()

def main():
    args = parse_args()

    # Define paths
    dataset_path = os.path.join(args.base_dir, args.dataset)
    prefix = os.path.join(dataset_path, args.dataset)
    
    hy_file = f"{prefix}_hyperedges.txt"
    lb_file = f"{prefix}_labels.txt"
    s_out  = f"{prefix}_node_similarity_matrix_S.pkl"
    u_out  = f"{prefix}_node_hyperedge_membership_U.pkl"

    # Validation
    if not os.path.exists(hy_file) or not os.path.exists(lb_file):
        print(f"[Error] Required files missing in {dataset_path}")
        return

    print(f"[*] Preprocessing Membership for: {args.dataset}")
    
    # Step 1: Load data
    hyperedges = read_hyperedges_txt(hy_file)
    labels_dict = read_hyperedges_label_txt(lb_file)
    all_nodes = sorted(labels_dict.keys())
    
    print(f"    Nodes: {len(all_nodes)} | Hyperedges: {len(hyperedges)}")

    # Step 2: Compute Node Similarity Matrix S
    if args.skip_s and os.path.exists(s_out):
        print("[!] Skipping S matrix (already exists).")
        # You'll need to load it here if U depends on it
        import pickle
        with open(s_out, 'rb') as f:
            s_matrix = pickle.load(f)
    else:
        print("[1/2] Computing Node Similarity Matrix S...")
        s_matrix = hypergraph_node_similarity_matrix(hyperedges, all_nodes)
        save_dict_to_pickle(s_matrix, s_out)
        print(f"      Saved S to: {s_out}")

    # Step 3: Compute Node-Hyperedge Membership Matrix U
    print("[2/2] Computing Membership Matrix U...")
    u_matrix = node_membership_to_hyperedge(hyperedges, all_nodes, s_matrix)
    save_dict_to_pickle(u_matrix, u_out)
    print(f"      Saved U to: {u_out}")

    print(f"\n[Success] Preprocessing for {args.dataset} complete.")

if __name__ == "__main__":
    main()