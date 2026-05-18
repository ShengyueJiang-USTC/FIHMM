# -*- coding: utf-8 -*-
"""
Hypergraph Community Detection — PSO Optimized Version
Main Execution Script for Research Reproduction.

Workflow:
    1. Load hypergraph data (Line graph, Hyperedges, S/U matrices).
    2. Initialize with Louvain partition.
    3. Optimize community structure using Particle Swarm Optimization (PSO).
    4. Export final community assignments (Node -> Community).
"""

import os
import argparse
import json
import numpy as np

# Import custom modules (ensure these files are in the same directory)
from utils import (
    load_line_graph_pickle,louvain_partition_and_map_to_nodes,
    read_hyperedges_txt, load_dict_from_pickle
)
from DPSO import run_DPSO

def parse_args():
    parser = argparse.ArgumentParser(description="PSO-based Hypergraph Community Detection")
    parser.add_argument("--dataset", type=str, default="contact_high_school", help="Name of the dataset")
    parser.add_argument("--data_dir", type=str, default="data", help="Directory containing datasets")
    parser.add_argument("--output_dir", type=str, default="output", help="Directory to save results")
    # PSO Hyperparameters
    parser.add_argument("--particles", type=int, default=100, help="Number of PSO particles")
    parser.add_argument("--iters", type=int, default=100, help="Max PSO iterations")
    parser.add_argument("--c1", type=float, default=0.4, help="Cognitive coefficient (c1)")
    parser.add_argument("--c2", type=float, default=0.4, help="Social coefficient (c2)")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 1. Path Preparation
    # Expects: dataset/{dataset_name}/{dataset_name}_...
    base_path = os.path.join(args.data_dir, args.dataset, args.dataset)
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    print(f"[*] Starting PSO Detection for dataset: {args.dataset}")

    try:
        # 2. Data Loading
        print(">> Loading hypergraph structures and membership matrices...")
        line_graph = load_line_graph_pickle(f"{base_path}_line_graph_weights.pkl")
        hyperedges_dict = read_hyperedges_txt(f"{base_path}_hyperedges.txt")
        S = load_dict_from_pickle(f"{base_path}_node_similarity_matrix_S.pkl")
        U = load_dict_from_pickle(f"{base_path}_node_hyperedge_membership_U.pkl")
        
        # Get sorted node list as index reference
        all_nodes = sorted(list(U.keys()))

        # 3. Louvain Initialization
        print(">> Performing Louvain initialization...")
        initial_labels = louvain_partition_and_map_to_nodes(
            line_graph, hyperedges_dict, all_nodes
        )

        # 4. PSO Iterative Optimization
        print(f">> Running PSO optimization (Particles: {args.particles}, Max Iters: {args.iters})...")
        best_position, best_Q = run_DPSO(
            hyperedges_dict, 
            all_nodes, 
            initial_labels, 
            S, 
            U,
            n_particles=args.particles, 
            n_iters=args.iters, 
            c1=args.c1, 
            c2=args.c2, 
            verbose=True
        )

        # 5. Results Mapping & Export
        # Map to {node_id: community_id}
        final_partition = {
            str(node): int(label) 
            for node, label in zip(all_nodes, np.array(best_position).ravel())
        }

        output_path = os.path.join(args.output_dir, f"{args.dataset}_pso_partition.json")
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(final_partition, f, indent=4)

        print("-" * 50)
        print("[SUCCESS] Detection completed!")
        print(f"   Final Modularity (Q): {best_Q:.6f}")
        print(f"   Results saved to: {output_path}")

    except FileNotFoundError as e:
        print(f"[ERROR] Required data files not found. Please check your paths.\n{e}")
    except Exception as e:
        print(f"[ERROR] An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()