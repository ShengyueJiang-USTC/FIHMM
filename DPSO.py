# -*- coding: utf-8 -*-
"""
Discrete Particle Swarm Optimization (DPSO) for Hypergraph Community Detection.
Optimizes Hypergraph Modularity (Q) through node migration and community merging.
"""

import random
import numpy as np
from tqdm import tqdm
from DPSO_utils import (
    merge_community_gain_q,
    detect_bridge_nodes_and_incident_edges,
    node_membership_to_community_single_optimized,
    precalculate_hyperedge_memberships, 
    preprocess_hypergraph, 
    calculate_modularity_with_B
)

def update_position(p, global_best, c1, c2):
    """
    Update particle position using probabilistic fusion.
    Samples labels from [current, pbest, gbest] based on weights.
    """
    new_position = p.position.copy()
    weights = [1 - c1 - c2, c1, c2]
    
    for i in range(len(p.nodes)):
        labels = [p.position[i], p.pbest[i], global_best.position[i]]
        
        # Merge weights for identical labels
        label_weight_map = {}
        for label, w in zip(labels, weights):
            label_weight_map[label] = label_weight_map.get(label, 0) + w

        keys = list(label_weight_map.keys())
        probs = np.array(list(label_weight_map.values()))
        probs /= probs.sum()

        new_position[i] = np.random.choice(keys, p=probs)
    
    p.position = new_position

class Random_Particle:
    """
    Particle with hybrid initialization:
    - 40% probability: Completely random initialization.
    - 60% probability: Louvain-based initialization with slight perturbation.
    """
    def __init__(self, nodes, hyperedges, init_position, random_start_p=0.4):
        self.nodes = nodes
        self.hyperedges = hyperedges
        num_nodes = len(nodes)

        if random.random() < random_start_p:
            # Random initialization
            k_max = max(10, int(np.sqrt(num_nodes) * 2))
            self.position = np.random.randint(0, k_max, size=num_nodes)
        else:
            # Louvain-based with perturbation
            self.position = self.perturb_position(init_position.copy(), random.uniform(0, 0.1))

        self.pbest = self.position.copy()
        self.pbest_obj = -float('inf')
        self.ue_C_cache = None

    def perturb_position(self, position, perturb_ratio):
        max_label = max(position) + 1 if len(position) > 0 else 1
        new_position = position.copy()
        for i in range(len(position)):
            if random.random() < perturb_ratio:
                old_label = new_position[i]
                new_label = random.randint(0, max_label)
                if max_label > 1:
                    while new_label == old_label:
                        new_label = random.randint(0, max_label)
                new_position[i] = new_label
        return new_position

def run_DPSO(hyperedges_dict, all_nodes, init_labels, S, U, 
            n_particles=100, n_iters=100, c1=0.3, c2=0.3, verbose=True):
    """
    Main DPSO loop for Hypergraph Community Detection.
    """
    if verbose:
        print(f"[*] Initializing DPSO: Nodes={len(all_nodes)}, Particles={n_particles}, Iters={n_iters}")

    # Initialize swarm
    particles = [
        Random_Particle(all_nodes, hyperedges_dict, init_labels)
        for _ in range(n_particles)
    ]

    obj_cache = {}  # Cache to avoid redundant Q calculations
    stagnant_counter = 0
    B_hyp, two_m = preprocess_hypergraph(hyperedges_dict)

    # Initial Best Evaluation
    for p in particles:
        pos_key = tuple(p.position)
        if pos_key not in obj_cache:
            obj_cache[pos_key] = calculate_modularity_with_B(B_hyp, two_m, p.position)
        p.pbest_obj = obj_cache[pos_key]
        p.pbest = p.position.copy()

    global_best = max(particles, key=lambda p: p.pbest_obj)

    # Main Evolution Loop
    for iteration in tqdm(range(n_iters), desc="DPSO Iteration", disable=not verbose):
        
        # 1. Node Migration (Bridge Node Refinement)
        for p in particles:
            p.ue_C_cache = precalculate_hyperedge_memberships(hyperedges_dict, p.position)
            bridge_nodes, bridge_comms, node_incident_edges = detect_bridge_nodes_and_incident_edges(
                hyperedges_dict, p.position
            )

            # Sample 80% of bridge nodes for efficiency
            random.shuffle(bridge_nodes)
            for node in bridge_nodes[:int(len(bridge_nodes) * 0.8)]:
                u_v_C = node_membership_to_community_single_optimized(
                    node, U, p.ue_C_cache, node_incident_edges[node], bridge_comms[node]
                )
                best_comm = max(u_v_C, key=u_v_C.get)

                if p.position[node] != best_comm:
                    new_sol = p.position.copy()
                    new_sol[node] = best_comm
                    new_q = calculate_modularity_with_B(B_hyp, two_m, new_sol)

                    if new_q > p.pbest_obj:
                        p.position = new_sol
                        p.pbest_obj = new_q
                        p.pbest = new_sol.copy()
                        p.ue_C_cache = precalculate_hyperedge_memberships(hyperedges_dict, p.position)

        # 2. Position Update (Social & Cognitive influence)
        for p in particles:
            update_position(p, global_best, c1, c2)

        # 3. Update PBest and GBest
        for p in particles:
            pos_key = tuple(p.position)
            if pos_key not in obj_cache:
                obj_cache[pos_key] = calculate_modularity_with_B(B_hyp, two_m, p.position)
            
            if obj_cache[pos_key] > p.pbest_obj:
                p.pbest_obj = obj_cache[pos_key]
                p.pbest = p.position.copy()

        current_best = max(particles, key=lambda p: p.pbest_obj)
        if current_best.pbest_obj > global_best.pbest_obj:
            global_best = current_best
            stagnant_counter = 0
        else:
            stagnant_counter += 1

        # 4. Community Merging (Triggered by stagnation)
        if stagnant_counter >= 5 and stagnant_counter % 5 == 0:
            best_new_pos, _, gain = merge_community_gain_q(global_best, B_hyp, two_m)
            if gain > 0:
                global_best.position = best_new_pos
                global_best.pbest_obj += gain
                global_best.pbest = best_new_pos.copy()
                stagnant_counter = 0

        # Early stopping check
        if stagnant_counter >= 50:
            if verbose: print("\n[Terminated] Convergence reached (50 iters without improvement).")
            break

    return global_best.pbest, global_best.pbest_obj