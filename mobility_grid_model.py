# -*- coding: utf-8 -*-
"""
Continual Decentralized Federated Learning under Mobility (Direction ii)
Mobility model on the grid.

Kept movement patterns:
  * 'DAM_cluster_RmCnst' : distribution-aware movement toward static-client
                           cluster centers, constrained to <= Rm cells/round,
                           walking toward a persistent desired location.
  * 'rand_RmConstraint'  : random walk within Rm cells/round.
  * 'static'             : nobody moves (Rm = 0, no mobile clients).
  * 'FC'                 : fully connected (huge Rc), nobody moves.
"""
import numpy as np
import random


# ----------------------------------------------------------------------------
# Neighbor discovery
# ----------------------------------------------------------------------------
def find_neighbors(current_location, args):
    """Neighbor set of each client: all other clients within Rc (Euclidean
    grid distance). For 'FC', Rc is set huge upstream so everyone is a
    neighbor."""
    neighbors_dict = {}
    for client_idx in range(args.num_clients):
        neighbors = []
        for idx in range(args.num_clients):
            if idx != client_idx:
                dis = np.linalg.norm(np.array(current_location[idx]) -
                                     np.array(current_location[client_idx]))
                if dis <= args.Rc:
                    neighbors.append(idx)
        neighbors_dict[client_idx] = neighbors
    return neighbors_dict


# ----------------------------------------------------------------------------
# Cluster centers (depend only on static-client positions, computed once)
# ----------------------------------------------------------------------------
def get_clusters_center(args, current_location):
    """Greedy set of grid cells that best 'cover' the static clients by Rc
    connectivity. Used as candidate destinations for cluster-based mobility."""
    static_neigh_wrt_grid = {
        (i, j): [idx for idx in args.static_clientsIDX
                 if np.linalg.norm(np.array([i, j]) - np.array(current_location[idx])) <= args.Rc]
        for i in range(args.grid_size[0])
        for j in range(args.grid_size[1])}

    neighbours_count = {
        (i, j): len(static_neigh_wrt_grid[i, j])
        for i in range(args.grid_size[0])
        for j in range(args.grid_size[1])}

    max_value = max(neighbours_count.values())
    max_indices = [key for key, value in neighbours_count.items() if value == max_value]
    random_max_index = random.choice(max_indices)

    cluster_center_index = [random_max_index]

    static_clients_before = args.static_clientsIDX
    while True:
        reduced_static_clients = set(static_clients_before) - set(static_neigh_wrt_grid[random_max_index])
        if len(reduced_static_clients) <= 0:
            break
        reduced_neigh_wrt_grid = {
            (i, j): [idx for idx in reduced_static_clients
                     if np.linalg.norm(np.array([i, j]) - np.array(current_location[idx])) <= args.Rc]
            for i in range(args.grid_size[0])
            for j in range(args.grid_size[1])}
        reduced_neighbours_count = {
            (i, j): len(reduced_neigh_wrt_grid[i, j])
            for i in range(args.grid_size[0])
            for j in range(args.grid_size[1])}
        max_value = max(reduced_neighbours_count.values())
        max_indices = [key for key, value in reduced_neighbours_count.items() if value == max_value]
        if len(max_indices) > 1:
            orig_neigh_count = {index: neighbours_count[index] for index in max_indices}
            max_value = max(orig_neigh_count.values())
            max_indices = [key for key, value in orig_neigh_count.items() if value == max_value]
        random_max_index = random.choice(max_indices)

        cluster_center_index.append(random_max_index)
        static_clients_before = reduced_static_clients

    return cluster_center_index


# ----------------------------------------------------------------------------
# Movement
# ----------------------------------------------------------------------------
def updated_locations(args, data_distribution_grids, current_location,
                      MC_Desired_Location, cluster_center_index=None):
    """Update mobile-client locations for the current round.

    `data_distribution_grids` is the per-grid distribution map from
    utils.get_data_distribution_on_grids (only needed by the distribution-aware
    pattern; it is recomputed at every task boundary so the steering reflects
    the current phase).

    Returns the (possibly updated) desired-location dict and the new locations.
    For 'static' and 'FC' there are no mobile clients, so this is a no-op.
    """
    if args.movement_type == 'DAM_cluster_RmCnst':
        for MC_id in args.moving_clientsIDX:
            ref_distr = data_distribution_grids[f"MC_{MC_id}"][f"{current_location[MC_id][0]},{current_location[MC_id][1]}"]['distri']
            distribution_distance = np.zeros((args.grid_size[0], args.grid_size[1]))

            for i, j in cluster_center_index:
                distrib = data_distribution_grids[f"MC_{MC_id}"][f"{i},{j}"]['distri']
                distribution_distance[i, j] = np.linalg.norm(np.array(distrib) - np.array(ref_distr))

            indices = np.array([(i, j) for i in range(args.grid_size[0])
                                for j in range(args.grid_size[1])])

            if distribution_distance.any() > 0:
                distribution_distance /= distribution_distance.sum()
                flattened_probs = distribution_distance.flatten()
            else:
                L = len(indices)
                flattened_probs = [1 / L for _ in range(L)]

            # Pick a fresh destination only once the previous one is reached.
            if (MC_Desired_Location[MC_id] == (-1, -1) or
                    current_location[MC_id] == MC_Desired_Location[MC_id]):
                chosen_index = indices[np.random.choice(len(flattened_probs), p=flattened_probs)]
                MC_Desired_Location[MC_id] = (chosen_index[0], chosen_index[1])
            else:
                chosen_index = MC_Desired_Location[MC_id]

            # Step at most Rm cells toward the chosen destination.
            posb_loc = [(i, j) for i in range(args.grid_size[0])
                        for j in range(args.grid_size[1])
                        if np.linalg.norm(np.array([i, j]) - np.array(current_location[MC_id])) <= args.Rm]
            cor_dis = {idx: np.linalg.norm(np.array(idx) - chosen_index) for idx in posb_loc}
            desired_loc = min(cor_dis, key=cor_dis.get)
            current_location[MC_id] = desired_loc

    elif args.movement_type == 'rand_RmConstraint':
        for MC_id in args.moving_clientsIDX:
            posb_loc = [(i, j) for i in range(args.grid_size[0])
                        for j in range(args.grid_size[1])
                        if np.linalg.norm(np.array([i, j]) - np.array(current_location[MC_id])) <= args.Rm]
            current_location[MC_id] = random.choice(posb_loc)

    elif args.movement_type in ('static', 'FC'):
        # No mobile clients; nothing to move.
        pass

    return MC_Desired_Location, current_location
