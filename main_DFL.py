# -*- coding: utf-8 -*-
"""
Continual Decentralized Federated Learning under Mobility (Direction ii)
Main orchestration: the conventional DFL pipeline (local train -> mobile
movement -> Metropolis aggregation) run over a Limitless-Task-Pool (LTP)
task stream with synchronized task boundaries.

Per global round:
    (0) if a task boundary is reached, every client switches to its newly
        drawn classes for this phase (data rebuilt; distribution map for
        mobility recomputed);
    (1) each client does one round of local SGD;
    (2) mobile clients move (every `sojourn_rounds`), neighbors recomputed;
    (3) decentralized Metropolis consensus over current neighbors;
    (4) periodic GLOBAL evaluation (every client tested on all classes).
"""
import copy
import os
import sys
import time
import numpy as np
import torch
import random

from utils import *
from models import Net
from models import NetEMNIST
from models import NetCIFAR100
from models import load_imagenet_resnet18_convs
from client_update import *
from mobility_grid_model import *
from fedspace_utils import fedspace_round, synth_pretrain
from csd_mc import (csd_rmc_round, csd_rmc_alt_round,
                    init_synth_banks, init_cache_RMC,
                    init_slot_Alt, distill_at_boundary)
from csd_gd import csd_gd_round, init_slot_GD, build_probe_bank
from csd_mc import csd_rmc_alt_mbg_round, build_probe_bank_MBG
from sota_baselines import (cached_dfl_round, init_cache_CDFL,
                            init_refed_state, refed_boundary_update,
                            refed_build_loaders, refed_round)


np.random.seed(121)
torch.manual_seed(121)
random.seed(121)
if torch.cuda.is_available():
    torch.cuda.manual_seed(121)


# ----------------------------------------------------------------------------
# Local training over all clients
# ----------------------------------------------------------------------------
def train_clients(models_dict, train_loaders, args):
    updated_models_dict = {}
    for client_idx in range(args.num_clients):
        if client_idx in args.moving_clientsIDX:
            args.lr = args.lr_moving
        else:
            args.lr = args.lr_static
        updated_model = local_training(train_loaders[client_idx],
                                       models_dict[client_idx], args)
        updated_models_dict[client_idx] = copy.deepcopy(updated_model.state_dict())
    return updated_models_dict


# ----------------------------------------------------------------------------
# Evaluation over a set of clients (global test set)
# ----------------------------------------------------------------------------
def evaluation_clients(models_dict, client_ids, test_loader, args):
    all_clients_acc = []
    all_clients_classWise_acc = []
    for client_idx in client_ids:
        overall_acc, class_wise_acc = assessNet(models_dict[client_idx],
                                                client_idx, test_loader, args)
        all_clients_acc.append(overall_acc)
        all_clients_classWise_acc.append(class_wise_acc)
    return all_clients_acc, all_clients_classWise_acc


# ----------------------------------------------------------------------------
# Metropolis-Hastings decentralized consensus
# ----------------------------------------------------------------------------
def W_metropolis(args, neighbors_dict):
    """Doubly-stochastic Metropolis-Hastings mixing matrix from the current
    time-varying topology."""
    W_mixing = np.zeros((args.num_clients, args.num_clients))
    for i in range(args.num_clients):
        row_i_sum = 0
        for j in range(args.num_clients):
            if j in neighbors_dict[i]:
                di = len(neighbors_dict[i])
                dj = len(neighbors_dict[j])
                W_mixing[i, j] = 1 / (1 + max(di, dj))
                row_i_sum += 1 / (1 + max(di, dj))
        W_mixing[i, i] = 1 - row_i_sum
    return W_mixing


def consensus_metropolis(models_dict, neighbors_dict, args):
    """One round of Metropolis consensus: each client mixes its model with its
    current neighbors using the Metropolis weights."""
    consensus_models_dict = {}
    W_mixing = W_metropolis(args, neighbors_dict)

    models = [copy.deepcopy(models_dict[i]) for i in range(args.num_clients)]

    for idx in range(args.num_clients):
        agg_weights = W_mixing[idx, :]
        w_avg = copy.deepcopy(models[idx])
        for k in w_avg.keys():
            w_avg[k] = 0
            for j in [idx] + neighbors_dict[idx]:
                w_avg[k] += agg_weights[j] * models[j][k]
        consensus_models_dict[idx] = w_avg
    return consensus_models_dict


# ----------------------------------------------------------------------------
# Main run
# ----------------------------------------------------------------------------
def DFL_run(args):
    np.random.seed(121)
    torch.manual_seed(121)
    random.seed(121)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(121)

    # ---- naming ----
    ltp_tag = f'T{args.num_tasks}_C{args.classes_per_task}_K{args.samples_per_class}'
    agg2 = 'MetroPolis'
    if args.SOTA == 1:
        if args.Cached_DFL == 1:
            method_suffix = f'_CachedDFL_Cmax{args.Cached_Cmax}_tmax{args.Cached_tau_max}'
        elif args.Re_Fed == 1:
            method_suffix = f'_ReFed_IPC{args.IPC}_lam{args.RF_lambda:g}_s{args.RF_s}'
    elif args.FedSpace_ADPT == 1:
        method_suffix = f'_FedSpace_lambda_p_{args.lambda_p}_lambda_r_{args.lambda_r}_rho_{args.rho}'
    elif args.CSD_RMC == 1:
        method_suffix = f'_CSDRMC_IPC{args.IPC}_Cmax_{args.Cmax_RMC}_tmax_{args.tau_max_RMC}_rho_{args.rho_RMC:.2f}_{args.rho_mode_RMC}'
    elif args.CSD_RMC_Alt == 1:
        method_suffix = (f'_CSDRMCAlt_IPC{args.IPC}_Cmax_{args.Cmax_RMC}'
                         f'_tmax_{args.tau_max_RMC}_rho_{args.rho_RMC:.2f}'
                         f'_{args.rho_mode_RMC}')
    elif args.CSD_GD == 1:
        method_suffix = (f'_CSDGD_IPC{args.IPC}_pipc_{args.GD_probe_ipc}'
                         f'_tau_{args.GD_tau:.2f}_kappa_{args.GD_kappa:.2f}'
                         f'_beta_{args.GD_beta:.3f}_rho_{args.GD_rho:.2f}'
                         f'_tmax_{args.GD_tau_max}')
    else:
        method_suffix = ''

    # CIFAR100 only: the Pillar B start round was not in the filename, so a
    # sweep over it silently overwrote results. MNIST/EMNIST names unchanged.
    if args.dataset == 'CIFAR100' and (args.CSD_RMC == 1 or args.CSD_RMC_Alt == 1):
        if args.rho_mode_RMC == 'fixed':
            method_suffix = method_suffix + f'_cs{args.cache_start_round_RMC}'
        else:
            method_suffix = method_suffix + f'_we{args.warmup_end_round_RMC}'
        # Paper-aligned DM (normalized space + Siamese crop/flip): keep these
        # results from overwriting the pre-change `_cs`/`_we` files.
        method_suffix = method_suffix + f'_dm{args.DM_iterations}_aug1'
        # Synthetic-batch augmentation in local SGD (keeps these results
        # separate from the un-augmented runs).
        if args.syn_aug == 1:
            method_suffix = method_suffix + '_saug1'

    if args.CSD_RMC_Alt == 1 and args.Maturity_Benefit_Gate_PB == 1:
        method_suffix = method_suffix + (
            f'_MBG_t{args.comp_tau_RMC:.2f}'
            f'_k{args.comp_kappa_RMC:.2f}'
            f'_b{args.comp_beta_RMC:.3f}'
            f'_p{args.probe_ipc_RMC}')

    if args.synth_loss_mode == 'weighted':
        method_suffix = method_suffix + f'_wsyn_{args.lambda_syn:.3f}'
        if args.lambda_syn_ramp == 1:
            method_suffix = method_suffix + f'_ramp{args.lambda_syn_ramp_end_round}'

    if getattr(args, 'explosive_gradient_fix', 0) == 1:
        method_suffix = method_suffix + f'_egfix_clip{args.grad_clip_norm:g}'

    # Output names carry the method and its hyperparameters only. Everything
    # before the method name (movement type, grid, client counts, LTP tag, round
    # count, aggregator, eval interval) is fixed across runs and was pushing the
    # full path past the Windows 260-character MAX_PATH limit.
    run_tag = method_suffix.lstrip('_')
    if run_tag == '':
        run_tag = 'Vanilla'
    if getattr(args, 'pretrained_init', 0) == 1:
        # Keep pretrained-init results from overwriting the random-init files.
        run_tag = run_tag + '_pretrained'
    if args.dataset != 'MNIST':
        run_tag = f'{args.dataset}_{run_tag}'

    logfile_name = 'logfiles'
    os.makedirs(logfile_name, exist_ok=True)
    txt_nam = f'{logfile_name}/{run_tag}.txt'
    sys.stdout = Tee(txt_nam)
    print('arguments: ', args)

    # ---- task-phase schedule (boundaries at n * global_rounds/T) ----
    rounds_per_phase = args.global_rounds // args.num_tasks
    if rounds_per_phase == 0:
        raise ValueError("global_rounds must be >= num_tasks.")
    if args.global_rounds % args.num_tasks != 0:
        print(f'[warn] global_rounds ({args.global_rounds}) is not divisible by '
              f'num_tasks ({args.num_tasks}); the final phase absorbs the remainder.')
    print(f'Task phases: T={args.num_tasks}, classes/task C={args.classes_per_task}, '
          f'samples/class K={args.samples_per_class}, rounds/phase={rounds_per_phase}')

    # ---- static / mobile split ----
    moving_clients = list(np.random.choice(np.arange(args.num_clients),
                                           args.num_movingClients, replace=False))
    static_clients = list(set(np.arange(args.num_clients)) - set(moving_clients))
    args.moving_clientsIDX = moving_clients
    args.static_clientsIDX = static_clients
    print(f'IDs for moving clients: {moving_clients}')
    print(f'IDs for static clients: {static_clients}')

    moving_client_ids_for_eval = list(np.random.choice(
        moving_clients, min(50, args.num_movingClients), replace=False)) if args.num_movingClients > 0 else []
    if args.movement_type == 'FC':
        static_client_ids_for_eval = list(np.random.choice(
            static_clients, min(1, len(static_clients)), replace=False))
    else:
        static_client_ids_for_eval = list(np.random.choice(
            static_clients, min(50, len(static_clients)), replace=False))
    print('moving_client_ids_for_eval', moving_client_ids_for_eval)
    print('static_client_ids_for_eval', static_client_ids_for_eval)

    # ---- accumulators across MRC runs ----
    moving_all_acc = []
    static_all_acc = []
    moving_all_client_wise_acc = []
    static_all_client_wise_acc = []
    moving_mean_acc = []
    static_mean_acc = []
    all_neighbors_store = []
    all_task_schedules = []

    for run in range(args.MRC_round):
        np.random.seed(121 + 100 * run)
        torch.manual_seed(121 + 100 * run)
        random.seed(121 + 100 * run)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(121 + 100 * run)

        # ---- data ----
        x_train, y_train, x_test, y_test = data_nd_labels(args)
        num_classes = len(np.unique(y_train))
        args.num_classes = num_classes
        train_transform, test_transform = get_transforms(args)
        label_idx = build_label_index(y_train, num_classes)
        test_loader = build_test_loader(x_test, y_test, test_transform, args)

        # full LTP schedule for this run
        task_schedule = draw_task_schedule(args, num_classes)
        all_task_schedules.append(
            np.array([[task_schedule[t][k] for k in range(args.num_clients)]
                      for t in range(args.num_tasks)]))

        print('Global test classes:', np.unique(test_loader.dataset.labels.numpy()))
        if args.Rm == 0:
            print('Static clients (no mobility).')
        else:
            print(f'Mobile clients present with mobility parameter Rm={args.Rm}')

        # ---- initial client positions ----
        current_location = {}
        for client_id in range(args.num_clients):
            current_location[client_id] = (np.random.choice(args.grid_size[0], 1).item(),
                                           np.random.choice(args.grid_size[1], 1).item())
        print('current_location', current_location)

        # cluster centers depend only on static positions -> computed once
        cluster_center_index = None
        if args.movement_type == 'DAM_cluster_RmCnst':
            cluster_center_index = get_clusters_center(args, current_location)
            print('cluster_center_index', cluster_center_index)

        neighbors = find_neighbors(current_location, args)
        print('neighbors', neighbors)

        # ---- initial model (shared) ----
        if args.dataset == 'MNIST':
            model = Net().to(args.device)
        elif args.dataset == 'EMNIST':
            model = NetEMNIST(num_classes=args.num_classes).to(args.device)
        elif args.dataset == 'CIFAR100':
            model = NetCIFAR100(num_classes=args.num_classes).to(args.device)
        else:
            raise NotImplementedError(f"Dataset {args.dataset} not supported yet.")
        print('total model parameters', sum(p.numel() for p in model.parameters()))
        if getattr(args, 'pretrained_init', 0) == 1:
            # Overwrite the layer1-4 convs of the shared initial model with
            # ImageNet weights, before it is copied to every client. No RNG
            # is consumed, so task draws, mobility and data order stay paired
            # with the random-init runs.
            load_imagenet_resnet18_convs(model)
        if args.FedSpace_ADPT == 1:
            init_state = synth_pretrain(args)
            models_dict = {idx: copy.deepcopy(init_state) for idx in range(args.num_clients)}
        else:
            models_dict = {idx: model.state_dict() for idx in range(args.num_clients)}
        print('Models initialization is done')

        # placeholders rebuilt at each task boundary
        train_loaders = None
        samples_each_client = {}
        data_distribution_grids = None
        MC_Desired_Location = {MC_id: (-1, -1) for MC_id in args.moving_clientsIDX}

        # FedSpace prototype banks (only used under --FedSpace_ADPT)
        client_banks = {k: {} for k in args.static_clientsIDX}
        mobile_banks = {m: {} for m in args.moving_clientsIDX}

        # ---- SOTA baseline state (Cached-DFL / Re-Fed) ----
        cache_CDFL = None
        refed_state = None
        train_loaders_RF = None
        if args.SOTA == 1:
            if args.Cached_DFL == 1:
                cache_CDFL = init_cache_CDFL(args)
            elif args.Re_Fed == 1:
                refed_state = init_refed_state(args)

        # ---- Direction (ii) CSD state ----
        synth_banks = None
        cache_RMC = None
        slot_Alt = None
        slot_GD = None
        probe_X = None
        probe_y = None
        if args.CSD_RMC == 1:
            synth_banks = init_synth_banks(args)
            cache_RMC = init_cache_RMC(args)
        elif args.CSD_RMC_Alt == 1:
            synth_banks = init_synth_banks(args)
            cache_RMC = init_cache_RMC(args)
            slot_Alt = init_slot_Alt(args)
        elif args.CSD_GD == 1:
            synth_banks = init_synth_banks(args)
            slot_GD = init_slot_GD(args)
            if getattr(args, 'probe_rng_isolated', 0) == 1:
                _probe_rng_state_GD = np.random.get_state()
            probe_X, probe_y = build_probe_bank(x_train, y_train, label_idx, args)
            if getattr(args, 'probe_rng_isolated', 0) == 1:
                np.random.set_state(_probe_rng_state_GD)

        # MBG probe bank (rides on the CSD_RMC_Alt branch above, which has
        # already created synth_banks / cache_RMC / slot_Alt). Built ONLY when
        # at least one gate is actually active, so that the both-gates-off
        # sentinel arm consumes no RNG and stays exactly paired with an
        # ungated run.
        if (args.CSD_RMC_Alt == 1 and args.Maturity_Benefit_Gate_PB == 1
                and (args.comp_kappa_RMC >= 0.0 or args.comp_beta_RMC >= 0.0)):
            if getattr(args, 'probe_rng_isolated', 0) == 1:
                _probe_rng_state_MBG = np.random.get_state()
            probe_X, probe_y = build_probe_bank_MBG(x_train, y_train,
                                                    label_idx, args)
            if getattr(args, 'probe_rng_isolated', 0) == 1:
                np.random.set_state(_probe_rng_state_MBG)

        # ---- logging accumulators (this run) ----
        round_idx = []
        moving_clients_acc = []
        moving_clinets_class_wise_acc = []
        static_clients_acc = []
        static_clinets_class_wise_acc = []
        neighbors_store = []

        print('***** MCR:', run)
        t1 = time.time()

        for glob_round_idx in range(args.global_rounds):

            # ---- (0) task boundary: switch every client to its new task ----
            if glob_round_idx % rounds_per_phase == 0:
                if (args.CSD_RMC == 1 or args.CSD_RMC_Alt == 1
                        or args.CSD_GD == 1) and train_loaders is not None:
                    distill_at_boundary(train_loaders, synth_banks, task_schedule,
                                        phase, args)
                if (args.SOTA == 1 and args.Re_Fed == 1
                        and train_loaders is not None):
                    refed_boundary_update(models_dict, refed_state, train_loaders,
                                          task_schedule, phase, args)
                phase = min(glob_round_idx // rounds_per_phase, args.num_tasks - 1)
                train_loaders = build_task_loaders(x_train, y_train, label_idx,
                                                   task_schedule, phase,
                                                   train_transform, args)
                if args.SOTA == 1 and args.Re_Fed == 1:
                    train_loaders_RF = refed_build_loaders(train_loaders,
                                                           refed_state, args)
                samples_each_client = {k: len(train_loaders[k].dataset)
                                       for k in range(args.num_clients)}
                print(f'\n===== Task phase {phase} begins at round {glob_round_idx} =====')
                for k in range(args.num_clients):
                    tag = 'M' if k in args.moving_clientsIDX else 'S'
                    print(f'  client {k} [{tag}] classes={task_schedule[phase][k]} '
                          f'samples={samples_each_client[k]}')
                # mobility steering depends on the (new) per-client distribution
                if args.movement_type == 'DAM_cluster_RmCnst':
                    data_distribution_grids = get_data_distribution_on_grids(
                        args, train_loaders, current_location)

            neighbors_store.append(neighbors)

            # ============================================================
            #  Per-round update: COMPLETE FedSpace workflow vs. vanilla
            # ============================================================
            if args.SOTA == 1:
                if args.Cached_DFL == 1:
                    (models_dict, cache_CDFL, neighbors, current_location,
                     MC_Desired_Location, sota_stats) = cached_dfl_round(
                        models_dict, cache_CDFL, train_loaders, glob_round_idx,
                        current_location, MC_Desired_Location,
                        cluster_center_index, data_distribution_grids, args
                    )
                elif args.Re_Fed == 1:
                    (models_dict, neighbors, current_location,
                     MC_Desired_Location) = refed_round(
                        models_dict, train_loaders_RF, neighbors, glob_round_idx,
                        current_location, MC_Desired_Location,
                        cluster_center_index, data_distribution_grids, args
                    )
            elif args.FedSpace_ADPT == 1:
                # existing FedSpace branch — DO NOT MODIFY
                (models_dict, neighbors, current_location,
                 MC_Desired_Location) = fedspace_round(
                    models_dict, train_loaders, client_banks, mobile_banks,
                    task_schedule[phase], neighbors, current_location,
                    MC_Desired_Location, cluster_center_index,
                    data_distribution_grids, glob_round_idx,
                    rounds_per_phase, args)
            elif args.CSD_RMC == 1:
                models_dict, cache_RMC = csd_rmc_round(
                    models_dict, cache_RMC, synth_banks,
                    train_loaders, task_schedule, phase, glob_round_idx,
                    current_location, MC_Desired_Location,
                    cluster_center_index, data_distribution_grids, args
                )
                neighbors = find_neighbors(current_location, args)
            elif args.CSD_RMC_Alt == 1 and args.Maturity_Benefit_Gate_PB == 1:
                (models_dict, cache_RMC, slot_Alt,
                 mbg_stats) = csd_rmc_alt_mbg_round(
                    models_dict, cache_RMC, slot_Alt, synth_banks,
                    probe_X, probe_y,
                    train_loaders, task_schedule, phase, glob_round_idx,
                    current_location, MC_Desired_Location,
                    cluster_center_index, data_distribution_grids, args
                )
                neighbors = find_neighbors(current_location, args)
            elif args.CSD_RMC_Alt == 1:
                models_dict, cache_RMC, slot_Alt = csd_rmc_alt_round(
                    models_dict, cache_RMC, slot_Alt, synth_banks,
                    train_loaders, task_schedule, phase, glob_round_idx,
                    current_location, MC_Desired_Location,
                    cluster_center_index, data_distribution_grids, args
                )
                neighbors = find_neighbors(current_location, args)
            elif args.CSD_GD == 1:
                models_dict, slot_GD, gd_stats = csd_gd_round(
                    models_dict, slot_GD, synth_banks, probe_X, probe_y,
                    train_loaders, task_schedule, phase, glob_round_idx,
                    current_location, MC_Desired_Location,
                    cluster_center_index, data_distribution_grids, args
                )
                neighbors = find_neighbors(current_location, args)
            else:
                # existing vanilla branch — DO NOT MODIFY
                # ---- vanilla: local train -> mobile move -> Metropolis consensus ----
                updated_models_dict = train_clients(models_dict, train_loaders, args)
                if glob_round_idx % args.sojourn_rounds == 0:
                    MC_Desired_Location, current_location = updated_locations(
                        args, data_distribution_grids, current_location,
                        MC_Desired_Location, cluster_center_index=cluster_center_index)
                    neighbors = find_neighbors(current_location, args)
                models_dict = consensus_metropolis(updated_models_dict, neighbors, args)
                del updated_models_dict

            # ---- (4) global evaluation ----
            if glob_round_idx % args.eval_interval == 0:
                round_idx.append(glob_round_idx)

                if len(moving_client_ids_for_eval) > 0:
                    moving_overall_acc, moving_class_wise_acc = evaluation_clients(
                        models_dict, moving_client_ids_for_eval, test_loader, args)
                else:
                    moving_overall_acc, moving_class_wise_acc = [], []
                moving_clients_acc.append(moving_overall_acc)
                moving_clinets_class_wise_acc.append(moving_class_wise_acc)

                static_overall_acc, static_class_wise_acc = evaluation_clients(
                    models_dict, static_client_ids_for_eval, test_loader, args)
                static_clients_acc.append(static_overall_acc)
                static_clinets_class_wise_acc.append(static_class_wise_acc)

                mc_mean = np.mean(moving_overall_acc) if len(moving_overall_acc) > 0 else float('nan')
                all_mean = np.mean(moving_overall_acc + static_overall_acc)
                print(f'** round:{glob_round_idx}   MC_Acc:{mc_mean}   '
                      f'SC_Acc:{np.mean(static_overall_acc)}   All_Acc:{all_mean}   '
                      f'time:{time.time()-t1}')
                if args.dataset == 'CIFAR100':
                    print(f'   [CIFAR100] round:{glob_round_idx}  '
                          f'max_memory_allocated:{torch.cuda.max_memory_allocated()/1e9:.3f} GB')
                if args.CSD_GD == 1:
                    n_mobiles = len(args.moving_clientsIDX)
                    n_mature = sum(1 for v in gd_stats['maturity_pass'].values() if v)
                    total_deposits = sum(gd_stats['n_deposits'].values())
                    print(f"[GD] round:{glob_round_idx}  mature:{n_mature}/{n_mobiles}  "
                          f"|M|:{gd_stats['M_size']}  deposits:{total_deposits}  "
                          f"B_mean:{gd_stats['B_mean']:.4f}  B_max:{gd_stats['B_max']:.4f}")
                    for m, u_vec in gd_stats['u_m'].items():
                        print(f"[GD]   u_m[{m}] = {u_vec}")
                if args.CSD_RMC_Alt == 1 and args.Maturity_Benefit_Gate_PB == 1:
                    n_cand = sum(mbg_stats['n_candidates'].values())
                    n_adm = sum(mbg_stats['n_admitted'].values())
                    n_pairs = sum(mbg_stats['n_static_neighbors'].values())
                    n_comp = sum(mbg_stats['n_complement_nonempty'].values())
                    n_dep = sum(mbg_stats['n_deposits'].values())
                    M_don = mbg_stats['M_donor']
                    M_mean = (sum(M_don) / len(M_don)) if len(M_don) > 0 else float('nan')
                    print(f"[MBG] round:{glob_round_idx}  "
                          f"ingest {n_adm}/{n_cand}  "
                          f"|M_donor|_mean:{M_mean:.2f}  "
                          f"cache:{mbg_stats['cache_size']}  "
                          f"deposit {n_dep}/{n_comp}/{n_pairs} "
                          f"(dep/complement/pairs)  "
                          f"B_mean:{mbg_stats['B_mean']:.4f}  "
                          f"B_max:{mbg_stats['B_max']:.4f}")
                if args.SOTA == 1 and args.Cached_DFL == 1:
                    sizes = list(sota_stats['cache_size'].values())
                    print(f"[CachedDFL] round:{glob_round_idx}  "
                          f"cache_size_mean:{np.mean(sizes):.2f}  "
                          f"cache_age_mean:{sota_stats['cache_age_mean']:.2f}")
                t1 = time.time()

        # ---- end of run: stash results ----
        if len(moving_clients_acc) > 0 and len(moving_clients_acc[0]) > 0:
            moving_mean_acc.append(np.mean(moving_clients_acc, 1))
        static_mean_acc.append(np.mean(static_clients_acc, 1))
        moving_all_acc.append(moving_clients_acc)
        static_all_acc.append(static_clients_acc)
        moving_all_client_wise_acc.append(moving_clinets_class_wise_acc)
        static_all_client_wise_acc.append(static_clinets_class_wise_acc)
        all_neighbors_store.append(neighbors_store)

        # ---- save ----
        folder_name = './all_results'
        os.makedirs(folder_name, exist_ok=True)
        file_name = lambda mcr: f'{run_tag}_MCR{mcr+1}'
        np.savez(
            os.path.join(folder_name, file_name(run)),
            moving_clientID=np.array(moving_client_ids_for_eval),
            static_clientID=np.array(static_client_ids_for_eval),
            round_idx=np.array(round_idx),
            moving_mean_acc=np.array(moving_mean_acc, dtype=object),
            moving_all_acc=np.array(moving_all_acc, dtype=object),
            static_mean_acc=np.array(static_mean_acc),
            static_all_acc=np.array(static_all_acc),
            moving_all_client_wise_acc=np.array(moving_all_client_wise_acc, dtype=object),
            static_all_client_wise_acc=np.array(static_all_client_wise_acc),
            all_neighbors_store=np.array(all_neighbors_store, dtype=object),
            task_schedule=np.array(all_task_schedules),
            task_boundaries=np.array([n * rounds_per_phase for n in range(args.num_tasks)]),
        )

        if run > 0:
            remove_path = os.path.join(folder_name, file_name(run - 1) + '.npz')
            if os.path.exists(remove_path):
                os.remove(remove_path)

    sys.stdout = sys.__stdout__
