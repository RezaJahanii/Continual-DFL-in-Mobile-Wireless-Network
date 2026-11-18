# -*- coding: utf-8 -*-
"""
CSD-GD (Gated Mobile Deposit) implementation for Continual DFL under
Mobility (Direction ii).

Pillar A (class-keyed synthetic bank + augmented local SGD) is shared with
CSD-RMC / CSD-RMC-Alt (reused from `csd_mc.py`, untouched).

Pillar B is new: mobile clients hold no model cache. Each round a mobile
probes its own post-SGD model and (conditionally) its static neighbors'
post-SGD models on a shared, fixed probe bank; two gates (maturity, then
benefit) decide whether the mobile deposits its own post-SGD state_dict
into a static neighbor's single slot. Statics consume the slot by
rho-blending with it after MH consensus. Mobiles never blend.

Design contract:
  * `models_dict[k]` holds state_dicts throughout.
  * `synth_banks[k]` is a dict class_id -> (syn_inputs_norm, syn_labels)
    (Pillar A; see `csd_mc.py`).
  * `slot_GD[k]` is `None` or {'model': state_dict, 'timestamp': int}
    (statics only). Mobiles never populate an entry.
  * `probe_X, probe_y` are fixed tensors built once per MRC run: probe_X
    has shape (num_classes * GD_probe_ipc, 1, 28, 28), already normalized
    and resident on `args.device`; probe_y is the matching label tensor.
"""

import copy
import numpy as np
import torch

from models import Net
from models import NetEMNIST
from models import NetCIFAR100
from mobility_grid_model import updated_locations, find_neighbors
from csd_mc import _train_clients_CSD
from synthetic_distillation import CIFAR100_MEAN, CIFAR100_STD


# ============================================================================
# State initializer
# ============================================================================

def init_slot_GD(args):
    """slot_GD[k] = None or {'model': state_dict, 'timestamp': int}.
    Populated only for static clients."""
    return {k: None for k in range(args.num_clients)}


# ============================================================================
# Probe bank
# ============================================================================

def build_probe_bank(x_train, y_train, label_idx, args):
    """Draw a fixed probe bank once per MRC run: `GD_probe_ipc` real samples
    per class, uniformly at random without replacement within a class, from
    the full MNIST training set. Normalized exactly as
    `synthetic_distillation.distill_for_new_classes` normalizes synth
    samples, then moved to `args.device` once.

    Returns (probe_X, probe_y):
      probe_X: (num_classes * GD_probe_ipc, 1, 28, 28) float tensor on device.
      probe_y: (num_classes * GD_probe_ipc,) long tensor on device.
    """
    imgs_list = []
    labels_list = []
    for c in range(args.num_classes):
        sel = np.random.choice(label_idx[c], size=args.GD_probe_ipc,
                               replace=False)
        imgs_list.append(x_train[sel])
        labels_list.append(np.full(len(sel), c, dtype=np.int64))

    imgs = np.concatenate(imgs_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)

    probe_X = torch.tensor(imgs, dtype=torch.float32)
    if args.dataset == 'CIFAR100':
        _mean = torch.tensor(CIFAR100_MEAN).view(1, 3, 1, 1)
        _std = torch.tensor(CIFAR100_STD).view(1, 3, 1, 1)
        probe_X = (probe_X / 255.0 - _mean) / _std
    else:
        probe_X = (probe_X / 255.0 - 0.1307) / 0.3081
    if probe_X.ndim == 3:
        probe_X = probe_X.unsqueeze(1)
    probe_X = probe_X.to(args.device)
    probe_y = torch.tensor(labels, dtype=torch.long).to(args.device)

    return probe_X, probe_y


# ============================================================================
# Competence metric
# ============================================================================

_PROBE_NET = None


def probe_competence(state_dict, probe_X, probe_y, args):
    """u(c) = (# probe samples of class c predicted as c) / GD_probe_ipc, for
    every class c. One batched forward pass, no_grad, eval mode. Reuses a
    single module-level Net instance across calls.

    Returns a numpy array of shape (num_classes,).
    """
    global _PROBE_NET
    if _PROBE_NET is None:
        if args.dataset == 'EMNIST':
            _PROBE_NET = NetEMNIST(num_classes=args.num_classes).to(args.device)
        elif args.dataset == 'CIFAR100':
            _PROBE_NET = NetCIFAR100(num_classes=args.num_classes).to(args.device)
        else:
            _PROBE_NET = Net().to(args.device)
    _PROBE_NET.load_state_dict(state_dict)
    _PROBE_NET.eval()

    with torch.no_grad():
        logits = _PROBE_NET(probe_X)
        preds = logits.argmax(dim=1)
    correct = (preds == probe_y)

    u = np.zeros(args.num_classes, dtype=np.float64)
    for c in range(args.num_classes):
        mask = probe_y == c
        n_c = mask.sum().item()
        if n_c == 0:
            continue
        u[c] = (correct & mask).sum().item() / float(n_c)
    return u


# ============================================================================
# CSD-GD — Pillar B
# ============================================================================

def _gate_and_deposit_GD(models_dict_post_sgd, slot_GD, neighbors, probe_X,
                         probe_y, current_round, args):
    """Stage 1 (start round) + Stage 2 (maturity) + Stage 3 (benefit) gating,
    per mobile, followed by deposit into passing statics' single slot.
    Mutates `slot_GD` in place. Returns the round's stats dict."""
    stats = {
        'maturity_pass': {},
        'M_size': {},
        'n_static_neighbors': {},
        'n_deposits': {},
        'B_mean': float('nan'),
        'B_max': float('nan'),
        'u_m': {},
    }
    if current_round < args.GD_start_round:
        return stats

    record_u = (current_round % args.eval_interval == 0)
    B_values = []

    for m in sorted(args.moving_clientsIDX):
        static_neighbors = [j for j in neighbors[m] if j in args.static_clientsIDX]
        stats['n_static_neighbors'][m] = len(static_neighbors)

        u_m = probe_competence(models_dict_post_sgd[m], probe_X, probe_y, args)
        if record_u:
            stats['u_m'][m] = u_m.tolist()

        M_m = [c for c in range(args.num_classes) if u_m[c] > args.GD_tau]
        stats['M_size'][m] = len(M_m)

        mature = len(M_m) > args.GD_kappa * args.num_classes
        stats['maturity_pass'][m] = mature
        stats['n_deposits'][m] = 0
        if not mature:
            continue

        for k in static_neighbors:
            u_k = probe_competence(models_dict_post_sgd[k], probe_X, probe_y, args)
            B = sum(max(0.0, u_m[c] - u_k[c]) for c in M_m) / float(args.num_classes)
            B_values.append(B)
            if B > args.GD_beta:
                slot_GD[k] = {
                    'model': copy.deepcopy(models_dict_post_sgd[m]),
                    'timestamp': current_round,
                }
                stats['n_deposits'][m] += 1
                if getattr(args, 'crash_log', 0) == 1:
                    from csd_mc import _crash_note_deposit
                    _crash_note_deposit(k, current_round)

    if len(B_values) > 0:
        stats['B_mean'] = float(np.mean(B_values))
        stats['B_max'] = float(np.max(B_values))

    return stats


def _slot_hygiene_GD(slot_GD, current_round, args):
    """Clear slots that have gone stale (older than GD_tau_max)."""
    for k in args.static_clientsIDX:
        if (slot_GD[k] is not None and
                current_round - slot_GD[k]['timestamp'] > args.GD_tau_max):
            slot_GD[k] = None


def _blend_slot_GD(models_dict_post_mh, slot_GD, args):
    """Statics: rho-blend with the slot model if present, else pass through
    unchanged. Mobiles: always pass through unchanged."""
    updated = {}
    for k in range(args.num_clients):
        if k in args.static_clientsIDX and slot_GD[k] is not None:
            blended = {}
            for name in models_dict_post_mh[k].keys():
                blended[name] = (
                    args.GD_rho * slot_GD[k]['model'][name].float()
                    + (1.0 - args.GD_rho) * models_dict_post_mh[k][name].float())
                blended[name] = blended[name].to(models_dict_post_mh[k][name].dtype)
            updated[k] = blended
        else:
            updated[k] = models_dict_post_mh[k]
    return updated


def csd_gd_round(models_dict, slot_GD, synth_banks, probe_X, probe_y,
                 train_loaders, task_schedule, phase, current_round,
                 current_location, MC_Desired_Location,
                 cluster_center_index, data_distribution_grids, args):
    """One CSD-GD round.

    Order:
      1. Local SGD (augmented) -> post-SGD state.
      2. Mobile movement + neighbor recomputation.
      3. Gating & deposit (using post-SGD models for both probing and what
         is deposited) + slot hygiene.
      4. MH consensus on post-SGD -> post-MH state.
      5. Static-side rho-blend with the slot -> next state (skipped
         entirely before GD_start_round).

    `task_schedule` and `phase` are accepted for signature symmetry with the
    other Direction (ii) round functions; CSD-GD gates purely via the probe
    bank and does not consult declared class sets.
    """
    from main_DFL import consensus_metropolis  # local import to avoid cycles

    # 1.
    models_dict_post_sgd = _train_clients_CSD(models_dict, train_loaders,
                                              synth_banks, args,
                                              current_round=current_round)
    # 2.
    if current_round % args.sojourn_rounds == 0:
        MC_Desired_Location, current_location = updated_locations(
            args, data_distribution_grids, current_location,
            MC_Desired_Location, cluster_center_index
        )
    neighbors = find_neighbors(current_location, args)
    # 3.
    gd_stats = _gate_and_deposit_GD(models_dict_post_sgd, slot_GD, neighbors,
                                    probe_X, probe_y, current_round, args)
    _slot_hygiene_GD(slot_GD, current_round, args)
    # 4.
    models_dict_post_mh = consensus_metropolis(models_dict_post_sgd,
                                               neighbors, args)
    # 5.
    if current_round < args.GD_start_round:
        models_dict_next = models_dict_post_mh
    else:
        models_dict_next = _blend_slot_GD(models_dict_post_mh, slot_GD, args)

    return models_dict_next, slot_GD, gd_stats
