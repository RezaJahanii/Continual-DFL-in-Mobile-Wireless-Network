# -*- coding: utf-8 -*-
"""
SOTA baselines for Continual DFL under Mobility (Direction ii): Cached-DFL
and Re-Fed. Only invoked when --SOTA 1 (with exactly one of --Cached_DFL 1
or --Re_Fed 1).

  * Cached-DFL: Wang et al., AAAI 2025; repo ShawnXiaoyuWang/Cached-DFL.
    A per-client bounded, staleness-pruned peer-model cache exchanged over
    the current mobility topology; consensus is a uniform average of a
    client's own post-SGD model and every model in its cache (Metropolis is
    not used on this path at all).

  * Re-Fed: Li et al., CVPR 2024. Rehearsal baseline. At every task boundary
    each client scores (just-finished phase data + its current buffer) with
    a personalized informative model (PIM) and keeps the top-M_k samples by
    accumulated per-sample gradient norm. Local SGD then runs on
    (new-phase data + buffer); consensus is plain Metropolis. Buffers never
    leave the client (mobiles carry their own, nothing is transported).

Design contract:
  * `models_dict[k]` holds state_dicts throughout.
  * `cache_CDFL[k]` is `{j: {'model': state_dict, 'time': int}}`; a client's
    own model is never a key in its own cache.
  * `refed_state` = {'buffer': {k: None | (raw_inputs, labels)},
    'pim': {k: None | state_dict}, 'seen': {k: set of class ids}}.
    Buffer inputs are CPU tensors in the same raw [0, 255] space as
    CustomImageDataset.inputs, so they go through the exact same transform
    path as the real loaders (all three datasets).

CIFAR-100: both baselines run unchanged in logic. The only CIFAR-specific
line is the per-sample-gradient chunk size in Re-Fed's PIM scoring (memory
only, the result does not depend on it). Local SGD for both goes through
client_update.local_training, so CIFAR-100's mini-batches, local_steps and
grad-norm clipping apply exactly as for Vanilla.
"""
import copy
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, vmap, grad

from models import Net
from models import NetEMNIST
from models import NetCIFAR100
from mobility_grid_model import updated_locations, find_neighbors
from utils import CustomImageDataset


def _build_net(args):
    if args.dataset == 'MNIST':
        return Net()
    elif args.dataset == 'EMNIST':
        return NetEMNIST(num_classes=args.num_classes)
    elif args.dataset == 'CIFAR100':
        return NetCIFAR100(num_classes=args.num_classes)
    else:
        raise NotImplementedError(f"Dataset {args.dataset} not supported yet.")


# ============================================================================
# Cached-DFL (Wang et al., AAAI 2025)
# ============================================================================

def init_cache_CDFL(args):
    """cache_CDFL[k] = {} (empty dict, peer_id -> {'model', 'time'})."""
    return {k: {} for k in range(args.num_clients)}


def _cache_age_mean_CDFL(cache_CDFL, current_round):
    ages = []
    for k in cache_CDFL:
        for entry in cache_CDFL[k].values():
            ages.append(current_round - entry['time'])
    return float(np.mean(ages)) if len(ages) > 0 else float('nan')


def cached_dfl_round(models_dict, cache_CDFL, train_loaders, current_round,
                     current_location, MC_Desired_Location,
                     cluster_center_index, data_distribution_grids, args):
    """One Cached-DFL round.

    Order (matches cached_dfl/trainer_single.py):
      1. Local SGD (plain CE, no proximal term -- see comment below).
      2. Mobile movement + neighbor recomputation.
      3. Cache hygiene (staleness eviction) BEFORE exchange.
      4. Snapshot post-SGD models so exchange order cannot cascade.
      5. Pairwise cache exchange over the current topology, ascending (a, b).
      6. Aggregation: uniform average of own post-SGD model + cache contents.
         This REPLACES Metropolis consensus entirely on this path.
    """
    from main_DFL import train_clients  # local import: avoid an import cycle

    # 1. Local SGD. Their released code (cached_dfl/utils_cnn.py:
    # normal_train) trains with plain cross-entropy and does NOT implement
    # the rho/2 * ||theta - theta_global||^2 proximal term written in
    # Algorithm 1 of the paper. We follow the code, not the paper, here --
    # a deliberate paper-vs-code choice.
    models_dict_post_sgd = train_clients(models_dict, train_loaders, args)

    # 2. Movement.
    if current_round % args.sojourn_rounds == 0:
        MC_Desired_Location, current_location = updated_locations(
            args, data_distribution_grids, current_location,
            MC_Desired_Location, cluster_center_index=cluster_center_index)
    neighbors = find_neighbors(current_location, args)

    # 3. Hygiene before exchange (matches their trainer order).
    for k in range(args.num_clients):
        to_delete = [j for j, entry in cache_CDFL[k].items()
                    if current_round - entry['time'] >= args.Cached_tau_max]
        for j in to_delete:
            del cache_CDFL[k][j]

    # 4. Snapshot -- every exchange below reads this, so exchange order
    # within the round cannot cascade one pair's update into another's.
    models_before = {k: copy.deepcopy(models_dict_post_sgd[k])
                     for k in range(args.num_clients)}

    # 5. Pairwise exchange, ascending (a, b), replicating update_model_cache.
    for a in range(args.num_clients):
        for b in neighbors[a]:
            if b <= a:
                continue

            cache_a = copy.deepcopy(cache_CDFL[a])
            cache_b = copy.deepcopy(cache_CDFL[b])

            cache_CDFL[a][b] = {'model': copy.deepcopy(models_before[b]),
                                'time': current_round}
            cache_CDFL[b][a] = {'model': copy.deepcopy(models_before[a]),
                                'time': current_round}

            for j, entry in cache_a.items():
                if j == b:
                    continue
                held = cache_CDFL[b].get(j)
                if held is None or entry['time'] > held['time']:
                    cache_CDFL[b][j] = copy.deepcopy(entry)
            for j, entry in cache_b.items():
                if j == a:
                    continue
                held = cache_CDFL[a].get(j)
                if held is None or entry['time'] > held['time']:
                    cache_CDFL[a][j] = copy.deepcopy(entry)

            for k in (a, b):
                while len(cache_CDFL[k]) > args.Cached_Cmax:
                    oldest = min(cache_CDFL[k].items(),
                                key=lambda kv: kv[1]['time'])[0]
                    del cache_CDFL[k][oldest]

    # 6. Aggregation replaces Metropolis entirely. Uniform because the LTP
    # gives every client exactly C * K samples per phase, so per-model
    # sample-count weights are constant and drop out of the weighted
    # average -- a plain uniform mean is the sample-weighted mean here.
    models_dict_next = {}
    for k in range(args.num_clients):
        peers = list(cache_CDFL[k].values())
        n = 1 + len(peers)
        avg = {}
        for name, own_val in models_dict_post_sgd[k].items():
            total = own_val.float().clone()
            for entry in peers:
                total = total + entry['model'][name].float()
            avg[name] = (total / float(n)).to(own_val.dtype)
        models_dict_next[k] = avg

    stats = {
        'cache_size': {k: len(cache_CDFL[k]) for k in range(args.num_clients)},
        'cache_age_mean': _cache_age_mean_CDFL(cache_CDFL, current_round),
    }

    return (models_dict_next, cache_CDFL, neighbors, current_location,
            MC_Desired_Location, stats)


# ============================================================================
# Re-Fed (Li et al., CVPR 2024)
# ============================================================================
# Adaptation decisions (serverless setting):
#   * The paper's global model w^{t-1} in the PIM prox term is the client's
#     OWN post-MH-consensus model at the end of the finished phase.
#   * The PIM runs once per task boundary, RF_s full-pool iterations, and is
#     persistent across boundaries (initialized from the client's model at
#     the first boundary).
#   * Eq. 3 uses the SUM of per-sample gradients; we use the MEAN so the PIM
#     step size sits on the same scale as our local SGD lr.
#   * Per-sample gradients are computed in eval mode (no dropout), so
#     scoring is deterministic and consumes no RNG.
#   * Buffer size is storage-matched to the CSD synthetic bank:
#     M_k = IPC * |classes k has drawn in finished phases|. Selection is the
#     paper's global top-M by importance (no class balancing).
#   * Local training is Vanilla's (train_clients -> local_training) on
#     (new-phase data U buffer); consensus is plain Metropolis.

# Per-sample gradients are computed this many samples at a time. Memory only,
# the result does not depend on it.
_REFED_CHUNK = 128
# CIFAR-100 only: ResNet-18-GN has ~11.75M parameters, so one chunk of 128
# per-sample gradients would be ~6 GB on its own. 32 keeps it at ~1.5 GB.
_REFED_CHUNK_CIFAR100 = 32


def init_refed_state(args):
    return {
        'buffer': {k: None for k in range(args.num_clients)},
        'pim': {k: None for k in range(args.num_clients)},
        'seen': {k: set() for k in range(args.num_clients)},
    }


def _pim_update_and_score(net, anchor, X, y, lr, args):
    """RF_s full-pool PIM steps (Eq. 3). At every step, each sample's squared
    gradient norm G^p (Eq. 4) is recorded and accumulated as
    I = sum_p G^p / p (Eq. 5). Returns (importance, updated params)."""
    net.eval()
    params = {n: p.detach().clone() for n, p in net.named_parameters()}
    buffers = {n: b.detach() for n, b in net.named_buffers()}
    q = (1.0 - args.RF_lambda) / (2.0 * args.RF_lambda)

    def sample_loss(p, xi, yi):
        out = functional_call(net, (p, buffers), (xi.unsqueeze(0),))
        return F.cross_entropy(out, yi.unsqueeze(0))

    per_sample_grads = vmap(grad(sample_loss), in_dims=(None, 0, 0))

    chunk = _REFED_CHUNK_CIFAR100 if args.dataset == 'CIFAR100' else _REFED_CHUNK

    n = X.shape[0]
    importance = torch.zeros(n, device=args.device)
    for p_it in range(1, args.RF_s + 1):
        g_sum = {name: torch.zeros_like(v) for name, v in params.items()}
        g_sq = torch.zeros(n, device=args.device)
        for s0 in range(0, n, chunk):
            s1 = min(s0 + chunk, n)
            g = per_sample_grads(params, X[s0:s1], y[s0:s1])
            for name in params:
                g_sq[s0:s1] += g[name].reshape(s1 - s0, -1).pow(2).sum(dim=1)
                g_sum[name] += g[name].sum(dim=0)
            del g
        importance += g_sq / p_it
        for name in params:
            step = g_sum[name] / n + q * (params[name] - anchor[name])
            params[name] = params[name] - lr * step
    return importance, params


def refed_boundary_update(models_dict, refed_state, train_loaders, task_schedule,
                          phase, args):
    """Called at a task boundary BEFORE the new loaders are built, with the
    loaders and `phase` of the phase that just ENDED. Updates every client's
    PIM and buffer.

    Wrapped in fork_rng: building the net here would otherwise consume torch
    RNG and shift the stream relative to Vanilla. No numpy / python RNG is
    used, so the task draws and the mobility trajectory stay paired."""
    t0 = time.time()
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        net = _build_net(args).to(args.device)
        for k in range(args.num_clients):
            refed_state['seen'][k] |= set(int(c) for c in task_schedule[phase][k])
            M_k = args.IPC * len(refed_state['seen'][k])
            if M_k <= 0:
                refed_state['buffer'][k] = None
                continue

            ds = train_loaders[k].dataset
            raw, lab = ds.inputs, ds.labels
            if refed_state['buffer'][k] is not None:
                raw = torch.cat([raw, refed_state['buffer'][k][0]], dim=0)
                lab = torch.cat([lab, refed_state['buffer'][k][1]], dim=0)

            # Same transform path as the loaders (MNIST/EMNIST go through
            # ToPILImage; CIFAR-100 goes through _scale_0_1 + Normalize, so the
            # buffer stays raw [0, 255] and is normalized exactly like real
            # data), applied sample by sample. No DataLoader here:
            # iterating one draws a seed from the torch RNG.
            pool_ds = CustomImageDataset(raw.numpy(), lab.numpy(), ds.transforms)
            X = torch.stack([pool_ds[i][0] for i in range(len(pool_ds))]).to(args.device)
            y = lab.to(args.device)

            if refed_state['pim'][k] is None:
                net.load_state_dict(models_dict[k])
            else:
                net.load_state_dict(refed_state['pim'][k])
            anchor = {name: models_dict[k][name].to(args.device).float()
                      for name, _ in net.named_parameters()}
            lr = args.lr_moving if k in args.moving_clientsIDX else args.lr_static

            importance, new_params = _pim_update_and_score(net, anchor, X, y, lr, args)

            pim_sd = {name: v.detach().cpu().clone() for name, v in net.state_dict().items()}
            for name, v in new_params.items():
                pim_sd[name] = v.detach().cpu().clone()
            refed_state['pim'][k] = pim_sd

            keep = torch.topk(importance, min(M_k, raw.shape[0])).indices.cpu()
            keep = torch.sort(keep).values
            refed_state['buffer'][k] = (raw[keep].clone(), lab[keep].clone())

            n_buf_cls = len(set(lab[keep].tolist()))
            print(f'[ReFed] phase {phase}->{phase + 1} client {k}: M_k={M_k} '
                  f'pool={raw.shape[0]} buffer_classes={n_buf_cls}/'
                  f'{len(refed_state["seen"][k])}')
    print(f'[ReFed] boundary update took {time.time() - t0:.1f}s')


def refed_build_loaders(train_loaders, refed_state, args):
    """Training loaders over (new-phase data U buffer), uniform sampling.
    Clients with no buffer (all of phase 0) reuse the original loader object,
    so phase 0 is exactly Vanilla. The original `train_loaders` are NOT
    modified: main_DFL still uses them for the mobility distribution map and
    the sample counts, which must not see the buffer."""
    loaders = []
    for k in range(args.num_clients):
        if refed_state['buffer'][k] is None:
            loaders.append(train_loaders[k])
            continue
        ds = train_loaders[k].dataset
        buf_x, buf_y = refed_state['buffer'][k]
        union = CustomImageDataset(torch.cat([ds.inputs, buf_x], dim=0).numpy(),
                                   torch.cat([ds.labels, buf_y], dim=0).numpy(),
                                   ds.transforms)
        loaders.append(torch.utils.data.DataLoader(union, batch_size=args.batch_size,
                                                   shuffle=True))
    return loaders


def refed_round(models_dict, train_loaders_RF, neighbors, current_round,
                current_location, MC_Desired_Location, cluster_center_index,
                data_distribution_grids, args):
    """One Re-Fed round. Mirrors main_DFL's vanilla branch line for line; the
    only difference is the loaders (new-phase data U buffer)."""
    from main_DFL import train_clients, consensus_metropolis  # avoid import cycle

    updated_models_dict = train_clients(models_dict, train_loaders_RF, args)
    if current_round % args.sojourn_rounds == 0:
        MC_Desired_Location, current_location = updated_locations(
            args, data_distribution_grids, current_location,
            MC_Desired_Location, cluster_center_index=cluster_center_index)
        neighbors = find_neighbors(current_location, args)
    models_dict_next = consensus_metropolis(updated_models_dict, neighbors, args)
    return models_dict_next, neighbors, current_location, MC_Desired_Location
