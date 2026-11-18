# -*- coding: utf-8 -*-
"""
CSD-RMC and CSD-RMC-Alt (+MBG) implementations for Continual DFL under
Mobility (Direction ii).

Pillar A (class-keyed synthetic bank + augmented local SGD) is shared.
Pillar B: a mobile-relayed multi-peer cache consumed via class-aware uniform
averaging + rho-blend.

Design contract:
  * `models_dict[k]` holds state_dicts throughout.
  * `synth_banks[k]` is a dict class_id -> (syn_inputs_norm, syn_labels).
  * `cache_RMC[k]` is a dict peer_id -> {'model': state_dict, 'classes': list,
    'timestamp': int}.
  * `slot_Alt[k]` is `None` or {'model': state_dict, 'timestamp': int}
    (statics only, CSD-RMC-Alt).
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import Net
from models import NetEMNIST
from models import NetCIFAR100
from client_update import local_training
from mobility_grid_model import updated_locations, find_neighbors
from synthetic_distillation import distill_for_new_classes


# ============================================================================
# State initializers
# ============================================================================

def init_synth_banks(args):
    """synth_banks[k] = {} (empty dict, class_id -> tensor)."""
    if getattr(args, 'syn_aug', 0) == 1:
        # Fresh, fixed-seed generator per MRC run for the synthetic-batch
        # augmentation, so it never touches the global torch RNG stream.
        global _SYN_AUG_GEN
        _SYN_AUG_GEN = torch.Generator().manual_seed(_SYN_AUG_SEED)
    return {k: {} for k in range(args.num_clients)}


# ----------------------------------------------------------------------------
# Synthetic-batch augmentation (CIFAR-100 only, --syn_aug 1)
# ----------------------------------------------------------------------------
_SYN_AUG_SEED = 2026
_SYN_AUG_GEN = None


def _syn_crop_flip(x, pad=4):
    """Random crop (zero padding `pad`) + horizontal flip, drawn independently
    per sample. x is (N, C, H, W) in normalized space, on any device. The
    random draws come from _SYN_AUG_GEN (CPU), never from the global torch
    RNG, so DataLoader shuffling and dropout stay exactly as without it."""
    n, c, h, w = x.shape
    dy = torch.randint(0, 2 * pad + 1, (n,), generator=_SYN_AUG_GEN)
    dx = torch.randint(0, 2 * pad + 1, (n,), generator=_SYN_AUG_GEN)
    flip = torch.rand(n, generator=_SYN_AUG_GEN) < 0.5

    rows = dy[:, None] + torch.arange(h)[None, :]              # (n, h)
    cols = dx[:, None] + torch.arange(w)[None, :]              # (n, w)
    cols = torch.where(flip[:, None], cols.flip(1), cols)
    rows, cols = rows.to(x.device), cols.to(x.device)

    xp = F.pad(x, (pad, pad, pad, pad))
    idx_n = torch.arange(n, device=x.device)[:, None, None, None]
    idx_c = torch.arange(c, device=x.device)[None, :, None, None]
    return xp[idx_n, idx_c, rows[:, None, :, None], cols[:, None, None, :]]


def init_cache_RMC(args):
    """cache_RMC[k] = {} (empty dict, peer_id -> entry)."""
    return {k: {} for k in range(args.num_clients)}


def init_slot_Alt(args):
    """slot_Alt[k] = None or {'model': state_dict, 'timestamp': int}.
    Populated only for static clients."""
    return {k: None for k in range(args.num_clients)}


# ============================================================================
# Shared: augmented training and distillation at boundary
# ============================================================================

# --- lambda_syn ramp state -------------------------------------------------
# Round at which the synthetic banks first became non-empty, i.e. the round the
# ramp starts from. Module-level because it must persist across rounds; reset at
# round 0 so each MRC run ramps independently.
_LAMBDA_RAMP_START = None


def _effective_lambda_syn(synth_banks, current_round, args):
    """Return the lambda_syn to use this round.

    Returns `args.lambda_syn` unchanged unless BOTH `--synth_loss_mode weighted`
    and `--lambda_syn_ramp 1` are set. While the banks are still empty the return
    value is irrelevant (the synthetic term is absent from the loss), so
    `args.lambda_syn` is returned there too.
    """
    global _LAMBDA_RAMP_START

    if current_round is not None and current_round == 0:
        _LAMBDA_RAMP_START = None  # new MRC run

    if (args.synth_loss_mode != 'weighted'
            or getattr(args, 'lambda_syn_ramp', 0) != 1
            or current_round is None):
        return args.lambda_syn

    if not any(len(b) > 0 for b in synth_banks.values()):
        return args.lambda_syn  # no synthetic term in the loss yet

    if _LAMBDA_RAMP_START is None:
        _LAMBDA_RAMP_START = current_round
        print(f"[RAMP] lambda_syn ramp starts at round {current_round}; "
              f"reaches {args.lambda_syn} at round "
              f"{args.lambda_syn_ramp_end_round}")

    span = args.lambda_syn_ramp_end_round - _LAMBDA_RAMP_START
    if span <= 0:
        return args.lambda_syn

    frac = (current_round - _LAMBDA_RAMP_START) / float(span)
    frac = min(1.0, max(0.0, frac))
    return args.lambda_syn * frac


# --- crash diagnostics (active only under --crash_log 1) -------------------
# Module-level because the metrics are produced inside the per-client local step
# and consumed once per round. Nothing here runs when --crash_log is 0.

_CL_LAST = {}          # scratch: metrics from the most recent local SGD step
_CL_ROUND = {}         # client_id -> metrics, accumulated over the current round
_CL_DEPOSITS = {}      # round -> set of static ids that received a deposit
_CL_GMAX_HIST = []     # rolling history of per-round max grad-norm
_CL_BURST_LEFT = 0     # rounds of full-table dump still owed
_CL_TRIPPED = False    # whether the first non-finite has already been reported

_CL_BURST_MULT = 10.0   # burst when round max gnorm exceeds this * running median
_CL_BURST_ROUNDS = 5    # rounds of full-table dump once triggered
_CL_HIST_LEN = 200      # window length for the running median


def _crash_grad_norm(net):
    """Global L2 norm over all parameter gradients. Returns inf/nan verbatim."""
    total = 0.0
    for p in net.parameters():
        if p.grad is None:
            continue
        total += float(p.grad.detach().float().pow(2).sum().item())
    return total ** 0.5


def _crash_weight_norm(net):
    """Global L2 norm over all parameters. Returns inf/nan verbatim."""
    total = 0.0
    for p in net.parameters():
        total += float(p.detach().float().pow(2).sum().item())
    return total ** 0.5


def _crash_stash(L_real, L_syn, gnorm, wnorm, n_syn):
    """Called from inside the local step; holds one client's metrics."""
    global _CL_LAST
    _CL_LAST = {'L_real': L_real, 'L_syn': L_syn, 'gnorm': gnorm,
                'wnorm': wnorm, 'n_syn': n_syn}


def _crash_collect(k):
    """Move the stashed metrics into the round table under client id k.
    No-op if nothing was stashed (e.g. the IPC==0 vanilla-training path)."""
    global _CL_LAST
    if len(_CL_LAST) == 0:
        return
    _CL_ROUND[k] = dict(_CL_LAST)
    _CL_LAST = {}


def _crash_note_deposit(k, current_round):
    """Record that static client k received a Pillar-B deposit this round."""
    _CL_DEPOSITS.setdefault(current_round, set()).add(k)


def _crash_report(current_round, lambda_syn_eff, args):
    """One compact line per round on the worst client, plus a full 20-client
    table whenever the round's max grad-norm spikes, plus a one-shot tripwire
    on the first non-finite value seen anywhere."""
    global _CL_BURST_LEFT, _CL_TRIPPED
    import math

    if current_round is None:
        _CL_ROUND.clear()
        return

    if current_round == 0:
        del _CL_GMAX_HIST[:]
        _CL_DEPOSITS.clear()
        _CL_BURST_LEFT = 0
        _CL_TRIPPED = False

    if len(_CL_ROUND) == 0:
        return

    dep_prev = _CL_DEPOSITS.get(current_round - 1, set())

    def _bad(v):
        return not math.isfinite(v)

    # --- tripwire: first non-finite anywhere, then never again ---
    if not _CL_TRIPPED:
        for k in sorted(_CL_ROUND):
            rec = _CL_ROUND[k]
            if (_bad(rec['L_real']) or _bad(rec['gnorm']) or _bad(rec['wnorm'])
                    or (rec['n_syn'] > 0 and _bad(rec['L_syn']))):
                _CL_TRIPPED = True
                print(f"[CL-TRIP] FIRST NON-FINITE  round:{current_round}  "
                      f"client:{k}  L_real:{rec['L_real']}  "
                      f"L_syn:{rec['L_syn']}  gnorm:{rec['gnorm']}  "
                      f"wnorm:{rec['wnorm']}  n_syn:{rec['n_syn']}  "
                      f"dep_prev:{int(k in dep_prev)}")
                break

    # --- per-round one-liner on the argmax-grad-norm client ---
    def _rank(k):
        g = _CL_ROUND[k]['gnorm']
        return float('inf') if math.isnan(g) else g

    k_max = max(_CL_ROUND, key=_rank)
    rec = _CL_ROUND[k_max]
    gvals = [_CL_ROUND[k]['gnorm'] for k in _CL_ROUND]
    finite = [g for g in gvals if math.isfinite(g)]
    gmax = max(finite) if len(finite) > 0 else float('inf')
    gmean = (sum(finite) / len(finite)) if len(finite) > 0 else float('nan')
    tag = 'M' if k_max in args.moving_clientsIDX else 'S'
    print(f"[CL] r:{current_round} lam:{lambda_syn_eff:.4f} | "
          f"gmax:{rec['gnorm']:.4e}@c{k_max}[{tag}] gmean:{gmean:.4e} | "
          f"L_real:{rec['L_real']:.4e} L_syn:{rec['L_syn']:.4e} "
          f"wnorm:{rec['wnorm']:.4e} n_syn:{rec['n_syn']} "
          f"dep_prev:{int(k_max in dep_prev)}")

    # --- burst mode: full table on a spike, and for the next few rounds ---
    _CL_GMAX_HIST.append(gmax)
    if len(_CL_GMAX_HIST) > _CL_HIST_LEN:
        _CL_GMAX_HIST.pop(0)
    hist = sorted(g for g in _CL_GMAX_HIST if math.isfinite(g))
    med = hist[len(hist) // 2] if len(hist) >= 20 else None

    trigger = False
    if med is not None and med > 0:
        if (not math.isfinite(gmax)) or gmax > _CL_BURST_MULT * med:
            trigger = True
    if trigger:
        _CL_BURST_LEFT = _CL_BURST_ROUNDS

    if _CL_BURST_LEFT > 0:
        med_str = f"{med:.4e}" if med is not None else "n/a"
        print(f"[CL-BURST] round:{current_round}  running_median_gmax:{med_str}  "
              f"trigger:{trigger}")
        for k in sorted(_CL_ROUND):
            r2 = _CL_ROUND[k]
            t2 = 'M' if k in args.moving_clientsIDX else 'S'
            print(f"[CL-BURST]   c{k:>2}[{t2}] L_real:{r2['L_real']:.4e} "
                  f"L_syn:{r2['L_syn']:.4e} gnorm:{r2['gnorm']:.4e} "
                  f"wnorm:{r2['wnorm']:.4e} n_syn:{r2['n_syn']} "
                  f"dep_prev:{int(k in dep_prev)}")
        _CL_BURST_LEFT -= 1

    _CL_ROUND.clear()
    for old in [x for x in list(_CL_DEPOSITS.keys()) if x < current_round - 2]:
        del _CL_DEPOSITS[old]


# --- explosive-gradient fix (active only under --explosive_gradient_fix 1) --
# Clip accounting is per-round: each client's local step records whether the
# clip bound actually bound, and _train_clients_CSD prints one summary line
# per round. Nothing here runs when the flag is 0.

_EG_CLIP_EVENTS = []   # pre-clip norms for clients that were clipped this round
_EG_ALL_NORMS = []     # pre-clip norms for every client this round


def _eg_note_clip(pre_clip_norm, args):
    """Record one client's pre-clip gradient norm and whether it was clipped."""
    _EG_ALL_NORMS.append(pre_clip_norm)
    if pre_clip_norm > args.grad_clip_norm:
        _EG_CLIP_EVENTS.append(pre_clip_norm)


def _eg_report(current_round, args):
    """One line per round: how many clients were clipped, and the largest
    pre-clip norm seen. Silent on rounds where nothing was clipped."""
    import math
    if len(_EG_ALL_NORMS) == 0:
        return
    finite = [g for g in _EG_ALL_NORMS if math.isfinite(g)]
    gmax = max(finite) if len(finite) > 0 else float('inf')
    n_clipped = len(_EG_CLIP_EVENTS)
    if n_clipped > 0:
        rnd = -1 if current_round is None else current_round
        print(f"[EG] round:{rnd}  clipped:{n_clipped}/{len(_EG_ALL_NORMS)}  "
              f"pre_clip_max:{gmax:.4e}  ceiling:{args.grad_clip_norm:g}")
    del _EG_ALL_NORMS[:]
    del _EG_CLIP_EVENTS[:]


def _augmented_local_training(train_loader, syn_bank_k, models_dic, args,
                              lambda_syn_eff=None):
    """Local SGD on real (from train_loader) concatenated with synth (from
    syn_bank_k). Returns the trained Module in eval mode."""
    if args.dataset == 'CIFAR100':
        # CIFAR100 only: build NetCIFAR100 alone, exactly as
        # client_update.local_training does. The throwaway Net() below consumed
        # torch RNG on every call, shifting DataLoader shuffle and dropout
        # relative to the vanilla path. MNIST/EMNIST keep the original
        # construction so their RNG streams stay as run.
        net = copy.deepcopy(NetCIFAR100(num_classes=args.num_classes))
    else:
        net = copy.deepcopy(Net())
        if args.dataset == 'EMNIST':
            net = copy.deepcopy(NetEMNIST(num_classes=args.num_classes))
    net.load_state_dict(models_dic)
    net.to(args.device)
    optimizer = torch.optim.SGD(net.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()
    criterion_ps = nn.CrossEntropyLoss(reduction='none')

    net.train()
    _steps_done = 0
    for data, target in train_loader:
        if args.dataset in ('EMNIST', 'CIFAR100') and _steps_done >= args.local_steps:
            break
        _steps_done += 1
        data, target = data.to(args.device), target.to(args.device)
        n_real = data.shape[0]

        if len(syn_bank_k) > 0:
            syn_inputs_list, syn_labels_list = [], []
            for c, (syn_x, syn_y) in syn_bank_k.items():
                syn_inputs_list.append(syn_x)
                syn_labels_list.append(syn_y)
            syn_data = torch.cat(syn_inputs_list, dim=0).to(args.device)
            syn_target = torch.cat(syn_labels_list, dim=0).to(args.device)
            # syn stored with channel dim; assert matches real
            if syn_data.ndim == 3:
                syn_data = syn_data.unsqueeze(1)
            if args.dataset == 'CIFAR100' and getattr(args, 'syn_aug', 0) == 1:
                # Fresh crop+flip of the whole bank at every local step.
                # Real batches are left untouched, as in Vanilla.
                syn_data = _syn_crop_flip(syn_data)
            data = torch.cat([data, syn_data], dim=0)
            target = torch.cat([target, syn_target], dim=0)

        if args.dataset == 'CIFAR100':
            # The full synthetic bank is concatenated onto every mini-batch
            # (up to ~1,100 images by the last phase), which exceeds 8 GB
            # VRAM in one forward/backward. Split into chunks (real part
            # first, then synthetic) and accumulate gradients over chunks
            # before a single clip + optimizer.step(). This reproduces the
            # exact full-batch gradient because GroupNorm has no
            # cross-sample dependence (unlike BatchNorm), so per-chunk
            # forward/backward is exactly separable.
            n_total = data.shape[0]
            has_syn = n_total > n_real
            n_syn = n_total - n_real
            egfix = getattr(args, 'explosive_gradient_fix', 0) == 1
            _lam = (args.lambda_syn if lambda_syn_eff is None else lambda_syn_eff)

            optimizer.zero_grad()
            _real_ce_sum = 0.0
            _syn_ce_sum = 0.0
            for _cs in range(0, n_total, args.chunk_size):
                _ce = min(_cs + args.chunk_size, n_total)
                chunk_data = data[_cs:_ce]
                chunk_target = target[_cs:_ce]
                chunk_y_hat = net(chunk_data)
                chunk_ce = criterion_ps(chunk_y_hat, chunk_target)

                n_real_in_chunk = max(0, min(n_real, _ce) - _cs)
                n_syn_in_chunk = (_ce - _cs) - n_real_in_chunk

                if args.synth_loss_mode == 'weighted':
                    chunk_loss = None
                    if n_real_in_chunk > 0:
                        real_part = chunk_ce[:n_real_in_chunk]
                        if egfix and has_syn:
                            term = (1.0 / (1.0 + _lam)) * real_part.sum() / n_real
                        else:
                            term = real_part.sum() / n_real
                        chunk_loss = term
                    if n_syn_in_chunk > 0:
                        syn_part = chunk_ce[n_real_in_chunk:]
                        if egfix:
                            term = (_lam / (1.0 + _lam)) * syn_part.sum() / n_syn
                        else:
                            term = _lam * syn_part.sum() / n_syn
                        chunk_loss = term if chunk_loss is None else chunk_loss + term
                else:
                    chunk_loss = chunk_ce.sum() / n_total

                chunk_loss.backward()

                if n_real_in_chunk > 0:
                    _real_ce_sum += float(chunk_ce[:n_real_in_chunk].detach().sum().item())
                if n_syn_in_chunk > 0:
                    _syn_ce_sum += float(chunk_ce[n_real_in_chunk:].detach().sum().item())

            if getattr(args, 'crash_log', 0) == 1:
                _cl_n_syn = n_syn
                if args.synth_loss_mode == 'weighted':
                    _cl_L_real = _real_ce_sum / n_real
                    _cl_L_syn = (_syn_ce_sum / n_syn) if n_syn > 0 else float('nan')
                else:
                    _cl_L_real = (_real_ce_sum + _syn_ce_sum) / n_total
                    _cl_L_syn = float('nan')
                _cl_gnorm = _crash_grad_norm(net)
            if egfix:
                _eg_pre = torch.nn.utils.clip_grad_norm_(
                    net.parameters(), args.grad_clip_norm)
                _eg_note_clip(float(_eg_pre), args)
            optimizer.step()
            if getattr(args, 'crash_log', 0) == 1:
                _crash_stash(_cl_L_real, _cl_L_syn, _cl_gnorm,
                             _crash_weight_norm(net), _cl_n_syn)
        else:
            optimizer.zero_grad()
            y_hat = net(data)
            if args.synth_loss_mode == 'weighted':
                per_sample = criterion_ps(y_hat, target)
                loss = per_sample[:n_real].mean()
                if per_sample.shape[0] > n_real:
                    _lam = (args.lambda_syn if lambda_syn_eff is None
                            else lambda_syn_eff)
                    loss = loss + _lam * per_sample[n_real:].mean()
            else:
                loss = criterion(y_hat, target)
            if getattr(args, 'explosive_gradient_fix', 0) == 1:
                if (args.synth_loss_mode == 'weighted'
                        and per_sample.shape[0] > n_real):
                    _lam_cvx = (args.lambda_syn if lambda_syn_eff is None
                                else lambda_syn_eff)
                    loss = ((1.0 / (1.0 + _lam_cvx)) * per_sample[:n_real].mean()
                            + (_lam_cvx / (1.0 + _lam_cvx))
                            * per_sample[n_real:].mean())
            if getattr(args, 'crash_log', 0) == 1:
                _cl_n_syn = int(target.shape[0] - n_real)
                if args.synth_loss_mode == 'weighted':
                    _cl_L_real = float(per_sample[:n_real].detach().mean().item())
                    _cl_L_syn = (float(per_sample[n_real:].detach().mean().item())
                                 if _cl_n_syn > 0 else float('nan'))
                else:
                    _cl_L_real = float(loss.detach().item())
                    _cl_L_syn = float('nan')
            loss.backward()
            if getattr(args, 'crash_log', 0) == 1:
                _cl_gnorm = _crash_grad_norm(net)
            if getattr(args, 'explosive_gradient_fix', 0) == 1:
                _eg_pre = torch.nn.utils.clip_grad_norm_(
                    net.parameters(), args.grad_clip_norm)
                _eg_note_clip(float(_eg_pre), args)
            optimizer.step()
            if getattr(args, 'crash_log', 0) == 1:
                _crash_stash(_cl_L_real, _cl_L_syn, _cl_gnorm,
                             _crash_weight_norm(net), _cl_n_syn)

    net.eval()
    return net


def _train_clients_CSD(models_dict, train_loaders, synth_banks, args,
                       current_round=None):
    """Run augmented local SGD on all clients. Returns updated state_dict
    dict.

    `current_round` is optional and used only by the lambda_syn ramp; when it is
    None (or the ramp is off) the effective lambda is args.lambda_syn, i.e. the
    original behaviour.
    """
    lambda_syn_eff = _effective_lambda_syn(synth_banks, current_round, args)
    updated = {}
    for k in range(args.num_clients):
        # mobile clients receive their own lr override, matching vanilla convention.
        args.lr = (args.lr_moving if k in args.moving_clientsIDX
                   else args.lr_static)
        if args.IPC == 0:
            net = local_training(train_loaders[k], models_dict[k], args)
        else:
            net = _augmented_local_training(train_loaders[k], synth_banks[k],
                                            models_dict[k], args,
                                            lambda_syn_eff=lambda_syn_eff)
        updated[k] = {name: p.detach().cpu().clone()
                      for name, p in net.state_dict().items()}
        if getattr(args, 'crash_log', 0) == 1:
            _crash_collect(k)
    if getattr(args, 'crash_log', 0) == 1:
        _crash_report(current_round, lambda_syn_eff, args)
    if getattr(args, 'explosive_gradient_fix', 0) == 1:
        _eg_report(current_round, args)
    return updated


def distill_at_boundary(train_loaders, synth_banks, task_schedule, phase, args):
    """At the last round of a phase, distill new classes for every client
    (both static and mobile — Pillar A applies to all)."""
    if args.IPC == 0:
        return  # Pillar A disabled; synth_banks stay empty for the whole run.
    for k in range(args.num_clients):
        ds = train_loaders[k].dataset
        synth_banks[k] = distill_for_new_classes(ds, synth_banks[k], args, client_id=k)


# ============================================================================
# CSD-RMC — Pillar B
# ============================================================================

def _cache_hygiene_RMC(cache_RMC, current_round, args):
    """Evict stale entries; drop oldest surviving if over capacity."""
    for k in range(args.num_clients):
        # 1. Evict stale.
        to_delete = [peer for peer, entry in cache_RMC[k].items()
                     if current_round - entry['timestamp'] > args.tau_max_RMC]
        for peer in to_delete:
            del cache_RMC[k][peer]
        # 2. Enforce Cmax_RMC.
        if len(cache_RMC[k]) > args.Cmax_RMC:
            sorted_peers = sorted(cache_RMC[k].items(),
                                  key=lambda kv: kv[1]['timestamp'])
            n_evict = len(cache_RMC[k]) - args.Cmax_RMC
            for peer, _ in sorted_peers[:n_evict]:
                del cache_RMC[k][peer]


def _refresh_cache_RMC(cache_RMC, models_dict_post_sgd, neighbors,
                       task_schedule, phase, current_round, args):
    """Mobile ingest + mobile deposit + hygiene.

    Ingest: for each mobile m and each j in N_m, add {model=models_dict[j],
    classes=task_schedule[phase][j], timestamp=current_round} to Cache_m keyed by j.
    Deposit: for each mobile m and each static j in N_m, copy every entry in
    Cache_m into Cache_j (overwriting by peer_id).
    """
    # 1. Ingest.
    for m in args.moving_clientsIDX:
        for j in neighbors[m]:
            cache_RMC[m][j] = {
                'model': copy.deepcopy(models_dict_post_sgd[j]),
                'classes': list(task_schedule[phase][j]),
                'timestamp': current_round,
            }
    # 2. Deposit.
    for m in args.moving_clientsIDX:
        for j in neighbors[m]:
            if j in args.static_clientsIDX:
                for peer_id, entry in cache_RMC[m].items():
                    cache_RMC[j][peer_id] = {
                        'model': copy.deepcopy(entry['model']),
                        'classes': list(entry['classes']),
                        'timestamp': entry['timestamp'],
                    }
    # 3. Hygiene.
    _cache_hygiene_RMC(cache_RMC, current_round, args)


def _rho_effective_RMC(current_round, args):
    """Two mutually exclusive modes:
      * 'fixed'    : rho = 0 for tau < cache_start_round_RMC;
                     rho = rho_RMC for tau >= cache_start_round_RMC.
      * 'scheduled': rho linearly ramps from 0 at round 0 to rho_RMC at
                     warmup_end_round_RMC; rho = rho_RMC afterwards.
                     cache_start_round_RMC is IGNORED.
    """
    if args.rho_mode_RMC == 'fixed':
        if current_round < args.cache_start_round_RMC:
            return 0.0
        return args.rho_RMC
    elif args.rho_mode_RMC == 'scheduled':
        if args.warmup_end_round_RMC <= 0:
            return args.rho_RMC
        progress = min(1.0, current_round / float(args.warmup_end_round_RMC))
        return args.rho_RMC * progress
    else:
        raise ValueError(f"Unknown rho_mode_RMC: {args.rho_mode_RMC}")


def _cache_aggregate_RMC(models_dict_post_mh, cache_RMC, task_schedule,
                         phase, current_round, args):
    """Class-aware gating + uniform average + rho-blend, per client."""
    rho_eff = _rho_effective_RMC(current_round, args)
    if rho_eff <= 0.0:
        return models_dict_post_mh

    updated = {}
    for k in range(args.num_clients):
        current_classes = set(task_schedule[phase][k])
        informative_peers = [peer for peer, entry in cache_RMC[k].items()
                             if len(set(entry['classes']) - current_classes) > 0]
        if len(informative_peers) == 0:
            updated[k] = models_dict_post_mh[k]
            continue

        # Uniform average over informative peers.
        n = len(informative_peers)
        avg_state = {}
        for name in models_dict_post_mh[k].keys():
            avg_state[name] = sum(cache_RMC[k][p]['model'][name].float()
                                  for p in informative_peers) / float(n)

        blended = {}
        for name in models_dict_post_mh[k].keys():
            blended[name] = (rho_eff * avg_state[name]
                             + (1.0 - rho_eff) * models_dict_post_mh[k][name].float())
            # cast back to original dtype
            blended[name] = blended[name].to(models_dict_post_mh[k][name].dtype)
        updated[k] = blended
    return updated


def csd_rmc_round(models_dict, cache_RMC, synth_banks,
                  train_loaders, task_schedule, phase, current_round,
                  current_location, MC_Desired_Location,
                  cluster_center_index, data_distribution_grids, args):
    """One CSD-RMC round.

    Order:
      1. Local SGD (augmented) -> post-SGD state.
      2. Mobile movement + neighbor recomputation.
      3. Cache refresh (mobile ingest + deposit + hygiene) using post-SGD.
      4. MH consensus on post-SGD -> post-MH state.
      5. Cache aggregation + rho-blend -> next state.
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
    _refresh_cache_RMC(cache_RMC, models_dict_post_sgd, neighbors,
                       task_schedule, phase, current_round, args)
    # 4.
    models_dict_post_mh = consensus_metropolis(models_dict_post_sgd,
                                               neighbors, args)
    # 5.
    models_dict_next = _cache_aggregate_RMC(models_dict_post_mh, cache_RMC,
                                            task_schedule, phase,
                                            current_round, args)
    return models_dict_next, cache_RMC


# ============================================================================
# CSD-RMC-Alt — Pillar B (mobile-side averaging, single static slot)
# ============================================================================

def _refresh_cache_RMC_Alt(cache_RMC, slot_Alt, models_dict_post_sgd,
                           neighbors, task_schedule, phase, current_round,
                           args):
    """Mobile ingest (as in RMC) + mobile-side gated-average deposit into
    static single slots + hygiene.

    Ingest: for each mobile m and each j in N_m, add {model, classes,
    timestamp} to Cache_m keyed by j (identical to CSD-RMC).
    Deposit: for each mobile m and each static j in N_m, gate Cache_m
    against j's current classes, uniformly average the survivors, and
    overwrite slot_Alt[j] unconditionally with timestamp=current_round.
    If nothing survives gating, leave slot_Alt[j] untouched.
    Hygiene: RMC hygiene on mobile caches only; staleness expiry on slots.
    """
    # 1. Ingest (mobiles only hold caches in Alt).
    for m in args.moving_clientsIDX:
        for j in neighbors[m]:
            cache_RMC[m][j] = {
                'model': copy.deepcopy(models_dict_post_sgd[j]),
                'classes': list(task_schedule[phase][j]),
                'timestamp': current_round,
            }
    # 2. Mobile-side gated average + deposit.
    for m in args.moving_clientsIDX:
        for j in neighbors[m]:
            if j not in args.static_clientsIDX:
                continue
            j_classes = set(task_schedule[phase][j])
            informative_peers = [
                peer for peer, entry in cache_RMC[m].items()
                if len(set(entry['classes']) - j_classes) > 0
            ]
            if len(informative_peers) == 0:
                continue
            n = len(informative_peers)
            theta_avg = {}
            for name in models_dict_post_sgd[j].keys():
                theta_avg[name] = sum(
                    cache_RMC[m][p]['model'][name].float()
                    for p in informative_peers) / float(n)
            slot_Alt[j] = {
                'model': theta_avg,
                'timestamp': current_round,
            }
    # 3. Hygiene: mobile caches (stale + capacity), then slot staleness.
    for m in args.moving_clientsIDX:
        to_delete = [peer for peer, entry in cache_RMC[m].items()
                     if current_round - entry['timestamp'] > args.tau_max_RMC]
        for peer in to_delete:
            del cache_RMC[m][peer]
        if len(cache_RMC[m]) > args.Cmax_RMC:
            sorted_peers = sorted(cache_RMC[m].items(),
                                  key=lambda kv: kv[1]['timestamp'])
            n_evict = len(cache_RMC[m]) - args.Cmax_RMC
            for peer, _ in sorted_peers[:n_evict]:
                del cache_RMC[m][peer]
    for j in args.static_clientsIDX:
        if (slot_Alt[j] is not None and
                current_round - slot_Alt[j]['timestamp'] > args.tau_max_RMC):
            slot_Alt[j] = None


def _cache_aggregate_RMC_Alt(models_dict_post_mh, cache_RMC, slot_Alt,
                             task_schedule, phase, current_round, args):
    """Mobiles: RMC-style class-aware gating + uniform average + rho-blend
    from their own cache. Statics: rho-blend with the single slot model."""
    rho_eff = _rho_effective_RMC(current_round, args)
    if rho_eff <= 0.0:
        return models_dict_post_mh

    updated = {}
    for k in range(args.num_clients):
        if k in args.moving_clientsIDX:
            current_classes = set(task_schedule[phase][k])
            informative_peers = [
                peer for peer, entry in cache_RMC[k].items()
                if len(set(entry['classes']) - current_classes) > 0
            ]
            if len(informative_peers) == 0:
                updated[k] = models_dict_post_mh[k]
                continue
            n = len(informative_peers)
            avg_state = {}
            for name in models_dict_post_mh[k].keys():
                avg_state[name] = sum(
                    cache_RMC[k][p]['model'][name].float()
                    for p in informative_peers) / float(n)
        else:
            if slot_Alt[k] is None:
                updated[k] = models_dict_post_mh[k]
                continue
            avg_state = {name: slot_Alt[k]['model'][name].float()
                         for name in models_dict_post_mh[k].keys()}

        blended = {}
        for name in models_dict_post_mh[k].keys():
            blended[name] = (rho_eff * avg_state[name]
                             + (1.0 - rho_eff)
                             * models_dict_post_mh[k][name].float())
            blended[name] = blended[name].to(
                models_dict_post_mh[k][name].dtype)
        updated[k] = blended
    return updated


def csd_rmc_alt_round(models_dict, cache_RMC, slot_Alt, synth_banks,
                      train_loaders, task_schedule, phase, current_round,
                      current_location, MC_Desired_Location,
                      cluster_center_index, data_distribution_grids, args):
    """One CSD-RMC-Alt round. Same ordering as csd_rmc_round; only the
    cache refresh and blend steps differ."""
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
    _refresh_cache_RMC_Alt(cache_RMC, slot_Alt, models_dict_post_sgd,
                           neighbors, task_schedule, phase, current_round,
                           args)
    # 4.
    models_dict_post_mh = consensus_metropolis(models_dict_post_sgd,
                                               neighbors, args)
    # 5.
    models_dict_next = _cache_aggregate_RMC_Alt(models_dict_post_mh,
                                                cache_RMC, slot_Alt,
                                                task_schedule, phase,
                                                current_round, args)
    return models_dict_next, cache_RMC, slot_Alt


# ============================================================================
# CSD-RMC-Alt + MBG — Pillar B with maturity (ingest) / benefit (deposit) gates
#
# Rides on CSD-RMC-Alt: identical Pillar A, identical class-complement
# selection, identical hygiene, identical consumption. The ONLY differences
# are (i) an admission test before a donor enters a mobile's cache and
# (ii) a veto on the averaged model before it is written to a static slot.
# Nothing in the CSD-RMC-Alt path above is modified or called differently.
# ============================================================================

def build_probe_bank_MBG(x_train, y_train, label_idx, args):
    """Build the MBG probe bank by reusing `csd_gd.build_probe_bank` verbatim.

    That function reads `args.GD_probe_ipc` directly, so the value is shadowed
    with `args.probe_ipc_RMC` for the duration of the call and restored
    afterwards. This keeps `csd_gd.py` completely untouched while letting MBG
    size its bank with its own flag.
    """
    from csd_gd import build_probe_bank
    _saved = args.GD_probe_ipc
    args.GD_probe_ipc = args.probe_ipc_RMC
    try:
        probe_X, probe_y = build_probe_bank(x_train, y_train, label_idx, args)
    finally:
        args.GD_probe_ipc = _saved
    return probe_X, probe_y


def _mature_MBG(u, args):
    """Maturity test on a competence vector u.

    Returns (passed, |M|) where M = {c : u[c] > comp_tau_RMC}.
    Callers must not reach this when comp_kappa_RMC < 0 (gate off).
    """
    M_size = sum(1 for c in range(args.num_classes) if u[c] > args.comp_tau_RMC)
    return (M_size > args.comp_kappa_RMC * args.num_classes), M_size


def _benefit_MBG(u_avg, u_k, args):
    """B = (1/|C|) * sum_{c in M_avg} max(0, u_avg[c] - u_k[c]),
    with M_avg = {c : u_avg[c] > comp_tau_RMC}. Normalized by |C| so the score
    rewards breadth and ports across datasets (same form as CSD-GD)."""
    total = 0.0
    for c in range(args.num_classes):
        if u_avg[c] > args.comp_tau_RMC:
            total += max(0.0, u_avg[c] - u_k[c])
    return total / float(args.num_classes)


def _refresh_cache_RMC_Alt_MBG(cache_RMC, slot_Alt, models_dict_post_sgd,
                               neighbors, task_schedule, phase, probe_X,
                               probe_y, current_round, args):
    """Gated counterpart of `_refresh_cache_RMC_Alt` (which is left untouched).

    Ingest: as in Alt, but a neighbour is written into the mobile's cache only
    if its post-SGD model clears the maturity bar. Note the ingest probe runs
    EVERY round for EVERY current neighbour, not once per peer: ungated Alt
    re-writes (and so re-timestamps) a neighbour's entry every round, and that
    refresh semantics must be preserved or persistently-adjacent peers would
    start expiring under tau_max_RMC. A cached entry is always a frozen
    snapshot that was mature at its own ingest time.

    Deposit: as in Alt (declared class-complement selection + uniform average),
    with a benefit veto on the averaged model. A vetoed deposit performs NO
    write; slot_Alt[j] retains whatever it held.

    Hygiene: identical to Alt.

    Mutates `cache_RMC` and `slot_Alt` in place. Returns a stats dict.
    """
    from csd_gd import probe_competence

    gate_in = (args.comp_kappa_RMC >= 0.0)
    gate_out = (args.comp_beta_RMC >= 0.0)

    stats = {
        'n_candidates': {}, 'n_admitted': {}, 'cache_size': {},
        'M_donor': [],
        'n_static_neighbors': {}, 'n_complement_nonempty': {}, 'n_deposits': {},
        'B_mean': float('nan'), 'B_max': float('nan'),
    }
    B_values = []

    # ---- 1. Ingest (mobiles only), maturity-gated. ----
    for m in args.moving_clientsIDX:
        n_cand = 0
        n_adm = 0
        for j in neighbors[m]:
            n_cand += 1
            if gate_in:
                u_j = probe_competence(models_dict_post_sgd[j], probe_X,
                                       probe_y, args)
                passed, M_size = _mature_MBG(u_j, args)
                stats['M_donor'].append(M_size)
                if not passed:
                    continue
            cache_RMC[m][j] = {
                'model': copy.deepcopy(models_dict_post_sgd[j]),
                'classes': list(task_schedule[phase][j]),
                'timestamp': current_round,
            }
            n_adm += 1
        stats['n_candidates'][m] = n_cand
        stats['n_admitted'][m] = n_adm

    # ---- 2. Mobile-side gated average + benefit-gated deposit. ----
    for m in args.moving_clientsIDX:
        n_stat = 0
        n_comp = 0
        n_dep = 0
        for j in neighbors[m]:
            if j not in args.static_clientsIDX:
                continue
            n_stat += 1
            j_classes = set(task_schedule[phase][j])
            informative_peers = [
                peer for peer, entry in cache_RMC[m].items()
                if len(set(entry['classes']) - j_classes) > 0
            ]
            if len(informative_peers) == 0:
                continue
            n_comp += 1
            n = len(informative_peers)
            theta_avg = {}
            for name in models_dict_post_sgd[j].keys():
                theta_avg[name] = sum(
                    cache_RMC[m][p]['model'][name].float()
                    for p in informative_peers) / float(n)
            if gate_out:
                u_avg = probe_competence(theta_avg, probe_X, probe_y, args)
                u_k = probe_competence(models_dict_post_sgd[j], probe_X,
                                       probe_y, args)
                B = _benefit_MBG(u_avg, u_k, args)
                B_values.append(B)
                if B <= args.comp_beta_RMC:
                    continue  # vetoed: no write, slot left untouched
            slot_Alt[j] = {
                'model': theta_avg,
                'timestamp': current_round,
            }
            n_dep += 1
        stats['n_static_neighbors'][m] = n_stat
        stats['n_complement_nonempty'][m] = n_comp
        stats['n_deposits'][m] = n_dep

    # ---- 3. Hygiene: mobile caches (stale + capacity), then slot staleness. ----
    for m in args.moving_clientsIDX:
        to_delete = [peer for peer, entry in cache_RMC[m].items()
                     if current_round - entry['timestamp'] > args.tau_max_RMC]
        for peer in to_delete:
            del cache_RMC[m][peer]
        if len(cache_RMC[m]) > args.Cmax_RMC:
            sorted_peers = sorted(cache_RMC[m].items(),
                                  key=lambda kv: kv[1]['timestamp'])
            n_evict = len(cache_RMC[m]) - args.Cmax_RMC
            for peer, _ in sorted_peers[:n_evict]:
                del cache_RMC[m][peer]
        stats['cache_size'][m] = len(cache_RMC[m])
    for j in args.static_clientsIDX:
        if (slot_Alt[j] is not None and
                current_round - slot_Alt[j]['timestamp'] > args.tau_max_RMC):
            slot_Alt[j] = None

    if len(B_values) > 0:
        stats['B_mean'] = float(sum(B_values) / len(B_values))
        stats['B_max'] = float(max(B_values))

    return stats


def csd_rmc_alt_mbg_round(models_dict, cache_RMC, slot_Alt, synth_banks,
                          probe_X, probe_y, train_loaders, task_schedule,
                          phase, current_round, current_location,
                          MC_Desired_Location, cluster_center_index,
                          data_distribution_grids, args):
    """One CSD-RMC-Alt + MBG round.

    Step-for-step identical to `csd_rmc_alt_round` except that step 3 calls the
    gated refresh. Step 5 reuses `_cache_aggregate_RMC_Alt` unchanged: gating
    alters what is in the cache and in the slot, never how they are consumed.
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
    mbg_stats = _refresh_cache_RMC_Alt_MBG(
        cache_RMC, slot_Alt, models_dict_post_sgd, neighbors, task_schedule,
        phase, probe_X, probe_y, current_round, args)
    # 4.
    models_dict_post_mh = consensus_metropolis(models_dict_post_sgd,
                                               neighbors, args)
    # 5.
    models_dict_next = _cache_aggregate_RMC_Alt(models_dict_post_mh,
                                                cache_RMC, slot_Alt,
                                                task_schedule, phase,
                                                current_round, args)
    return models_dict_next, cache_RMC, slot_Alt, mbg_stats
