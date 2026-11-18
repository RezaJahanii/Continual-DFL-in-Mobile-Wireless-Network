# -*- coding: utf-8 -*-
"""
Distribution Matching (Zhao & Bilen, WACV 2023) — Direction (ii) version.
Used by the CSD-RMC family at each LTP task boundary to append
per-class synthetic samples to each client's class-keyed synthetic bank
D_k^{(syn)}, for classes newly seen in the just-finished phase.

Only the classes NOT already in the bank are distilled (per method spec).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

# EMNIST statistics. Single source of truth for EMNIST normalization; imported
# by utils.py and csd_gd.py so that real batches, synthetic-bank entries, and
# probe-bank samples all land in the same normalized space. Three independent
# hardcoded copies of the MNIST constants already exist in this codebase; do
# not add a fourth for EMNIST.
EMNIST_MEAN = 0.1736
EMNIST_STD = 0.3317

# CIFAR-100 per-channel statistics (standard values used across the CIFAR-100
# literature).
CIFAR100_MEAN = (0.5071, 0.4865, 0.4409)
CIFAR100_STD = (0.2673, 0.2564, 0.2762)


class ConvNetFeatureExtractor(nn.Module):
    """Random-weight ConvNet used as feature extractor in DM.
    Re-initialized fresh each DM outer iteration."""

    def __init__(self, channel: int, im_size: tuple,
                 net_width: int = 128, net_depth: int = 3):
        super().__init__()
        layers = []
        in_ch = channel
        for _ in range(net_depth):
            layers += [
                nn.Conv2d(in_ch, net_width, kernel_size=3, padding=1),
                nn.InstanceNorm2d(net_width, affine=False),
                nn.ReLU(inplace=True),
                nn.AvgPool2d(kernel_size=2, stride=2),
            ]
            in_ch = net_width
        self.features = nn.Sequential(*layers)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        out = self.features(x)
        return out.view(out.size(0), -1)


def _siamese_augment(real_batch, syn_batch, pad=4):
    """CIFAR-100 DM only. Random crop (zero padding `pad`) + random horizontal
    flip, with ONE parameter draw applied identically to the real and the
    synthetic batch (the Siamese property of Zhao & Bilen). Pure torch ops;
    differentiable w.r.t. syn_batch."""
    H, W = real_batch.shape[2], real_batch.shape[3]
    dy, dx = torch.randint(0, 2 * pad + 1, (2,)).tolist()
    flip = bool(torch.randint(0, 2, (1,)).item())
    out = []
    for x in (real_batch, syn_batch):
        x = F.pad(x, (pad, pad, pad, pad))[:, :, dy:dy + H, dx:dx + W]
        if flip:
            x = torch.flip(x, dims=[3])
        out.append(x)
    return out[0], out[1]


def distribution_matching_synthesize(real_inputs, real_labels,
                                     classes_to_distill, ipc, args, stats=None):
    """DM synthesis restricted to `classes_to_distill`.

    real_inputs: raw tensor (uint8-float32 in [0, 255]) shape (N, H, W) or (N, C, H, W).
    real_labels: long tensor (N,).
    classes_to_distill: list of ints — only these classes are synthesized.
    ipc: int — samples per class to produce.
    stats: optional dict, CIFAR-100 only. If given, it is filled with cheap
      diagnostics ('loss_first', 'loss_last', 'move_over_std'); filling it
      consumes no RNG.

    Returns (syn_inputs, syn_labels). The space of syn_inputs depends on the
    dataset:
      - MNIST / EMNIST: raw [0, 255], same space as real_inputs, no
        augmentation. Normalization is applied by the caller.
      - CIFAR-100: NORMALIZED space ((x/255 - CIFAR100_MEAN) / CIFAR100_STD),
        as in the paper: real images are normalized up front, synthetic images
        are initialized from them and optimized there, and each class's real
        and synthetic batch get the same crop+flip per iteration (Siamese
        augmentation). The caller must NOT normalize again.
    """
    squeezed = real_inputs.ndim == 3
    if squeezed:
        real_inputs = real_inputs.unsqueeze(1)
    C, H, W = real_inputs.shape[1], real_inputs.shape[2], real_inputs.shape[3]

    is_cifar100 = args.dataset == 'CIFAR100'
    if is_cifar100:
        # CIFAR-100 path: move the real pool into normalized space ONCE, here.
        # The real-image init, the embedding input, the optimization and the
        # returned tensor all live in this space from now on.
        _mean = torch.tensor(CIFAR100_MEAN, dtype=real_inputs.dtype).view(1, 3, 1, 1)
        _std = torch.tensor(CIFAR100_STD, dtype=real_inputs.dtype).view(1, 3, 1, 1)
        real_inputs = (real_inputs / 255.0 - _mean) / _std

    # Group real samples by class we care about.
    real_by_class = {}
    for c in classes_to_distill:
        mask = real_labels == c
        if mask.sum() == 0:
            continue
        real_by_class[c] = real_inputs[mask]

    present_classes = list(real_by_class.keys())
    if len(present_classes) == 0:
        # Nothing to distill.
        empty_inputs = torch.zeros((0, C, H, W)) if not squeezed else torch.zeros((0, H, W))
        return empty_inputs, torch.zeros((0,), dtype=torch.long)

    # Initialize synth per class by copying real samples.
    syn_images = {}
    for c in present_classes:
        pool = real_by_class[c]
        idx = torch.randint(0, pool.shape[0], (ipc,))
        syn_images[c] = pool[idx].clone().to(args.device).requires_grad_(True)

    track = is_cifar100 and stats is not None
    if track:
        syn_init = {c: syn_images[c].detach().clone() for c in present_classes}

    optimizer = torch.optim.SGD(list(syn_images.values()),
                                lr=args.DM_lr_img, momentum=0.5)

    for it in range(args.DM_iterations):
        net = ConvNetFeatureExtractor(channel=C, im_size=(H, W)).to(args.device)
        net.eval()

        loss = torch.tensor(0.0, device=args.device)
        for c in present_classes:
            pool = real_by_class[c]
            n = min(args.DM_batch_real, pool.shape[0])
            idx = torch.randint(0, pool.shape[0], (n,))
            real_batch = pool[idx].to(args.device)
            syn_batch = syn_images[c]
            if is_cifar100:
                real_batch, syn_batch = _siamese_augment(real_batch, syn_batch)

            with torch.no_grad():
                feat_real = net.embed(real_batch).mean(dim=0)
            feat_syn = net.embed(syn_batch).mean(dim=0)
            loss = loss + ((feat_real - feat_syn) ** 2).sum()

        if track:
            if it == 0:
                stats['loss_first'] = loss.item()
            if it == args.DM_iterations - 1:
                stats['loss_last'] = loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if track:
        # Mean |syn - init| in units of the class's real-image std, averaged
        # over the distilled classes. Deterministic reductions only.
        moves = []
        for c in present_classes:
            d = (syn_images[c].detach() - syn_init[c]).abs().mean().item()
            moves.append(d / max(real_by_class[c].std().item(), 1e-12))
        stats['move_over_std'] = sum(moves) / len(moves)

    # Concatenate and return CPU tensors.
    all_inputs = []
    all_labels = []
    for c in present_classes:
        all_inputs.append(syn_images[c].detach().cpu())
        all_labels.append(torch.full((ipc,), c, dtype=torch.long))

    syn_inputs = torch.cat(all_inputs, dim=0)
    syn_labels = torch.cat(all_labels, dim=0)
    if squeezed:
        syn_inputs = syn_inputs.squeeze(1)
    return syn_inputs, syn_labels


def distill_for_new_classes(client_dataset, existing_bank_k, args, client_id=None):
    """Distill only classes present in `client_dataset` that are NOT already
    keyed in `existing_bank_k`.

    client_dataset: a CustomImageDataset from the client's current-phase loader.
      Its `.inputs` are raw float32 in [0, 255] and `.labels` are long tensor.
    existing_bank_k: dict mapping class_id -> (syn_inputs_norm, syn_labels).

    Returns the same dict, updated with entries for newly-distilled classes.
    Synth samples are normalized (matching MNIST transform: /255, then
    (x - MNIST_MEAN) / MNIST_STD; EMNIST analogously) BEFORE being stored, so
    they can be concatenated with transformed real batches in training.
    For CIFAR-100, distribution_matching_synthesize already returns normalized
    samples, so they are stored as-is (no second normalization).
    client_id is only used in the CIFAR-100 log line.
    """
    all_inputs = client_dataset.inputs
    all_labels = client_dataset.labels

    current_classes = set(int(c) for c in torch.unique(all_labels).tolist())
    new_classes = sorted(current_classes - set(existing_bank_k.keys()))

    if len(new_classes) == 0:
        return existing_bank_k

    dm_stats = {} if args.dataset == 'CIFAR100' else None
    syn_out, syn_lbl = distribution_matching_synthesize(
        all_inputs, all_labels, new_classes, args.IPC, args, stats=dm_stats
    )
    if args.dataset == 'CIFAR100':
        # CIFAR-100: DM already optimized and returned the samples in
        # NORMALIZED space. Pass through unchanged -- normalizing again here
        # would silently squash the bank (double normalization).
        syn_norm = syn_out
        print(f'   [DM CIFAR100] client {client_id}: new_classes={len(new_classes)}  '
              f'loss_first={dm_stats.get("loss_first", float("nan")):.4f}  '
              f'loss_last={dm_stats.get("loss_last", float("nan")):.4f}  '
              f'move/std={dm_stats.get("move_over_std", float("nan")):.4f}')
    else:
        syn_raw = syn_out
        # Normalize into the transformed-real space.
        syn_norm = (syn_raw / 255.0 - MNIST_MEAN) / MNIST_STD
        if args.dataset == 'EMNIST':
            syn_norm = (syn_raw / 255.0 - EMNIST_MEAN) / EMNIST_STD

    for c in new_classes:
        mask = syn_lbl == c
        # Store with a leading channel dim to match training batch shape (B, 1, 28, 28).
        stored = syn_norm[mask]
        if stored.ndim == 3:
            stored = stored.unsqueeze(1)
        existing_bank_k[c] = (stored, syn_lbl[mask])

    return existing_bank_k
