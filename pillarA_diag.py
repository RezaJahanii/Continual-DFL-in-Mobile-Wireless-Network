# -*- coding: utf-8 -*-
"""
Pillar A diagnostic (offline synthetic-quality probe). CIFAR-100 only.

Runs ONLY under --PillarA_Diag 1 and never touches the DFL pipeline: no
clients, no mobility, no consensus, no task stream. arguments.py calls
run_pillarA_diag(args) instead of DFL_run(args).

Question: is Pillar A weak because the synthetic images are poor (quality),
or because of how the bank is used during local training (usage)?

Procedure
  1. Draw one "client phase": `classes_per_task` classes, `samples_per_class`
     real images per class (same C=20, K=400 as the campaign), with a private
     RNG so nothing else is affected.
  2. Build IPC images per class with the SAME DM function the campaign uses
     (synthetic_distillation.distribution_matching_synthesize), at every
     iteration count in --diag_DM_iters. Torch is reseeded before every DM
     call, so all DM sets start from the SAME real images. DM at 0 iterations
     therefore IS the random-real baseline: the exact images DM starts from.
     With --Resnet18_feature_extractor 1, DM instead draws a fresh random
     NetCIFAR100 (our ResNet-18-GN classifier) as the extractor each
     iteration (dm_synthesize_resnet18), step 4 trains ResNet-18-GN only,
     and output names gain `_FE-ResNet18`.
  3. Also build the full real pool (K per class) as an upper bound.
  4. Train a fresh model on each set ALONE: ResNet-18-GN (our classifier) and
     the DM ConvNet (paper's evaluation net), each with and without crop+flip.
  5. Test on all CIFAR-100 test images of those classes (100 per class).
     Labels are remapped to 0..C-1, so this is a C-way problem.

Reading the table
  * accuracy rises with DM iterations and clearly beats DM-0 -> quality is
    the lever; more iterations are worth paying for.
  * flat across iterations / close to DM-0 -> iterations are not the lever.
  * ConvNet good but ResNet-18-GN poor -> architecture transfer costs us.
  * big gain from augmentation -> rehearsal batches likely need it too.
"""

import copy
import os
import random
import sys
import time

import numpy as np
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import Tee, data_nd_labels
from models import NetCIFAR100
from models import load_imagenet_resnet18_convs
from synthetic_distillation import (ConvNetFeatureExtractor,
                                    distribution_matching_synthesize,
                                    CIFAR100_MEAN, CIFAR100_STD)
from synthetic_distillation import _siamese_augment


# ----------------------------------------------------------------------------
# DM with a ResNet-18-GN feature extractor (--Resnet18_feature_extractor 1)
# ----------------------------------------------------------------------------
def resnet18_embed(net, x):
    """NetCIFAR100 trunk up to the global avgpool (512-d). The random fc1/fc_b
    MLP and the head are left out: DM matches trunk embeddings, the same way
    ConvNetFeatureExtractor.embed stops before any classifier layer."""
    x = F.relu(net.gn1(net.conv1(x)))
    x = net.layer1(x)
    x = net.layer2(x)
    x = net.layer3(x)
    x = net.layer4(x)
    x = net.avgpool(x)
    return x.view(x.size(0), -1)


def dm_synthesize_resnet18(real_inputs, real_labels, classes_to_distill, ipc,
                           args, stats=None):
    """Copy of the CIFAR-100 branch of
    synthetic_distillation.distribution_matching_synthesize, with ONE change:
    the random extractor drawn each iteration is a fresh NetCIFAR100 instead
    of a fresh ConvNetFeatureExtractor. Same normalization, same real-image
    init (same torch RNG draws, so DM-0 is identical to the ConvNet run),
    same Siamese crop+flip, same loss, same optimizer, same stats.
    The campaign function is not touched."""
    _mean = torch.tensor(CIFAR100_MEAN, dtype=real_inputs.dtype).view(1, 3, 1, 1)
    _std = torch.tensor(CIFAR100_STD, dtype=real_inputs.dtype).view(1, 3, 1, 1)
    real_inputs = (real_inputs / 255.0 - _mean) / _std

    real_by_class = {}
    for c in classes_to_distill:
        mask = real_labels == c
        if mask.sum() == 0:
            continue
        real_by_class[c] = real_inputs[mask]
    present_classes = list(real_by_class.keys())

    syn_images = {}
    for c in present_classes:
        pool = real_by_class[c]
        idx = torch.randint(0, pool.shape[0], (ipc,))
        syn_images[c] = pool[idx].clone().to(args.device).requires_grad_(True)

    track = stats is not None
    if track:
        syn_init = {c: syn_images[c].detach().clone() for c in present_classes}

    optimizer = torch.optim.SGD(list(syn_images.values()),
                                lr=args.DM_lr_img, momentum=0.5)

    for it in range(args.DM_iterations):
        # Built directly on the device: re-initializing ~11.7M params on CPU
        # and copying them over every iteration would dominate the run time.
        with torch.device(args.device):
            net = NetCIFAR100(num_classes=args.num_classes)
        net.eval()

        loss = torch.tensor(0.0, device=args.device)
        for c in present_classes:
            pool = real_by_class[c]
            n = min(args.DM_batch_real, pool.shape[0])
            idx = torch.randint(0, pool.shape[0], (n,))
            real_batch = pool[idx].to(args.device)
            syn_batch = syn_images[c]
            real_batch, syn_batch = _siamese_augment(real_batch, syn_batch)

            with torch.no_grad():
                feat_real = resnet18_embed(net, real_batch).mean(dim=0)
            feat_syn = resnet18_embed(net, syn_batch).mean(dim=0)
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
        moves = []
        for c in present_classes:
            d = (syn_images[c].detach() - syn_init[c]).abs().mean().item()
            moves.append(d / max(real_by_class[c].std().item(), 1e-12))
        stats['move_over_std'] = sum(moves) / len(moves)

    all_inputs = []
    all_labels = []
    for c in present_classes:
        all_inputs.append(syn_images[c].detach().cpu())
        all_labels.append(torch.full((ipc,), c, dtype=torch.long))
    return torch.cat(all_inputs, dim=0), torch.cat(all_labels, dim=0)


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
class ConvNetClassifier(nn.Module):
    """The DM ConvNet (depth 3, width 128, InstanceNorm, avgpool) with a linear
    head. Same trunk as ConvNetFeatureExtractor, but trained here."""

    def __init__(self, num_classes, channel=3, im_size=(32, 32)):
        super().__init__()
        self.trunk = ConvNetFeatureExtractor(channel=channel, im_size=im_size)
        feat_dim = 128 * (im_size[0] // 8) * (im_size[1] // 8)
        self.head = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        return self.head(self.trunk.embed(x))


def make_model(arch, num_classes):
    if arch == 'ResNet18-GN':
        return NetCIFAR100(num_classes=num_classes)
    if arch == 'ConvNet':
        return ConvNetClassifier(num_classes)
    raise ValueError(arch)


# ----------------------------------------------------------------------------
# Data helpers
# ----------------------------------------------------------------------------
def normalize(x):
    """Raw [0, 255] float tensor (N, 3, H, W) -> CIFAR-100 normalized space."""
    mean = torch.tensor(CIFAR100_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR100_STD).view(1, 3, 1, 1)
    return (x / 255.0 - mean) / std


def crop_flip(x, pad=4):
    """Independent random crop (zero pad) + horizontal flip per sample."""
    n, _, h, w = x.shape
    xp = F.pad(x, (pad, pad, pad, pad))
    out = torch.empty_like(x)
    dy = torch.randint(0, 2 * pad + 1, (n,))
    dx = torch.randint(0, 2 * pad + 1, (n,))
    flip = torch.rand(n) < 0.5
    for i in range(n):
        img = xp[i, :, dy[i]:dy[i] + h, dx[i]:dx[i] + w]
        out[i] = torch.flip(img, dims=[2]) if flip[i] else img
    return out


def draw_client_phase(x_train, y_train, args):
    """One client phase with a private RNG: C classes, K images per class."""
    rs = np.random.RandomState(args.diag_seed)
    classes = sorted(rs.choice(args.num_classes, args.classes_per_task,
                               replace=False).tolist())
    idx = []
    for c in classes:
        pool = np.where(y_train == c)[0]
        idx += rs.choice(pool, size=args.samples_per_class, replace=False).tolist()
    idx = np.array(idx)
    x = torch.tensor(x_train[idx], dtype=torch.float32)       # raw [0, 255]
    y = torch.tensor(y_train[idx], dtype=torch.long)
    return classes, x, y


def remap(y, classes):
    """Global class ids -> 0..C-1."""
    lut = {c: i for i, c in enumerate(classes)}
    return torch.tensor([lut[int(c)] for c in y], dtype=torch.long)


# ----------------------------------------------------------------------------
# Train / test
# ----------------------------------------------------------------------------
def train_and_test(arch, x_tr, y_tr, x_te, y_te, epochs, use_aug, seed, args):
    """Train a fresh model on (x_tr, y_tr) alone, return test accuracy (%).
    Recipe follows the DM evaluation protocol: SGD lr 0.01, momentum 0.9,
    weight decay 5e-4, lr x0.1 at half the epochs, batch 256."""
    torch.manual_seed(seed)
    n_cls = int(y_tr.max()) + 1
    net = make_model(arch, n_cls).to(args.device)
    if arch == 'ResNet18-GN' and getattr(args, 'pretrained_init', 0) == 1:
        load_imagenet_resnet18_convs(net)
    opt = torch.optim.SGD(net.parameters(), lr=args.diag_train_lr,
                          momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[epochs // 2],
                                                 gamma=0.1)
    n = x_tr.shape[0]
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n)
        for s in range(0, n, args.diag_batch):
            b = perm[s:s + args.diag_batch]
            xb, yb = x_tr[b], y_tr[b]
            if use_aug:
                xb = crop_flip(xb)
            xb, yb = xb.to(args.device), yb.to(args.device)
            loss = F.cross_entropy(net(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

    net.eval()
    correct = 0
    with torch.no_grad():
        for s in range(0, x_te.shape[0], 500):
            xb = x_te[s:s + 500].to(args.device)
            pred = net(xb).argmax(dim=1).cpu()
            correct += (pred == y_te[s:s + 500]).sum().item()
    return 100.0 * correct / x_te.shape[0]


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------
def run_pillarA_diag(args):
    if args.dataset != 'CIFAR100':
        raise NotImplementedError('--PillarA_Diag is CIFAR-100 only.')

    args = copy.deepcopy(args)          # never mutate the caller's args
    np.random.seed(args.diag_seed)
    torch.manual_seed(args.diag_seed)
    random.seed(args.diag_seed)

    dm_iters = [int(v) for v in args.diag_DM_iters.split(',')]
    tag = (f'PillarA_Diag_IPC{args.IPC}_C{args.classes_per_task}'
           f'_K{args.samples_per_class}_seed{args.diag_seed}')
    # --Resnet18_feature_extractor 1: DM with NetCIFAR100 as the extractor,
    # ResNet-18-GN only for train/test. Off => everything exactly as before.
    use_resnet_fe = getattr(args, 'Resnet18_feature_extractor', 0) == 1
    if use_resnet_fe:
        tag = tag + '_FE-ResNet18'
        # Image lr is swept for the ResNet extractor; keep runs from
        # overwriting each other. (The lr=1.0 run predates this and has no
        # _lr suffix.) ConvNet-extractor names are unchanged.
        if args.DM_lr_img != 1.0:
            tag = tag + f'_lr{args.DM_lr_img:g}'
        dm_fn = dm_synthesize_resnet18
        archs = ['ResNet18-GN']
    else:
        dm_fn = distribution_matching_synthesize
        archs = ['ResNet18-GN', 'ConvNet']
    # --pretrained_init 1: the ResNet18-GN classifiers trained below start
    # from ImageNet conv weights (DM extractors and the ConvNet stay random).
    if getattr(args, 'pretrained_init', 0) == 1:
        tag = tag + '_pretrained'
    os.makedirs('logfiles', exist_ok=True)
    os.makedirs('all_results', exist_ok=True)
    sys.stdout = Tee(f'logfiles/{tag}.txt')
    print('arguments: ', args)

    # ---- data ----
    x_train, y_train, x_test, y_test = data_nd_labels(args)
    args.num_classes = len(np.unique(y_train))
    classes, x_real, y_real = draw_client_phase(x_train, y_train, args)
    print(f'classes: {classes}')

    te_mask = np.isin(y_test, classes)
    x_te = normalize(torch.tensor(x_test[te_mask], dtype=torch.float32))
    y_te = remap(torch.tensor(y_test[te_mask]), classes)
    print(f'real pool: {x_real.shape[0]} images, test: {x_te.shape[0]} images')

    # ---- training sets ----
    sets = {}
    dm_rows = []
    for it in dm_iters:
        a = copy.deepcopy(args)
        a.DM_iterations = it
        torch.manual_seed(args.diag_seed)   # same init images for every it
        stats = {}
        t0 = time.time()
        x_syn, y_syn = dm_fn(
            x_real, y_real, classes, args.IPC, a, stats=stats)
        minutes = (time.time() - t0) / 60
        name = 'DM-0 (random real)' if it == 0 else f'DM-{it}'
        sets[name] = (x_syn, remap(y_syn, classes))      # already normalized
        dm_rows.append(dict(set=name, minutes=round(minutes, 1),
                            loss_first=stats.get('loss_first', np.nan),
                            loss_last=stats.get('loss_last', np.nan),
                            move_over_std=stats.get('move_over_std', 0.0)))
        print(f'{name}: {x_syn.shape[0]} images, {minutes:.1f} min, '
              f'move/std={stats.get("move_over_std", 0.0):.3f}')
    sets['Full real'] = (normalize(x_real), remap(y_real, classes))
    to_save = {k: v for k, v in sets.items() if k != 'Full real'}
    to_save['classes'] = classes
    torch.save(to_save, f'all_results/{tag}_sets.pt')

    # ---- train on each set alone ----
    rows = []
    for name, (x_tr, y_tr) in sets.items():
        epochs = args.diag_full_epochs if name == 'Full real' else args.diag_epochs
        for arch in archs:
            for use_aug in [False, True]:
                for r in range(args.diag_eval_runs):
                    t0 = time.time()
                    acc = train_and_test(arch, x_tr, y_tr, x_te, y_te, epochs,
                                         use_aug, seed=1000 + r, args=args)
                    rows.append(dict(set=name, arch=arch, aug=use_aug,
                                     run=r, acc=acc))
                    print(f'{name} | {arch} | aug={use_aug} | run {r}: '
                          f'{acc:.2f}%  ({(time.time() - t0) / 60:.1f} min)')

    # ---- report (plain csv, no pandas) ----
    with open(f'all_results/{tag}_runs.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['set', 'arch', 'aug', 'run', 'acc'])
        for r in rows:
            w.writerow([r['set'], r['arch'], r['aug'], r['run'], f"{r['acc']:.2f}"])

    summary = []
    for name in sets:
        for arch in archs:
            for use_aug in [False, True]:
                accs = [r['acc'] for r in rows
                        if r['set'] == name and r['arch'] == arch and r['aug'] == use_aug]
                summary.append([name, arch, use_aug, np.mean(accs),
                                np.std(accs, ddof=1) if len(accs) > 1 else 0.0, len(accs)])

    with open(f'all_results/{tag}_summary.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['set', 'arch', 'aug', 'mean', 'std', 'n_runs'])
        for name, arch, use_aug, m, sd, n in summary:
            w.writerow([name, arch, use_aug, f'{m:.2f}', f'{sd:.2f}', n])

    print('\n==== DM synthesis ====')
    for d in dm_rows:
        print(f"{d['set']}: {d['minutes']} min, loss {d['loss_first']:.3f} -> "
              f"{d['loss_last']:.3f}, move/std {d['move_over_std']:.3f}")

    print(f'\n==== Test accuracy on the {len(classes)} classes '
          f'(chance = {100 / len(classes):.1f}%) ====')
    for name, arch, use_aug, m, sd, n in summary:
        print(f'{name} | {arch} | aug={use_aug}: {m:.2f} ± {sd:.2f}  (n={n})')
    print(f'\nsaved: all_results/{tag}_summary.csv, _runs.csv, _sets.pt')
