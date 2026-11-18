# -*- coding: utf-8 -*-
"""
Continual Decentralized Federated Learning under Mobility (Direction ii)
Data utilities.

This module handles:
  * stdout tee-logging,
  * MNIST loading,
  * the Limitless-Task-Pool (LTP) task draw and per-phase data loaders,
  * the global test loader,
  * the per-grid data-distribution map used by distribution-aware mobility.

No Dirichlet partitioning is used. Under the LTP each client independently
draws `classes_per_task` classes from the global class pool at the start of
every task phase, and for each drawn class samples a fixed number of images
(`samples_per_class`) uniformly at random. Sampling is independent across
clients (so two clients drawing the same class pull their own random subset,
overlap allowed) and is re-done from scratch every phase (so re-drawing a
class yields a fresh subset). Label skew across clients is the only source of
non-IID-ness.
"""
import sys
import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data.dataset import Dataset
from synthetic_distillation import EMNIST_MEAN, EMNIST_STD, CIFAR100_MEAN, CIFAR100_STD


# ----------------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------------
class Tee:
    """Mirror everything written to stdout into a logfile as well."""

    def __init__(self, filename):
        self.file = open(filename, "w")
        self.stdout = sys.stdout

    def write(self, message):
        self.file.write(message)
        self.file.flush()
        self.stdout.write(message)
        self.stdout.flush()

    def flush(self):
        self.file.flush()
        self.stdout.flush()


# ----------------------------------------------------------------------------
# Dataset wrapper
# ----------------------------------------------------------------------------
class CustomImageDataset(Dataset):
    def __init__(self, inputs, labels, transforms=None):
        assert inputs.shape[0] == labels.shape[0]
        self.inputs = torch.Tensor(inputs)
        self.labels = torch.Tensor(labels).long()
        self.transforms = transforms

    def __getitem__(self, index):
        img, label = self.inputs[index], self.labels[index]
        if self.transforms is not None:
            img = self.transforms(img)
        return (img, label)

    def __len__(self):
        return self.inputs.shape[0]


# ----------------------------------------------------------------------------
# Raw data + transforms
# ----------------------------------------------------------------------------
def data_nd_labels(args):
    """Load raw MNIST tensors. (Other datasets to be added later.)"""
    if args.dataset == 'MNIST':
        train_data = datasets.MNIST(root=args.data_dir, train=True, download=True)
        test_data = datasets.MNIST(root=args.data_dir, train=False, download=True)
        x_train, y_train = np.array(train_data.data), np.array(train_data.targets)
        x_test, y_test = np.array(test_data.data), np.array(test_data.targets)
    elif args.dataset == 'EMNIST':
        train_data = datasets.EMNIST(root=args.data_dir, split=args.emnist_split,
                                     train=True, download=True)
        test_data = datasets.EMNIST(root=args.data_dir, split=args.emnist_split,
                                    train=False, download=True)
        x_train, y_train = np.array(train_data.data), np.array(train_data.targets)
        x_test, y_test = np.array(test_data.data), np.array(test_data.targets)

        # EMNIST ships images transposed relative to MNIST (column-major). Fix
        # once, here, so that real loaders, the DM synthetic bank, and the probe
        # bank all see the same orientation.
        x_train = np.transpose(x_train, (0, 2, 1))
        x_test = np.transpose(x_test, (0, 2, 1))

        # The 'letters' split labels classes 1..26. build_label_index indexes a
        # list of length num_classes, so label 26 would raise IndexError before
        # any training happens. Remap to 0-based. 'balanced' and 'digits' are
        # already 0-based and are left alone.
        if args.emnist_split == 'letters':
            y_train = y_train - 1
            y_test = y_test - 1
    elif args.dataset == 'CIFAR100':
        train_data = datasets.CIFAR100(root=args.data_dir, train=True, download=True)
        test_data = datasets.CIFAR100(root=args.data_dir, train=False, download=True)
        x_train, y_train = np.array(train_data.data), np.array(train_data.targets)
        x_test, y_test = np.array(test_data.data), np.array(test_data.targets)

        # torchvision CIFAR100 ships (N, 32, 32, 3) uint8 -> (N, 3, 32, 32).
        x_train = np.transpose(x_train, (0, 3, 1, 2))
        x_test = np.transpose(x_test, (0, 3, 1, 2))
    else:
        raise NotImplementedError(
            f"Dataset {args.dataset} not supported yet (MNIST only for now).")
    return x_train, y_train, x_test, y_test


def _scale_0_1(x):
    """CIFAR100 transform helper: inputs are already float tensors in
    [0, 255], shape (3, 32, 32) -- no ToPILImage/ToTensor needed."""
    return x / 255.0


def get_transforms(args):
    if args.dataset == 'MNIST':
        train_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        test_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
    elif args.dataset == 'EMNIST':
        train_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize((EMNIST_MEAN,), (EMNIST_STD,)),
        ])
        test_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize((EMNIST_MEAN,), (EMNIST_STD,)),
        ])
    elif args.dataset == 'CIFAR100':
        train_transform = transforms.Compose([
            _scale_0_1,
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ])
        test_transform = transforms.Compose([
            _scale_0_1,
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ])
    else:
        raise NotImplementedError(
            f"Dataset {args.dataset} not supported yet (MNIST only for now).")
    return train_transform, test_transform


def build_label_index(y_train, num_classes):
    """label_idx[c] = np.array of all training indices whose label is c."""
    label_idx = [[] for _ in range(num_classes)]
    for idx, lbl in enumerate(y_train):
        label_idx[lbl].append(idx)
    return [np.array(v) for v in label_idx]


# ----------------------------------------------------------------------------
# Limitless Task Pool (LTP)
# ----------------------------------------------------------------------------
def draw_task_schedule(args, num_classes):
    """Draw the full task schedule for one run.

    Returns a dict task_schedule[phase][client] = sorted list of `C` distinct
    class ids drawn uniformly at random from the pool. Independent across
    clients and across phases; a client may re-draw classes from earlier
    phases purely by chance.
    """
    task_schedule = {}
    for t in range(args.num_tasks):
        task_schedule[t] = {}
        for k in range(args.num_clients):
            classes = np.random.choice(num_classes, args.classes_per_task,
                                       replace=False)
            task_schedule[t][k] = sorted(int(c) for c in classes)
    return task_schedule


def build_task_loaders(x_train, y_train, label_idx, task_schedule, phase,
                       transform, args):
    """Build the per-client train loaders for a given task phase.

    For every client and every class it drew this phase, sample
    `samples_per_class` images uniformly at random (without replacement within
    that client's draw; independent across clients).
    """
    train_loaders = []
    for k in range(args.num_clients):
        classes = task_schedule[phase][k]
        chosen_idx = []
        for c in classes:
            pool = label_idx[c]
            n_take = min(args.samples_per_class, len(pool))
            sel = np.random.choice(pool, size=n_take, replace=False)
            chosen_idx.extend(sel.tolist())
        chosen_idx = np.array(chosen_idx)

        ds = CustomImageDataset(x_train[chosen_idx], y_train[chosen_idx], transform)
        loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size,
                                             shuffle=True)
        train_loaders.append(loader)
    return train_loaders


def build_test_loader(x_test, y_test, transform, args):
    """Global test loader covering ALL classes in the pool."""
    if args.dataset in ('EMNIST', 'CIFAR100'):
        # Class-balanced subsample: `test_ipc` images per class, so every class
        # is guaranteed present and equally weighted.
        #
        # A DEDICATED RandomState is used on purpose. This function is called
        # BEFORE draw_task_schedule in main_DFL.DFL_run, so drawing from the
        # global numpy stream here would shift the task schedule and every
        # per-phase sample draw downstream. A private, fixed-seed generator
        # consumes nothing from the global stream, so EMNIST runs stay paired
        # with each other exactly as MNIST runs are.
        rs = np.random.RandomState(12345)
        n_classes = int(np.max(y_test)) + 1
        sel = []
        for c in range(n_classes):
            idx_c = np.where(y_test == c)[0]
            take = min(int(args.test_ipc), len(idx_c))
            sel.extend(rs.choice(idx_c, size=take, replace=False).tolist())
        sel = np.array(sorted(sel))
        print(f'[{args.dataset}] test loader: {len(sel)} images, '
              f'{n_classes} classes, up to {args.test_ipc} per class')
        return torch.utils.data.DataLoader(
            CustomImageDataset(x_test[sel], y_test[sel], transform),
            batch_size=args.batch_size, shuffle=False)

    test_loader = torch.utils.data.DataLoader(
        CustomImageDataset(x_test[:5000], y_test[:5000], transform),
        batch_size=args.batch_size, shuffle=False)
    return test_loader


# ----------------------------------------------------------------------------
# Per-grid data distribution (used only by distribution-aware mobility)
# ----------------------------------------------------------------------------
def get_data_distribution_on_grids(args, train_loaders, current_location):
    """For each mobile client and each grid cell, the normalized aggregate
    class distribution of the static neighbors that would surround the mobile
    if it stood on that cell (plus the mobile's own data).

    Recomputed at every task boundary because the per-client class sets change
    with each phase. Static-client positions are fixed, so neighbor *sets* per
    cell are stable across phases; only the distributions change.
    """
    data_distribution = {f"clientID-{i}": {f"label:{k}": 0 for k in range(args.num_classes)}
                         for i in range(args.num_clients)}

    for client_idx in range(args.num_clients):
        unique, counts = np.unique(train_loaders[client_idx].dataset.labels,
                                   return_counts=True)
        print(f'client ID: {client_idx},   classes: {unique},   counts: {counts}')
        for ii in range(len(unique)):
            data_distribution[f'clientID-{client_idx}'][f'label:{int(unique[ii])}'] = counts[ii]
        data_distribution[f'clientID-{client_idx}']['total'] = np.sum(counts)

    neigh_wrt_grid = {}
    for MC_id in args.moving_clientsIDX:
        neigh_wrt_grid[f"MC_{MC_id}"] = {}
        for i in range(args.grid_size[0]):
            for j in range(args.grid_size[1]):
                neigh_wrt_grid[f"MC_{MC_id}"][f"{i},{j}"] = [
                    idx for idx in args.static_clientsIDX
                    if np.linalg.norm(np.array([i, j]) - np.array(current_location[idx])) <= args.Rc]

    dis_diff_grid_point = {}
    for MC_id in args.moving_clientsIDX:
        dis_diff_grid_point[f"MC_{MC_id}"] = {}
        for i in range(args.grid_size[0]):
            for j in range(args.grid_size[1]):
                dis_diff_grid_point[f"MC_{MC_id}"][f"{i},{j}"] = {}
                neighbors_around_grid = set(neigh_wrt_grid[f"MC_{MC_id}"][f"{i},{j}"]) | set([MC_id])
                distri = [
                    sum(data_distribution[f"clientID-{clients_id}"][f"label:{cls_id}"]
                        for clients_id in neighbors_around_grid)
                    for cls_id in range(args.num_classes)
                ]
                total_samples = sum(distri)
                dis_diff_grid_point[f"MC_{MC_id}"][f"{i},{j}"]['distri'] = [
                    x / total_samples if total_samples > 0 else 0 for x in distri]
                dis_diff_grid_point[f"MC_{MC_id}"][f"{i},{j}"]['neighbors'] = \
                    neigh_wrt_grid[f"MC_{MC_id}"][f"{i},{j}"]

    return dis_diff_grid_point
