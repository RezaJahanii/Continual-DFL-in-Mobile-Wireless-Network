# -*- coding: utf-8 -*-
"""
Continual Decentralized Federated Learning under Mobility (Direction ii)
Client-side routines: local training and (global) evaluation.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

from models import Net
from models import NetEMNIST
from models import NetCIFAR100


def local_training(train_loader, models_dic, args):
    """One round of local SGD for a single client.

    With the default (very large) batch size each round is effectively a
    single full-batch gradient step on the client's current-phase data.
    """
    if args.dataset == 'MNIST':
        net = copy.deepcopy(Net())
    elif args.dataset == 'EMNIST':
        net = copy.deepcopy(NetEMNIST(num_classes=args.num_classes))
    elif args.dataset == 'CIFAR100':
        net = copy.deepcopy(NetCIFAR100(num_classes=args.num_classes))
    else:
        raise NotImplementedError(
            f"Dataset {args.dataset} not supported yet (MNIST only for now).")

    net.load_state_dict(models_dic)
    net.to(args.device)
    optimizer = torch.optim.SGD(net.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()

    net.train()
    _steps_done = 0
    for data, target in train_loader:
        if args.dataset in ('EMNIST', 'CIFAR100') and _steps_done >= args.local_steps:
            break
        _steps_done += 1
        data, target = data.to(args.device), target.to(args.device)
        optimizer.zero_grad()
        y_hat = net(data)
        loss = criterion(y_hat, target)
        loss.backward()
        if args.dataset in ('EMNIST', 'CIFAR100'):
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip_norm)
        optimizer.step()

    net.eval()
    return net


def assessNet(model_dict, clientID, test_loader, args):
    """Evaluate one client's model on the GLOBAL test set (all classes).

    Returns overall accuracy and per-class accuracy.
    """
    if args.dataset == 'MNIST':
        model = Net()
    elif args.dataset == 'EMNIST':
        model = NetEMNIST(num_classes=args.num_classes)
    elif args.dataset == 'CIFAR100':
        model = NetCIFAR100(num_classes=args.num_classes)
    else:
        raise NotImplementedError(
            f"Dataset {args.dataset} not supported yet (MNIST only for now).")

    model.load_state_dict(model_dict)
    model.to(args.device)

    num_classes = len(np.unique(test_loader.dataset.labels))
    if args.dataset in ('EMNIST', 'CIFAR100'):
        num_classes = args.num_classes
    class_correct = [0. for _ in range(num_classes)]
    class_total = [0. for _ in range(num_classes)]

    model.eval()
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(args.device), target.to(args.device)
            output = model(data)
            _, pred = torch.max(output, 1)
            correct_tensor = pred.eq(target.data.view_as(pred))
            if args.dataset == 'CIFAR100':
                # Vectorized per-class tally (identical result to the
                # per-sample loop below, just without the Python loop).
                correct_bin = torch.bincount(target, weights=correct_tensor.float(),
                                             minlength=num_classes)
                total_bin = torch.bincount(target, minlength=num_classes)
                for i in range(num_classes):
                    class_correct[i] += correct_bin[i].item()
                    class_total[i] += total_bin[i].item()
            else:
                correct = np.squeeze(correct_tensor.cpu().numpy())
                for i in range(len(target)):
                    label = target.data[i]
                    class_correct[label] += correct[i].item()
                    class_total[label] += 1

    overall_acc = 100 * np.sum(class_correct) / np.sum(class_total)
    class_acc = []
    for i in range(num_classes):
        if class_total[i] > 0:
            class_acc.append(100 * class_correct[i] / class_total[i])
        else:
            class_acc.append(0.0)

    return overall_acc, class_acc
