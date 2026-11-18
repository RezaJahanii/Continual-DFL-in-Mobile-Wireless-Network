# -*- coding: utf-8 -*-
"""
Continual Decentralized Federated Learning under Mobility (Direction ii)
Model definitions.

For now only the MNIST CNN (`Net`) is provided. Additional dataset
architectures (EMNIST / CIFAR-10) will be added when those datasets are
brought in.
"""
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    """Small CNN used for MNIST (1x28x28 -> 10 logits)."""

    def __init__(self, num_classes=10):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 15, kernel_size=5)
        self.conv2 = nn.Conv2d(15, 25, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()
        self.fc1 = nn.Linear(400, 50)
        self.fc2 = nn.Linear(50, num_classes)

    def encode(self, x):
        """Encoder features (50-d): conv1 -> conv2 -> fc1 -> ReLU, BEFORE the
        final dropout/head. Used for prototypes and the FedSpace losses."""
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = x.view(-1, 400)
        x = F.relu(self.fc1(x))
        return x

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = x.view(-1, 400)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, training=self.training)
        x = self.fc2(x)
        return x


class NetEMNIST(nn.Module):

    def __init__(self, num_classes=26):
        super(NetEMNIST, self).__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(2304, 512)
        self.fc_b = nn.Linear(512, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def _features(self, x):
        x = F.max_pool2d(F.leaky_relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.leaky_relu(self.conv2(x)), 2)
        x = F.max_pool2d(F.leaky_relu(self.conv3(x)), 2)
        return x.view(x.size(0), -1)

    def encode(self, x):
        x = self._features(x)
        x = F.leaky_relu(self.fc1(x))
        x = F.leaky_relu(self.fc_b(x))
        return x

    def forward(self, x):
        x = self._features(x)
        x = F.leaky_relu(self.fc1(x))
        x = F.leaky_relu(self.fc_b(x))
        x = F.dropout(x, training=self.training)
        x = self.fc2(x)
        return x


"""EMNIST backbone. Three-layer CNN [64, 128, 256] -> FC(512) -> FC(512)
    -> classification head, LeakyReLU throughout.

    Architecture follows DCFCL (Yang et al., NeurIPS 2025), Appendix C.5, so
    that results are comparable with the decentralized-FCL baselines that use
    the same backbone on EMNIST.

    Layer names are chosen for drop-in compatibility with code written against
    `Net`:
      * `fc1`  -- h_a, out_features = 512. `fedspace_utils.local_training_fedspace`
                  reads `net.fc1.out_features` to size its prototype space.
      * `fc2`  -- h_c, the classification head. `fedspace_utils.synth_pretrain`
                  calls `net.fc2.reset_parameters()` to discard the synthetic head.
      * `fc_b` -- h_b, the second 512-unit FC layer, between fc1 and the head.

    Spatial dimensions, input 1x28x28:
        conv1 (k3,p1) -> 28x28 -> pool2 -> 14x14   (64 ch)
        conv2 (k3,p1) -> 14x14 -> pool2 ->  7x7    (128 ch)
        conv3 (k3,p1) ->  7x7  -> pool2 ->  3x3    (256 ch)
        flatten = 256 * 3 * 3 = 2304
    """


class _BasicBlockGN(nn.Module):
    """ResNet-18 basic block with GroupNorm(2, C) in place of BatchNorm,
    including the projection shortcut. No running buffers anywhere."""

    def __init__(self, in_channels, out_channels, stride=1):
        super(_BasicBlockGN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(2, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(2, out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                         stride=stride, bias=False),
                nn.GroupNorm(2, out_channels),
            )

    def forward(self, x):
        out = F.relu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        out = out + self.shortcut(x)
        out = F.relu(out)
        return out


class NetCIFAR100(nn.Module):
    """ResNet-18 trunk (CIFAR stem: 3x3 conv, stride 1, no maxpool) with
    GroupNorm(2, C) everywhere BatchNorm would be, BasicBlocks [2, 2, 2, 2]
    at 64/128/256/512. Head: avgpool -> fc1(512,512) -> LeakyReLU ->
    fc_b(512,512) -> LeakyReLU -> dropout -> fc2(512, num_classes).

    Layer names `fc1`, `fc_b`, `fc2` match `Net` / `NetEMNIST` for drop-in
    compatibility with FedSpace (`net.fc1.out_features`,
    `net.fc2.reset_parameters()`).
    """

    def __init__(self, num_classes=100):
        super(NetCIFAR100, self).__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1,
                               bias=False)
        self.gn1 = nn.GroupNorm(2, 64)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(512, 512)
        self.fc_b = nn.Linear(512, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def _make_layer(self, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(_BasicBlockGN(self.in_channels, out_channels, s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def encode(self, x):
        x = F.relu(self.gn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = F.leaky_relu(self.fc1(x))
        x = F.leaky_relu(self.fc_b(x))
        return x

    def forward(self, x):
        x = self.encode(x)
        x = F.dropout(x, training=self.training)
        x = self.fc2(x)
        return x


# ----------------------------------------------------------------------------
# ImageNet-pretrained init for NetCIFAR100 (--pretrained_init 1 only)
# ----------------------------------------------------------------------------
# torchvision ResNet18_Weights.IMAGENET1K_V1, expected next to the code files.
PRETRAINED_RESNET18_FILE = 'resnet18-f37072fd.pth'
PRETRAINED_RESNET18_URL = 'https://download.pytorch.org/models/resnet18-f37072fd.pth'


def load_imagenet_resnet18_convs(net):
    """Copy the layer1-4 conv weights of torchvision's ImageNet ResNet-18 into
    a NetCIFAR100, in place. Only these transfer: the BasicBlock convs and the
    1x1 projection shortcuts have identical shapes in both networks
    (torchvision `downsample.0` == our `shortcut.0`). Left as built:
      * stem conv1 (theirs 7x7 stride 2 + maxpool, ours 3x3 stride 1),
      * all GroupNorm affine params (theirs are BatchNorm, paired with
        running stats we do not have),
      * the head fc1 / fc_b / fc2.
    Consumes no RNG."""
    import os
    import torch

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        PRETRAINED_RESNET18_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f'--pretrained_init 1 needs {PRETRAINED_RESNET18_FILE} next to the '
            f'code files ({path}). Download: {PRETRAINED_RESNET18_URL}')
    src = torch.load(path, map_location='cpu', weights_only=True)

    sd = net.state_dict()          # tensors share storage with the parameters
    n_tensors, n_params = 0, 0
    with torch.no_grad():
        for name, t in sd.items():
            if not name.startswith('layer'):
                continue
            if not (name.endswith('conv1.weight') or name.endswith('conv2.weight')
                    or name.endswith('shortcut.0.weight')):
                continue
            src_name = name.replace('shortcut.0', 'downsample.0')
            if src[src_name].shape != t.shape:
                raise ValueError(f'shape mismatch {name}: ours {tuple(t.shape)} '
                                 f'vs checkpoint {tuple(src[src_name].shape)}')
            t.copy_(src[src_name])
            n_tensors += 1
            n_params += t.numel()
    n_total = sum(p.numel() for p in net.parameters())
    print(f'[pretrained_init] loaded {n_tensors} conv tensors '
          f'({n_params} of {n_total} params) from {PRETRAINED_RESNET18_FILE}')
    return net