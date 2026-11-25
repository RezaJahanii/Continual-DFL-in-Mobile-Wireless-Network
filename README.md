# Continual Decentralized FL under Mobility

The setting is decentralized federated learning (no server) where some clients move around a grid, and every client gets its own stream of tasks (new classes every phase). CSD-RMC tries to stop the forgetting this causes with two parts:
- **Pillar A:** each client distills the classes it has seen into a small synthetic bank (distribution matching) and rehearses it.
- **Pillar B:** mobile clients cache their neighbors' models and drop an averaged model off at the static clients they visit.

Datasets: MNIST, EMNIST-letters, CIFAR-100.

## Files
- `arguments.py`: entry point, all the flags are here
- `main_DFL.py`: training loop, MH consensus, evaluation
- `csd_mc.py`: CSD-RMC (both pillars)
- `synthetic_distillation.py`: distribution matching
- `sota_baselines.py`: Cached-DFL and Re-Fed
- `mobility_grid_model.py`: mobility / neighbors
- `models.py`, `utils.py`, `client_update.py`: models, data, local training

## Requirements
Python 3, PyTorch, torchvision, numpy. For CIFAR-100 with `--pretrained_init 1`, put `resnet18-f37072fd.pth` (torchvision ImageNet weights) next to `models.py`.

## Running
Defaults are the MNIST setting.

```bash
# vanilla DFL
python arguments.py --data_dir ./Dataset/

# CSD-RMC
python arguments.py --data_dir ./Dataset/ --CSD_RMC_Alt 1 --IPC 15 --rho_RMC 0.3 --cache_start_round_RMC 200

# baselines
python arguments.py --data_dir ./Dataset/ --SOTA 1 --Cached_DFL 1 --Cached_Cmax 2 --Cached_tau_max 20
python arguments.py --data_dir ./Dataset/ --SOTA 1 --Re_Fed 1 --IPC 15 --RF_lambda 0.5 --RF_s 20
```

For EMNIST add `--dataset EMNIST --classes_per_task 5`. For CIFAR-100:

```bash
python arguments.py --data_dir ./Dataset/ --dataset CIFAR100 --classes_per_task 20 --samples_per_class 400 \
  --test_ipc 100 --global_rounds 5000 --pretrained_init 1 --CSD_RMC_Alt 1 --IPC 15 --syn_aug 1 \
  --DM_iterations 5000 --rho_RMC 0.5 --cache_start_round_RMC 950
```

Ablations: `--rho_RMC 0` gives Pillar A only, `--IPC 0` gives Pillar B only.

Logs go to `logfiles/` and results (per-client, per-class accuracy) to `all_results/*.npz`.
