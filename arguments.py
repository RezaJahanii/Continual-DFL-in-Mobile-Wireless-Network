# -*- coding: utf-8 -*-
"""
Continual Decentralized Federated Learning under Mobility (Direction ii)
Argument parser and entry point.

Foundational scenario: conventional decentralized FL (local training ->
mobile movement -> Metropolis aggregation) over a Limitless-Task-Pool task
stream with synchronized task boundaries. MNIST, EMNIST, and CIFAR100.
"""
import argparse
import torch

from main_DFL import DFL_run


def arg_parser():
    parser = argparse.ArgumentParser()

    # ---- data / network ----
    parser.add_argument('--data_dir', type=str, default='./Dataset')
    parser.add_argument('--dataset', type=str, default='CIFAR100',
                        help="Dataset (MNIST, EMNIST, or CIFAR100).")
    parser.add_argument('--emnist_split', type=str, default='letters',
                        choices=['balanced', 'letters', 'digits'],
                        help="EMNIST split, used only when --dataset EMNIST. "
                             "'letters' = 26 classes (labels remapped to 0-based "
                             "on load; upper and lower case share a label), "
                             "'balanced' = 47, 'digits' = 10. Ignored for MNIST.")
    parser.add_argument('--test_ipc', type=int, default=100,
                        help="Test images PER CLASS in the global test loader "
                             "for EMNIST/CIFAR100, drawn class-balanced with a "
                             "dedicated RNG. Ignored for MNIST, which keeps its "
                             "fixed 5000-image slice.")
    parser.add_argument('--emnist_batch_size', type=int, default=128,
                        help="Mini-batch size for EMNIST local training. "
                             "Assigned to args.batch_size in the derived block "
                             "when --dataset EMNIST. MNIST keeps its "
                             "full-batch default of 100000 and is unaffected.")
    parser.add_argument('--local_steps', type=int, default=5,
                        help="Number of local SGD steps per global round for "
                             "EMNIST/CIFAR100. Caps the training loop so one "
                             "round stays a small, fixed amount of local "
                             "progress -- matching the single full-batch step "
                             "MNIST takes -- rather than a full epoch over the "
                             "loader. Ignored entirely for MNIST.")
    parser.add_argument('--syn_aug', type=int, default=0,
                        help="CIFAR-100 only. 1 = random crop (pad 4) + "
                             "horizontal flip on the synthetic-bank samples "
                             "at every local step (real batches untouched).")
    parser.add_argument('--pretrained_init', type=int, default=0,
                        help="CIFAR-100 only. 0 (default) = random init, "
                             "exactly as before. 1 = load the layer1-4 conv "
                             "weights of torchvision's ImageNet ResNet-18 "
                             "(resnet18-f37072fd.pth, next to the code) into "
                             "the shared initial NetCIFAR100 before it is "
                             "copied to every client. Stem conv, GroupNorm "
                             "and head stay as built. Run tags gain "
                             "_pretrained.")
    parser.add_argument('--chunk_size', type=int, default=384,
                        help="CIFAR100 only: max images per forward/backward "
                             "chunk in csd_mc._augmented_local_training, used "
                             "to keep the concatenated real+synthetic batch "
                             "within VRAM. Gradients are accumulated across "
                             "chunks to reproduce the full-batch gradient "
                             "exactly. Ignored for MNIST/EMNIST.")
    parser.add_argument('--num_clients', type=int, default=20,
                        help="Total number of clients N.")
    parser.add_argument('--num_movingClients', type=int, default=3,
                        help="Number of mobile clients.")
    parser.add_argument('--grid_size', type=int, default=18,
                        help="Side length of the G x G grid.")
    parser.add_argument('--Rc', type=int, default=3,
                        help="D2D communication radius (grid cells).")
    parser.add_argument('--Rm', type=int, default=5,
                        help="Max cells a mobile client moves per round (0 = static).")
    parser.add_argument('--movement_type', type=str, default='DAM_cluster_RmCnst',
                        choices=['DAM_cluster_RmCnst', 'rand_RmConstraint',
                                 'static', 'FC'],
                        help="Mobility pattern.")

    # ---- Limitless Task Pool (LTP) ----
    parser.add_argument('--num_tasks', type=int, default=5,
                        help="Number of synchronized task phases T.")
    parser.add_argument('--classes_per_task', type=int, default=20,
                        help="Classes drawn per client per phase, C.")
    parser.add_argument('--samples_per_class', type=int, default=400,      #300
                        help="Images sampled per drawn class per client per phase, K. "
                             "(CIFAR-100 has only 500 images/class.)")

    # ---- training ----
    parser.add_argument('--global_rounds', type=int, default=2000,  #1000
                        help="Total communication rounds (task boundaries at "
                             "n * global_rounds / num_tasks).")
    parser.add_argument('--batch_size', type=int, default=100000,
                        help="Local batch size (large => full-batch local step).")
    parser.add_argument('--lr_moving', type=float, default=0.1,
                        help="Learning rate for mobile clients.")
    parser.add_argument('--lr_static', type=float, default=0.1,
                        help="Learning rate for static clients.")
    parser.add_argument('--sojourn_rounds', type=int, default=1,
                        help="Move mobiles / refresh topology every this many rounds.")
    parser.add_argument('--concensus_rounds', type=int, default=1,
                        help="Number of consensus mixing rounds per global round.")

    # ---- experiment control ----
    parser.add_argument('--MRC_round', type=int, default=1,
                        help="Number of repeated (Monte-Carlo) runs to average over.")
    parser.add_argument('--eval_interval', type=int, default=10,
                        help="Evaluate every this many rounds.")
    parser.add_argument('--gpu', action="store_true")

    # ---- FedSpace adoption (Direction ii) ----
    # Single master switch. When 1, the COMPLETE FedSpace workflow runs:
    # synthetic pre-training + prototype transport/L_p + contrastive L_r + model momentum. 
    # There are NO per-component sub-flags.
    parser.add_argument('--FedSpace_ADPT', type=int, default=0,
                        help="Master switch for the (complete) FedSpace variant.")
    parser.add_argument('--lambda_p', type=float, default=0, #0.25
                        help="Ceiling weight on L_p.")
    parser.add_argument('--lambda_r', type=float, default=0.25,
                        help="Ceiling weight on L_r.")
    parser.add_argument('--rho', type=float, default=0.8,
                        help="Momentum blend: theta <- rho*MH + (1-rho)*own_prev.")
    parser.add_argument('--proto_n_aug', type=int, default=64,
                        help="Augmented prototype samples per replayed class.")
    parser.add_argument('--lambda_warmup', type=int, default=1,
                        help="Ramp L_p/L_r from 0 to ceiling over the first half of "
                             "the first task phase, then hold (1=on, 0=constant).")

    parser.add_argument('--FedSpace_Log', type=int, default=0,
                        help="Diagnostic logging for the FedSpace-adopted "
                             "variant. No-op unless --FedSpace_ADPT 1 is also "
                             "set; never alters numerical results (no RNG "
                             "consumption, no extra tensor ops when off).")

    # ---- Pillar A shared (Distribution Matching) — used by both CSD methods ----
    parser.add_argument('--IPC', type=int, default=15, #12
                        help="Synthetic images per class in D_k^{syn}.")
    parser.add_argument('--DM_iterations', type=int, default=1000,
                        help="Outer iterations for DM per distillation call.")
    parser.add_argument('--DM_lr_img', type=float, default=1.0,
                        help="LR on synthetic pixels in DM.")
    parser.add_argument('--DM_batch_real', type=int, default=256,
                        help="Real minibatch size per class in DM.")
    parser.add_argument('--synth_loss_mode', type=str, default='weighted',
                        choices=['concat', 'weighted'],
                        help="Pillar A loss form. 'concat' (default) pools "
                             "real+synth into one mean-reduced CE — the synth "
                             "share of the gradient is then set by IPC. "
                             "'weighted' uses L = CE_mean(real) + lambda_syn * "
                             "CE_mean(syn), decoupling rehearsal strength from "
                             "bank size.")
    parser.add_argument('--lambda_syn', type=float, default=1, #0.03
                        help="[weighted mode only] Weight on the synthetic CE "
                             "term. Synth share of the gradient is "
                             "lambda_syn/(1+lambda_syn). Default 0.03 "
                             "approximately reproduces 'concat' behaviour at "
                             "IPC=12.")
    parser.add_argument('--lambda_syn_ramp', type=int, default=0,
                        help="[weighted mode only] 0 (default) = lambda_syn is "
                             "fixed, exactly as before. 1 = ramp lambda_syn "
                             "linearly from 0, starting at the first round the "
                             "synthetic banks are non-empty, reaching "
                             "--lambda_syn at --lambda_syn_ramp_end_round, then "
                             "held flat. Prevents the discontinuous switch-on "
                             "of the synthetic loss term at the first task "
                             "boundary, which can diverge at large lambda_syn.")
    parser.add_argument('--lambda_syn_ramp_end_round', type=int, default=600,
                        help="[lambda_syn_ramp only] Round at which the ramp "
                             "reaches --lambda_syn. If this is <= the round the "
                             "banks first become non-empty, the ramp is skipped "
                             "and lambda_syn is used at full value.")
    parser.add_argument('--crash_log', type=int, default=0,
                        help="0 (default) = off, no diagnostics computed or "
                             "printed, behaviour bit-identical to before this "
                             "flag existed. 1 = log per-client L_real, L_syn, "
                             "grad-norm and weight-norm from the local SGD "
                             "step each round, to locate the origin of the "
                             "NaN divergence. Requires --IPC > 0.")
    parser.add_argument('--explosive_gradient_fix', type=int, default=1,
                        help="0 (default) = off, behaviour bit-identical to "
                             "before this flag existed. 1 = enable two "
                             "stability measures in augmented local SGD: (a) "
                             "convex normalization of the 'weighted' synth "
                             "loss, L = 1/(1+lambda)*CE(real) + "
                             "lambda/(1+lambda)*CE(syn), so the loss weights "
                             "sum to 1 at every lambda instead of 1+lambda "
                             "(the current form silently inflates the "
                             "effective learning rate with lambda); and (b) "
                             "gradient-norm clipping at --grad_clip_norm. "
                             "Applies to every method whose local step goes "
                             "through csd_mc._augmented_local_training, i.e. "
                             "CSD-RMC, CSD-RMC-Alt, CSD-RMC-Alt+MBG and "
                             "CSD-GD. Has no effect on the vanilla or "
                             "FedSpace paths, or when --IPC 0.")
    parser.add_argument('--probe_rng_isolated', type=int, default=0,
                        help="0 (default) = off, behaviour bit-identical to "
                             "before this flag existed. 1 = snapshot and "
                             "restore the global numpy RNG state around "
                             "probe-bank construction (CSD-GD and MBG), so "
                             "the bank consumes zero net draws from the "
                             "global stream. The probe bank itself is "
                             "unchanged; what changes is that per-phase "
                             "sample draws and the mobility trajectory are no "
                             "longer displaced. Required for a valid "
                             "--Maturity_Benefit_Gate_PB 1 vs 0 comparison, "
                             "and it also pairs CSD-GD with CSD-RMC-Alt on "
                             "task schedule, sample draws and trajectory.")
    parser.add_argument('--grad_clip_norm', type=float, default=50.0,
                        help="[explosive_gradient_fix only] Global L2 "
                             "gradient-norm ceiling applied after backward() "
                             "and before optimizer.step(). Clipping is a "
                             "no-op whenever the norm is already below this "
                             "value. Default 50.0: with convex normalization "
                             "active, instrumented runs show a network-wide "
                             "median grad-norm of ~2.5 and a p95 of ~5.9, so "
                             "50 is roughly an order of magnitude above "
                             "routine operation and acts purely as an "
                             "overflow guard rather than as a training "
                             "constraint.")

    # ---- CSD-RMC (Direction ii main method) ----
    parser.add_argument('--CSD_RMC', type=int, default=0,
                        help="Master switch for CSD-RMC (main).")
    parser.add_argument('--Cmax_RMC', type=int, default=5,
                        help="Max cache capacity per client.")
    parser.add_argument('--tau_max_RMC', type=int, default=50,
                        help="Max cache staleness (rounds).")
    parser.add_argument('--rho_RMC', type=float, default=0.3,
                        help="Blend coefficient for cache aggregation.")
    parser.add_argument('--rho_mode_RMC', type=str, default='fixed',
                        choices=['fixed', 'scheduled'],
                        help="Cold-start strategy for rho.")
    parser.add_argument('--cache_start_round_RMC', type=int, default=200,
                        help="[fixed mode] Round at which cache aggregation "
                             "activates (rho jumps to rho_RMC).")
    parser.add_argument('--warmup_end_round_RMC', type=int, default=200,
                        help="[scheduled mode] Round at which the ramp reaches "
                             "rho_RMC; rho is 0 at round 0, linear in between, "
                             "flat rho_RMC after.")

    # ---- CSD-RMC-Alt (mobile-side averaging, single static slot) ----
    parser.add_argument('--CSD_RMC_Alt', type=int, default=0,
                        help="Master switch for CSD-RMC-Alt. Reuses all "
                             "CSD-RMC hyperparameters; statics hold one "
                             "mobile-deposited averaged model.")

    # ---- Maturity-Benefit Gating on Pillar B (rides on CSD-RMC-Alt) ----
    # Single master switch: 0 => Pillar B behaves exactly as CSD-RMC-Alt.
    parser.add_argument('--Maturity_Benefit_Gate_PB', type=int, default=0,
                        help="Master switch for Maturity-Benefit Gating on "
                             "Pillar B. Requires --CSD_RMC_Alt 1. When 0, "
                             "Pillar B is byte-identical to CSD-RMC-Alt.")
    parser.add_argument('--comp_tau_RMC', type=float, default=0.5,
                        help="Per-class competence threshold on u in [0,1]. "
                             "Used by both gates (defines M_j and M_avg). "
                             "Named comp_* to avoid confusion with "
                             "--tau_max_RMC, which is a staleness bound.")
    parser.add_argument('--comp_kappa_RMC', type=float, default=0.15,
                        help="Maturity coverage fraction at INGEST; a donor is "
                             "admitted iff |M_j| > comp_kappa_RMC * "
                             "num_classes. NEGATIVE VALUE = gate exactly off "
                             "(ingest probing skipped entirely).")
    parser.add_argument('--comp_beta_RMC', type=float, default=0.05,
                        help="Benefit threshold at DEPOSIT on the normalized "
                             "score B(m,k). NEGATIVE VALUE = gate exactly off "
                             "(deposit probing skipped entirely).")
    parser.add_argument('--probe_ipc_RMC', type=int, default=60,
                        help="Probe-bank real samples per class for MBG.")

    # ---- CSD-GD (Gated Mobile Deposit) ----
    parser.add_argument('--CSD_GD', type=int, default=0,
                        help="Master switch for CSD-GD (Gated Mobile Deposit).")
    parser.add_argument('--GD_probe_ipc', type=int, default=20,
                        help="Probe-bank real samples per class.")
    parser.add_argument('--GD_tau', type=float, default=0.5,
                        help="Per-class competence threshold (u in [0,1]).")
    parser.add_argument('--GD_kappa', type=float, default=0.2,
                        help="Maturity coverage fraction; gate is "
                             "|M_m| > GD_kappa * num_classes.")
    parser.add_argument('--GD_beta', type=float, default=0.05,
                        help="Deposit threshold on the normalized benefit score.")
    parser.add_argument('--GD_rho', type=float, default=0.3,
                        help="Blend coefficient for the static slot (fixed scalar).")
    parser.add_argument('--GD_tau_max', type=int, default=50,
                        help="Max slot staleness (rounds) before the slot clears.")
    parser.add_argument('--GD_start_round', type=int, default=200,
                        help="Round at which Pillar B activates.")

    # ---- SOTA baselines (Cached-DFL, Re-Fed) ----
    parser.add_argument('--SOTA', type=int, default=0,
                        help="Master switch for the SOTA baselines (Cached-DFL, Re-Fed).")
    parser.add_argument('--Cached_DFL', type=int, default=0,
                        help="Run Cached-DFL (Wang et al., AAAI 2025). Requires --SOTA 1.")
    parser.add_argument('--Re_Fed', type=int, default=0,
                        help="Run Re-Fed (Li et al., CVPR 2024). Requires --SOTA 1. "
                             "Buffer size is storage-matched to the CSD bank: "
                             "M_k = --IPC x |classes client k has drawn so far|.")

    # ---- Cached-DFL ----
    parser.add_argument('--Cached_Cmax', type=int, default=10,
                        help="Cache capacity per client.")
    parser.add_argument('--Cached_tau_max', type=int, default=20,
                        help="Cache staleness tolerance, in rounds.")

    # ---- Re-Fed ----
    parser.add_argument('--RF_lambda', type=float, default=0.5,
                        help="Local/global balance of the PIM, in (0, 1). "
                             "Prox weight q = (1 - RF_lambda) / (2 * RF_lambda).")
    parser.add_argument('--RF_s', type=int, default=20,
                        help="PIM update iterations per task boundary; each is "
                             "one full pass over the candidate pool.")

    # ---- Pillar A diagnostic (offline, CIFAR-100 only; see pillarA_diag.py) ----
    # 1 => run ONLY the synthetic-quality probe and exit. DFL_run is never
    # called: no clients, no mobility, no consensus, no task stream.
    parser.add_argument('--PillarA_Diag', type=int, default=0,
                        help="1 = run the offline Pillar A diagnostic instead "
                             "of the DFL simulation.")
    parser.add_argument('--diag_DM_iters', type=str, default='0,1000,5000,20000',
                        help="Comma-separated DM iteration counts. 0 = the "
                             "random real images DM starts from.")
    parser.add_argument('--diag_epochs', type=int, default=1000,
                        help="Training epochs on each IPC-sized set.")
    parser.add_argument('--diag_full_epochs', type=int, default=200,
                        help="Training epochs on the full real pool.")
    parser.add_argument('--diag_eval_runs', type=int, default=3,
                        help="Training seeds per (set, arch, aug) cell.")
    parser.add_argument('--diag_train_lr', type=float, default=0.01,
                        help="SGD lr for diagnostic training (DM eval recipe).")
    parser.add_argument('--diag_batch', type=int, default=256,
                        help="Batch size for diagnostic training.")
    parser.add_argument('--diag_seed', type=int, default=0,
                        help="Seed for the class/sample draw and DM init.")
    parser.add_argument('--Resnet18_feature_extractor', type=int, default=0,
                        help="[PillarA_Diag only] 0 (default) = DM uses the "
                             "random ConvNet extractor, exactly as before. "
                             "1 = DM uses a freshly initialized NetCIFAR100 "
                             "(ResNet-18-GN, our local classifier) as the "
                             "random feature extractor, and only ResNet-18-GN "
                             "is trained/tested on the sets (no ConvNet).")

    return parser.parse_args()


args = arg_parser()
args.grid_size = (args.grid_size, args.grid_size)
args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# derived constraints
if args.movement_type == 'static':
    args.Rm = 0
    args.num_movingClients = 0

if args.movement_type == 'FC':
    args.Rm = 0
    args.Rc = args.grid_size[0] * 2
    args.num_movingClients = 0

if args.dataset == 'MNIST':
    args.lr_moving = 0.3
    args.lr_static = 0.3

if args.dataset == 'EMNIST':
    # NetEMNIST is ~60x larger than Net, and at C=5 a client holds
    # 5 * samples_per_class examples. Full-batch is not viable: the conv1
    # activations alone for 7500 images at 64x28x28 are ~1.9 GB before conv2
    # and conv3. Switch to mini-batch for EMNIST only; MNIST keeps
    # batch_size=100000, i.e. one full-batch step per round, unchanged.
    args.batch_size = args.emnist_batch_size
    # 0.05 is a starting point, not a tuned value -- confirm with the smoke
    # test before any campaign.
    args.lr_moving = 0.05
    args.lr_static = 0.05

if args.dataset == 'CIFAR100':
    args.batch_size = args.emnist_batch_size
    args.lr_moving = 0.05
    args.lr_static = 0.05


# ---- SOTA baseline guards ----
if args.SOTA == 1 and (args.Cached_DFL + args.Re_Fed) != 1:
    raise ValueError("--SOTA 1 requires exactly one of --Cached_DFL 1 or "
                     "--Re_Fed 1.")
if args.SOTA == 1 and (args.FedSpace_ADPT == 1 or args.CSD_RMC == 1
                       or args.CSD_RMC_Alt == 1 or args.CSD_GD == 1):
    raise ValueError("--SOTA 1 is mutually exclusive with --FedSpace_ADPT, "
                     "--CSD_RMC, --CSD_RMC_Alt, and --CSD_GD.")
if args.SOTA == 0 and (args.Cached_DFL == 1 or args.Re_Fed == 1):
    raise ValueError("--Cached_DFL / --Re_Fed require --SOTA 1.")
if args.SOTA == 1 and args.Re_Fed == 1:
    if not (0.0 < args.RF_lambda < 1.0):
        raise ValueError("--RF_lambda must be in (0, 1).")

if args.syn_aug == 1 and args.dataset != 'CIFAR100':
    raise ValueError("--syn_aug 1 is CIFAR-100 only.")

if args.pretrained_init == 1 and args.dataset != 'CIFAR100':
    raise ValueError("--pretrained_init 1 is CIFAR-100 only.")
if args.pretrained_init == 1 and args.FedSpace_ADPT == 1:
    raise ValueError("--pretrained_init 1 and --FedSpace_ADPT 1 both set the "
                     "initial model (FedSpace uses synth_pretrain); pick one.")


if args.PillarA_Diag == 1:
    from pillarA_diag import run_pillarA_diag
    run_pillarA_diag(args)
else:
    print(f'simulation is for {args.movement_type}')
    DFL_run(args)
    print('###################################################################################')
    print()
