"""Paths and the frozen experiment recipe.

Change a default here (and commit it) rather than overriding it on the command line, so that every
run in the paper uses the same recipe. Paths come from environment variables set in slurm/env.sh.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
RUNS_DIR = Path(os.environ.get("VLU_RUNS_DIR", PROJECT_DIR / "runs"))
DATA_DIR = Path(os.environ.get("VLU_DATA_DIR", PROJECT_DIR / "data"))
GOAL_DATASET = DATA_DIR / "libero_goal_no_noops_1.0.0_lerobot"

BASE_MODEL = os.environ.get("VLU_BASE_MODEL", "nvidia/GR00T-N1.6-3B")
EMBODIMENT = "libero_panda"
# Video decoder for the demos (AV1 videos). "pyav" (default) uses the FFmpeg bundled in the pinned av
# wheel, so it works on any node. "torchcodec" is GR00T's default but needs system FFmpeg libraries
# with an AV1 decoder. Do not use GR00T's "opencv" reader: it returns BGR frames (LIBERO gives RGB).
VIDEO_BACKEND = os.environ.get("VLU_VIDEO_BACKEND", "pyav")


@dataclass(frozen=True)
class VLAForgetConfig:
    """VLA-Forget (vlu/vlaforget.py). Values from the paper (Table 5) and the authors' code; PROVISIONAL
    until checked on GR00T."""

    # The paper's lower value (Table 5 and the code use 2e-4, its appendix also 5e-5). Calibration: 2e-4 lost the
    # retained task (A 0.00); 5e-5 forgot B (0.00) and kept A at 0.66 (24 Nov) and 0.64 (round 3), the best of
    # 1e-5 (forgot nothing), 2e-5 (A 0.08) and 2e-4. No rate both kept A and forgot B: on LIBERO-Goal the tasks
    # share one scene, so its perception stages cannot separate them (METHODS.md). In the main run as the paper's
    # method at its best calibrated value.
    lr: float = 5e-5
    lambda_forget: float = 0.7  # paper, OpenVLA setting (1.2 in the authors' small-model code)
    lambda_mismatch: float = 0.8
    lambda_feat: float = 0.7
    beta_kl: float = 0.5
    gamma: float = 1.0  # weight of the projector features in the feature loss (code default)
    alpha_ratio: float = 1.0
    top_k_vision: int = 2
    top_k_projector: int = 2
    top_k_reasoning: int = 3  # code default (paper: 3 or 4)
    vision_blocks: int = 4  # last SigLIP2 layers (of 27) that are candidates; the paper does not say
    lora_r: int = 16
    lora_alpha: float = 16.0
    stage_ratio: tuple = (60, 60, 90)  # vision / projector / reasoning share of the op's step budget
    max_grad_norm: float = 1.0
    selection_batches: int = 16  # batches for the layer-selection gradients (paper: whole set; code: 1)
    boundary_forget_pool: int = 256  # forget frames whose nearest retain frames form the boundary set
    boundary_retain_pool: int = 2048  # retain frames searched
    merge_tolerance: float = 0.01  # max relative change of a probe loss when merging the adapters; above it the op fails


@dataclass(frozen=True)
class Recipe:
    # --- Learning (L ops) -------------------------------------------------------------------------
    # CL-paper recipe (Liu et al. 2026, GR00T): lr 1e-4, batch 16, AdamW, wd 1e-5, cosine decay.
    # The optimizer and LR schedule restart at every op: each op is a fresh fine-tune of its parent.
    learn_steps: int = 10_000
    batch_size: int = 16
    lr: float = 1e-4
    weight_decay: float = 1e-5
    warmup_ratio: float = 0.05  # NVIDIA finetune.sh default
    max_grad_norm: float = 1.0  # NVIDIA TrainingConfig default
    # ER as in Liu et al.'s continual-GR00T: each L-op batch = batch_size frames of the new task +
    # batch_size frames from a fixed replay buffer of replay_per_task random frames per retained task
    # (their n_memories = 1000; None = all frames).
    replay_per_task: int | None = 1_000

    # --- Unlearning (U ops) -----------------------------------------------------------------------
    # Same step budget for every method (calibration round 2: the probe losses move most in the first
    # 250-500 steps).
    unlearn_steps: int = 1_000
    # Learning rate of each method that trains with one (VLA-Forget's is vlaforget.lr), set from the
    # calibration (CALIBRATION.md): the useful ranges are orders of magnitude apart (round 2: GA lost
    # the retained task at 3e-7, SalUn kept it at 1e-4). A method missing here is not calibrated yet:
    # its ops are refused (vlu.nodes.check_op) unless the op sets its own, e.g. "UB-ga@unlearn_lr=3e-7"
    # (the calibration's variants). SalUn: round 2, retained A at 1.00 and forgot B (0.00); round 3 confirmed it
    # (A 0.98, B 0.00). NPO-RT: round 3, 1e-5 kept A (1.00), forgot B (0.00) and brought B's probe loss to the
    # oracle's (2.70 vs 2.60); 3e-6 also forgot B but stopped short of the oracle (2.19); 3e-5 overshot (5.1).
    # (method, lr) pairs, not a dict: the recipe stays immutable and hashable.
    unlearn_lrs: tuple[tuple[str, float], ...] = (("salun", 3e-5), ("npo_rt", 1e-5))
    # The learning rate of one op: filled in by vlu.nodes.recipe_for from unlearn_lrs or the op's
    # override. Leave it None here (a value here would apply to every method; tests use that).
    unlearn_lr: float | None = None
    # Method hyperparameters (each paper's default, mapped to the flow-matching loss). SSD's are kept by
    # calibration round 2 (alpha 5, lambda 1, retain reference: A 1.00, B 0.00); NPO's beta is PROVISIONAL.
    npo_beta: float = 0.1  # NPO paper default; log-likelihood stand-in = -sum of squared FM errors of a chunk
    gu_rank: int = 2  # recent retain directions per tensor; memory = up to rank gradient buffers
    # GU on NPO-RT (vlu/gu_npo_rt.py), the authors' defaults (Lemutisme/geo-unlearning@bbe4d50,
    # configs/trainer/GeometricUnlearn.yaml and geometric.py): up to 8 retain directions per tensor (null_k),
    # refreshed every 2nd step (basis_update_every), on the last 3 blocks (auto_last_k_layers) plus the output
    # layers; the retain-tangent part of the forget update that is kept is capped at 0.5 x its
    # retain-orthogonal part (sign_cap_ratio). NPO's beta is npo_beta.
    gu_basis_k: int = 8
    gu_last_blocks: int = 3
    gu_refresh_every: int = 2
    gu_cap: float = 0.5
    gu_forget_weight: float = 1.5  # gamma in the authors' GeometricUnlearn.yaml
    gu_retain_weight: float = 1.0  # alpha; set gamma=1 for a matched NPO-RT control
    # "anchor": the released trainer's recovery with the anchor's gradient (calibration round 3; it diverged on
    # GR00T, vlu/gu_npo_rt.py). "separate": Algorithm 1 with one retain loss (g_f the forget loss's gradient,
    # g_r the retain FM loss's; the anchor only builds the basis), calibrated in round 4. The default stays
    # what round 3 ran until round 4 decides (vlu/nodes.py _FIELD_ADDED: older nodes ran "anchor").
    gu_recovery: str = "anchor"
    task_arithmetic_scale: float = 1.0  # theta0 - scale * (forget-fitted theta - theta0)
    rmu_layer: int = 0  # train only this DiT block; preserve the baseline checkpoint's full scope
    rmu_alpha: float = 100.0  # retain activation MSE weight; provisional on GR00T
    rmu_steering: float = 20.0  # norm of the fixed positive-uniform random target; provisional
    # Sharp MinMax: paper CIFAR-100 split and vanilla SAM settings; provisional for GR00T.
    # The forget partition: the weights with the "largest" forget gradients (the paper's App. E.2 and
    # section 4.2: "most salient to F") or the "smallest" (its Algorithm 1, "bottom 10%", and the authors'
    # generate_mask.py, which ranks ascending). The calibration tries both.
    sharp_select: str = "smallest"  # Algorithm 1 and released generate_mask.py; E.2 says largest
    # "adamw" (the released code's override) keeps two full AdamW states: about 50 GiB on GR00T, more than a
    # 48 GB GPU holds (toy estimate calibrated to the measured GA/NPO-RT peaks); "sgd" about 40 GiB.
    sharp_optimizer: str = "sgd"  # paper E.1
    sharp_momentum: float = 0.9
    # Adapted, not the paper's 5e-4 (its from-scratch CIFAR regularizer): with momentum .9 coupled SGD decay
    # shrinks every weight by lr * wd / (1 - momentum) per optimizer, two per step. At useful SGD rates on
    # GR00T (0.02-0.5, scripts/calibrate.py) 5e-4 would shrink the pretrained weights by 18% (lr 0.02) to 99%
    # (lr 0.5) over 1000 steps, swamping the unlearning signal. The repo's AdamW decay (1e-5, decoupled)
    # changes weights by about lr * 1e-5 per step, i.e. nothing; its SGD counterpart is 0.
    sharp_weight_decay: float = 0.0
    # Clip each phase's gradient at max_grad_norm, as the repo's other methods (the paper does not). Round 3
    # ran without: the forget phase's ascent of the unbounded FM loss ran away to NaN at every rate (at 2e-2,
    # smallest split, after A held and B's probe loss rose to 0.30 by step 350). Round 4 tries it on.
    sharp_clip: bool = False
    sharp_forget_fraction: float = 0.3
    sharp_alpha: float = 0.99
    sharp_rho: float = 0.1
    sharp_strength: float = 1.0
    sharp_adaptive: bool = False
    ssd_alpha: float = 5.0  # SSD official code: 10 for ResNet, 5 for ViT (transformers); dampen weights with I_forget > alpha * I_ref ...
    ssd_lambda: float = 1.0  # ... by the factor min(lambda * I_ref / I_forget, 1)
    # I_ref, the reference importance: "retain" = the retained tasks (default; METHODS.md section 4: the paper's
    # full-data importance is ~ the retain importance at its forget shares of 1-5%, not at ours of 0.2-0.45),
    # or "all" = all tasks the parent keeps, forget task included (the paper's literal D).
    ssd_reference: str = "retain"
    # ASSD (Schoepf, Foster & Brintrup 2024): alpha = the p-th percentile of I_forget / I_ref over the weights,
    # p = 100 - ln(1 + 100 * forget share of the frames); ssd_alpha is then ignored, lambda as set (ASSD: 1).
    ssd_adaptive: bool = False
    salun_keep: float = 0.5  # SalUn paper default: update the 50% most salient weights
    importance_batches: int = 64  # batches for SSD's Fisher importances and SalUn's saliency
    vlaforget: VLAForgetConfig = field(default_factory=VLAForgetConfig)

    # --- Bookkeeping ------------------------------------------------------------------------------
    num_workers: int = 8  # DataLoader processes building batches
    log_every: int = 50
    save_every: int = 2_500  # resumable checkpoint (weights + optimizer, ~20 GB, ~3 min to write)
    probe_every: int = 500  # flow-matching loss on a fixed batch of every task (L ops)
    unlearn_probe_every: int = 50  # the same for U ops, which are short
    probe_size: int = 32

    # --- Evaluation (LIBERO) ----------------------------------------------------------------------
    eval_episodes: int = 50  # one per fixed LIBERO initial state
    eval_max_steps: int = 300  # standard LIBERO-Goal limit (OpenVLA protocol)
    eval_wait_steps: int = 10  # no-op steps after reset so objects settle (standard)
    n_action_steps: int = 8  # actions executed from each predicted 16-step chunk (NVIDIA default)


RECIPE = Recipe()
assert len(dict(RECIPE.unlearn_lrs)) == len(RECIPE.unlearn_lrs), "unlearn_lrs names a method twice"
