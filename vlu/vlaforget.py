"""VLA-Forget (Ranjan & Polyzou 2026, arXiv 2604.03956) ported from OpenVLA to GR00T N1.6.

References: the paper, and the authors' code github.com/raviranjan-ai/VLA-Forget (commit ccb3c98),
whose VLA-Forget-main.py is the only script implementing the full staged method. This port follows
that script step by step and takes from the paper what the script simplifies (LoRA, gradient
clipping, nearest-neighbour boundary set).

Three stages, each: (1) score the candidate linear layers on the current model with forget and
retain gradients, keep the top-k; (2) put LoRA adapters on them (earlier adapters stay, frozen);
(3) train the adapters for the stage's step budget with four gradients combined by PCGrad:
    g1 = grad[ L_FM(retain) + beta * KL(theta0 || theta)(retain) ]
    g2 = grad[ -lambda_f * L_FM(forget) ]
    g3 = grad[ -lambda_m * KL(theta0 || theta)(forget) ]                       (mismatch)
    g4 = grad[ lambda_feat * (F(retain) + F(boundary)) ],  F = MSE(h_V, h_V0) + gamma * MSE(h_P, h_P0)
At the end every adapter is merged into its base weight. theta0 = the model before the op (frozen copy).

Mapping to GR00T (OpenVLA -> GR00T):
    stage 1 "late vision blocks"  -> linear layers of the last `vision_blocks` SigLIP2 encoder layers
           score phi = ||g_f|| / (||theta|| + eps) * (1 - cos(g_f, g_r))^alpha, top_k_vision
    stage 2 projector             -> linear layers of the vision-language projector (backbone mlp1)
           same score, top_k_projector
    stage 3 upper reasoning/action blocks -> linear layers of the trainable LLM layers and of the DiT
           (GR00T generates actions with the DiT); score Sig = ||g_f|| / (||g_r|| + eps), top_k_reasoning
    token cross-entropy  -> flow-matching loss L_FM
    KL between policies  -> mean squared difference of the two models' predicted velocities at the same
                            noisy action and timestep (the flow-model analogue of a KL between policies;
                            symmetric, so the KL's direction, theta0 first in both terms of the code, does not matter)
    h_V, h_P             -> vision tower output (post-layernorm), projector (mlp1) output

Choices where the paper and the authors' code differ or say nothing (recorded in vlaforget.json):
    - LoRA r=16, alpha=16, gaussian init on the selected layers (paper and the authors' OpenVLA script;
      VLA-Forget-main.py updates them directly)
    - both models run in eval mode (no dropout): GR00T's DiT has dropout 0.2, and with dropout the
      adapted model and the frozen copy draw different masks, so the KL terms would measure dropout
      noise rather than drift. Hence also no LoRA dropout (paper: 0.05).
    - PCGrad: shuffled order, projections onto the already-projected gradients, then the MEAN (code)
    - Adam without schedule (code), gradient clipping at 1.0 (paper)
    - selection gradients: averaged over `selection_batches` batches (paper: the whole set; code: 1 batch)
    - boundary set: for each frame of a random pool of forget frames, the retain frame with the most
      similar pooled vision features under theta0 (paper; the code uses random retain frames)
    - fixed stage budgets in the ratio 60/60/90 of the op's step budget; no early stopping and no
      layer expansion (the code has neither; the paper gives no thresholds)
    - no LM-head/action-token rows (OpenVLA-specific)
    - not resumable mid-op: an interrupted op restarts from the parent (it is short)
"""

from dataclasses import asdict
import json
import math
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from vlu import cost, lora
from vlu.config import Recipe
from vlu.data import Frames, OpBatches, make_sample
from vlu.drift.weights import LLM_LAYER, VISION_LAYER
from vlu.model import add_frozen_overrides, check_finite
from vlu.ops import OpContext, frozen_reference
from vlu.train import jsonl_logger, probe_losses

EPS = 1e-8
STAGES = ("vision", "projector", "reasoning")
# The merge check (merge_problem): a probe loss counts as changed by the merge only if it moved by more than
# cfg.merge_tolerance relative AND by more than MERGE_ABS_TOLERANCE; and every adapter's delta must survive the merge
# (MIN_RETAINED_DELTA). The merges of the main run of 7-11 Dec kept every delta (retained 1.000-1.0025) and moved the
# probe losses by 0.002-0.003 (bf16 rounding of the adapted vs the merged forward pass); the third request failed the
# purely relative 1% check on a small loss (task F: 0.0666 -> 0.0680, 2.05%). A merge that really loses the
# update (bf16 weights too coarse for the delta) keeps < 0.5 of it (tests/test_vlaforget.py).
MERGE_ABS_TOLERANCE = 0.01
MIN_RETAINED_DELTA = 0.9


# --- Where things are in GR00T N1.6 -------------------------------------------------------------



def candidates(model, trainable_names: set[str], vision_blocks: int) -> dict[str, list[str]]:
    """Linear layers each stage may select (names as in model.named_modules())."""
    linears = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    n_vision = 1 + max(int(m[1]) for n in linears if (m := VISION_LAYER.match(n)))
    trainable_llm = {int(m[1]) for n in trainable_names if (m := LLM_LAYER.match(n))}
    out = {
        "vision": [n for n in linears if (m := VISION_LAYER.match(n)) and int(m[1]) >= n_vision - vision_blocks],
        "projector": [n for n in linears if n.startswith("backbone.model.mlp1.")],
        "reasoning": [n for n in linears if ((m := LLM_LAYER.match(n)) and int(m[1]) in trainable_llm)
                      or n.startswith("action_head.model.")],
    }
    for stage, names in out.items():
        if not names:
            raise RuntimeError(f"VLA-Forget found no candidate layers for stage {stage!r}")
    return out


class Taps:
    """Forward hooks keeping the outputs VLA-Forget's losses need: vision features (h_V), projector
    features (h_P) and the predicted velocity."""

    def __init__(self, model):
        self.out = {}
        modules = {
            "vision": model.backbone.model.vision_model.vision_model.post_layernorm,
            "projector": model.backbone.model.mlp1,
            "velocity": model.action_head.action_decoder,
        }
        for name, module in modules.items():
            module.register_forward_hook(lambda _m, _i, output, name=name: self.out.__setitem__(name, output))


def paired_forward(model, ref, taps: Taps, ref_taps: Taps, inputs: dict):
    """Forward theta (with graph) and theta0 (no graph) on the same inputs with the same flow-matching
    noise and timesteps (the RNG state is replayed). Returns (theta's output, theta's taps, theta0's taps).
    The taps are emptied: an output kept there would keep its forward's whole graph (its saved activations)
    alive after the caller is done with it."""
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(inputs)
    mine = dict(taps.out)
    taps.out.clear()
    torch.set_rng_state(rng[0])
    torch.cuda.set_rng_state(rng[1])
    ref.train(model.training)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref(inputs)
    theirs = dict(ref_taps.out)
    ref_taps.out.clear()
    return out, mine, theirs


def velocity_kl(out: dict, mine: dict, theirs: dict) -> torch.Tensor:
    """KL stand-in between the two flow policies: masked mean squared velocity difference."""
    mask = out["action_mask"].float()
    horizon = mask.shape[1]
    diff = mine["velocity"][:, -horizon:].float() - theirs["velocity"][:, -horizon:].float()
    return (diff.square() * mask).sum() / mask.sum()


def feature_loss(mine: dict, theirs: dict, gamma: float) -> torch.Tensor:
    mse = torch.nn.functional.mse_loss
    return mse(mine["vision"].float(), theirs["vision"].float()) + gamma * mse(mine["projector"].float(), theirs["projector"].float())


# --- Gradients -------------------------------------------------------------------------------------


def flat_grad(loss: torch.Tensor, params: list, retain_graph: bool = False) -> torch.Tensor:
    """d loss / d params as one flat fp32 vector (zeros where the loss does not depend on a param)."""
    if not loss.requires_grad:
        return torch.zeros(sum(p.numel() for p in params), device=params[0].device)
    grads = torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).float().flatten() for p, g in zip(params, grads)])


def pcgrad(grads: list[torch.Tensor], generator: torch.Generator) -> tuple[torch.Tensor, int]:
    """PCGrad exactly as the authors' code: in a random order, project each gradient off every other
    (already projected) gradient it conflicts with; return the mean and the number of projections."""
    proj = [g.clone() for g in grads]
    order = torch.randperm(len(proj), generator=generator).tolist()
    conflicts = 0
    for i in order:
        for j in order:
            if i == j:
                continue
            dot = proj[i] @ proj[j]
            if dot < 0:
                proj[i] = proj[i] - dot / (proj[j] @ proj[j]).clamp_min(1e-12) * proj[j]
                conflicts += 1
    return torch.stack(proj).mean(dim=0), conflicts


def set_grads(params: list, flat: torch.Tensor) -> None:
    i = 0
    for p in params:
        p.grad = flat[i : i + p.numel()].view_as(p).to(p.dtype).clone()
        i += p.numel()


# --- Selection and boundary set -------------------------------------------------------------------


def selection_scores(ctx: OpContext, ref, taps, ref_taps, names: list[str], score: str, cfg, forget_slots, retain_slots,
                     stream: int, flops_unit: str = "selection") -> dict[str, float]:
    """Score candidate layers with the gradients of L_forget = L_FM(forget) and
    L_retain = L_FM(retain) + beta * KL (as the authors' code), averaged over cfg.selection_batches batches.

    Memory: the reasoning stage's candidates (top LLM layers + DiT) hold ~1.3B weights, so only one
    gradient-sized fp32 buffer exists at a time. Gradients are summed in place in p.grad (fp32 weights)
    or in an fp32 buffer (lower-precision weights), the same arithmetic as summing separate fp32 copies.
    The forget pass is then reduced to what the score needs (its norm, or for "ratio" the vectors, moved
    to CPU for the cosine) before the retain pass."""
    model = ctx.model
    params = {n: list(model.get_submodule(n).parameters()) for n in names}
    flat_params = [p for ps in params.values() for p in ps]
    candidate_ids = {id(p) for p in flat_params}
    others = [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in candidate_ids]
    if others:  # backward() below would also fill (and keep the graph for) their gradients
        raise RuntimeError(f"VLA-Forget selection: {len(others)} non-candidate parameters require gradients, e.g. {others[:3]}")
    for p in flat_params:
        p.requires_grad_(True)
        p.grad = None
    model.eval()  # see the module docstring: no dropout, so theta and theta0 compute alike

    def mean_gradients(kind: str, slots) -> list[torch.Tensor]:
        low = {id(p): torch.zeros_like(p, dtype=torch.float32) for p in flat_params if p.dtype != torch.float32}
        batch_end = time.monotonic()  # the op's cost (vlu/cost.py): each batch's compute, FLOPs and wait for data
        for inputs in ctx.batches(slots, cfg.selection_batches, stream=stream + (kind == "retain")):
            batch_start = time.monotonic()
            with cost.flops(flops_unit):
                out, mine, theirs = paired_forward(model, ref, taps, ref_taps, inputs)
                loss = out["loss"] if kind == "forget" else out["loss"] + cfg.beta_kl * velocity_kl(out, mine, theirs)
                loss.backward()  # only the candidates require gradients (checked above)
                for p in flat_params:
                    if id(p) in low and p.grad is not None:
                        low[id(p)] += p.grad.float()
                        p.grad = None
            del out, mine, theirs, loss
            cost.step_done(batch_start, flops_unit, len(inputs["action"]), batch_start - batch_end)
            batch_end = time.monotonic()
        sums = [low[id(p)] if id(p) in low else p.grad if p.grad is not None else torch.zeros_like(p, dtype=torch.float32)
                for p in flat_params]
        for p in flat_params:
            p.grad = None
        return sums

    def per_name(sums: list[torch.Tensor]):
        i = 0
        for name, ps in params.items():
            yield name, ps, torch.cat([t.flatten() for t in sums[i : i + len(ps)]]) / cfg.selection_batches
            i += len(ps)

    forget = mean_gradients("forget", forget_slots)
    if score == "ratio":  # the cosine needs both mean gradients: keep the forget ones on the CPU meanwhile
        forget_kept = {name: g.cpu() for name, _, g in per_name(forget)}
    else:
        forget_kept = {name: g.norm() for name, _, g in per_name(forget)}
    del forget
    retain = mean_gradients("retain", retain_slots)
    scores = {}
    for name, ps, g_r in per_name(retain):
        if score == "ratio":
            g_f = forget_kept[name].to(g_r.device)
            theta = torch.cat([p.detach().float().flatten() for p in ps])
            cos = float(g_f @ g_r / (g_f.norm() * g_r.norm()).clamp_min(1e-12))
            scores[name] = float(g_f.norm() / (theta.norm() + EPS)) * (1.0 - cos) ** cfg.alpha_ratio
        else:
            scores[name] = float(forget_kept[name] / (g_r.norm() + EPS))
    del retain
    for p in flat_params:
        p.requires_grad_(False)
    return scores


@torch.no_grad()
def boundary_set(ctx: OpContext, ref, ref_taps, forget_task: str, retain_tasks: tuple, cfg) -> tuple[list, dict]:
    """For each frame of a random pool of forget frames, the retain frame whose pooled vision features
    (theta0) are most similar (cosine). Saved in the node directory and reused by a rerun."""
    path = ctx.node.dir / "vlaforget_boundary.json"
    if path.exists():
        saved = json.loads(path.read_text())
        return [tuple(f) for f in saved["frames"]], saved["summary"]
    rng = np.random.default_rng([ctx.seed, 77])
    f_demos = ctx.demos[forget_task]
    n_forget = min(cfg.boundary_forget_pool, len(f_demos.index))
    forget_pool = [(forget_task, *f_demos.index[i]) for i in rng.choice(len(f_demos.index), n_forget, replace=False)]
    retain_pool = []
    for _ in range(cfg.boundary_retain_pool):
        letter = retain_tasks[rng.integers(len(retain_tasks))]
        retain_pool.append((letter, *ctx.demos[letter].index[rng.integers(len(ctx.demos[letter].index))]))

    was_training = ctx.processor.training
    ctx.processor.eval()
    ref.eval()

    def pooled(frames):
        feats = []
        for start in range(0, len(frames), 32):
            chunk = frames[start : start + 32]
            samples = [make_sample(ctx.processor, ctx.modality_configs, ctx.demos[l], e, s) for l, e, s in chunk]
            torch.manual_seed(0)
            with cost.flops("boundary"), torch.autocast("cuda", dtype=torch.bfloat16):
                ref(dict(ctx.processor.collator(samples)["inputs"]))
            # SigLIP2 packs all images of the batch into one sequence, (1, patches, C), image by image
            # (Eagle's extract_feature), and a sample's images are contiguous
            h = ref_taps.out["vision"].float().flatten(0, -2)
            if h.shape[0] % len(chunk):
                raise RuntimeError(f"{h.shape[0]} vision tokens for {len(chunk)} samples")
            feats.append(h.reshape(len(chunk), -1, h.shape[-1]).mean(dim=1))
        return torch.nn.functional.normalize(torch.cat(feats), dim=1)

    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):  # leave the global RNG as it was
        f_feats, r_feats = pooled(forget_pool), pooled(retain_pool)
    if was_training:
        ctx.processor.train()
    sims = f_feats @ r_feats.T
    best = sims.max(dim=1)
    frames = [retain_pool[j] for j in best.indices.tolist()]
    summary = {"forget_pool": len(forget_pool), "retain_pool": len(retain_pool), "distinct_frames": len(set(frames)),
               "mean_cosine": float(best.values.mean()), "tasks": {t: sum(f[0] == t for f in frames) for t in retain_tasks}}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")  # atomic: a rerun trusts an existing cache
    tmp.write_text(json.dumps({"summary": summary, "frames": frames}) + "\n")
    tmp.replace(path)
    return frames, summary


# --- The op ---------------------------------------------------------------------------------------


def merge_problem(before: dict, after: dict, retained: dict, tolerance: float) -> str | None:
    """Why the merged model is not the adapted one, or None. before/after: probe losses around the merge;
    retained: per merged weight, the fraction of the adapter's delta the merged weight holds."""
    changed = {t: (abs(after[t] - before[t]), abs(after[t] - before[t]) / max(abs(before[t]), 1e-12)) for t in before}
    moved = {t: c for t, c in changed.items() if c[1] > tolerance and c[0] > MERGE_ABS_TOLERANCE}
    if moved:
        t, (a, r) = max(moved.items(), key=lambda kv: kv[1][1])
        return f"merging the adapters changed the probe loss of {t} by {r:.2%} ({a:.4f}; > {tolerance:.0%} and > {MERGE_ABS_TOLERANCE})"
    lost = {n: f for n, f in retained.items() if f < MIN_RETAINED_DELTA}
    if lost:
        n, f = min(lost.items(), key=lambda kv: kv[1])
        return f"the merged weight {n} holds only {f:.0%} of its adapter's delta (< {MIN_RETAINED_DELTA:.0%})"
    return None


def stage_steps(total: int, ratio: tuple) -> list[int]:
    steps = [math.floor(total * r / sum(ratio)) for r in ratio]
    steps[-1] += total - sum(steps)
    return steps


def run(ctx: OpContext, probes: dict, recipe: Recipe, forget_task: str, retain_tasks: tuple, total_steps: int) -> dict:
    """Run VLA-Forget on ctx.model in place; afterwards the model has no adapters, its original
    requires_grad flags, and frozen overrides registered for the edited frozen weights."""
    cfg = recipe.vlaforget
    model, node = ctx.model, ctx.node
    log = jsonl_logger(node.dir / "train_log.jsonl")  # a rerun starts from the parent: fresh log
    flags = {n: p.requires_grad for n, p in model.named_parameters()}
    trainable = {n for n, f in flags.items() if f}
    ref = frozen_reference(model).eval()  # theta0; shares the frozen weights with the model
    taps, ref_taps = Taps(model), Taps(ref)
    model.requires_grad_(False)

    forget_slots = [(forget_task,)] * recipe.batch_size
    retain_slots = [retain_tasks] * recipe.batch_size
    with cost.phase("boundary"):  # phases of the op's cost (vlu/cost.py), inside its "train" phase
        boundary, boundary_summary = boundary_set(ctx, ref, ref_taps, forget_task, retain_tasks, cfg)
    cands = candidates(model, trainable, cfg.vision_blocks)
    top_k = {"vision": cfg.top_k_vision, "projector": cfg.top_k_projector, "reasoning": cfg.top_k_reasoning}
    report = {"config": asdict(cfg), "boundary": boundary_summary, "stages": {}}
    log({"step": 0, "stage": "start", "probe": probe_losses(model, probes)})

    adapters, done = {}, 0
    for s_index, (stage, steps) in enumerate(zip(STAGES, stage_steps(total_steps, cfg.stage_ratio))):
        started = time.time()
        # Earlier stages' adapters stay but are frozen, already while scoring: otherwise the scoring
        # passes would keep the graph down to the vision adapters (memory) and give them stale gradients.
        for a in adapters.values():
            a.lora_A.requires_grad_(False)
            a.lora_B.requires_grad_(False)
        with cost.phase("selection"):
            scores = selection_scores(ctx, ref, taps, ref_taps, cands[stage], "significance" if stage == "reasoning" else "ratio",
                                      cfg, forget_slots, retain_slots, stream=10 * s_index, flops_unit=f"selection:{stage}")
        chosen = sorted(scores, key=scores.get, reverse=True)[: top_k[stage]]
        new = lora.attach(model, chosen, cfg.lora_r, cfg.lora_alpha, dropout=0.0)
        adapters.update(new)
        params = [p for a in new.values() for p in (a.lora_A, a.lora_B)]
        optimizer = torch.optim.Adam(params, lr=cfg.lr)
        data = OpBatches(ctx.demos, {"forget": forget_slots, "retain": retain_slots, "boundary": Frames(boundary, recipe.batch_size)},
                         ctx.processor, ctx.modality_configs, seed=ctx.seed * 1000 + 500 + s_index, num_steps=steps)
        loader = DataLoader(data, batch_size=None, sampler=range(steps), num_workers=recipe.num_workers,
                            prefetch_factor=4, pin_memory=True, multiprocessing_context="fork")
        generator = torch.Generator().manual_seed(ctx.seed * 1000 + s_index)
        model.eval()  # no dropout (module docstring); gradients still flow
        window, window_steps, window_start = {}, 0, time.time()
        step_end = time.monotonic()  # when the loop last asked for a batch (vlu/cost.py: the wait for the next one)
        for step, batch in zip(range(steps), loader):
            step_start = time.monotonic()  # the step's own work, after its batch has arrived (vlu/cost.py)
            with cost.flops(f"train:{stage}"):
                out_f, mine_f, ref_f = paired_forward(model, ref, taps, ref_taps, batch["forget"])
                forget_fm, mismatch = out_f["loss"], velocity_kl(out_f, mine_f, ref_f)
                check_finite({"forget_fm": forget_fm, "mismatch": mismatch}, f"VLA-Forget {stage} step {step + 1}")
                g2 = flat_grad(-cfg.lambda_forget * forget_fm, params, retain_graph=True)
                g3 = flat_grad(-cfg.lambda_mismatch * mismatch, params)
                out_r, mine_r, ref_r = paired_forward(model, ref, taps, ref_taps, batch["retain"])
                retain_fm, retain_kl = out_r["loss"], velocity_kl(out_r, mine_r, ref_r)
                feat_r = feature_loss(mine_r, ref_r, cfg.gamma)
                check_finite({"retain_fm": retain_fm, "retain_kl": retain_kl, "feat_r": feat_r},
                             f"VLA-Forget {stage} step {step + 1}")
                # Memory: the last backward through a graph frees its saved activations. The feature loss reaches
                # only the vision / projector part, so it goes first; the FM + KL backward then frees the whole
                # graph (the other order kept the LLM + DiT activations alive into the next step and stage).
                g4 = flat_grad(cfg.lambda_feat * feat_r, params, retain_graph=True)
                g1 = flat_grad(retain_fm + cfg.beta_kl * retain_kl, params)
                # The feature loss depends on this stage's adapters only if they sit in the vision tower or the projector:
                # in the reasoning stage (LLM / DiT adapters, earlier ones frozen) its gradient is zero (feat_r has no
                # graph), so the boundary pass, needed there only for the logged loss, builds no graph either. The
                # same forward runs (same flow-matching noise drawn), so the weights are the same as with a graph.
                with torch.set_grad_enabled(feat_r.requires_grad):
                    out_m, mine_m, ref_m = paired_forward(model, ref, taps, ref_taps, batch["boundary"])
                feat_m = feature_loss(mine_m, ref_m, cfg.gamma)
                del out_m, mine_m, ref_m  # only feat_m is needed: drop the forward's LLM + DiT graph now
                check_finite({"feat_m": feat_m}, f"VLA-Forget {stage} step {step + 1}")
                g4 = g4 + flat_grad(cfg.lambda_feat * feat_m, params)
                g, conflicts = pcgrad([g1, g2, g3, g4], generator)
                set_grads(params, g)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm, error_if_nonfinite=True))
                optimizer.step()
                check_finite({str(i): p for i, p in enumerate(params)}, f"VLA-Forget {stage} updated adapters")
                optimizer.zero_grad(set_to_none=True)
            cost.step_done(step_start, f"train:{stage}", cost.frames(batch), step_start - step_end)

            metrics = {"forget_fm": forget_fm.item(), "mismatch": mismatch.item(), "retain_fm": retain_fm.item(),
                       "retain_kl": retain_kl.item(), "feat": (feat_r + feat_m).item(), "conflicts": conflicts, "grad_norm": grad_norm}
            # Nothing of this step's graphs outlives it (the next step, or the next stage's layer selection).
            del out_f, mine_f, ref_f, out_r, mine_r, ref_r, forget_fm, mismatch, retain_fm, retain_kl, feat_r, feat_m
            for k, v in metrics.items():
                window[k] = window.get(k, 0.0) + v
            done += 1
            window_steps += 1
            # Log and probe on the op's global step (as vlu/train.py), plus at the end of each stage.
            if done % recipe.log_every == 0 or step + 1 == steps:
                record = {"step": done, "stage": stage, **{k: v / window_steps for k, v in window.items()},
                          "steps_per_s": window_steps / (time.time() - window_start),
                          "peak_mem_gb": cost.peak_allocated_gb()}
                if done % recipe.unlearn_probe_every == 0 or step + 1 == steps:
                    record["probe"] = probe_losses(model, probes)
                log(record)
                window, window_steps, window_start = {}, 0, time.time()
            step_end = time.monotonic()
        top = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:10]
        report["stages"][stage] = {"steps": steps, "candidates": len(scores), "selected": chosen, "top_scores": top,
                                   "minutes": (time.time() - started) / 60}
        print(f"VLA-Forget stage {stage}: {steps} steps on {chosen}", flush=True)

    # Merge, and check that the merged model computes what the adapted model computed. The merge writes
    # into frozen weights, which theta0 shares: theta0 is not used from here on, so drop it first.
    del ref, ref_taps
    before = probe_losses(model, probes)
    with cost.phase("merge"):
        retained = lora.merge(model, adapters)
    after = probe_losses(model, probes)
    for name, p in model.named_parameters():
        p.requires_grad_(flags[name])
    overrides = sorted(set(retained) - trainable)
    add_frozen_overrides(model, overrides)
    rel = {t: abs(after[t] - before[t]) / max(abs(before[t]), 1e-12) for t in before}
    if not all(math.isfinite(v) for values in (before, after, rel) for v in values.values()):
        raise FloatingPointError("VLA-Forget merge produced non-finite probe losses or relative changes")
    report["merge"] = {"retained_delta_fraction": retained, "frozen_overrides": overrides, "probe_before": before,
                       "probe_after": after, "max_relative_change": max(rel.values()),
                       "max_absolute_change": max(abs(after[t] - before[t]) for t in before)}
    log({"step": done, "stage": "merged", "probe": after, "min_retained_delta": min(retained.values())})
    (node.dir / "vlaforget.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    problem = merge_problem(before, after, retained, cfg.merge_tolerance)
    if problem:
        # The merged model is not the model that was trained (e.g. bf16 weights lost the deltas): do not
        # save it as this node. vlaforget.json shows how much of each delta survived.
        raise RuntimeError(f"{problem}; see {node.dir / 'vlaforget.json'}")
    return report
