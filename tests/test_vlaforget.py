"""Base-level checks of VLA-Forget's pieces (PCGrad, LoRA, frozen overrides) and of the whole op on a
fake model with GR00T N1.6's module layout.   python tests/test_vlaforget.py
"""
import copy
import dataclasses
import json
from types import SimpleNamespace

import stubs  # noqa: F401  (first: temp dirs + GR00T stand-ins)
import torch
from torch import nn

import vlu.data, vlu.vlaforget as vf
from vlu import lora
from vlu.config import RECIPE
from vlu.model import frozen_overrides, load_weights, save_weights, trainable_named_parameters
from vlu.nodes import Node
from vlu.ops import OpContext, plan_op

torch.manual_seed(0)

# --- 1. PCGrad known answers -----------------------------------------------------------------
g = [torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 1.0])]
seen = set()
for seed in range(20):
    out, conflicts = vf.pcgrad(g, torch.Generator().manual_seed(seed))
    seen.add((tuple(round(x, 6) for x in out.tolist()), conflicts))
assert seen == {((-0.25, 0.75), 1), ((0.5, 0.5), 1)}, seen
out, conflicts = vf.pcgrad([torch.tensor([1.0, 0.0]), torch.tensor([1.0, 1.0])], torch.Generator().manual_seed(0))
assert torch.allclose(out, torch.tensor([1.0, 0.5])) and conflicts == 0
print("1. PCGrad matches the hand-computed answers")

# --- 2. LoRA: identity at init, merge == adapter --------------------------------------------
lin = nn.Linear(16, 8).cuda()
x = torch.randn(5, 16, device="cuda")
holder = nn.Module(); holder.l = lin
ref_out = lin(x).detach().clone()
ad = lora.attach(holder, ["l"], r=4, alpha=4.0, dropout=0.0)
assert torch.equal(holder.l(x), ref_out), "fresh adapter must not change the output"
big = lora.attach(nn.ModuleDict({"l": nn.Linear(4096, 8).cuda()}), ["l"], r=16, alpha=16.0, dropout=0.0)["l"]
assert abs(big.lora_A.std().item() - 1 / 16) < 0.002 and abs(big.lora_A.mean().item()) < 0.002, "peft 'gaussian' init: A ~ N(0, 1/r^2)"
with torch.no_grad():
    ad["l"].lora_B.normal_()
adapted = holder.l(x).detach().clone()
retained = lora.merge(holder, ad)
assert isinstance(holder.l, nn.Linear) and list(retained) == ["l.weight"] and torch.allclose(holder.l(x), adapted, atol=1e-5)
assert abs(retained["l.weight"] - 1) < 1e-4, retained
# A bf16 weight cannot hold a delta far below its precision: merge must report the loss.
holder.l = nn.Linear(16, 8).cuda().to(torch.bfloat16)
ad = lora.attach(holder, ["l"], r=4, alpha=4.0, dropout=0.0)
with torch.no_grad():
    ad["l"].lora_B.fill_(1e-6)
assert lora.merge(holder, ad)["l.weight"] < 0.5
print("2. LoRA: gaussian init, identity at init, merged == adapted, retained delta 1 (fp32) / reported lost (bf16)")

# The merge check: the third request of the main run of 7-11 Dec (every delta kept; task F's small probe loss moved by
# 2.05% but 0.0014) is a faithful merge; a loss that really moves, or a lost delta, is not.
before = {"A": 1.4406, "B": 0.4104, "F": 0.0666, "H": 0.0747}
after = {"A": 1.4413, "B": 0.4107, "F": 0.0680, "H": 0.0755}
kept = {"v.fc2.weight": 1.0025, "dit.to_q.weight": 1.0}
assert vf.merge_problem(before, after, kept, 0.01) is None
assert "probe loss of B" in vf.merge_problem(before, {**after, "B": 0.45}, kept, 0.01)
assert "v.fc2.weight holds only 40%" in vf.merge_problem(before, after, {**kept, "v.fc2.weight": 0.4}, 0.01)
print("2b. merge check: rounding-level changes of small probe losses pass; a moved loss or a lost delta fails")

# --- 3. Fake GR00T-shaped model --------------------------------------------------------------
from fakes import Demos, Fake, P, Proc, collate, install, make_sample  # noqa: E402

install(vf)
demos = {t: Demos(t) for t in "ABC"}
proc = Proc()
probes = {t: collate([make_sample(None, None, demos[t], 0, s) for s in range(4)])["inputs"] for t in "ABC"}

recipe = dataclasses.replace(RECIPE, unlearn_steps=21, num_workers=2, log_every=5, batch_size=4,
                             vlaforget=dataclasses.replace(RECIPE.vlaforget, selection_batches=2, boundary_forget_pool=16,
                                                           boundary_retain_pool=32, top_k_vision=2, top_k_reasoning=3))
node = Node.from_path("vf", "LA/LB/LC/UB-vlaforget")
plan = plan_op(node, recipe)
assert plan.custom_train is not None and plan.steps == 21

model = Fake().cuda()
base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
flags_before = {n: p.requires_grad for n, p in model.named_parameters()}
ctx = OpContext(node, model, demos, proc, {"action": SimpleNamespace(delta_indices=list(range(16)))}, seed=0)

# Step-0 property: theta == theta0 -> both KL stand-ins exactly 0 (eval mode: no dropout mismatch).
ref = copy.deepcopy(model).eval(); taps, ref_taps = vf.Taps(model), vf.Taps(ref)
model.eval()
out, mine, theirs = vf.paired_forward(model, ref, taps, ref_taps, probes["A"])
assert vf.velocity_kl(out, mine, theirs).item() == 0.0 and vf.feature_loss(mine, theirs, 1.0).item() == 0.0
print("3. step 0: velocity KL and feature loss are exactly 0")
cands = vf.candidates(model, {n for n, f in flags_before.items() if f}, vision_blocks=4)
assert all(".encoder.layers." in n and int(n.split(".layers.")[1].split(".")[0]) >= 2 for n in cands["vision"])
assert cands["projector"] == ["backbone.model.mlp1.1", "backbone.model.mlp1.3"]
assert "backbone.model.language_model.model.layers.2.self_attn.q_proj" in cands["reasoning"]
assert not any("layers.0." in n or "layers.1." in n for n in cands["reasoning"] if n.startswith("backbone"))
print("4. candidates: late vision layers / mlp1 linears / trainable LLM layer + DiT:", {k: len(v) for k, v in cands.items()})


# selection_scores keeps one gradient-sized buffer (the reasoning stage ran out of memory on a 48 GB GPU
# in the calibration); its scores must equal those of the previous version, copied here, which kept
# separate fp32 sums of both passes. Two vision candidates are bf16 (as GR00T's frozen weights).
def previous_selection_scores(ctx, ref, taps, ref_taps, names, score, cfg, forget_slots, retain_slots, stream):
    model = ctx.model
    params = {n: list(model.get_submodule(n).parameters()) for n in names}
    flat_params = [p for ps in params.values() for p in ps]
    for p in flat_params:
        p.requires_grad_(True)
    sums = {}
    model.eval()
    for kind, slots in (("forget", forget_slots), ("retain", retain_slots)):
        total = [torch.zeros_like(p, dtype=torch.float32) for p in flat_params]
        for inputs in ctx.batches(slots, cfg.selection_batches, stream=stream + (kind == "retain")):
            out, mine, theirs = vf.paired_forward(model, ref, taps, ref_taps, inputs)
            loss = out["loss"] if kind == "forget" else out["loss"] + cfg.beta_kl * vf.velocity_kl(out, mine, theirs)
            grads = torch.autograd.grad(loss, flat_params, allow_unused=True)
            for t, g in zip(total, grads):
                if g is not None:
                    t += g.float()
        sums[kind] = total
    for p in flat_params:
        p.requires_grad_(False)
    scores, i = {}, 0
    for name, ps in params.items():
        k = len(ps)
        g_f = torch.cat([t.flatten() for t in sums["forget"][i : i + k]]) / cfg.selection_batches
        g_r = torch.cat([t.flatten() for t in sums["retain"][i : i + k]]) / cfg.selection_batches
        i += k
        if score == "ratio":
            theta = torch.cat([p.detach().float().flatten() for p in ps])
            cos = float(g_f @ g_r / (g_f.norm() * g_r.norm()).clamp_min(1e-12))
            scores[name] = float(g_f.norm() / (theta.norm() + vf.EPS)) * (1.0 - cos) ** cfg.alpha_ratio
        else:
            scores[name] = float(g_f.norm() / (g_r.norm() + vf.EPS))
    return scores


sel_model = Fake().cuda(); sel_model.load_state_dict(base_state)
for name in cands["vision"][:2]:
    sel_model.get_submodule(name).to(torch.bfloat16)
sel_ref = copy.deepcopy(sel_model).eval(); sel_taps, sel_ref_taps = vf.Taps(sel_model), vf.Taps(sel_ref)
sel_model.requires_grad_(False)  # as run() does before selecting
sel_ctx = OpContext(node, sel_model, demos, proc, ctx.modality_configs, seed=0)
forget_slots, retain_slots = [("C",)] * 4, [("A", "B")] * 4
for stage, kind in (("vision", "ratio"), ("projector", "ratio"), ("reasoning", "significance")):
    args = (sel_ref, sel_taps, sel_ref_taps, cands[stage], kind, recipe.vlaforget, forget_slots, retain_slots, 3)
    torch.manual_seed(5)  # the flow-matching noise comes from the global RNG: same draws for both versions
    new_scores = vf.selection_scores(sel_ctx, *args)
    torch.manual_seed(5)
    old_scores = previous_selection_scores(sel_ctx, *args)
    assert new_scores == old_scores, (stage, new_scores, old_scores)
    assert all(p.grad is None and not p.requires_grad for p in sel_model.parameters()), "gradients or flags left behind"
# Anything else that requires gradients (e.g. an earlier stage's adapter left unfrozen) is refused.
other = next(p for n, p in sel_model.named_parameters() if n.startswith("action_head."))
other.requires_grad_(True)
try:
    vf.selection_scores(sel_ctx, sel_ref, sel_taps, sel_ref_taps, cands["vision"], "ratio", recipe.vlaforget,
                        forget_slots, retain_slots, 3)
    raise AssertionError("selection_scores must refuse non-candidate parameters that require gradients")
except RuntimeError as e:
    assert "non-candidate" in str(e), e
other.requires_grad_(False)
print("4b. selection_scores with one gradient buffer: identical scores to the previous version (ratio and significance, "
      "fp32 and bf16 candidates); no gradients left on the model")

# --- 4. The whole op ---------------------------------------------------------------------------
model = Fake().cuda(); model.load_state_dict(base_state)
ctx.model = model
node.dir.mkdir(parents=True, exist_ok=True)
# Memory: no activation saved for backward may outlive its training step. A graph kept alive into the next
# step, or into the next stage's layer selection, doubled the memory on GR00T: the reasoning stage ran out of
# memory on a 48 GB GPU. Count the saved activations still held at every step's start and every selection.
import gc  # noqa: E402
saved = [0]


class Held:
    def __init__(self, t):
        self.t = t.detach()  # keeps the memory alive as autograd would; t itself could point back to its graph (a cycle)
        saved[0] += 1

    def __del__(self):
        saved[0] -= 1


held_at = {"selection": [], "step": []}  # at each stage's layer selection; at each training forward
with_graph = []  # at each training forward: whether it builds a graph
real_selection, real_forward = vf.selection_scores, vf.paired_forward
selecting = [False]


def counting_selection(*args, **kwargs):
    gc.collect()
    held_at["selection"].append(saved[0])
    selecting[0] = True
    try:
        return real_selection(*args, **kwargs)
    finally:
        selecting[0] = False


def counting_forward(*args):
    if not selecting[0]:
        gc.collect()
        held_at["step"].append(saved[0])
        with_graph.append(torch.is_grad_enabled())
    return real_forward(*args)


vf.selection_scores, vf.paired_forward = counting_selection, counting_forward
from vlu import cost  # noqa: E402
vf_meter = cost.Meter(source=cost.NoEnergy())
try:
    with torch.autograd.graph.saved_tensors_hooks(Held, lambda h: h.t), vf_meter.active():
        plan.custom_train(ctx, probes)
finally:
    vf.selection_scores, vf.paired_forward = real_selection, real_forward
# A training step is three forwards (forget, retain, boundary): each step and each selection starts with nothing held.
assert held_at["selection"] == [0, 0, 0] and len(held_at["step"]) == 3 * 21, held_at
assert held_at["step"][0::3] == [0] * 21, held_at["step"]
# Within a step, only loss-level pieces (at most 7 here) may stay while the next forward runs, never a forward's
# network graph (26-32 here: the retain pass's, when its FM + KL backward kept the graph for the feature loss).
assert max(held_at["step"]) <= 7, held_at["step"]
# The boundary pass (every third) builds a graph only where the feature loss has a gradient: vision and projector
# stages (6 + 6 steps), not the reasoning stage (9), whose LLM / DiT adapters come after the features.
assert with_graph[0::3] == with_graph[1::3] == [True] * 21 and with_graph[2::3] == [True] * 12 + [False] * 9, with_graph
# The op's cost (vlu/cost.py): its own phases, each training step timed, the probes apart
counts = {n: ph["count"] for n, ph in vf_meter.phases.items()}
assert counts["boundary"] == 1 and counts["selection"] == 3 and counts["merge"] == 1 and counts["probe"] >= 3, counts
# steps per stage (6, 6, 9), the FLOP-counted first one of each untimed; each stage's step and selection counted apart
selection = {f"selection:{st}": 2 * recipe.vlaforget.selection_batches - 1 for st in vf.STAGES}  # forget + retain batches
assert {g: len(e["seconds"]) for g, e in vf_meter.steps.items()} == {"train:vision": 5, "train:projector": 5, "train:reasoning": 8,
                                                                      **selection}, {g: len(e["seconds"]) for g, e in vf_meter.steps.items()}
assert {u: f["calls"] for u, f in vf_meter.flops.items()} == {
    "boundary": 2, **{f"selection:{st}": 2 * recipe.vlaforget.selection_batches for st in vf.STAGES},
    **{f"train:{st}": n for st, n in zip(vf.STAGES, (6, 6, 9))}}, vf_meter.flops
assert all(f["per_call"] > 0 for f in vf_meter.flops.values()) and vf_meter.steps["train:vision"]["frames"] == 3 * recipe.batch_size
report = json.loads((node.dir / "vlaforget.json").read_text())
assert not any(isinstance(mod, lora.LoRALinear) for mod in model.modules()), "adapters left in the model"
assert {n: p.requires_grad for n, p in model.named_parameters()} == flags_before, "requires_grad flags not restored"
sel = {s: report["stages"][s]["selected"] for s in vf.STAGES}
assert all(n in cands[s] for s in vf.STAGES for n in sel[s]) and [report["stages"][s]["steps"] for s in vf.STAGES] == [6, 6, 9]
ov = frozen_overrides(model)
assert ov and all(n.startswith(("backbone.model.vision_model", "backbone.model.mlp1")) for n in ov), ov
assert report["merge"]["max_relative_change"] < 0.01, report["merge"]   # bf16 rounding of probe forward passes
assert all(abs(r - 1) < 1e-3 for r in report["merge"]["retained_delta_fraction"].values()), "fp32 fake weights keep the whole delta"
# Exact check in fp32 (no autocast): a model with adapters on every stage's layers == the merged model.
m2 = Fake().cuda(); m2.load_state_dict(base_state); m2.eval()
ads = lora.attach(m2, cands["vision"][:2] + cands["projector"] + cands["reasoning"][:3], r=4, alpha=4.0, dropout=0.0)
with torch.no_grad():
    for a in ads.values():
        a.lora_B.normal_(std=0.05)
torch.manual_seed(1); before_fp32 = m2(probes["B"])["loss"].item()
lora.merge(m2, ads)
torch.manual_seed(1); after_fp32 = m2(probes["B"])["loss"].item()
assert abs(before_fp32 - after_fp32) < 1e-5 * abs(before_fp32), (before_fp32, after_fp32)
after_state = model.state_dict()
changed = {k for k in base_state if not torch.equal(base_state[k], after_state[k])}
assert changed == set(report["merge"]["retained_delta_fraction"]), (changed, report["merge"]["retained_delta_fraction"])
log = [json.loads(l) for l in open(node.dir / "train_log.jsonl")]
assert log[0]["stage"] == "start" and log[-1]["stage"] == "merged" and any(r.get("conflicts", 0) > 0 for r in log)
# Logged on the op's global step (every log_every = 5) and at each stage end (6, 12, 21), as vlu/train.py.
assert [r["step"] for r in log if "stage" in r and r["stage"] in vf.STAGES] == [5, 6, 10, 12, 15, 20, 21], [r["step"] for r in log]
print("5. op: selections", sel, "; no saved activation outlives its step (nor reaches the next selection)")
print("   adapters merged, flags restored, overrides", sorted(ov), "merge rel. change", report["merge"]["max_relative_change"])

# --- 5. Save/load round trip with frozen overrides --------------------------------------------
path = node.dir / "weights.safetensors"
save_weights(model, path)
from safetensors import safe_open
keys = set(safe_open(str(path), "pt").keys())
assert keys == set(trainable_named_parameters(model)) | ov
fresh = Fake().cuda(); fresh.load_state_dict(base_state)
load_weights(fresh, path)
assert all(torch.equal(fresh.state_dict()[k], after_state[k]) for k in after_state) and frozen_overrides(fresh) == ov
child = node.dir / "child.safetensors"; save_weights(fresh, child)   # a descendant carries the overrides forward
assert set(safe_open(str(child), "pt").keys()) == keys
bad = Fake().cuda(); bad.action_head.vlln.requires_grad_(False)
try:
    load_weights(bad, path); raise AssertionError("loading into a different trainable scope must fail")
except ValueError:
    pass
print("6. weights: trainable + frozen overrides saved, reloaded exactly, carried to descendants; scope mismatch rejected")

# --- 6. The global RNG is the same whether the boundary set is computed or read from its cache ------
node3 = Node.from_path("vf_rng", "LA/LB/LC/UB-vlaforget"); node3.dir.mkdir(parents=True)
m3 = Fake().cuda(); m3.load_state_dict(base_state)
ref3 = copy.deepcopy(m3).eval(); ref3_taps = vf.Taps(ref3)
ctx3 = OpContext(node3, m3, demos, proc, ctx.modality_configs, seed=0)
states = []
for _ in range(2):  # first call computes and caches, second reads the cache
    torch.manual_seed(123)
    frames, _ = vf.boundary_set(ctx3, ref3, ref3_taps, "B", ("A", "C"), recipe.vlaforget)
    states.append((torch.get_rng_state(), torch.cuda.get_rng_state(), frames))
assert torch.equal(states[0][0], states[1][0]) and torch.equal(states[0][1], states[1][1]) and states[0][2] == states[1][2]
print("7. boundary set: same frames and same global RNG state whether computed or cached")

# --- 7. A merge that changes the model beyond the tolerance fails the op -----------------------------
strict = dataclasses.replace(recipe, vlaforget=dataclasses.replace(recipe.vlaforget, merge_tolerance=1e-12))
merge_abs_tolerance, vf.MERGE_ABS_TOLERANCE = vf.MERGE_ABS_TOLERANCE, 0.0  # any change counts (restored below)
node4 = Node.from_path("vf_tol", "LA/LB/LC/UB-vlaforget"); node4.dir.mkdir(parents=True)
m4 = Fake().cuda(); m4.load_state_dict(base_state)
try:
    plan_op(node4, strict).custom_train(OpContext(node4, m4, demos, proc, ctx.modality_configs, seed=0), probes)
    raise AssertionError("a merge beyond the tolerance must fail the op")
except RuntimeError as e:
    assert "merging the adapters changed the probe loss of" in str(e), e
finally:
    vf.MERGE_ABS_TOLERANCE = merge_abs_tolerance
print("8. merge beyond tolerance -> the op fails (node not saved)")
print("ALL VLA-FORGET CHECKS PASSED")
