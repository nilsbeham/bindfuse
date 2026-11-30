#!/usr/bin/env python3
"""Verify the new pairwise modes: default is unchanged, each mode is sane."""
import sys, importlib.util, torch
spec = importlib.util.spec_from_file_location(
    "aff", "/home/nilsbeham/boltz_finetune/run_003_arch_verify/boltz_src/src/boltz/model/loss/affinity.py")
aff = importlib.util.module_from_spec(spec); spec.loader.exec_module(aff)

torch.manual_seed(0)
pred = torch.tensor([0.0, 0.5, 1.0, 2.0], requires_grad=True)
targ = torch.tensor([0.0, 0.1, 1.5, 3.0])
assays = ["A", "A", "A", "A"]
mask = torch.ones(4).bool()
ok = True

# --- 1. default must reproduce the shipped Huber-on-magnitude exactly
ref = aff.PairwiseDifferenceLoss(delta=0.5)
manual, n = 0.0, 0
h = aff.HuberAffinityLoss(delta=0.5, reduction='none')
for i in range(4):
    for j in range(i+1, 4):
        manual += h((pred[i]-pred[j]).unsqueeze(0), (targ[i]-targ[j]).unsqueeze(0)).item(); n += 1
got = ref(pred, targ, assays, mask=mask).item()
d = abs(got - manual/n)
print(f"default == shipped Huber:        {got:.6f} vs {manual/n:.6f}   delta {d:.2e}  "
      f"{'OK' if d < 1e-6 else 'FAIL'}")
ok &= d < 1e-6

# --- 2. every mode produces a finite loss and a real gradient
print(f"\n{'mode':>12} {'gap':>5} {'loss':>9} {'grad|pred|':>11} {'pairs used':>11}")
for mode in ("huber", "ranknet", "ranknet_w", "hinge"):
    for gap in (0.0, 1.0):
        p = pred.detach().clone().requires_grad_(True)
        L = aff.PairwiseDifferenceLoss(delta=0.5, mode=mode, min_gap=gap, margin=1.0)
        v = L(p, targ, assays, mask=mask)
        v.backward()
        gn = p.grad.abs().sum().item()
        used = sum(1 for i in range(4) for j in range(i+1,4)
                   if abs((targ[i]-targ[j]).item()) >= gap)
        fin = torch.isfinite(v).item() and gn > 0
        print(f"{mode:>12} {gap:>5.2f} {v.item():>9.4f} {gn:>11.4f} {used:>11}  "
              f"{'OK' if fin else 'FAIL'}")
        ok &= fin

# --- 3. the gap filter must actually drop the near-noise pairs
L0 = aff.PairwiseDifferenceLoss(delta=0.5, mode="hinge", min_gap=0.0)
L1 = aff.PairwiseDifferenceLoss(delta=0.5, mode="hinge", min_gap=1.0)
a, b = L0(pred, targ, assays, mask=mask).item(), L1(pred, targ, assays, mask=mask).item()
print(f"\ngap filter changes the loss:     {a:.4f} -> {b:.4f}   "
      f"{'OK' if abs(a-b) > 1e-6 else 'FAIL'}")
ok &= abs(a-b) > 1e-6

# --- 4. collapsed predictions: sign losses must still push, Huber must not
flat = torch.zeros(4, requires_grad=True)
print(f"\ncollapsed batch (all preds identical) -- gradient that pushes them apart:")
for mode in ("huber", "ranknet", "ranknet_w", "hinge"):
    f = flat.detach().clone().requires_grad_(True)
    L = aff.PairwiseDifferenceLoss(delta=0.5, mode=mode, margin=1.0)
    L(f, targ, assays, mask=mask).backward()
    print(f"{mode:>12}   loss-grad magnitude {f.grad.abs().sum().item():>8.4f}")

# --- 5. variance floor: zero when spread, positive when collapsed
import torch.nn.functional as F
for name, v in (("spread out", torch.tensor([0., 1., 2., 3.])), ("collapsed", torch.zeros(4))):
    pen = F.relu(0.5 - v.std()).item()
    print(f"variance floor 0.5, {name:<10}: penalty {pen:.4f}")


# ---------------------------------------------------------------- extras
print("\n--- listwise ---")
p = pred.detach().clone().requires_grad_(True)
L = aff.PairwiseDifferenceLoss(mode="listwise")
v = L(p, targ, assays, mask=mask); v.backward()
fin = torch.isfinite(v).item() and p.grad.abs().sum().item() > 0
print(f"listwise  loss {v.item():>8.4f}  grad {p.grad.abs().sum().item():>8.4f}  "
      f"{'OK' if fin else 'FAIL'}")
ok &= fin
# a perfectly ordered prediction must score better than a reversed one
good = aff.PairwiseDifferenceLoss(mode="listwise")(targ.clone(), targ, assays, mask=mask).item()
bad  = aff.PairwiseDifferenceLoss(mode="listwise")(-targ.clone(), targ, assays, mask=mask).item()
print(f"listwise  correct order {good:.4f}  <  reversed {bad:.4f}   "
      f"{'OK' if good < bad else 'FAIL'}")
ok &= good < bad

print("\n--- assay centring ---")
v = torch.tensor([1.0, 2.0, 3.0, 10.0])
c = aff.center_by_assay(v, ["A","A","A","B"], torch.ones(4).bool())
print(f"A=[1,2,3] -> {c[:3].tolist()}  (mean removed)   "
      f"{'OK' if abs(c[:3].mean().item()) < 1e-6 else 'FAIL'}")
print(f"B=[10] singleton -> {c[3].item()}   "
      f"{'OK' if c[3].item() == 0.0 else 'FAIL'}")
# adding a constant to one assay must not change the centred values
v2 = torch.tensor([1.0+5, 2.0+5, 3.0+5, 10.0])
c2 = aff.center_by_assay(v2, ["A","A","A","B"], torch.ones(4).bool())
same = torch.allclose(c[:3], c2[:3])
print(f"assay offset is invisible after centring   {'OK' if same else 'FAIL'}")
# gradient must still flow through centring
g = torch.tensor([1.0,2.0,3.0,10.0], requires_grad=True)
aff.center_by_assay(g, ["A","A","A","B"], torch.ones(4).bool()).abs().sum().backward()
print(f"gradient flows through centring: {g.grad.abs().sum().item():.4f}   "
      f"{'OK' if g.grad.abs().sum().item() > 0 else 'FAIL'}")

print("\nALL CHECKS PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
