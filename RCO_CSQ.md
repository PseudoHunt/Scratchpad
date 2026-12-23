# CLAUDE_TASK_CONT_RCO.md: continuous RCO, first experiments

You have no other context. Everything you need is in this file and in the repo.
Read `CLAUDE.md` section 5 (working rules) and `HANDOFF.md` section 1 (environment) first. Then follow this file in order.
This file is the authority for this task. Stop at every gate that says STOP.

## 0. Goal in three sentences
We quantise Llama-3.2-1B to 4-bit weights and entropy-code them. Today every layer uses the same step-width multiplier
(1.4x on the searched scale). This task tests whether choosing **one multiplier per weight matrix**, at the same total
entropy, lowers perplexity, and it tests a new way to choose them ("continuous RCO").

Number to beat (seed 0, A30, `results/runs/local_w4_step1.4_s0`):
wiki2 **10.943**, c4-new 17.361, ideal 3.389 bpw, Huffman **3.427** bpw.

## 1. Background you need
- Earlier RCO runs in this repo picked one of 5 widths per layer from a solved option database
  (`STEP_RCO.md`, branches `step-width-rco`, `experiment/rd-bank`). None beat uniform 1.4x.
- Suspected reason: every option in that database was solved against inputs from an all-1.4x model, so the search
  favours 1.4x. Not proven. Do not spend time on it in this task.
- New method: each matrix `i` has one real knob `theta_i = log(multiplier)`. The search rounds weights to nearest (no
  solver call), so a new `theta` costs one re-round. Entropy is a hard budget: after every Adam step all knobs shift by
  one common amount until the entropy table matches the budget. One backward pass gives `dL/dtheta_i` for all 112
  matrices: `sum(dL/dWq * (Wq - W))`, with `Wq - grid centre` for clipped weights. Each pass uses a random grid offset
  per group (dither). The real solver (TurboBoA) runs once at the end at the chosen multipliers.
- Kill gate: from the gradients at the uniform point, `1 - geometric mean / mean` of "loss paid per bit saved" over
  layers. It is a ceiling on the gain. In CPU tests it over-predicted (68 % predicted, 48 % obtained).
- Status of the code: tested on CPU only (toy network, tiny random Llama). **Never run on a GPU or on the real model.**
  Expect first-run problems. Section 9 says what you may change.

## 2. Setup (10 min)
```bash
cd $NB_ROOT && git fetch origin && git checkout -b cont-rco origin/step-width-rco
cp /path/to/this/file CLAUDE_TASK_CONT_RCO.md
python - <<'PY'                      # writes the three files of the appendix, exactly
import re, pathlib
t = pathlib.Path("CLAUDE_TASK_CONT_RCO.md").read_text()
for path, body in re.findall(r"<!-- FILE: (\S+) -->\n````python\n(.*?)\n````", t, flags=re.S):
    pathlib.Path(path).write_text(body + "\n"); print("wrote", path, len(body.splitlines()) + 0, "lines")
PY
sha256sum scripts/cont_manifold.py scripts/rco_cont.py check_cont_rco.py     # must match section 10
python check_cont_rco.py                                                     # CPU, about 1 min
```
`check_cont_rco.py` must end with `all checks passed`. Expected lines (small numeric drift is fine, the asserts decide):
gradient correlation 0.999, retraction on budget, toy loss about 48 % lower, control toy under 10 %.
If it fails, STOP and report. Do not go on with a broken core.

Commit the three files and this brief. Then:
```bash
source env.sh; export OUT=$NB_ROOT/results/cont_rco; mkdir -p $OUT; nvidia-smi     # the GPU must be idle; one job at a time
```
`results/cont_rco/` is not git-ignored. Never `git add` any `.npz` or `.pt` file.

## 3. Inputs (0 to 60 min)
**3a. Searched scales at 1.0x.** The search needs the solver's own scales. Use the first directory that has 112
`layers.*.npz` files: `results/step_rco/db/x1.0`, `results/rd_bank_s0/db/x1.0`. If neither exists:
```bash
scripts/run.sh cont_x1.0_s0 0 4 --scale_mult 1.0            # about 30 min; dumps land in results/runs/cont_x1.0_s0
```
```bash
export X10=<that directory>; ls $X10/layers.*.npz | wc -l    # 112
```
**3b. Same-GPU baseline.** If `results/runs/local_w4_step1.4_s0/layers.00.mlp.down_proj.npz` exists, this is the machine
that made the baseline; reuse it. Otherwise rerun it here (PPL differs by about 0.02 across GPUs):
```bash
scripts/run.sh cont_uni1.4_s0 0 4 --scale_mult 1.4           # about 30 min
```
Call its numbers `UNI_s0` (wiki2, c4-new, ideal, Huffman).

**3c. Search windows.** 112 calibration windows for gradients, 16 WikiText *validation* windows for reporting:
```bash
cd $NB_ROOT/turboboa
python - $OUT 0 "$LLAMA_PATH" <<'PY'
import sys, torch
from datasets import load_dataset
from transformers import AutoTokenizer
out, seed, model = sys.argv[1:4]
seq = torch.load(f"cache/calib_llama_wikitext2_128_2048_{seed}.cache", map_location="cpu", weights_only=True)
assert len(seq) == 128
tok = AutoTokenizer.from_pretrained(model)
ids = tok("\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")["text"]), return_tensors="pt").input_ids
assert ids.shape[1] >= 16 * 2048
torch.save(seq[:112] + [(x.clone(),) for x in ids[:, :16 * 2048].split(2048, dim=1)], f"{out}/search_s{seed}.pt")
PY
```
If the validation split cannot be loaded offline, use the calibration cache itself as `--calib` (its last 16 windows
become the held-out set) and say so in the results file.

## 4. Smoke test on the GPU (5 min)
```bash
cd $NB_ROOT/turboboa
python -u ../scripts/rco_cont.py --model "$LLAMA_PATH" --calib $OUT/search_s0.pt --out $OUT/smoke \
  --scales dump $X10 --base 1.4 --max_mult 2.5 --steps 2 --g 1 --gate_passes 2 --grid 9 2>&1 | tee $OUT/smoke.log
```
Check and write down:
- it finishes and writes `result.json`, `multipliers.json`, `layer_options.json`. If it stops on the scale-shape
  assert, print the shapes in the dump and reshape to `[d_out, n_groups]` (this counts as a make-it-run fix);
- `112 matrices, 973...` weights (about 0.97e9);
- peak GPU memory (`nvidia-smi` while it runs) and seconds per backward pass;
- `uniform` ideal bpw, next to the solver's 3.389. It is round-to-nearest on the same scales, so it will not be
  identical. If it is off by more than 0.08, note it and go on; section 7 matches the real rate;
- `share of grid cells where cost goes UP` is below 0.02. If not, report it; the retraction assumes cost falls as the
  step widens.

Out of memory: see section 9.

## 5. Kill gate (10 min)
```bash
python -u ../scripts/rco_cont.py --model "$LLAMA_PATH" --calib $OUT/search_s0.pt --out $OUT/gate_s0 \
  --scales dump $X10 --base 1.4 --max_mult 2.5 --gate_only 2>&1 | tee $OUT/gate_s0.log
```
Read the line `KILL GATE: predicted loss drop at equal entropy X %  (matrices with a non-positive slope carry Y %)`.
- `Y > 30`: the gradients are too noisy. Rerun once with `--gate_passes 64 --out $OUT/gate_s0_64`. If `Y` is still
  above 30, **STOP** and report.
- `X < 15`: **STOP**. Per-layer widths cannot pay on this model. Write the results file and report.
- Otherwise go on.

Record `X`, `Y`, the uniform held-out KL, and the "loss paid per bit saved, by layer type" line.

## 6. Search (45 min)
```bash
for S in 0 1; do
python -u ../scripts/rco_cont.py --model "$LLAMA_PATH" --calib $OUT/search_s0.pt --out $OUT/search_s0_r$S \
  --scales dump $X10 --base 1.4 --max_mult 2.5 --steps 150 --g 4 --lr 0.02 --seed $S 2>&1 | tee $OUT/search_s0_r$S.log
done
```
`--seed` here is the search's own randomness (windows, dither). Both runs use calibration seed 0.

Gate, from the last lines `uniform`, `water-fill`, `continuous RCO` (held-out KL, round-to-nearest weights):
- `continuous RCO` KL is at most 0.90 x `uniform` KL in **both** runs, and
- the two runs agree: Pearson correlation of the 112 log-multipliers in `multipliers.json` is at least 0.7.

If either fails, **STOP** and report (include both KL triples and the correlation). Do not tune `--lr` or `--steps` to
pass. One exception: if the `held_kl` values in the log are still falling at step 150, run once more with
`--steps 300` and judge that run.

## 7. Real solves at matched rate (2 to 3.5 hours)
Use `search_s0_r0`.
```bash
cd $NB_ROOT
scripts/run.sh cont_rco_s0 0 4 --layer_options $OUT/search_s0_r0/layer_options.json
scripts/run.sh cont_wf_s0  0 4 --layer_options $OUT/search_s0_r0/layer_options_waterfill.json    # ablation: one closed-form step
```
**Rate matching, for each arm.** A run counts only if its Huffman bpw is within **0.02** of `UNI_s0`'s. The search priced bits with
round-to-nearest codes, so the solved model can land off. If it does, scale every multiplier by one constant and solve
again. This is tuned on rate only, never on PPL. At most 2 adjustments per arm.
```bash
python - $OUT/search_s0_r0/layer_options.json $OUT/cont_rco_s0_adj1.json <H_RUN> <H_UNI> <<'PY'
import json, sys
src, dst, h_run, h_uni = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
c = 2 ** (h_run - h_uni)                       # too many bits -> c > 1 -> wider steps
o = json.load(open(src))
for v in o.values():
    v["scale_mult"] = max(1.0, v["scale_mult"] * c)
json.dump(o, open(dst, "w"), indent=1); print("scaled by", c)
PY
scripts/run.sh cont_rco_s0_adj1 0 4 --layer_options $OUT/cont_rco_s0_adj1.json
```
**Calibration seed 1.** Only if `cont_rco_s0` is at least 0.05 wiki2 PPL below `UNI_s0` at matched rate. Otherwise the
verdict is FAIL; skip seed 1.
```bash
scripts/run.sh cont_uni1.4_s1 1 4 --scale_mult 1.4                       # also creates the seed-1 calibration cache
# build $OUT/search_s1.pt with the 3c snippet, seed argument 1
cd turboboa && python -u ../scripts/rco_cont.py --model "$LLAMA_PATH" --calib $OUT/search_s1.pt --out $OUT/search_s1_r0 \
  --scales dump $X10 --base 1.4 --max_mult 2.5 --steps 150 --g 4 --lr 0.02 2>&1 | tee $OUT/search_s1_r0.log; cd ..
scripts/run.sh cont_rco_s1 1 4 --layer_options $OUT/search_s1_r0/layer_options.json      # then rate matching as above
```
The seed-1 search reuses the seed-0 scale dump `$X10`. That is a small mismatch and is accepted; note it.

**Decision rule** (wiki2 PPL, same GPU, Huffman within 0.02 of the uniform run of the same seed):

| verdict | condition |
|---|---|
| PASS | `cont_rco` is at least **0.10** below uniform on both seeds, and c4-new is not more than 0.05 worse on either |
| PARTIAL | at least 0.05 below uniform on both seeds |
| FAIL | anything else |

Apply the rule as written. Also state whether `cont_rco_s0` beats `cont_wf_s0` by at least 0.05: that says whether the
manifold search adds anything over one closed-form step. Then **stop**. Do not start anything in section 8.

## 8. Out of scope for this task
- Nested Babai with per-layer thresholds. That is the next task and depends on this verdict.
- The option-database bias test.
- AdaRound. The author has an AdaRound pipeline with RTN (min/max) scales that is **not in this repo**. Do not write
  one. If, and only if, the author points you to that code on this machine: run the search with `--scales rtn` and the
  base multiplier that pipeline uses, hand it `multipliers.json` (step = multiplier x (max - min) / 15 per group,
  zero = round(7.5 - (max + min) / (2 x step))), and compare at matched Huffman bpw with the same rule. Note that
  `--rtn_scales` together with a multiplier is not supported by the TurboBoA patch (it asserts), so do not try that route.
- Other models, other bit widths, other budgets.

## 9. Rules
Do:
- Run one GPU job at a time. `rco_cont.py` does not take `NB_GPU_LOCK`.
- Commit and push to `cont-rco` after every run: `result.json`, `rate.json`, `layers.jsonl`, `log.txt`, the search
  `result.json` / `multipliers*.json` / `layer_options*.json` / `*.log`. Update `results/CONT_RCO_RESULTS.md` each time.
- Report to the author in short messages: what ran, the number, what is next.

You may change `rco_cont.py` only to make it run (memory, dtype, device, a crash). If it runs out of memory, in this
order: (1) `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; (2) activation checkpointing for the quantised
model, as `scripts/weight_rco.py` on branch `experiment/weight-rco` does (`student.train();
gradient_checkpointing_enable(use_reentrant=False)`, KL over the sequence in chunks of 512 tokens);
(3) keep the reference model's body on the CPU between calls, as the same script does. `--g` does not change memory.
After any change: rerun `python check_cont_rco.py`, rerun the smoke test, and put the diff in the results file.

Do not:
- change the gradient rule, the retraction, the dither, the budget definition, or any gate or threshold in this file;
- change solver defaults or `scripts/run.sh`;
- read test data in the search, or choose anything by test PPL (multipliers, rate constant, seeds, which run to report);
- use the 16 held-out windows for gradients;
- drop a run because it looks bad. Every run that finished goes in the table.

## 10. Deliverable: `results/CONT_RCO_RESULTS.md`
Keep it short. It must contain:
1. Verdict line: PASS / PARTIAL / FAIL / STOPPED AT GATE (which one), in the first line.
2. Gate numbers: `X`, `Y`, uniform KL, slope by layer type.
3. Search table: for each search run, held-out KL of uniform / water-fill / continuous RCO, min and max multiplier,
   wall time, and the correlation between the two seed-0 runs.
4. Final table, one row per solved run: tag, calibration seed, wiki2, c4-new, ideal bpw, Huffman bpw, quant time,
   rate adjustments used.
5. Median multiplier by layer type (q, k, v, o, gate, up, down) and by block (first 4, middle 8, last 4).
6. Deviations: any code change, any fallback, anything that did not match this brief.
7. GPU model, peak memory, seconds per search step.

File hashes for section 2:
```
ea2dca46437b1991dfd1dbaad5459305ec9231f3e09ce225203ce713eadf53d1  scripts/cont_manifold.py
c62c0e16c118774ea1919e6db9c519f38cb9348e9ffae2dcc8720c2c314799dc  scripts/rco_cont.py
53287f0f27910d730555021e02bdff7b9d1301aab902932202345f6ad81af208  check_cont_rco.py
```

## Appendix: files to write

<!-- FILE: scripts/cont_manifold.py -->
````python
"""
Budget manifold for ONE CONTINUOUS KNOB PER UNIT (numpy only, no model code).

RCO (Helcig & Alistarh, arXiv 2605.00649) keeps K logits per unit and stays on the surface "expected cost = budget".
Here every unit i has one real number theta_i (log of its step multiplier, or log of its refinement threshold) and a
measured cost curve R_i(theta_i) that only goes down as theta_i goes up. The surface is

    M = { theta :  sum_i R_i(theta_i) = B }.

Same three moves as RCO, with no softmax, no Gumbel noise and no knapsack DP:
    normal      n_i = dR_i/dtheta_i                      (read off the cost curve)
    tangent     g <- g - (g.n)/(n.n) n                   (remove the part of the step that would change total cost)
    retraction  theta <- theta + t*1, t by bisection     (total cost is monotone in t, so the root is unique)
"""
import numpy as np


class RateTable:
    """bits[i, m] = cost of unit i at knob value grid[m]. Uniform grid, linear interpolation, clamped at the ends."""

    def __init__(self, grid, bits):
        self.grid = np.asarray(grid, dtype=np.float64)
        self.bits = np.asarray(bits, dtype=np.float64)
        assert self.bits.shape[1] == len(self.grid) and len(self.grid) >= 5
        self.h = self.grid[1] - self.grid[0]
        assert np.allclose(np.diff(self.grid), self.h)
        self.rows = np.arange(len(self.bits))

    def clip(self, theta):
        return np.clip(theta, self.grid[0], self.grid[-1])

    def each(self, theta):
        x = (self.clip(theta) - self.grid[0]) / self.h
        j = np.minimum(x.astype(np.int64), len(self.grid) - 2)
        f = x - j
        return self.bits[self.rows, j] * (1 - f) + self.bits[self.rows, j + 1] * f

    def total(self, theta):
        return float(self.each(theta).sum())

    def slope(self, theta, cells=2):
        """dR_i/dtheta_i by a central difference over +-cells grid cells (smooths the kinks of the interpolation)."""
        d = cells * self.h
        lo, hi = self.clip(theta - d), self.clip(theta + d)
        return (self.each(hi) - self.each(lo)) / np.maximum(hi - lo, 1e-12)


def retract(theta, table, budget, iters=60):
    """Shift every knob by the same t so that total cost <= budget and as close to it as the curve allows."""
    lo = table.grid[0] - theta.max()          # everything at the finest setting  -> highest cost
    hi = table.grid[-1] - theta.min()         # everything at the coarsest setting -> lowest cost
    if table.total(theta + hi) > budget:
        raise ValueError("budget is below the cheapest setting")
    if table.total(theta + lo) <= budget:
        return table.clip(theta + lo)
    for _ in range(iters):
        mid = (lo + hi) / 2
        if table.total(theta + mid) > budget:
            lo = mid
        else:
            hi = mid
    return table.clip(theta + hi)


def tangent(g, n):
    return g - (g @ n) / max(n @ n, 1e-300) * n


class ManifoldAdam:
    """Adam step wrapped in tangent projection, retraction and momentum transport (RCO Alg. 1, continuous knobs)."""

    def __init__(self, table, budget, lr=0.02, b1=0.9, b2=0.999, eps=1e-12):
        self.table, self.budget, self.lr, self.b1, self.b2, self.eps = table, budget, lr, b1, b2, eps
        self.m = self.v = None
        self.t = 0

    def step(self, theta, grad):
        if self.m is None:
            self.m, self.v = np.zeros_like(theta), np.zeros_like(theta)
        self.t += 1
        g = tangent(np.asarray(grad, dtype=np.float64), self.table.slope(theta))
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        upd = (self.m / (1 - self.b1 ** self.t)) / (np.sqrt(self.v / (1 - self.b2 ** self.t)) + self.eps)
        theta = retract(theta - self.lr * upd, self.table, self.budget)
        self.m = tangent(self.m, self.table.slope(theta))
        return theta


def slope_ratio(grad, rate_slope):
    """x_i = loss paid per bit saved, at the margin, in unit i.  x_i = (dL/dtheta_i) / (-dR_i/dtheta_i)."""
    return np.asarray(grad, dtype=np.float64) / np.maximum(-np.asarray(rate_slope, dtype=np.float64), 1e-300)


def predicted_gain(grad, rate_slope):
    """
    Kill gate. Local model: loss of unit i ~ exp(2 theta_i), cost of unit i linear in theta_i.
    Then  best loss / current loss = (weighted geometric mean of x) / (weighted mean of x), weights = -dR_i/dtheta_i.
    Returns (1 - that ratio, share of the weight that sits on units with x <= 0, which the model cannot use).
    """
    rho = -np.asarray(rate_slope, dtype=np.float64)
    x = slope_ratio(grad, rate_slope)
    ok = (x > 0) & (rho > 0)
    w = rho[ok] / rho[ok].sum()
    gm = np.exp((w * np.log(x[ok])).sum())
    am = (w * x[ok]).sum()
    return 1.0 - gm / am, float(1.0 - rho[ok].sum() / rho.sum())


def waterfill(theta, grad, rate_slope, table, budget, max_shift=0.3):
    """One equal-slope step: move each knob by -1/2 log(x_i / weighted geometric mean), then go back to the budget."""
    rho = -np.asarray(rate_slope, dtype=np.float64)
    x = slope_ratio(grad, rate_slope)
    ok = (x > 0) & (rho > 0)
    w = rho[ok] / rho[ok].sum()
    shift = np.full(len(theta), max_shift)                  # x <= 0: a wider step does not hurt here, so widen it
    shift[ok] = np.clip(-0.5 * (np.log(x[ok]) - (w * np.log(x[ok])).sum()), -max_shift, max_shift)
    return retract(theta + shift, table, budget)
````

<!-- FILE: scripts/rco_cont.py -->
````python
#!/usr/bin/env python
"""
Continuous-knob RCO: one step-width multiplier per weight matrix, entropy as a hard budget, true model loss.

Knob    theta_i = log(step multiplier) of weight matrix i. step = exp(theta_i) * base step, per group of --group weights.
Rounding in the search is plain round-to-nearest, so a new theta costs one re-round (no solver call, no option database).
Cost    measured entropy of the codes (+ scales, zeros, code table), tabulated once per matrix on a grid of theta.
Loss    KL(FP || quantised) on calibration windows. Held-out windows are only used to report.
Step    one backward pass gives dL/dtheta_i for every matrix:  sum( dL/dWq * dWq/dtheta ),
        dWq/dtheta = Wq - W inside the range, Wq - grid centre where the weight is clipped.
        Each pass slides every group's grid by a random fraction of a step (dither), so the gradient is the slope of the
        AVERAGE loss over rounding patterns, not of one lucky pattern. Reported numbers use no dither.
Then    tangent projection, Adam, retraction by one common shift of all knobs (scripts/cont_manifold.py).

--scales rtn         base step = min/max step of the original weights (the repo's --rtn_scales), grid centred on the range.
--scales dump DIR    base step = scales stored in DIR/layers.*.npz (e.g. the x1.0 option of a step-width database),
                     zero fixed at 2^(bits-1), as --scale_mult does.
--gate_only          only measure the kill gate at the uniform starting point and stop.
Writes OUT/result.json, OUT/multipliers.json and OUT/layer_options.json (for main.py --layer_options). No test data is read.
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch, torch.nn.functional as F
import transformers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cont_manifold import RateTable, ManifoldAdam, retract, predicted_gain, waterfill, slope_ratio
from rate import huffman_lengths

NAMES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True); ap.add_argument("--calib", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--scales", nargs="+", default=["rtn"], help="rtn | dump DIR")
    ap.add_argument("--bits", type=int, default=4); ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--base", type=float, default=1.4, help="uniform multiplier to start from and to beat")
    ap.add_argument("--budget", type=float, default=None, help="mean ideal bits/weight; default = the uniform base's own")
    ap.add_argument("--min_mult", type=float, default=1.0, help="below the base step weights clip and entropy stops being monotone; keep >= 1"); ap.add_argument("--max_mult", type=float, default=3.0); ap.add_argument("--grid", type=int, default=97)
    ap.add_argument("--steps", type=int, default=150); ap.add_argument("--g", type=int, default=4); ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--nheld", type=int, default=16); ap.add_argument("--gate_passes", type=int, default=16)
    ap.add_argument("--no_dither", action="store_true"); ap.add_argument("--gate_only", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    maxq, nsym = 2 ** a.bits - 1, 2 ** a.bits
    rtn = a.scales[0] == "rtn"
    assert rtn or (a.scales[0] == "dump" and len(a.scales) == 2)

    load = lambda: transformers.AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dt).to(dev).eval()
    ref, model = load(), load()
    ref.config.use_cache = model.config.use_cache = False
    for p in [*ref.parameters(), *model.parameters()]:
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    keys = [f"layers.{b:02d}.{n}" for b in range(model.config.num_hidden_layers) for n in NAMES]
    P = [mods[f"model.layers.{int(k.split('.')[1])}.{k.split('.', 2)[2]}"].weight for k in keys]
    N = len(keys)

    # ---- per matrix: base step and grid centre (FP weights are read from the reference model when needed) ----------
    refm = dict(ref.named_modules())
    R = [refm[f"model.layers.{int(k.split('.')[1])}.{k.split('.', 2)[2]}"].weight for k in keys]
    gs = [p.shape[1] if a.group == -1 else a.group for p in P]
    Wg = lambda i: R[i].data.float().view(R[i].shape[0], -1, gs[i])
    S0, CTR = [], []
    for i, k in enumerate(keys):
        do, di = P[i].shape
        assert di % gs[i] == 0
        w = Wg(i)
        if rtn:
            lo = w.amin(-1, keepdim=True).clamp(max=0); hi = w.amax(-1, keepdim=True).clamp(min=0)
            flat = (lo == 0) & (hi == 0); lo[flat], hi[flat] = -1, 1
            S0.append((hi - lo) / maxq); CTR.append((hi + lo) / 2)
        else:
            d = np.load(os.path.join(a.scales[1], k + ".npz"))
            assert int(d["bits"]) == a.bits and d["scale"].shape == (do, di // gs[i])
            S0.append(torch.tensor(d["scale"], device=dev).float().unsqueeze(-1)); CTR.append(torch.zeros(do, di // gs[i], 1, device=dev))
    n_w = sum(p.numel() for p in P)
    side = np.array([s.numel() * (16 + a.bits) + nsym * 4 for s in S0], dtype=np.float64)      # scales, zeros, code table

    def quant(i, th, u=None):
        """returns Wq [do, ng, g], codes, clipped mask. u: per-group grid offset in steps (dither)."""
        s = S0[i] * math.exp(th)
        z = (torch.round(maxq / 2 - CTR[i] / s).clamp(0, maxq) if rtn else torch.full_like(s, (maxq + 1) // 2))
        if u is not None:
            z = z + u
        raw = torch.round(Wg(i) / s + z)
        q = raw.clamp(0, maxq)
        return s * (q - z), q, raw != q

    def hist(i, th):
        return torch.bincount(quant(i, th)[1].flatten().long(), minlength=nsym).double().cpu().numpy()

    def ent_bits(h):
        p = h[h > 0] / h.sum()
        return -float(h.sum() * (p * np.log2(p)).sum())

    def real_rate(theta):
        ideal = huff = 0.0
        for i in range(N):
            h = hist(i, float(theta[i])); L = huffman_lengths(h.astype(np.int64))
            ideal += ent_bits(h) + side[i]; huff += sum(h[j] * L[j] for j in L) + side[i]
        return dict(ideal_bpw=ideal / n_w, huffman_bpw=huff / n_w)

    # ---- cost curves ---------------------------------------------------------------------------------------------
    t0 = time.time()
    grid = np.linspace(math.log(a.min_mult), math.log(a.max_mult), a.grid)
    table = RateTable(grid, [[ent_bits(hist(i, float(t))) + side[i] for t in grid] for i in range(N)])
    worst = max(float((np.diff(b) > 0).mean()) for b in table.bits)
    print(f"{N} matrices, {n_w} weights, cost curves {time.time() - t0:.0f}s; share of grid cells where cost goes UP with the step: worst matrix {worst:.3f}", flush=True)
    theta0 = np.full(N, math.log(a.base))
    budget = (a.budget * n_w) if a.budget else table.total(theta0)
    print(f"budget {budget / n_w:.4f} ideal bits/weight; uniform x{a.base}: {real_rate(theta0)}", flush=True)

    # ---- loss and gradient ---------------------------------------------------------------------------------------
    seqs = [x[0] for x in torch.load(a.calib, map_location="cpu")]
    held, train = seqs[-a.nheld:], seqs[:-a.nheld]

    def kl(x):
        x = x.to(dev)
        with torch.no_grad():
            lr = F.log_softmax(ref(x).logits[0].float(), -1)
        return (lr.exp() * (lr - F.log_softmax(model(x).logits[0].float(), -1))).sum(-1).mean()

    @torch.no_grad()
    def assign(theta, dither):
        us = []
        for i in range(N):
            us.append((torch.rand_like(S0[i]) - 0.5) if dither else None)
            P[i].data = quant(i, float(theta[i]), us[-1])[0].view(P[i].shape).to(dt)
        return us

    @torch.no_grad()
    def kl_eval(theta):
        assign(theta, False)
        return float(np.mean([kl(x).item() for x in held]))

    def grad(theta, passes):
        """mean over `passes` backward passes of dL/dtheta_i; fresh window and fresh dither each pass"""
        for p in P:
            p.requires_grad_(True)
        g, ls = np.zeros(N), []
        for _ in range(passes):
            us = assign(theta, not a.no_dither)
            loss = kl(train[rng.integers(len(train))]); loss.backward(); ls.append(loss.item())
            with torch.no_grad():
                for i in range(N):
                    wq, _, clip = quant(i, float(theta[i]), us[i])          # same dither as the forward pass
                    dw = wq - torch.where(clip, CTR[i].expand_as(wq), Wg(i))
                    g[i] += float((P[i].grad.float().view_as(wq) * dw).sum(dtype=torch.float64)) / passes
                    P[i].grad = None
        for p in P:
            p.requires_grad_(False)
        return g, float(np.mean(ls))

    res = dict(args=vars(a), keys=keys, budget_bpw=budget / n_w)
    res["uniform"] = dict(kl=kl_eval(theta0), **real_rate(theta0)); print("uniform", res["uniform"], flush=True)

    # ---- kill gate -----------------------------------------------------------------------------------------------
    g0, _ = grad(theta0, a.gate_passes)
    slope0 = table.slope(theta0)
    gain, unused = predicted_gain(g0, slope0)
    x = slope_ratio(g0, slope0) * n_w
    res["gate"] = dict(predicted_loss_drop=gain, unusable_weight=unused, loss_per_bit=dict(zip(keys, x.tolist())))
    print(f"KILL GATE: predicted loss drop at equal entropy {100 * gain:.1f}%  (matrices with a non-positive slope carry {100 * unused:.1f}% of the weight)", flush=True)
    print("  loss paid per bit saved, by layer type (median over blocks):",
          {n: float(np.median([x[i] for i, k in enumerate(keys) if k.endswith(n)])) for n in NAMES}, flush=True)
    if a.gate_only:
        json.dump(res, open(f"{a.out}/result.json", "w"), indent=1); return

    def finish(theta):
        """exact entropy check; widen all steps a hair if interpolation left the real cost above the budget"""
        for _ in range(20):
            r = real_rate(theta)
            if r["ideal_bpw"] * n_w <= budget * (1 + 1e-6):
                return theta, r
            theta = table.clip(theta + 0.002)
        raise RuntimeError("could not meet the entropy budget")

    # ---- one water-filling step (reported as a baseline), and manifold Adam from the uniform point ----------------------------------------------------------------
    th_wf, r = finish(waterfill(theta0, g0, slope0, table, budget))
    res["waterfill"] = dict(kl=kl_eval(th_wf), **r, theta=th_wf.tolist()); print("water-fill", {k: v for k, v in res["waterfill"].items() if k != "theta"}, flush=True)
    opt, theta, t0, log = ManifoldAdam(table, budget, lr=a.lr), theta0.copy(), time.time(), []   # start from uniform: the water-fill step can overshoot
    for step in range(1, a.steps + 1):
        g, l = grad(theta, a.g)
        theta = opt.step(theta, g)
        if step == 1 or step % 10 == 0 or step == a.steps:
            row = dict(step=step, train_kl=l, table_bpw=table.total(theta) / n_w, min_mult=float(np.exp(theta.min())), max_mult=float(np.exp(theta.max())))
            if step % 50 == 0 or step == a.steps:
                row["held_kl"] = kl_eval(theta)
            log.append(row); print(row, f"{time.time() - t0:.0f}s", flush=True)
    theta, r = finish(theta)
    res["rco"] = dict(kl=kl_eval(theta), **r, theta=theta.tolist()); res["log"] = log
    print("continuous RCO", {k: v for k, v in res["rco"].items() if k != "theta"}, flush=True)
    json.dump(res, open(f"{a.out}/result.json", "w"), indent=1)
    for name, th in (("waterfill", th_wf), ("rco", theta)):
        tag = "" if name == "rco" else "_waterfill"
        json.dump({k: float(math.exp(t)) for k, t in zip(keys, th)}, open(f"{a.out}/multipliers{tag}.json", "w"), indent=1)
        json.dump({k: dict(name="cont", w_bits=a.bits, lam=None, scale_mult=float(math.exp(t))) for k, t in zip(keys, th)},
                  open(f"{a.out}/layer_options{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
````

<!-- FILE: check_cont_rco.py -->
````python
"""
CPU check of the continuous-knob RCO core (numpy only). Run from the repo root:  python check_cont_rco.py

Toy "model": a residual tanh network, h <- h + a_l * B_l tanh(A_l h), with branch gains a_l that differ a lot, so the
layers do not matter equally. Every A_l / B_l is quantised to a 4-bit grid with min/max (RTN) scales per group of 32,
step = exp(theta_i) * RTN step. Cost = entropy of the codes. Loss = squared output error against the unquantised net.

Checks
  1. dL/dtheta_i from ONE backward pass (dWq/dtheta = Wq - W inside the range, Wq - grid centre where clipped)
     against finite differences of the loss, both averaged over the same random grid offsets (dither).
  2. The retraction lands on the entropy budget, and the re-measured entropy agrees with the table.
  3. At equal entropy: uniform multiplier  vs  one water-filling step  vs  manifold Adam on the true loss.
  4. The kill-gate number (1 - GM/AM) against the gain actually obtained.
  5. Control: when every layer matters the same, the gate and the gain are both small.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from cont_manifold import RateTable, ManifoldAdam, retract, predicted_gain, waterfill

D, L, GS, MAXQ = 128, 6, 32, 15
N = 2 * L
grp = lambda w: w.reshape(D, D // GS, GS)


class Toy:
    def __init__(self, gains, seed=0):
        rng = np.random.default_rng(seed)
        self.gain = np.asarray(gains, dtype=np.float64)
        self.W0 = [rng.standard_normal((D, D)) / np.sqrt(D) for _ in range(N)]
        self.read = np.linalg.qr(rng.standard_normal((D, D)))[0]
        self.s0 = [(grp(w).max(-1, keepdims=True) - grp(w).min(-1, keepdims=True)) / MAXQ for w in self.W0]
        self.mid = [(grp(w).max(-1, keepdims=True) + grp(w).min(-1, keepdims=True)) / 2 for w in self.W0]

    def quant(self, i, th, u=0.0):
        """RTN on the widened grid, centred on the group's range (equals min/max RTN at th = 0).
        u in [-0.5, 0.5) per group slides the grid by a fraction of a step (dither); u = 0 is the real quantiser."""
        s = self.s0[i] * np.exp(th)
        z = np.round(MAXQ / 2 - self.mid[i] / s) + u
        raw = np.round(grp(self.W0[i]) / s + z)
        q = np.clip(raw, 0, MAXQ)
        return (s * (q - z)).reshape(D, D), q.astype(np.int64).ravel(), (raw != q).reshape(D, D)

    def forward(self, Ws, x, keep=False):
        h, tape = x, []
        for l in range(L):
            v = np.tanh(h @ Ws[2 * l].T)
            if keep:
                tape.append((h, v))
            h = h + self.gain[l] * v @ Ws[2 * l + 1].T
        return (h @ self.read.T, tape) if keep else h @ self.read.T

    def loss_and_grads(self, theta, x, u=None):
        u = [0.0] * N if u is None else u
        Q = [self.quant(i, theta[i], u[i]) for i in range(N)]
        Ws = [q[0] for q in Q]
        y, tape = self.forward(Ws, x, keep=True)
        r = y - self.forward(self.W0, x)
        dh = r @ self.read / len(x)
        G = [None] * N
        for l in range(L - 1, -1, -1):
            h, v = tape[l]
            G[2 * l + 1] = self.gain[l] * dh.T @ v
            du = (self.gain[l] * dh @ Ws[2 * l + 1]) * (1 - v ** 2)
            G[2 * l] = du.T @ h
            dh = dh + du @ Ws[2 * l]
        # a weight inside the range: dWq/dtheta = Wq - W.  a clipped weight rides the grid edge, which moves away
        # from the centre of the group's range: dWq/dtheta = Wq - centre
        g = np.empty(N)
        for i in range(N):
            ctr = np.broadcast_to(self.mid[i], grp(self.W0[i]).shape).reshape(D, D)
            g[i] = (G[i] * (Q[i][0] - np.where(Q[i][2], ctr, self.W0[i]))).sum()
        return 0.5 * (r ** 2).sum() / len(x), g

    def loss(self, theta, x, u=None):
        u = [0.0] * N if u is None else u
        r = self.forward([self.quant(i, theta[i], u[i])[0] for i in range(N)], x) - self.forward(self.W0, x)
        return 0.5 * (r ** 2).sum() / len(x)

    def bits(self, i, th):
        h = np.bincount(self.quant(i, th)[1], minlength=MAXQ + 1).astype(np.float64)
        p = h[h > 0] / h.sum()
        return -float(h.sum() * (p * np.log2(p)).sum())


def dither(rng):
    return [rng.random((D, D // GS, 1)) - 0.5 for _ in range(N)]


def run(toy, tag, rng, check_grad):
    grid = np.linspace(np.log(1.0), np.log(5.0), 161)        # never below the RTN step: no clipping, entropy monotone
    table = RateTable(grid, [[toy.bits(i, t) for t in grid] for i in range(N)])
    real = lambda th: sum(toy.bits(i, th[i]) for i in range(N))
    n_w = N * D * D
    theta0 = np.full(N, np.log(1.5))
    budget = table.total(theta0)
    xe = rng.standard_normal((4096, D))                 # evaluation inputs, never used for a gradient
    xg = rng.standard_normal((2048, D))
    us = [dither(rng) for _ in range(16)]
    g = np.mean([toy.loss_and_grads(theta0, xg, u)[1] for u in us], 0)
    print(f"[{tag}] {N} units, budget {budget / n_w:.4f} bits/weight (uniform x1.5 on RTN scales)")

    if check_grad:
        eps, fd = 0.1, np.zeros(N)
        for i in range(N):
            a, b = theta0.copy(), theta0.copy()
            a[i] += eps; b[i] -= eps
            fd[i] = np.mean([toy.loss(a, xg, u) - toy.loss(b, xg, u) for u in us]) / (2 * eps)
        corr, rel = np.corrcoef(g, fd)[0, 1], np.abs(g - fd).sum() / np.abs(fd).sum()
        print(f"1. backward-pass gradient vs finite differences: correlation {corr:.4f}, total relative error {rel:.3f}")
        assert corr > 0.99 and rel < 0.08
        th = retract(theta0 + rng.normal(0, 0.3, N), table, budget)
        print(f"2. retraction: table {table.total(th) / n_w:.5f}, re-measured {real(th) / n_w:.5f}, budget {budget / n_w:.5f}")
        assert abs(table.total(th) - budget) / budget < 1e-6 and abs(real(th) - budget) / budget < 2e-3

    gate, unused = predicted_gain(g, table.slope(theta0))
    th_wf = waterfill(theta0, g, table.slope(theta0), table, budget)
    opt, th_rco = ManifoldAdam(table, budget, lr=0.02), theta0.copy()
    for _ in range(300):                                # one backward pass per step, fresh inputs and fresh dither
        th_rco = opt.step(th_rco, toy.loss_and_grads(th_rco, rng.standard_normal((256, D)), dither(rng))[1])
    ev = lambda t: (toy.loss(t, xe), np.mean([toy.loss(t, xe, u) for u in us]))
    res = [ev(t) for t in (theta0, th_wf, th_rco)]
    for name, t, (l, ld) in zip(("uniform", "water-fill, 1 step", "manifold Adam, 300 steps"), (theta0, th_wf, th_rco), res):
        print(f"3. {name:25s} loss {l:.4f} ({100 * (1 - l / res[0][0]):5.1f}% lower)  dither-averaged {ld:.4f} "
              f"({100 * (1 - ld / res[0][1]):5.1f}% lower)  bits/weight {real(t) / n_w:.4f}  multipliers {np.exp(t).min():.2f}..{np.exp(t).max():.2f}")
    got = 1 - res[2][1] / res[0][1]
    print(f"4. kill gate predicted {100 * gate:.1f}% lower loss (unusable weight {100 * unused:.1f}%); obtained {100 * got:.1f}%")
    assert real(th_rco) <= budget * 1.002 and real(th_wf) <= budget * 1.002
    return gate, got, res


def main():
    rng = np.random.default_rng(0)
    gate, got, res = run(Toy([0.15, 2.5, 0.4, 1.5, 0.25, 1.0]), "layers matter unequally", rng, True)
    assert res[1][1] < res[0][1] and res[2][1] <= res[1][1] * 1.02 and got > 0.5 * gate
    gate, got, _ = run(Toy([1.0] * L, seed=1), "control: equal layers", rng, False)
    print("5. control gate and gain are small" if gate < 0.1 and abs(got) < 0.1 else "5. CONTROL FAILED")
    assert gate < 0.1 and abs(got) < 0.1
    print("all checks passed")


if __name__ == "__main__":
    main()
````
