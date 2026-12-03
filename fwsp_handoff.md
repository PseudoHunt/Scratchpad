# Handoff: forward-only weight edits on Qwen3.5-0.8B (status after Gate 1)

You are picking up a research thread from another assistant session. The person running it (Sanjay) can give you results from his work machine. The earlier session cannot see those results. Your job: review what Claude Code produced, find out why Gate 1 failed, and recommend the next step.

**How to work**
- Be sceptical of everything in sections 2 to 5. Several claims came from search summaries, not from reading the papers.
- Check for implementation bugs before drawing research conclusions.
- Say plainly when the evidence is too thin to decide.
- Do not change a pass rule after seeing the result without labelling the change as post-hoc.

## 1. What to attach with this file

Ask for these if they are missing:
1. `CLAUDE_CODE_TASK.md`, the brief Claude Code followed. It defines the stages and gates.
2. Claude Code's `REPORT.md`, in full.
3. The Gate 0 numbers: arithmetic accuracy for base, published fix and soft fix, with sample sizes.
4. The Stage 1 table, one row per layer: alpha, gain, harm on math-healthy tokens, harm on non-math-healthy tokens, top-1 agreement, price. For gains 0.5G, G and 2G.
5. The downstream probe numbers per layer, and the predicted-vs-measured correlation.
6. Which of the three Gate 1 criteria failed, with the actual values.
7. Sample sizes: number of train and test problems, tokens per group.
8. Every deviation from the brief, and anything in the brief that turned out to be wrong.
9. If available: per-token read-outs on healthy tokens for each layer (needed for section 7).

## 2. The problem and the published fix

- `Qwen/Qwen3.5-0.8B` with thinking on gets stuck on math: it repeats a line until the token limit.
- `RikiyaT/Qwen3.5-0.8B-weight-space-programming` is the same model with one edit, made by an LLM agent (MIT CSAIL, "weight-space programming", Nov 2026). Reported MATH-500: 7.9% to 48.1%.
- Only `layers.{15,19}.mlp.down_proj.weight` differ. Each change is rank-1 over 64 columns: `Delta = u c^T`. `c` reads the MLP hidden activation `h` (3584 numbers); `u` (1024) is written to the output.
- MLP is SwiGLU with no bias: `h = silu(gate_proj(x)) * up_proj(x)`.

## 3. Ideas developed so far

**Soft fix (tested in a sandbox).** Keep `u`, re-solve the read side so it responds the same on stuck tokens and as little as possible on normal tokens:
```
S  = mean of h h^T over healthy tokens
m  = mean of h over loop tokens
c' = solve(S + lam*I, m),  lam = 0.05 * trace(S)/3584, then rescale to the published loop response
```
This is the minimum-variance distortionless-response (Capon) solution; close to a Fisher discriminant.

**Switched fix (tested only as runtime hooks).** A Fisher key on the layer-15 MLP input decides per token whether to apply the published change.

**Cross-layer solver (the idea Gate 1 tested).** Extend FWSP (arXiv 2611.34612, forward-only, per-layer) with: (1) a one-pass downstream probe per layer, (2) harm-weighted per-layer fits, (3) splitting the edit across layers by price = harm per unit gain.

## 4. Sandbox results (CPU, small sample; treat as weak evidence)

Data: published sample generations, 9 looping problems and 7 healthy solutions, teacher-forced through the base model. The soft fix was fitted on the same 9 problems it was tested on.

- **No silent neurons:** of 86,016 MLP neurons none is below 10% of the median contribution. Quietest neuron at layer 15 is 35% of median; the 64 quietest carry about 0.2% of the layer's output energy.
- **Separability** (Fisher key on MLP input, leave-one-problem-out): AUROC 0.996 to 0.998 at layers 13 to 19; worst fold 0.98. Separation in healthy-sigma units: about 20 to 23 at layers 10 to 14, 18.6 at layer 15, 12.6 at layer 19.
- **Published edit exposure:** shifts the layer 15/19 MLP output by a median 19 to 29% on healthy tokens. Leak (mean |read-out| healthy / loop): 0.26 and 0.29.
- **Leak by method (held-out):** AlphaEdit-style hard projection 0.21 / 0.29 at best, worse with more directions; soft fix 0.06 / 0.10; gated neuron about 0.001 to 0.002 (different measure).
- **Final answers, 300 arithmetic questions, thinking off, greedy:**

| Version | Accuracy | Right to wrong | Wrong to right |
|---|---|---|---|
| Base | 77.7% | | |
| Published fix | 72.3% | 19 | 3 (p = 0.0009) |
| Soft fix | 76.7% | 7 | 4 (p = 0.55) |
| Switched fix (hooks) | 77.3% | 1 | 0 |

- **Loop test, thinking on, 18 starts, 250 new tokens, 1 seed, truncated context:** starts that looped: base 13, published 4, soft 3, switched 6. Each fix beats base (p 0.001 to 0.004); the fixes cannot be told apart.
- **Size:** the soft fix changes about 56 times more weights than the published fix yet costs less on arithmetic.

## 5. Prior work and its status

Read only through search summaries unless marked otherwise. Verify before relying on any of it.
- **FWSP**, "Do We Really Need an LLM for Weight-Space Programming?" (arXiv 2611.34612): forward-only, closed-form, per-layer. Its "Protected FisherGate" is a covariance-whitened Fisher direction kept orthogonal to a protected subspace, applied to the `</think>` row of the output head. Closest prior work to the soft fix. Not reproduced.
- **CAKE** (ACL 2026): closed-form allocation of an edit across layers, for fact editing, with gradients. Closest prior work to the cross-layer split.
- **AlphaEdit, BetaEdit, Fora, MEMIT, DOW-KE:** null-space or multi-layer editing for facts.
- **"A Bias in Disguise"** and **Tree-Ising:** cheaper ways to get the same Qwen loop fix.
- **Hase et al. 2023**, "Does Localization Inform Editing?": where a feature is found does not predict where to edit.
- **Lazarus, T-Patcher:** gated neurons as attack or as trained patches.
- Public repos already test the Qwen edit under 4-bit and 8-bit quantization.

## 6. Mistakes made in the earlier session (so you can calibrate)

- Claimed WSP only worked on tiny networks; the original work already repaired a 0.8B model.
- Proposed "agent-written runtime controllers"; dropped after noticing labels are free and trained versions exist.
- Said the published edit is "always-on, equal on all inputs"; measured, it is about 4 times stronger on loop tokens.
- Cited "finished-but-wrong grew from 6 to 187" as harm; that is confounded, since the fixed model finishes far more answers.
- Stretched one oracle result on speculative decoding beyond its scope.

## 7. A flaw in the Gate 1 rule that you should check first

Gate 1 said: if the per-layer price is flat, stop. That reasoning was incomplete.

With harm modelled as `sum k_L a_L^2` and gain as `sum g_L a_L`, spreading an edit over n layers of **equal** price still cuts harm by up to n times, provided the harms from different layers add up independently. A flat price curve rules out *choosing* a better layer. It does not rule out *spreading*.

Whether spreading helps depends on something Gate 1 did not measure: **how correlated the leak is across layers on healthy tokens.**
- If the per-layer read-outs on healthy tokens are nearly uncorrelated, while they are all positive on loop tokens, spreading averages the leak down.
- If they are highly correlated, or the writes add up coherently downstream, spreading gives nothing.

The general form is the same minimum-variance formula one level up: `a = R^-1 g`, where `R` is the cross-layer harm covariance matrix (full, not diagonal) and `g` is the per-layer gain.

**This is a post-hoc change to a pre-registered rule.** Treat any follow-up as exploratory, and fix its pass rule before running it. Suggested check, cheap and forward-only:
1. From Stage 1 data, compute the correlation matrix across layers of the read-out on healthy tokens, and separately of the output change (per-token KL or logit shift).
2. Build one edit split evenly over the 4 best layers and one concentrated in the single best layer, at equal measured gain.
3. Pass rule to fix in advance: the split has at least 30% lower harm on held-out healthy tokens.

If Gate 1 failed on a different criterion (layers 15 and 19 already cheapest, or the probe correlation under 0.7), this section may not apply. Diagnose that first.

## 8. Questions to answer

1. Is the Gate 1 failure real, or caused by a bug? Check: the sign of the edit, alpha calibration converging, the gain metric saturating, a weak write direction `u_L` at some layers, train/test leakage, too few test tokens.
2. Which criterion failed, by how much, and with what uncertainty?
3. Does the section 7 check change the verdict?
4. Did the soft fix hold up at Gate 0 when fitted on separate problems? That result matters more than Gate 1.
5. What is the best next step? Candidates:
   - **A.** The soft fix as the method, at the published layers, with the full MATH-500 run and a head-to-head against FWSP's Protected FisherGate.
   - **B.** The cross-layer correlation version from section 7.
   - **C.** The on-device angle: fit the soft fix on a quantized model's own activations, store it as a rank-1 side patch.
   - **D.** An analysis paper: edit size does not predict side effects, with leak as a better predictor.
   - **E.** Stop this line.

## 9. Constraints from the person

- The project needs a method that improves on something, not only a negative finding.
- Closed-form, mathematical methods are preferred.
- Forward passes only for our method.
- Relevance to on-device models (1B to 3B, phones) is a plus; this began as a proof of concept for a phone maker's research team.
- Novelty matters. The field is about one month old and gets new papers weekly, so re-check prior work before recommending anything.
