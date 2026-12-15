# Implement and evaluate mixed FP4 format selection inside BoA

You are the research engineer responsible for implementing, testing and running these experiments. Work in the available BoA or TurboBoA repository. Inspect its instructions, model support, calibration, evaluation and quantization paths first. Preserve existing results and unrelated changes. Implement the work, run it, and return measured results with reproducible commands. If a resource is missing, complete the independent tests and report the exact blocked runs.

## Research question

Does selecting E2M1 or E0M3 **during** BoA compensation improve held-out language modeling at the same deployed weight budget? Separate three effects.

1. Does mixed FP4 improve on an all-E2M1 FourOverSix BoA baseline?
2. Given the same two compensation trials, does BoA's quadratic score improve on plain MSE?
3. Does attention-aware compensation add value beyond a mixed-format GPTQ control?

The primary comparison is Method C versus BoA E2M1. The most important mechanism check is Method C versus dynamic MSE. Accept negative results. A smaller local quadratic alone does not establish improved perplexity.

### Read first

- [BoA](https://arxiv.org/pdf/2406.13474) — Table 1, Algorithms 1 and 2, equations 14–16, Appendix C. [Authors' code](https://github.com/SamsungLabs/BoA).
- [FlipQuant](https://arxiv.org/pdf/2611.18769) — sections 2.3 and 3.1, appendices A.2–A.3, D and F.2. [Authors' code](https://github.com/brian030128/flipquant). Table F.2 already combines GPTQ candidates with gradient-trained format selection. Our methods A/B/C are proposed backpropagation-free variants. Never label them as a reproduction of FlipQuant.
- Both Python files are embedded in [section 8](#8-embedded-python-files). Save each code block under its heading in the same directory, run both checks, then port the logic to the GPU implementation.

## 1. Freeze the protocol before running models

These are study defaults. Record any deviations and keep them identical across matched comparisons.

| Setting | Specification |
|---|---|
| First checkpoint | `meta-llama/Llama-3.2-3B` base. Record checkpoint and tokenizer revisions. Use authorized cached weights if available. |
| Device | Target one H200 141 GB. Record the actual device. Use FP4 fake quantization with BF16 GEMMs for accuracy. No native Blackwell speed claims. |
| Scope | Quantize q, k, v, o, gate, up and down projections. Preserve embeddings, LM head, norms, attention arithmetic and KV cache at baseline precision. Preserve tied weights. |
| Calibration | WikiText-2 raw train, 128 windows × 2,048 tokens, seed 0. Save sampled offsets and token hashes. Use 8 separate validation windows for diagnostics. |
| Evaluation | WikiText-2 raw test and 256 fixed C4 English validation windows. See section 6. |
| Ordering | Natural row/column order. Disable act-order, rotations, smoothing, learned clipping, scale refitting and post-rounding code optimization for the main comparison. |
| Numerics | FP32 statistics, feedback and scoring. Use stable Cholesky solves and FP64 checks on small inputs. Disable TF32 during validation. Start with 1% of mean diagonal damping per nonidentity factor, or the repository's validated BoA default. Freeze and log the rule. |
| Formats | One weight format per contiguous 16 × 64 tile in physical [out, in] order. One UE4M3 scale per 1 × 16 block. One FP32 scale per entire projection. |

Run W4A16 first, with BF16 activations. Then run W4A4 using FourOverSix E2M1 activation fake quantization at each quantized linear input during both calibration and evaluation. Use a fresh FP32 scale per token and 1 × 16 blocks along the input dimension. Keep activations causal. Never mix activation formats in this study.

For each method, calibrate transformer blocks sequentially using the outputs of its own already-quantized blocks. Keep the within-block statistics collection and module order fixed. Cache token IDs across runs. Reuse Hessians only when their inputs and other dependencies match. For isolated layer comparisons, deliberately freeze the same input, factors and weights across policies.

## 2. Implement the quantizers exactly

For original weights W, compute alpha = max(abs(W)) / (6 × 448) once for the full projection, even when processing one head at a time. Use alpha = 1 for an all-zero tensor. For each 16-weight block let v = W_block / alpha and a = max(abs(v)).

- Define s(d) as a/d clipped to [2^-9, 448] and rounded to UE4M3. Use the rounded scales when scoring and encoding.
- E2M1 magnitudes are [0, 0.5, 1, 1.5, 2, 3, 4, 6]. Choose between s(6) and s(4) using smaller original-block squared reconstruction error after nearest rounding. Break ties toward s(6).
- E0M3 magnitudes are [0, 1, 2, 3, 4, 5, 6, 7]. Use s(7).
- Use signed nearest-grid rounding, ties to even magnitude index, and saturation. Reconstruct as alpha × s × signed grid value. Precompute both sets of scales from W before feedback. Recompute codes from the current compensated values during rounding.
- Persist only the selected 4-bit sign-magnitude codes, selected scale bytes, tensor scale and a bit-packed format map for deployment. It is fine to evaluate decoded weights. Verify packing and decoding on a test projection. Report ideal bits per weight separately from framework memory and physical file size. With an explicit map the ideal cost is 4 + 8/16 + 1/1024 = 4.5009765625 bits per weight before tensor scales and padding. Two candidate banks are calibration workspace.

## 3. Preserve the BoA objective and feedback

Use W shaped [out, in]. Let R and C be the damped row and column factors. For E = W − Q use

    L(Q) = tr(R E C Eᵀ)
    R⁻¹ = U_rᵀ U_r          C⁻¹ = U_cᵀ U_c
    W − Q = U_rᵀ Z U_c     L(Q) = ||Z||²_F

Both U factors are upper triangular. Compute factors for the complete head or projection before slicing them. Inverting a tile's Hessian independently changes the algorithm. Never construct a full Kronecker matrix for a real projection.

- Reuse the validated BoA head-wise Q/K/V path, including RoPE-aware Q/K factors and attention-weighted V factors. Verify grouped-query attention mapping against the checkpoint. Each Q head uses its actual KV head. A shared K or V weight must be quantized once with contributions from its associated query heads. Inspect and document how the code combines them, especially any approximation to a sum of Kronecker products for V. Never silently replace BoA with GPTQ or duplicate stored KV weights.
- For o and MLP projections use R = I and ordinary input Gram C. For the pure GPTQ controls use R = I and ordinary input Gram C for every layer, including V. Merely zeroing BoA's row coupling while retaining its V column factor is a separate ablation.
- If a tile spans heads, sum the per-head costs in consistent units for each format and commit one common bit. Maintain the separate feedback states. Start with 16 × 64 tiles. Treat 256 × 64 as a separate follow-up.

### Method C — two trials from the same compensated state

Traverse row panels I of 16 rows, then column tiles J of 64 columns. Initialize work = W. For each tile, copy T = work[I,J]. Run two independent local BoA trials, one per format. In each trial set X = copy(T), A = U_r[I,I], B = U_c[J,J]. Use local indices below.

    for i in tile rows:
        row = copy(X[i,:])
        for j in tile columns:
            Q[i,j] = round_to_grid(row[j], format, fixed_scale[i,j//16], alpha)
            e = (row[j] - Q[i,j]) / B[j,j]
            Z[i,j] = e / A[i,i]
            row[j:] -= e * B[j,j:]
        X[i+1:,:] -= outer(A[i,i+1:], Z[i,:] @ B)
    score = sum(Z**2)

Choose the smaller score, breaking ties toward E2M1. Only commit the winning Q, scales, format and Z. Apply the following updates exactly once.

    after tile J, with K = columns after J:
        work[I,K] -= U_r[I,I].T @ Z[I,J] @ U_c[J,K]
    after finishing panel I, with P = rows after I:
        work[P,:] -= U_r[I,P].T @ (Z[I,:] @ U_c)

The score is the tile's exact contribution along the visited trajectory under the fixed quadratic. Future discrete rounding remains unknown. This is greedy. A final loss above the all-E2M1 baseline is possible.

Batch formats and independent heads on GPU. For R = I, vectorize independent rows. Avoid Python loops over weights and host synchronization per tile in model runs. Profile one block before launching the full matrix. Run only one trial for fixed-format timing baselines.

## 4. Run the comparison matrix

Use the same scale recipe, tile boundaries, quantized modules and evaluation windows. In all BoA rows use GPTQ-style feedback on o and MLP with the row's stated format policy.

| Run ID | Method |
|---|---|
| BF16 | Unquantized reference, evaluated once |
| G-E | GPTQ with FourOverSix E2M1 everywhere |
| B-E | BoA with FourOverSix E2M1 everywhere |
| B-U | BoA with E0M3 everywhere for weights |
| B-MSE-static | Select each tile by original weight MSE between the two nearest-rounded candidates. Freeze map and run BoA. |
| A | Select by the static Hessian score below. Freeze map and run BoA. |
| B | Two complete compensated candidate banks followed by binary coordinate descent, as below |
| B-MSE-live | Run the same two local trials as C. Choose smaller sum((T − Q_trial)^2) on the compensated tile. Propagate the winner. |
| C | Joint BoA trials and quadratic selection from section 3 |
| G-C | Same joint procedure with pure GPTQ factors |

**Method A.** Compute nearest-rounded candidates from original W. For each tile use D = W[I,J] − Q_candidate[I,J] and score tr(R[I,I] D C[J,J] Dᵀ). Ignore off-tile interactions only while selecting the map. Run ordinary BoA with that map to generate final codes.

**Method B.** Build Q0 and Q1 with all-E2M1 and all-E0M3 BoA from the same original W and factors for this projection. Start Q = Q0. Let G = R (W − Q) C. Visit tiles in fixed row-major order. For a proposed switch let D be the alternate bank's tile minus the current tile. Compute

    delta = -2 * sum(G[I,J] * D) + tr(R[I,I] D C[J,J] Dᵀ)

Accept only strictly negative changes beyond numerical tolerance. Then set Q[I,J] to the alternate tile, toggle its tag and scales, and update G -= R[:,I] @ D @ C[J,:]. Use current G for each decision. Stop at zero accepted flips or three sweeps. Record the trace. Optimize updates with head locality or row independence. Validate any batching against the sequential oracle. Keep the selected bank codes, with no further BoA replay in B. Replaying the B map would constitute a separate experiment.

## 5. Execute in stages

1. **Correctness.** Use synthetic correlated positive-definite factors, zero blocks, midpoint ties, clipping and partial row panels. Verify the score sum against the full quadratic and fixed-map replay against independent scalar BoA. Target relative agreement of 1e-9 in FP64 and 1e-4 in FP32 on well-conditioned nonzero tests. Check absolute errors at zero. Compare B's predicted deltas with direct loss changes, including rejected flips. With R = C = I, static and dynamic MSE and quadratic policies must agree under the same tie rule. Verify identical results when swapping trial execution order.
2. **Real layers.** Test the first, middle and last blocks of the 3B model on shared inputs. Compare all policies on q/k/v/o and at least one MLP projection. Check forced-format agreement, GQA head indexing, reconstructed codes and attention output error. Fix failed invariants before scaling up. Zero flips is a diagnostic, not automatically a bug.
3. **W4A16.** Run BF16, B-E, C, B-MSE-live, G-E and G-C first. Complete the remaining rows. Save per-window results, maps and resumable checkpoints. Log failures explicitly.
4. **W4A4.** Repeat the quantized rows with fresh activation-aware calibration. If compute is constrained, finish the six priority comparisons before spending time on secondary variants. Report which cells are incomplete. Do not stop merely because C loses.
5. **Replication.** Repeat B-E, C, B-MSE-live, G-E and G-C with calibration seeds 1 and 2. Keep test windows unchanged. If resources permit, repeat the key comparisons on Llama-3.1-8B and test 256 × 64 tags separately. Defer scale tuning, code refinement and a gradient-trained FlipQuant reproduction until the core runs are complete.

## 6. Measure and report

- WikiText-2 raw test, joined with two newlines and tokenized once with one initial BOS. Cut into nonoverlapping 2,048-token windows. Drop the last incomplete window. For C4 use 256 distinct documents longer than 2,049 tokens from the first English validation shard, one fixed random 2,048-token crop per document, evaluation seed 42. Save document IDs, offsets and input hashes. Use identical tokenization and target masks for all comparisons.
- Compute teacher-forced next-token NLL, excluding the first token of each window from targets. Accumulate in high precision. PPL = exp(total NLL / total scored tokens). Save NLL per window. Report paired ΔNLL = method minus baseline, in nats/token, with mean ± 2 paired standard errors across windows. Negative favors the method. Report calibration-seed variation separately.
- Measure held-out relative squared attention output error before the residual addition and after o_proj, using identical block input for reference and quantized paths. Divide summed squared error by summed squared reference norm. Log the quadratic separately. Compare raw quadratic scores only with identical factors and input states.
- Report E0M3 tile percentage by layer and projection, map disagreement, winning margins, calibration time including factor collection, peak GPU memory, and actual packing overhead. Distinguish calibration time from simulated evaluation time.
- For each corpus and precision compare C with B-E, B-MSE-live, A, B and G-C. Estimate the added benefit of BoA for mixed selection using (NLL_C − NLL_B-E) − (NLL_G-C − NLL_G-E). A negative value favors a larger gain with BoA. If results are mixed or within uncertainty, say so. If gains only appear outside attention, run a Q/K/V-only format-switch ablation with all other weights fixed to B-E.
- Do not claim superiority over gradient-trained FlipQuant from cross-paper numbers. A direct comparison requires a matched checkpoint, precision, data, activation recipe and evaluation protocol.

## 7. Return these deliverables

Return the code diff and tests, a runnable launch script with exact commands, pinned environment and dataset revisions, configuration files, logs, machine-readable results, per-window NLL, per-layer diagnostics and a concise report. List completed, failed and pending runs. Include both tables below, with one row per run and seed. Give the measured answer to each research question, the most important limitation and the next experiment justified by the evidence.

| Run | Precision | Seed | Wiki PPL | C4 PPL | Wiki ΔNLL vs B-E ± 2SE | C4 ΔNLL vs B-E ± 2SE |
|---|---|---|---|---|---|---|

| Run | Precision | Seed | Attention relative error | E0M3 % | Calibration min | Peak GiB | Packed bits/weight |
|---|---|---|---|---|---|---|---|

## 8. Embedded Python files

Create a fresh directory for the reference checks. Copy the two Python blocks below into separate files using the exact filenames shown. Keep them together because the second script imports the first. From that directory, run these commands in a Python 3 environment with NumPy installed.

```bash
python boa_mixfp4.py
python check_selectors.py
```

Both scripts should finish without assertion errors. The first checks BoA feedback and fixed-map replay. The second checks the format selectors and the predicted change in loss for each proposed flip. These tests use synthetic matrices. Run the model experiments in sections 4–6 separately.

### `boa_mixfp4.py`

```python
"""NumPy reference for greedy, tile-wise mixed FP4 with BoA error feedback.

Run 'python boa_mixfp4.py' for synthetic algebra and replay tests.
Reference math only. This is a proposed variant, not code from either paper.
Based on BoA (arXiv:2406.13474, Algorithms 1-2) and FlipQuant
(arXiv:2611.18769, Sec. 3.1 and App. F.2).

Use one head at a time for Q/K/V when format tiles fit inside a head.
Pass the *whole projection's* alpha = abs(W_full).max() / (6 * 448),
including when W is a head slice. Supply the same positive definite, damped
R and C as BoA, in original channel order. Set R=I for the GPTQ control.
Calibration of R,C, activation quantization and model execution are external.
For a tile spanning heads, score each head slice separately, sum costs for
each format, then commit the same winner to every slice. This single-head
demo does not implement that multi-head dispatch.
"""
from dataclasses import dataclass
import numpy as np

GRIDS = np.array([[0, .5, 1, 1.5, 2, 3, 4, 6],
                  [0, 1, 2, 3, 4, 5, 6, 7]], dtype=float)


def _ue4m3(x):
    """Rounded positive scale values in the range specified by FlipQuant."""
    x = np.clip(x, 2.**-9, 448.)
    step = np.exp2(np.maximum(np.floor(np.log2(x)) - 3, -9))
    return np.rint(x / step) * step


def _nearest(x, grid):
    # Ties go to the even magnitude index.
    mid = (grid[:-1] + grid[1:]) / 2
    idx = np.searchsorted(mid, np.abs(x))
    idx = idx + ((idx % 2 == 1) & (np.abs(x) == mid[np.minimum(idx, 6)]))
    return np.copysign(grid[idx], x)


def tensor_scale(w):
    amax = float(np.max(np.abs(w)))
    return float(np.float32(amax / (6 * 448))) if amax else 1.


def _scales(w, alpha):
    # Fixed scales from original weights. Only codes change during feedback.
    v = (w / alpha).reshape(w.shape[0], -1, 16)
    a = np.max(np.abs(v), axis=-1, keepdims=True)
    s6, s4, s7 = [_ue4m3(a / d) for d in (6, 4, 7)]

    def mse(s):
        return np.sum((v - s * _nearest(v / s, GRIDS[0]))**2,
                      axis=-1, keepdims=True)

    se = np.where(mse(s4) < mse(s6), s4, s6)
    return np.stack([se[..., 0], s7[..., 0]])


def _factor(h):
    # R^-1 = U_r.T @ U_r, likewise for C. Form only small reference matrices.
    if not np.allclose(h, h.T):
        raise ValueError("Expected a symmetric, damped Hessian factor")
    return np.linalg.cholesky(np.linalg.inv(h)).T


def _trial(target, ur, uc, scales, fmt):
    """Local BoA pass for a single format, with no changes to outside state."""
    x = target.copy()
    q = np.empty_like(x)
    z = np.empty_like(x)
    grid = GRIDS[fmt]
    mid = (grid[:-1] + grid[1:]) * .5
    for i in range(len(x)):
        row = x[i].copy()
        for j in range(len(row)):
            s = scales[i, j // 16]
            v = row[j] / s
            k = int(np.searchsorted(mid, abs(v)))
            if k < 7 and k % 2 and abs(v) == mid[k]:
                k += 1
            q[i, j] = np.copysign(grid[k] * s, v)
            e = (row[j] - q[i, j]) / uc[j, j]
            z[i, j] = e / ur[i, i]
            row[j:] -= e * uc[j, j:]
        x[i+1:] -= ur[i, i+1:, None] * (z[i] @ uc)[None, :]
    return q, z


@dataclass
class Result:
    weight: np.ndarray       # dequantized W
    formats: np.ndarray      # 0 = E2M1, 1 = E0M3 per r x 64 tile
    scales: np.ndarray       # UE4M3 values per 1 x 16 before multiplying by alpha
    alpha: float
    costs: np.ndarray        # [..., 0 or 1] counterfactual costs at the visited state
    loss: float              # sum of chosen costs, excluding the conventional 1/2


def quantize(w, R, C, *, alpha=None, r=16, policy="boa"):
    """Quantize one matrix with the objective tr(R @ (W-Q) @ C @ (W-Q).T).

    policy='boa' selects the smaller conditional BoA cost. 'mse' compares
    those same two feedback-rounded tiles to the compensated tile by MSE.
    'e2m1' or 'e0m3' fixes every tile. An array of bits replays a fixed map.
    The algorithm greedily minimizes each increment, with no global guarantee.
    """
    w, R, C = [np.asarray(x, dtype=float) for x in (w, R, C)]
    m, n = w.shape
    if not m or not n or r <= 0 or n % 64 or R.shape != (m,m) or C.shape != (n,n):
        raise ValueError("Need W[m,n], R[m,m], C[n,n], positive r and n divisible by 64")
    if not all(np.isfinite(x).all() for x in (w, R, C)):
        raise ValueError("Expected finite inputs")
    alpha = tensor_scale(w) if alpha is None else float(alpha)
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Expected a positive tensor scale")
    ur, uc = _factor(R), _factor(C)
    options = _scales(w, alpha)
    work, q, z = w.copy(), np.empty_like(w), np.empty_like(w)
    fmt = np.zeros(((m+r-1)//r, n//64), dtype=np.uint8)
    costs = np.zeros(fmt.shape + (2,))
    selected = np.empty_like(options[0])
    if isinstance(policy, str):
        if policy not in ("boa", "mse", "e2m1", "e0m3"):
            raise ValueError("Unknown policy")
        fixed = None
    else:
        fixed = np.asarray(policy)
        if fixed.shape != fmt.shape or not np.isin(fixed, (0,1)).all():
            raise ValueError("Expected one bit per tile")

    for a, i in enumerate(range(0, m, r)):
        I = slice(i, min(i+r, m))
        for b, j in enumerate(range(0, n, 64)):
            J = slice(j, j+64)
            B = slice(j//16, j//16+4)
            target = work[I,J]
            trials = [_trial(target, ur[I,I], uc[J,J], alpha * options[f,I,B], f)
                      for f in (0, 1)]
            costs[a,b] = [np.sum(t[1]**2) for t in trials]
            if fixed is not None:
                f = int(fixed[a,b])
            elif policy == "boa":
                f = int(np.argmin(costs[a,b]))
            elif policy == "mse":
                f = int(np.argmin([np.sum((target-t[0])**2) for t in trials]))
            else:
                f = int(policy == "e0m3")
            fmt[a,b] = f
            selected[I,B] = options[f,I,B]
            q[I,J], z[I,J] = trials[f]
            # Same panel, later columns. Delay lower panels until panel end.
            work[I,j+64:] -= ur[I,I].T @ z[I,J] @ uc[J,j+64:]
        work[I.stop:] -= ur[I,I.stop:].T @ (z[I] @ uc)
    return Result(q, fmt, selected, alpha, costs, float(np.sum(z*z)))


def _self_test():
    rng = np.random.default_rng(11)
    np.testing.assert_equal(_ue4m3(np.array([0, 1.0625, 1.1875, 500])),
                            [2.**-9, 1., 1.25, 448.])
    for grid in GRIDS:
        np.testing.assert_equal(_nearest((grid[1:] + grid[:-1])/2, grid),
                                grid[[0,2,2,4,4,6,6]])
    m, n = 32, 192
    w = rng.normal(size=(m,n))
    w[:,64:128] = rng.uniform(-2, 2, size=(m,64))
    w[:,128::16] *= 8
    def spd(d):
        x = rng.normal(size=(d, d))
        return x @ x.T / d + .2 * np.eye(d)
    R, C = spd(m), spd(n)
    for mode in ("e2m1", "e0m3", "mse", "boa"):
        out = quantize(w, R, C, policy=mode)
        err = w - out.weight
        direct = np.sum((R @ err @ C) * err)
        np.testing.assert_allclose(out.loss, direct, rtol=1e-11)
        chosen = np.take_along_axis(out.costs, out.formats[...,None], axis=2)
        np.testing.assert_allclose(chosen.sum(), direct, rtol=1e-11)
        # Independent traversal. Process a full row at a time over the fixed map.
        ur, uc = _factor(R), _factor(C)
        live = w.copy()
        q = np.empty_like(w)
        for i in range(m):
            for j in range(n):
                f = out.formats[i//16, j//64]
                s = out.alpha * out.scales[i, j//16]
                q[i,j] = s * _nearest(live[i,j]/s, GRIDS[f])
                e = (live[i,j] - q[i,j]) / (ur[i,i]*uc[j,j])
                live[i:,j:] -= e * ur[i,i:,None] * uc[j,j:]
        np.testing.assert_allclose(out.weight, q, atol=1e-12)
        print(mode, "quadratic", round(direct,5), "map", out.formats.tolist())
    replay = quantize(w, R, C, policy=out.formats)
    np.testing.assert_array_equal(out.weight, replay.weight)
    np.testing.assert_allclose(out.loss, np.min(out.costs, axis=-1).sum())
    assert quantize(np.zeros((3,64)), np.eye(3), np.eye(64)).loss == 0
    # Contrast a single-tile decision with weight MSE under correlated inputs.
    # These random matrices only check that the criteria can disagree.
    rng = np.random.default_rng(15)
    different = 0
    for _ in range(35):
        w = rng.normal(size=(16, 64))
        x, y = rng.normal(size=(16, 8)), rng.normal(size=(64, 32))
        R = x @ x.T / 16 + .05 * np.eye(16)
        C = y @ y.T / 64 + .05 * np.eye(64)
        a = quantize(w, R, C)
        b = quantize(w, R, C, policy="mse")
        if a.formats.item() != b.formats.item():
            different += 1
            assert a.loss <= b.loss
            assert np.sum((w-b.weight)**2) <= np.sum((w-a.weight)**2)
    print("MSE and BoA chose different formats on", different, "of 35 synthetic tiles")
    print("Synthetic tests passed. No model accuracy or throughput measured.")


if __name__ == "__main__":
    _self_test()
```

### `check_selectors.py`

```python
"""Small-matrix oracles for the experiment brief. NumPy only.
Use the dense updates here for unit tests, never for a full checkpoint.
"""
import numpy as np
import boa_mixfp4 as ref


def loss(err, R, C):
    return float(np.sum(err * (R @ err @ C)))


def tiles(shape, r=16):
    n, k = shape
    assert k % 64 == 0
    for i in range(0, n, r):
        for j in range(0, k, 64):
            yield (i // r, j // 64), (slice(i, i+r), slice(j, j+64))


def static_map(w, R, C, *, hessian=True, r=16, alpha=None):
    """Method A or its static MSE control. Replay the map in BoA."""
    alpha = ref.tensor_scale(w) if alpha is None else alpha
    scales = np.repeat(ref._scales(w, alpha), 16, axis=-1) * alpha
    candidates = [s * ref._nearest(w/s, grid)
                  for s, grid in zip(scales, ref.GRIDS)]
    bits = np.zeros(((w.shape[0]+r-1)//r, w.shape[1]//64), dtype=np.uint8)
    for ij, (I, J) in tiles(w.shape, r):
        errors = [w[I,J] - q[I,J] for q in candidates]
        scores = [(loss(e, R[I,I], C[J,J]) if hessian else np.sum(e*e))
                  for e in errors]
        bits[ij] = np.argmin(scores)
    return ref.quantize(w, R, C, alpha=alpha, r=r, policy=bits)


def bank_cd(w, R, C, *, r=16, alpha=None, sweeps=3):
    """Method B. Return the selected dequantized weights, map and loss trace."""
    banks = [ref.quantize(w, R, C, alpha=alpha, r=r, policy=mode).weight
             for mode in ('e2m1', 'e0m3')]
    q = banks[0].copy()
    bits = np.zeros(((w.shape[0]+r-1)//r, w.shape[1]//64), dtype=np.uint8)
    G = R @ (w-q) @ C
    trace = [loss(w-q, R, C)]
    for _ in range(sweeps):
        start = len(trace)
        for ij, (I, J) in tiles(w.shape, r):
            f = 1 - int(bits[ij])
            D = banks[f][I,J] - q[I,J]
            delta = -2 * np.sum(G[I,J]*D) + loss(D, R[I,I], C[J,J])
            trial = q.copy()
            trial[I,J] = banks[f][I,J]
            direct = loss(w-trial, R, C)
            np.testing.assert_allclose(delta, direct-trace[-1], rtol=1e-9, atol=1e-10)
            if delta < -1.e-12 * max(1., trace[-1]):
                q = trial
                bits[ij] = f
                G -= R[:,I] @ D @ C[J,:]
                np.testing.assert_allclose(G, R @ (w-q) @ C, rtol=1e-9, atol=1e-10)
                trace.append(direct)
        if start == len(trace):
            break
    assert np.all(np.diff(trace) < 0)
    return q, bits, trace


def main():
    rng = np.random.default_rng(37)
    def spd(d):
        x = rng.normal(size=(d,d))
        return x @ x.T / d + .15*np.eye(d)
    w = rng.normal(size=(32,192))
    w[:,:64] = rng.uniform(-2,2,size=(32,64))
    w[:,128::16] *= 10
    R,C = spd(32),spd(192)
    for name, result in [('static MSE',static_map(w,R,C,hessian=False)),
                         ('A',static_map(w,R,C)),
                         ('dynamic MSE',ref.quantize(w,R,C,policy='mse')),
                         ('C',ref.quantize(w,R,C))]:
        np.testing.assert_allclose(result.loss,loss(w-result.weight,R,C),rtol=1e-10)
        print(name, result.formats.tolist(), 'quadratic', round(result.loss,6))
    q, bits, trace = bank_cd(w,R,C)
    # A strong correlation can leave no profitable single-tile move.
    _, _, second = bank_cd(w, R + 3.85*np.eye(32), C + 3.85*np.eye(192))
    assert len(second) > 1  # exercise accepted updates as well as rejected ones
    print("B additional regularized test, accepted moves", len(second)-1)
    print('B', bits.tolist(), 'accepted loss trace',np.round(trace,6))
    ri,ci = np.eye(32), np.eye(192)
    controls = [static_map(w,ri,ci),static_map(w,ri,ci,hessian=False),
                ref.quantize(w,ri,ci),ref.quantize(w,ri,ci,policy='mse')]
    for result in controls[1:]:
        np.testing.assert_array_equal(result.formats, controls[0].formats)
        np.testing.assert_array_equal(result.weight, controls[0].weight)
    print('Selector checks passed on synthetic inputs only.')


if __name__ == '__main__':
    main()
```
