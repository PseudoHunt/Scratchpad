# program.md: 30-trial search for a step-width rule

You are the research agent. Work in `PseudoHunt/nested-babai-public`, starting from branch `experiment/rd-bank`.
Create the branch `autosearch/scale-rule` and put all new files in `autosearch/`.
Read `STEP_RCO.md`, `CLAUDE.md`, and `scripts/rco_steps.py` before you start.

## 1. Question

Llama-3.2-1B is quantized to a 4-bit grid (group size 128), and the codes are entropy-coded. A wider step gives fewer bits
but more error. Can a **simple, explainable rule** choose the step width of each 256-row block better than one uniform 1.4x
step, at the same entropy-coded size?

You are looking for a better **damage predictor**: a formula that says how much each width will hurt each block.
A frozen solver then turns those predictions into widths that fit the bit budget.

## 2. What is already known

Do not repeat these runs. All use calibration seed 0.

KL on 16 WikiText-2 validation windows, from `results/rd_bank_s0/`:

| Config | KL | ideal bpw | wiki2 PPL | c4-new PPL |
|---|---|---|---|---|
| Uniform 1.4x | 0.1170 | 3.389 | 10.943* | 17.361* |
| RCO, whole layers (`plain`) | 0.1196 | 3.374 | 10.963 | 17.433 |
| RCO, 256-row blocks (`blocks`) | 0.1149 | 3.379 | 10.876 | 17.269 |
| RD-bank + RCO (`rco`) | 0.1173 | 3.386 | 10.955 | 17.369 |

\* from `local_w4_step1.4_s0` in `results/LOW_ENTROPY.md`.

- Free per-layer choice with RCO did not beat uniform 1.4x. Only 256-row blocks look slightly better, on one seed.
- The metric is suspect. Search KL sometimes jumps from about 0.1 to above 0.3.
- Uniform 1.0x from the option database has *worse* KL (0.1682) than 1.4x (0.1170), though it uses more bits. A separately
  solved native W4 run has much *better* wiki2 PPL (10.224 vs 10.943). The cause is not known. It could be noise from
  16 windows, or bias because every database option was solved on inputs propagated through the 1.4x weights.

**So the metric must pass Phase 0 before any search starts.**

## 3. Files

| File | Who may change it |
|---|---|
| `autosearch/damage.py` | You, in every trial. This is the **only** file you edit after Phase 0. |
| `autosearch/evaluate.py` | You write it in Phase 0. Frozen once Sanjay approves it. |
| `autosearch/final.py` | Same. Reads the hidden sets. Run once, in Phase 2. |
| `autosearch/results.tsv` | Append only. One row per trial, failures included. |
| `autosearch/NOTES.md` | You. A short reason and lesson for each trial. |

Do not change `turboboa/` or the existing files in `scripts/`.

### `damage.py`

```python
def damage(f, widths):
    """f: dict of per-block feature arrays. Returns float array [n_blocks, n_widths]. Lower = less harm."""
```

Allowed features: `rd_loss` (summed over the block), weight error, code entropy, step size, weight statistics, tensor type
(q/k/v/o/gate/up/down), and depth as a fraction from 0 to 1.

Limits:
- At most 6 tunable constants.
- No tables indexed by layer or block number.
- No reading of KL, PPL, or earlier RCO allocations.

### `evaluate.py`

1. Load the option database and compute the features.
2. Call `damage()`, then pick widths with the knapsack plus real-rate check already in `rco_steps.py` (`dp`, `decode`).
3. Assert that the **real mixed ideal bpw is no higher than uniform 1.4x**. Recompute that budget from the database.
   It should be about 3.389.
4. Mix the stored codes and scales (no new solve), then compute KL(FP16 || quantized) per window on the search set.
5. Print one JSON line: `score`, 95% CI, mean KL, worst-window KL, ideal bpw, Huffman bpw, blocks per width, seconds.

**Score** = mean over windows of `log(KL_rule / KL_uniform1.4)`. Below 0 is better than uniform. The log and the pairing
stop a few spiky windows from deciding the result. Always report mean and worst-window KL too, so spikes stay visible.
Get the CI from a paired bootstrap over windows (10,000 resamples, fixed seed).

## 4. Data

| Set | Content | When it is used |
|---|---|---|
| Calibration | Existing 128 WikiText-2 train windows, seed 0 | Hessians only |
| Search | WikiText-2 **validation**, windows 0-63 | Every trial |
| Hidden A | WikiText-2 **validation**, windows 64 to the end | Phase 2, once |
| Hidden B | 64 windows from `en/c4-validation.00001-of-00008.json.gz` | Phase 2, once |
| Test | wiki2 test and c4-new PPL | Phase 2, once |

Windows are 2048 tokens and do not overlap. Assert that Hidden A has at least 32 windows; if not, stop and report.
Never open the hidden or test sets during Phase 1, even to debug.

## 5. Phase 0: build and check the metric

Set up the environment from `HANDOFF.md` section 1. Then build the option database (about 63 min on an A30):

```bash
source env.sh
export NB_GPU_LOCK=/tmp/nb_gpu.lock
cd "$NB_ROOT/turboboa"
python -u main.py --llm_path "$LLAMA_PATH" --w_bits 4 --group_size 128 --block_v --n_quant_rows 16 --consider_dX \
  --adaptive_qparam --refine_qparam --qparam_comput Hessian --seed 0 --nsamples 128 \
  --rd_loss --rco_db_options ../scripts/step_options.json --dump_dir "$NB_ROOT/results/autosearch_s0/db"
```

An interrupted build must restart from the beginning. The database is too big for git, so keep it on persistent disk if there
is any. Check that `git status` does not list its `.npz` files.

Then run these checks:

| Check | Pass condition |
|---|---|
| **Repeat** | The same config scored twice gives the same score |
| **Reproduce** | Uniform 1.4x has ideal bpw of 3.389 +/- 0.005 and KL of 0.117 +/- 0.005 on windows 0-15 |
| **Order** | On 64 windows, uniform 1.0x scores better than 1.4x, and 1.8x scores worse |
| **Noise** | Report the CI half-width for the `blocks` RCO config (`results/rd_bank_s0/blocks/rco.json`) against uniform 1.4x |

If **Order** fails for 1.0x, solve native W4 with `scripts/run.sh autosearch_w4_s0 0 4` (about 25 min) and score it on the
same windows:
- Native W4 beats 1.4x but database 1.0x does not: the database is biased toward 1.4x. **Stop and report.**
- Native W4 also loses to 1.4x: this KL does not track quality. **Stop and report.**

**Stop here in every case.** Commit, show Sanjay the check results and `evaluate.py`, and wait for his approval.

## 6. Phase 1: 30 trials

First score these references. They do not count as trials: uniform 1.4x, the `blocks` RCO config, and `damage = rd_loss`.
The best rule so far starts as `damage = rd_loss`.

For each trial:
1. Write one sentence in `NOTES.md`: what you will change and why it should help.
2. Make **one** change in `damage.py`.
3. Run `evaluate.py`.
4. Keep the change if the score is lower than the best so far. Otherwise revert `damage.py`.
5. Append to `results.tsv`: trial, commit, score, CI, mean KL, worst KL, ideal bpw, Huffman bpw, kept or reverted, description.
6. Commit and **push** before the next trial. The instance can vanish at any time.

Ideas to start from:
- Normalize `rd_loss` by the layer's output energy.
- Scale it by tensor type or by depth.
- Use a power of `rd_loss` in place of a linear cost.
- Add a penalty for clipping or for large weights.
- Shrink each block's estimate toward its layer mean.

Hard limits:
- 30 trials. Crashed trials count.
- 4 GPU hours in total, including Phase 0. If Phase 0 used more than 2, ask before you continue.
- Stop early after 12 trials in a row with no kept change.
- Never raise a limit yourself.

Then run a control: 30 random draws of the best rule's constants, scored on the search set. If the best random draw matches
your best rule, say so. It means the formula matters more than the agent's tuning.

## 7. Phase 2: one final test

1. Freeze the 3 best rules. Commit them **before** running `final.py`.
2. Score all 3, plus the `blocks` RCO config, on Hidden A and Hidden B. Use 98.3% CIs, because there are 3 candidates.
3. Take the candidate with the best average score across Hidden A and Hidden B. Compute wiki2 and c4-new PPL for it only.

| Result | Meaning |
|---|---|
| **PASS** | One rule has its whole CI below 0 on both hidden sets, **and** a better average score than `blocks` RCO |
| **PARTIAL** | It beats uniform on both hidden sets but not `blocks` RCO |
| **FAIL** | Anything else |

- **PASS:** propose a seed-1 repeat with a new database and the rule unchanged. Do not call it a finding before that repeat holds.
- **PARTIAL:** report it. The rule may still be useful because it needs no gradient search.
- **FAIL:** stop. Do not add trials, swap metrics, or look for a subset where it wins.

## 8. AdaRound

The current best line uses AdaRound with RTN scales, but that code is not on any public branch of this repo.
**Do not rewrite it from memory.** Run this pilot on the TurboBoA database. After a PASS, ask Sanjay for the AdaRound code,
then test whether the same rule carries over without retuning.

## 9. Final report

Write `autosearch/REPORT.md`, one page at most:
- The verdict, with the hidden-set table.
- The winning formula in plain math.
- **Why it works**: remove one term at a time and show the effect on the search set.
- The number of trials run, kept, and crashed, and the GPU hours used.
- Anything that looked like a win but did not hold up.

Report failures as plainly as wins. If you find a bug in `evaluate.py` after approval, stop and tell Sanjay. Do not patch it
quietly, because every earlier score would then be wrong.
