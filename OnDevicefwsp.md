# Task: experiments to turn the on-device FWSP loop fix into a method paper

You are continuing an existing project on this machine. Work on your own, in the order below.
Stop only where this file says STOP. Read all of it before you run anything.

## 0. Settings the owner may edit

- BUDGET_HOURS = 25 GPU hours in total (the GPU is rented by the hour; do not exceed this)
- PHASE 6 (full 500 problems, 3 seeds) needs the owner's written go-ahead. Never start it yourself.

## 1. Background

**Goal of the paper.** A weight repair for small on-device LLMs that needs no gradients, no bigger LLM,
and memory that grows only with the layer width. It should forget less than FWSP when many edits are applied.

**FWSP** = "Do We Really Need an LLM for Weight-Space Programming?" (arXiv 2611.34612). Forward passes only,
closed-form solvers, a protected subspace, and a verify-and-rollback stage.

**Our method (rank-1 edit per layer, added to the MLP down_proj weight):**

    delta_W = k * u c^T        added output for a token = k * (c . h) * u

- h = MLP hidden activation (input of down_proj) for the token
- u = write direction (size of the residual stream)
- c = read vector (size of the MLP hidden layer)

Read vector, the "running rule" (two vectors per edit, no matrix):

    m = mean of h over loop tokens
    c = m / (m . m)
    for each normal token h:
        fired = c . h
        c = c - 0.5 * fired * h / (h . h)          # fire less on normal text
        c = c + (1 - c . m) * m / (m . m)          # keep firing fully on loops

Variants that already exist here:

| name | write direction u | read vector c |
|---|---|---|
| edit | published LLM-written edit (delta.npz) | published |
| softbroad | published | exact closed-form solve on broad text (needs a width x width matrix) |
| stream | published | running rule |
| own | mean layer output on healthy tokens minus mean on loop tokens | running rule |
| own2 | as own, but healthy = last 200 tokens before `</think>` | running rule |
| fwsp (old row) | an MLP FisherGate at layers 15/19 | INVALID, see section 2 |

The paper stands on **own at k = 1**, because it uses no LLM-written edit anywhere.

## 2. Results so far (do NOT rerun these)

Model Qwen3.5-0.8B, float, layers 15 and 19. 200 MATH-500 problems, thinking on, 32,768 new tokens, strict grading.

| variant | seed 0 | seed 1 | pooled | arithmetic (300 Q) vs base |
|---|---|---|---|---|
| base | 6.5% | not rerun | | |
| edit | 56.0% | | 55.3% | -5.33 points |
| stream 1x | 60.5% | 56.0% | 58.3% | -0.67 |
| own k=1 | 54.0% | 52.5% | 53.3% | -0.67 |
| own2 k=1 | 52.0% | | | |

- own k=1 is level with edit (pooled p = 0.43). own2 did not help: drop it.
- More strength (k = 1.5, 2) removes more loops but fewer runs finish. Keep k = 1.
- Thinking off, GSM8K / MMLU / HumanEval: every variant, including edit, is within about 2 points of base
  (base 51.7 / 49.3 / 34.1).
- The old "fwsp" row scored 11.0%. It is not what the FWSP paper does on this model, so never report it as FWSP.
- Pass line used so far: 46% (80% of edit's gain over base).
- Personalization (pers_poc.py): recall 94-97%, but 75-89% near-miss errors. It is NOT part of the paper claims.

## 3. Files expected on this machine

- /home/RESULTS.md and /home/poc_out/partB/ : long_table.md, long_paired.md, own_sweep.json, NOTES.md, generations, logs
- Gate-0 folder: base/ (model), acts/, delta.npz, common.py (loop-onset rule), collect.py, answers4.py (300 arithmetic), looptest.py (MATH-500)
- loop_stream.py, nm_float.py, prompts_nm.py, pers_poc.py

**First action:** check these exist and read /home/RESULTS.md and NOTES.md.
If the folder or the saved activations are missing (for example a fresh machine), STOP and tell the owner which files are missing. Do not rebuild from memory.

## 4. Rules

1. Forward passes only for every method of ours. No gradient steps. Baselines may use what their paper uses; say so.
2. Never report a number you did not measure. Never fill a gap with an estimate.
3. Same grader, sampling settings, loop-onset rule and table columns as section 3.2 of RESULTS.md.
4. Never use the published edit (delta.npz) inside `own`, not even to set a scale. Cosine with it is a diagnostic only.
5. When a paper detail is unclear, read the paper. If still unclear, pick the simplest reading, and list every guess in NOTES.md.
   A baseline built on guesses must be labelled "our reading of X" in every table.
6. Keep three disjoint problem sets and write their ids to a file: FIT (for directions and read vectors),
   SELECT (for any choice such as k), TEST (the 200 problems). Nothing is ever tuned on TEST.
7. Paired tests against `edit` and against `own k=1` for every new row (right->wrong and wrong->right counts, exact p).
8. Append each result to /home/RESULTS_PAPER.md as soon as its run ends. Keep a 10-line summary at the top, updated after each phase.
9. A run that crashes is retried once. If it crashes again, skip it, note why, and move on. Do not leave the GPU idle.
10. Never rerun base on MATH-500 at 32k (it is the slowest run and the number is known), except where a phase asks for a new model.

## 5. Before any GPU work

Print a time estimate per phase and the total. If phases 1 to 5 exceed BUDGET_HOURS, cut from the bottom
(phase 5 first, then phase 4) until they fit, list what you cut, and continue. Track hours used after every run.
If the budget runs out, finish the current run, write the summary, and STOP.

## 6. Phases

### Phase 1: baselines that could kill the paper (do first)

**1a. Real FWSP edit on this model.** Read arXiv 2611.34612 and implement what it actually does for Qwen3.5-0.8B.
Notes from a partial read, to verify and not to trust: the fix edits the output row of the `</think>` token plus a
bias shift in another module; the paper reports 9.6% -> 29.6% on 125 problems with a 1,408-token budget; no code link was seen.
- First reproduce their setting (their budget, as close as you can to their problems) to check the implementation.
  If you are more than 8 points from their reported number, say so and list the likely causes.
- Then run it on TEST at 32,768 tokens, plus arithmetic, GSM8K, MMLU and HumanEval (thinking off).
- Also run `own k=1` and `stream` at the 1,408-token budget on TEST, so both methods are seen at both budgets.

**1b. Low-memory exact solve (FWSP's Woodbury form).** Read vector from the exact solve using only N stored normal tokens,
N in {100, 300, 1000}, with u as in `own`. Report memory, leak on held-out normal text (math and chat), arithmetic, and TEST accuracy for N = 300.
This is the baseline the running rule must match or beat at 14 KB.

**1c. Token-bias baseline.** The post https://kohsukeide.github.io/blog/posts/weight-edit-files/index.html (and its page 2,
more-results.html) describes a vocabulary logit bias plus a small copy rule that fixes the same loop. Read it and implement
the bias (and the copy rule if it is specified well enough). If the pages cannot be reached, implement the simplest forward-only
logit bias you can justify, and label it "our approximation". Run on TEST at 32k plus all side-effect sets.

**Gate 1 (write the verdict into the summary, then continue either way):**
- If 1a at 32k is within 3 points of `own k=1` AND has equal or lower side effects: verdict "FWSP already solves this case".
- If 1b at N = 300 matches the running rule on leak, arithmetic and accuracy: verdict "memory advantage is 14 KB vs ~2 MB only".
- If 1c matches `own k=1` on accuracy with equal or lower side effects: verdict "a bias is enough for this failure".

### Phase 2: a second case (biggest open risk)

**2a. Second model.** Qwen3.5-2B, same failure. Measure base on TEST first (thinking on, 32k, same settings; this base run is allowed).
If fewer than 15% of base runs loop, pick the next size that does loop and say so.
Then apply the whole `own` recipe from scratch on that model: collect healthy and loop activations on FIT, pick two layers by the same
rule used for 15/19 on the 0.8B model (take them at the same relative depth if no rule was recorded, and note it),
u from means, c from the running rule on normal text, k = 1 (also k = 0.5 if time allows, chosen on SELECT by finish rate).
No values copied from the 0.8B model. Report TEST accuracy, loop share, finish share, and all side-effect sets.

**2b. Second behaviour.** Pick ONE repair task from the FWSP paper that can be set up in under 2 hours (backdoor removal is the first choice).
Use the same recipe: mean difference between faulty and healthy activations for u, running rule for c, forward-only choice of k on SELECT.
Report the task metric and the side-effect sets, next to the paper's own number for that task. If it cannot be set up in 2 hours, skip it and say why.

**Gate 2:** "recipe generalises" if 2a passes 80% of the gain that the best available reference reaches on that model
(or, with no reference, removes at least half of the loops with under 2 points arithmetic loss), or if 2b works. Write the verdict and continue.

### Phase 3: many edits (the forgetting claim)

Stream of edits: the loop fix first, then single-preference edits from pers_poc.py (one preference = one rank-1 edit), up to 100 edits,
applied one after another at one layer.
Protection methods to compare, same edits and same order:
- none (c = key only)
- exact solve with the full matrix
- hard projection onto the null space of the top normal-text directions (FWSP / AlphaEdit style), with the rank chosen on SELECT
- running rule (ours), where the rule keeps updating on normal text between edits

After 1, 10, 25, 50 and 100 edits measure: perplexity on 20k held-out tokens of normal text, the 300 arithmetic questions,
GSM8K / MMLU / HumanEval (thinking off, 300 / 300 / all), recall of the first 10 edits, and loop share on 50 TEST problems (is the loop fix still alive).
Repeat the whole curve with 3 different calibration (normal-text) sets to test sensitivity to calibration. Report the edit norm relative to W at each point.
Draw one table per metric: rows = methods, columns = number of edits.

### Phase 4: on-device conditions

**4a. Fully quantized model.** 4-bit weights in every linear layer (use the quantizer already used on this machine; if none, a standard 4-bit one; name it).
All statistics, directions and read vectors must be collected on the quantized model itself. The edit stays a separate float side patch (u, c, k) added at run time;
the 4-bit codes are never changed. Run `own k=1` on TEST plus arithmetic and the side-effect sets. Also report the quantized base on arithmetic and side-effect sets.
**4b. Stream content.** Learn c from (i) chat text only, (ii) chat first and code later, (iii) text that itself contains some loop tokens.
Report leak over time (every 500 tokens) and final TEST accuracy for (i). This shows drift, or no drift.
**4c. Cost.** On CPU only: bytes per edit, time per token for the rule update, time for the exact solve at the same width, peak memory for both.

### Phase 5: numbers for the math section (CPU, cheap)

For layers 15 and 19: distance between the running c and the exact-solve c (cosine, and leak ratio) after 100, 300, 1k, 3k, 10k, 30k tokens,
for step sizes 0.1, 0.25, 0.5 and 1.0, over 5 random token orders. Save the curves as a CSV and a plot.

### Phase 6: final numbers (ONLY after the owner says go)

Full 500 problems, seeds 0-2, 32k tokens, for: edit, stream, own k=1, the real FWSP edit (1a), the token bias (1c), and the best row from 4a.

## 7. Deliverables (all under /home/paper_out/)

- RESULTS_PAPER.md: 10-line summary at the top, the three gate verdicts, then one section per phase with tables and paired tests
- NOTES.md: every guess, deviation, bug fixed, model or dataset substitution, and what was cut for budget
- COMMANDS.md: the exact commands, in order
- splits.json: FIT / SELECT / TEST ids for every model
- every generation file and log, so any number can be re-graded
- hours used per phase

## 8. When the queue is empty

1. Update the summary at the top of RESULTS_PAPER.md.
2. Print "QUEUE DONE" and the hours used.
3. Stop all GPU processes so the machine can be shut down.
