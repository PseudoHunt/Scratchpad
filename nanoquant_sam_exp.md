# Experiment brief: acceptance length of a NanoQuant-quantized DFlash drafter

## What this is for

Sanjay is an ML researcher working on on-device (mobile phone) LLM inference. He wants to know whether the DFlash speculative-decoding drafter for Qwen3-4B can be compressed to about 1 bit per weight or less with NanoQuant without losing much acceptance length (tau). On a phone, decoding is limited by memory bandwidth, so a smaller drafter is cheaper to run per draft step, but only if tau holds up.

This experiment measures tau only. Speed, phone kernels and energy are out of scope.

## Your role

You are the executor. You set up the code, run the experiments and report what you measured. A separate lead-researcher session (another Claude) decides direction. Sanjay relays your reports to it and brings back decisions.

Stop at every checkpoint below, write the report, and wait. Do not start Phase B work (anything involving SAM) on your own.

## Ground rules

- Separate what you measured from what you assume. Every number in a report is either measured in this run (give the command and log path) or marked as an estimate.
- Keep the eval protocol identical across all arms: same prompts, same order, same decoding settings, same seeds, same block size.
- No eval prompts in calibration data. Check for overlap and say that you checked.
- Items in this brief marked (unverified) were not checked against the code. If the repo disagrees with this brief, trust the repo and report the mismatch.
- Record for every run: git commit of each repo, full command, seed, config, wall-clock time, peak GPU memory.
- Keep everything on this machine. Do not upload weights, data or results anywhere.
- If a step looks like it will take more than twice its budget, stop and report instead of pushing on.

## Background

**DFlash** is a speculative decoding method. A small block-diffusion drafter predicts a block of future tokens in one forward pass, conditioned on hidden features taken from the target model. The target then verifies the block in parallel.
- Repo: https://github.com/z-lab/dflash
- Drafter: `z-lab/Qwen3-4B-DFlash-b16` on Hugging Face, listed as 0.5B parameters, BF16. The "b16" presumably means block size 16 (unverified).
- Target: `Qwen/Qwen3-4B` (confirm the exact target checkpoint from the drafter's config or the repo).
- Whether the training recipe is released is unknown. An older README said it would come later.
- The paper's benchmarks include GSM8K, Math500, AIME25, HumanEval, MBPP, LiveCodeBench and MT-Bench.

**NanoQuant** is a post-training quantization method for 1-bit and sub-1-bit weights.
- Repo: https://github.com/SamsungLabs/NanoQuant (named in the paper; not yet opened by anyone on this project).
- Each linear weight W (n x m) is replaced by `s1 * (U @ V.T) * s2`, where U (n x r) and V (m x r) hold only -1 and +1, and s1 (n) and s2 (m) are FP16 scale vectors.
- Bits per weight for one layer: `(r + 16) * (n + m) / (n * m)`. Pick the rank r per layer from the target bits per weight.
- Pipeline:
  1. Global calibration: diagonal preconditioners from activation and gradient statistics, with shrinkage (the paper uses about 0.2 for Qwen models).
  2. Per block, in order: (a) tune the block's full-precision weights to absorb error from earlier quantized blocks; (b) initialize U, V, s1, s2 per layer with the LB-ADMM solver, then balance factor magnitudes; (c) refine latent U, V and the scales with a straight-through estimator against the full-precision block output (weighted MSE).
  3. Freeze the signs. Tune only the scales with a KL loss between full-precision and quantized model outputs.
- Paper hyperparameters: 128 calibration sequences of length 2048, seed 0; step (a) lr 1e-4 batch 4; step (c) lr 1e-5 batch 1; phase 3 lr 1e-6 batch 1; 8 epochs each with cosine schedule; 400 ADMM steps with a linear penalty schedule; torch 2.6.0, transformers 4.51.3.
- It quantizes the linear layers inside decoder blocks. Embeddings and the output head stay full precision.

**Why the adapter is the hard part.** NanoQuant assumes a standard causal LM fed text tokens with a next-token loss. The drafter instead takes target hidden features plus a masked block and predicts the block. So calibration inputs, the loss used for gradient statistics, and the phase-3 KL loss all have to be rebuilt around the drafter's own forward pass.

## Phase 0: recon (budget 1 to 2 hours). Checkpoint 1.

1. Report hardware: GPU model, memory, driver, CUDA, free disk.
2. Clone both repos. Record commits. Read them before writing code.
3. Report on the DFlash side:
   - drafter architecture: layer count, hidden size, list of linear layers with shapes, parameter count per group;
   - which parts are shared with or copied from the target (embeddings, output head) and whether they count toward the 0.5B;
   - exactly which target hidden features the drafter consumes and how they enter (which layers, any fusion or projection layer);
   - whether training code and data preparation are in the repo;
   - how the benchmark script defines and computes tau (quote the definition, including whether the bonus token counts).
4. Report on the NanoQuant side: entry points, where the model forward and the losses are assumed, and what must change for a non-standard model.
5. Propose the adapter design and a time estimate.

## Phase 1: FP16 baseline tau (budget 2 to 4 hours). Checkpoint 2.

1. Run the repo's own eval with the unmodified drafter. Greedy decoding (temperature 0).
2. Fix an eval set: a subset of each benchmark the repo supports, large enough that the tau confidence interval is tight. Aim for a 95% interval of about plus or minus 2% of tau, and report the interval you got (bootstrap over prompts).
3. Save per-prompt results (accepted length for every draft-verify cycle) so later arms can be compared prompt by prompt.
4. If the paper or repo states tau for this drafter, compare. If not, say so.

## Phase 2: 4-bit baseline drafter (budget 1 to 2 hours)

Quantize the same drafter layers to 4 bits with a simple standard method (round-to-nearest per channel first; GPTQ or AWQ if it is quick to wire in). Measure tau with the Phase 1 protocol.

This arm matters. A 4-bit drafter is the realistic alternative on a phone, so the sub-1-bit arms are judged against it, not only against FP16.

## Phase 3: NanoQuant adapter (budget 1 to 2 days)

1. Calibration data. Build sequences that match how the drafter is used: prompts from training splits (not eval prompts), target-generated continuations, target hidden features extracted the same way the inference path does it, then anchor positions and masked blocks as the drafter expects. If the repo has a training data pipeline, reuse it. Build two sets: 128 and 512 sequences. Hold out a separate set of 64 for diagnostics.
2. Block reconstruction. Teacher is the full-precision drafter block output on the same inputs.
3. Gradient statistics for the preconditioners. Use the drafter's own training loss on masked-block positions.
4. Phase-3 scale tuning. KL between the full-precision drafter's and the quantized drafter's output distributions on masked-block positions. The teacher is the full-precision drafter, not the target model.
5. Layers. Quantize linear layers in the drafter's transformer blocks. Keep embeddings, output head and any feature-fusion layer in full precision at first, and report their size in MB so the true compressed size is known.
6. Eval path. After quantization, write the dequantized weights `s1 * (sign(U) @ sign(V).T) * s2` back into ordinary BF16 linear layers and run the unchanged DFlash eval. Verify on a few inputs that this model's logits match the fake-quantized model's logits.
7. Sanity check before spending GPU time: run the unmodified NanoQuant on a small standard model from its paper (Qwen3-0.6B at 1 bit; the paper reports WikiText-2 perplexity 27.56, against 12.66 for full precision) to confirm the code reproduces.

## Phase 4: NanoQuant runs (budget 2 to 4 hours)

Arms, each with the Phase 1 eval protocol:

| Arm | Bits per weight | Calibration sequences | Seeds |
|---|---|---|---|
| A | 2.0 | 128 | 1 |
| B | 1.0 | 128 | 2 |
| C | 1.0 | 512 | 2 |
| D | 0.55 | 512 | 2 |

For each arm also record:
- block reconstruction loss per block on the calibration set and on the held-out set, after step (c);
- phase-3 KL on calibration and held-out, before and after scale tuning;
- sign-flip ratio per layer during step (c);
- compressed size in MB of quantized layers plus everything left in full precision.

## Checkpoint 3: final report for Phase A

Use the report format below. Do not interpret beyond what the numbers show. Do not begin any SAM variant.

## Phase B (only after the lead researcher says so)

Possible follow-ups, in the order they would be tried: plain SAM on phase-3 scale tuning; SAM applied through the sign function on step (c) latents; a bit-flip perturbation restricted to near-zero latents. Details will come with the go-ahead.

## Report format (every checkpoint)

Write `reports/checkpoint_N.md` and print it. Sections:

1. **Status**: done, partly done, or blocked, in one line.
2. **Results table**: one row per arm with tau, 95% interval, tau relative to FP16 and to 4-bit, compressed MB, run time.
3. **Diagnostics**: calibration against held-out losses per arm.
4. **Deviations**: anything that differs from this brief, and why.
5. **Unverified or shaky**: anything you could not check.
6. **Questions for the lead researcher**: only decisions you cannot make from the brief.
7. **Artifacts**: paths to logs, configs, per-prompt result files.
