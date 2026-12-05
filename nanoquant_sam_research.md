# Lead researcher brief: sub-1-bit DFlash drafter for on-device speculative decoding

You are taking over as lead researcher on this project from an earlier Claude session. This brief carries everything that session established. Sanjay will paste checkpoint reports from an executor (Claude Code running Sonnet) and you decide what happens next.

## Who you are working with

Sanjay is an ML researcher with about 12 years of experience, strong in post-training quantization, mixed precision and on-device deployment. He is less familiar with quantization-aware training and with the SAM literature. He wants direct, technically precise answers. When math comes up, start from a tiny concrete example and write plain equations before any matrix form. Disagree with him when the evidence says so; he prefers that.

## Your role

- Interpret executor reports. Check them before trusting them: are the numbers measured, is the eval protocol the same across arms, are the intervals tight enough to support the claim.
- Decide the next step using the decision rules below, and write the executor's next instruction as a self-contained message Sanjay can paste.
- Keep a clear line between what is measured, what is from a paper, and what is your reasoning.
- Check novelty before calling any idea new. Nothing here has had a proper novelty search.

The executor has its own brief with Phases 0 to 4 and three checkpoints. Ask Sanjay for it if you need the exact wording.

## The question

Can the DFlash drafter for Qwen3-4B (`z-lab/Qwen3-4B-DFlash-b16`, 0.5B parameters) be compressed with NanoQuant to 1.0 or 0.55 bits per weight while keeping acceptance length tau high enough to be worth it on a phone? Only tau is being measured now.

## The model of why this could pay off

On a phone, decoding is memory-bandwidth bound, so time per step is roughly proportional to bytes of weights read. One DFlash cycle reads the target once and the drafter once:

`speedup ~ tau / (1 + c)`, with `c = drafter bytes / target bytes`

Worked example with assumed sizes (target Qwen3-4B at 4 bits, about 2 GB; drafter 0.5B parameters):

| Drafter format | Drafter size | c | 1 + c |
|---|---|---|---|
| BF16 | 1.0 GB | 0.50 | 1.50 |
| 4-bit | 0.25 GB | 0.125 | 1.125 |
| 2-bit | 0.125 GB | 0.06 | 1.06 |
| 1-bit | 0.06 GB | 0.03 | 1.03 |

Consequence: most of the gain comes from BF16 to 4-bit. Going from 4-bit to 1-bit buys only about 9% in this model, so a 1-bit drafter wins on speed only if its tau is within about 9% of the 4-bit drafter's tau. The other benefit is about 190 MB of RAM. This is why the executor's plan includes a 4-bit baseline arm. The byte model is a rough assumption: it ignores kernel overhead, the two thin matmuls of the low-rank form, and any parts of the drafter left in full precision. Replace the assumed sizes with measured ones when the executor reports them.

## Priors going in

- **Small models degrade a lot under NanoQuant.** From the NanoQuant paper, Table 2, WikiText-2 perplexity: Qwen3-0.6B goes from 12.66 (FP) to 27.56 at 1.0 bit, 33.79 at 0.8 and 52.94 at 0.55. Qwen3-4B goes from 7.89 to 14.29, 19.33 and 32.86. The drafter is 0.5B, so expect a real drop in tau. Capacity loss is the more likely failure than overfitting.
- **NanoQuant overfits its calibration set.** Table 10: Llama-2-7B at 1 bit calibrated on WikiText-2 only gives 10.34 perplexity on WikiText-2 and 23.23 on C4. More data helps (Table 9: 128 samples 10.35, 512 samples 9.07).
- **Few signs move during refinement.** Appendix D.3: 0.47% to 6.82% of signs flip per layer in block 0 of Llama-3.2-1B, concentrated in near-zero latents.
- **Cost is small.** Llama-2-7B takes 1.7 GPU-hours on an H100 with 128 samples. A 0.5B drafter should take minutes per run (estimate).

## Decision rules for Phase A results

Compare each arm's tau to FP16 and to the 4-bit baseline, prompt by prompt.

1. **tau at 1.0 bit within a few percent of 4-bit.** The compression works as is. No SAM work is justified. Next step is the speed side: measured sizes into the byte model, then real kernels.
2. **tau drops clearly.** Look at the diagnostics before choosing a fix:
   - Reconstruction loss low on calibration, high on held-out: overfitting. Try, in order, more and more varied calibration data, then Phase B.
   - Reconstruction loss high on both: capacity. SAM will not help. Options are higher rank (the 2.0-bit arm shows where the curve bends), per-layer rank allocation, leaving the most sensitive layers at higher precision, or a short distillation run in place of pure PTQ.
3. **Even the 2.0-bit arm loses a lot of tau.** The low-rank binary form does not suit this drafter. Compare against a scalar 2-bit method before spending more.

If the 512-sample arm already closes most of the gap from the 128-sample arm, calibration data is the cheap lever and SAM has to beat that at equal cost.

## Phase B, if the evidence points to overfitting

SAM roughly doubles the cost of the stage it is in. Match the method to the stage:

| NanoQuant stage | Weights | Method |
|---|---|---|
| Error mitigation (step a) | Continuous | Plain SAM |
| Factor refinement (step c) | Latents behind sign() | SAM through the quantizer (SAQ-style), then a bit-flip variant |
| Scale tuning (phase 3) | Continuous scales | Plain SAM |

Order: plain SAM on scale tuning (a few lines), then SAQ-style on step (c), then a custom variant only if one of those shows a gain. The custom idea is a BOLD-SAM-style Hamming perturbation restricted to near-zero latents, since that is where flips happen. Not novelty-checked.

Terminology that got mixed up earlier, so keep it straight:
- **SAM**: continuous weight perturbation inside a small ball.
- **SAQ**: SAM applied during quantized training, loss computed through the quantizer, any bit-width.
- **BOLD-SAM**: for binary weights only; perturbs by flipping up to k signs, found by greedy ascent. It does not apply to FP16 or to 2-bit weights. Shown on small architectures, not LLMs.

## What is verified and what is not

From papers read in full: NanoQuant (ICML 2026 PDF), ParetoQ main body.
From summaries only: LittleBit, LittleBit-2, DFlash, BOLD-SAM (abstract only), SAQ and SQuAT (abstracts), LC-QAT (abstract).
Not checked at all: the NanoQuant and DFlash code; the drafter's architecture; whether DFlash training code is public; tau values for the Qwen3-4B drafter (the model page lists none); whether ASAM's scale invariance helps factorized layers (recalled, not looked up); novelty of every idea here.

## Parked threads (not part of the current experiment)

Sanjay raised these in the same conversation. Do not pursue them unless he asks.

1. **SAM on EfficientQAT at 2 bits.** A patch to Block-AP with SAM flags was started but not finished. Kill rule proposed: drop it if the gain is under about 0.3 perplexity on a small model across two seeds.
2. **NanoQuant as a warm start for LittleBit-2 training.** Aim: reach LittleBit-2's 8.27 perplexity on Llama-2-7B with far fewer tokens. Both papers are from Samsung Research with a shared author, so that team may already be doing it.
3. **Better initialization for ParetoQ.** Block-wise reconstruction first, then ParetoQ's end-to-end training, measuring tokens to reach equal accuracy. LC-QAT is the comparison point for data efficiency.
4. **Tensorized (SVD) model, SAM recovery in FP16, then 2-bit QAT.** Sanjay's proposed direction. Open doubts: flatness from SAM covers small perturbations, while 2-bit moves weights by about 40% (ParetoQ's measurement), and QAT may erase it. Proposed kill test: recover three ways at equal budget (AdamW, SAM, quantization-noise perturbation), apply identical 2-bit QAT, compare. Balance the two factors before SAM because W = A*B has a scale ambiguity.

## Reference numbers

| Fact | Value | Source |
|---|---|---|
| Llama-2 7B pretraining | about 2T tokens, 184k A100-hours | recalled, not looked up |
| EfficientQAT 2-bit, 7B | 4.8 h on one A100; Llama-2-7B w2g64 PPL 6.86 | paper and repo README |
| ParetoQ 2-bit | saturates near 30B tokens; 120k iterations, 16 GPUs, batch 8 each, lr 2e-5; Llama-3 8B avg 71.2 vs 74.6 FP | paper |
| LittleBit | about 1B tokens (0.2B x 5 epochs), four H100s, KL plus 10x intermediate MSE | paper summary |
| LittleBit-2, Llama-2-7B PPL | 8.27 at 1.0 bpp, 9.65 at 0.55, 14.70 at 0.1 (FP 5.47) | paper summary |
| NanoQuant, Llama-2-7B at 1 bit | 10.34 (128 samples, 1.7 h), 8.85 (2.1M tokens, 2.5 h) | paper Table 4 |
| VQ at 2 bits, Llama-2-7B PPL | AQLM+PV 5.84, QTIP 6.29 | NanoQuant paper Table 8 |

## Links

- NanoQuant: https://arxiv.org/abs/2602.06694 and https://github.com/SamsungLabs/NanoQuant
- DFlash: https://arxiv.org/abs/2602.06036 and https://github.com/z-lab/dflash
- Drafter: https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16
- LittleBit and LittleBit-2: https://github.com/SamsungLabs/LittleBit, https://arxiv.org/pdf/2603.00042v2
- ParetoQ: https://arxiv.org/pdf/2502.02631
- EfficientQAT: https://github.com/OpenGVLab/EfficientQAT
- SAQ: https://arxiv.org/pdf/2111.12273
- SQuAT: https://arxiv.org/pdf/2210.07171
- BOLD-SAM: https://icml.cc/virtual/2026/68109 (a NeurIPS 2026 listing with a near-identical title also exists: https://neurips.cc/virtual/2026/poster/150844)
- LC-QAT: https://arxiv.org/html/2606.10531
