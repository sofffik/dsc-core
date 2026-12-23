# Predictions written before the GPU runs (2026-12-22)

Setup: Colab Tesla T4, GPT-2 small (124 M, public weights), fp32 unless a name says amp, SDPA attention,
eval mode (no dropout), 2 untimed + 12 timed steps, 3 seeds, method order reversed on odd seeds.
Script: `bench_gpu.py`. Raw lines: `results/*.jsonl`.

## Part "update" (ordinary long text = WikiText-103, code = NumPy sources; 4 rows x 1024 tokens; no repeats)

1. `dsc_direct` (CUDA port of the package's direct SGD) vs `torch_sgd` (fused): median step time within +-5 %.
   Reason: the same X^T dY matrix products run either way; direct only skips writing and reading one
   weight-sized gradient per matrix (~0.5 GB of traffic against a step of over a second).
2. Peak memory at 4 x 1024: `dsc_direct` HIGHER than `dsc_inbackward` (it keeps every layer's input and
   output gradient until the end of backward: ~3 GB of factors against ~0.5 GB of dense gradients).
   The package's own selector (`dsc_auto`) picks in-backward here.
3. `dsc_inbackward`, `optimi_sgd` and `lomo` within +-5 % of each other in time; each below `torch_sgd` in
   peak memory by roughly one copy of the gradients.
4. `torch_adamw_amp` (fp16 autocast on the T4) at least 2x faster per step than fp32 `torch_adamw`.
   The largest speed lever on ordinary data is then mixed precision, which DSC direct and prefix refuse.
5. `dsc_adamw` (the package's AdamW, foreach=False) slower than fused `torch_adamw` by 3-10 % of a step.
6. Held-out loss after 14 steps: every SGD method at lr 5e-5 equal to each other (to ~1e-5) and clearly
   worse than AdamW at 5e-5.

## Part "input" (8 rows x 512 tokens; update fixed to fused AdamW fp32)

7. `text` (no repeats): no method saves positions; grouping and prefix checks cost <= 2 % time.
8. `revisions` (Flask, last 40 revisions of 4 files, package chunking): 25-60 % of positions skipped by
   grouping; time saved slightly less than positions saved.
9. `dups27` (27 % repeated rows): ~25 % fewer positions, ~20 % less time; `torch_unique` and
   `dsc_grouped` equal in time within 3 %, but `dsc_grouped` has higher peak memory (it materialises a
   float32 log-softmax over the whole vocabulary for the grouped rows: ~0.6 GB here).
10. `prompt384` (384 shared + 128 own tokens): `plain_prefix` encodes 1,408 of 4,096 positions and saves
   >= 45 % time; `dsc_prefix` exceeds its 1,024-node cap, falls back to row grouping and saves nothing.
11. `prompt448` (448 shared + 64 own): both prefix methods encode ~960 positions; `dsc_prefix` (dense
   960 x 960 mask, no flash kernel) is not faster than `plain_prefix`.
12. All exact methods match `all_rows` training losses to <= 1e-5 per step.

## Optimizers on ordinary text (`light_gpt2.py`; written 2026-12-22 ~11:30, before the T4 runs)

GPT-2 small (pretrained), WikiText-103, 8 x 512 tokens, 150 steps, fp32, held-out loss on 32 windows every 25
steps, 3 seeds; AdamW and DSC Light at lr 1e-4 and 3e-4; Muon 1e-3 / 3e-3 and two-sided SOAP 1e-4 / 3e-4
(both with AdamW 1e-4 on embeddings, biases and norms). Pre-written decision rule: a method "helps" only if its best
rate beats AdamW's best rate on 3 of 3 seeds, at equal steps AND at equal wall-clock (loss at AdamW's total time
read off the method's curve).

13. DSC Light vs AdamW, each at its best rate: -0.5 % to -2 % held-out loss at 150 steps (fine-tuning a
    pretrained model leaves much less to gain than training from scratch, where she measured -4..-17 %);
    +10-20 % time a step on the T4; at equal time the gain shrinks to about 0 to -1 %.
14. Muon (best rate) <= AdamW within 1 % (Muon is known to fit poorly to a model pretrained with AdamW).
15. SOAP (best rate) beats AdamW by 0.5-2 % at equal steps but costs +40-100 % time a step (QR of 3072 x 3072
    bases every 10 steps), so it loses at equal time.
16. If DSC Light passes rule 13, the next check is the random-rotation control (rand10) and code data.

## Long shared beginnings in real open data (`prefix_scan.py`, CPU; written ~11:55 before the run)

17. OASST1 conversation trees (threads of trees with more than one thread): 40-60 % of tokens repeated;
    threads are short, so 2k / 4k / 8k caps give nearly the same number.
18. UltraFeedback, 4 completions per prompt: 15-30 % repeated (prompts are short next to the answers).
19. Agent trajectories split into one sample per model call: 80-95 % repeated, BUT each call's text extends the
    previous one in ~100 % of cases, so one sequence per trajectory with a loss mask already removes the repeats:
    a prefix tree beats that strong baseline only where contexts branch (several rollouts per prompt, siblings) or
    are edited (dropped reasoning, truncation).
20. Decision rule: a GPU comparison of `prefix` / plain shared prefix vs AMP training is worth a T4 slot only for a
    dataset with >= 30 % repeated tokens AFTER the strongest no-tree baseline (one sequence per linear trajectory).

## Peak memory of one step (`mem_gpt2.py`, laptop RTX 4050 6 GB, fp32; written ~12:10 before the run)

Sofi's point after the first laptop run: the update-in-backward paths must save memory, and they did not at
2 x 1024 tokens. Reason: there the peak is activations + vocabulary logits (~3 GB), gradients are 0.5 GB.
21. 1 x 128 tokens, no checkpointing: gradients dominate. GPT-2 small peak: fused SGD ~1.1 GB, in-backward /
    direct / LOMO / Optimi ~0.6-0.7 GB (-35..-45 %). AdamW fused ~2.1 GB vs Optimi release ~1.6 GB (-25 %).
22. Medium (355M): fused SGD ~2.9 GB vs gradient release ~1.6 GB; fused AdamW does not fit (OOM), Optimi AdamW
    release ~4.4 GB fits or just misses.
23. Large (774M, 3.1 GB of weights): fused SGD OOM; in-backward, direct, LOMO, Optimi SGD fit (~3.3-3.6 GB).
    This is the practical claim: a model twice as large trains on the same card.
24. 2 x 1024 without checkpointing: no saving (as measured); with checkpointing the saving returns (~0.5 GB small).
25. DSC direct and checkpointing may break (forward hooks fire twice on recompute): recorded as an error, not
    hidden. The capability is LOMO's published claim (2023), so a pass means parity, not something new.

## Streaming direct update (`direct-stream`, written ~13:05 before its memory run)

Measured first (results/laptop-rtx4050-memory.jsonl): at 1 x 128 tokens `direct` needs 5-10 % less peak memory
than LOMO / Optimi / in-backward (GPT-2 large 3.71 vs 3.90 GB; fused torch SGD runs out of memory), but `direct`
refuses gradient checkpointing and a chunked loss, which are needed at 2 x 1024 tokens.
`direct-stream` applies W -= lr X^T dY right after each projection's input gradient, saves X through autograd
(so checkpointing frees and recomputes it) and waits for the last call of a projection used several times.
Exact against torch SGD in fp64 (max difference 3e-17) in eval, dropout, checkpointing and chunked-loss runs.
26. 1 x 128: same as `direct` (+-0.03 GB).
27. 2 x 1024 with checkpointing and chunked loss: 0.15-0.3 GB below LOMO (large: ~3.85 vs 4.11 GB), because the
    tied 50257 x d head/embedding gradient is never built.
28. 2 x 1024 without checkpointing: within 0.2 GB of LOMO (activations dominate).

## DSC Light from scratch, equal time (job E, written ~13:20 before the run)

The fine-tuning result (-0.07 % at equal steps, worse at equal time) came from a pretrained model; her earlier
-4..-17 % were from random init. 8.5 % of its step time is the statistics refresh (30 s of 209 s), so `light50`
refreshes every 50 steps instead of 10. Setting: GPT-2 shape 6 layers x 512 from one random init, WikiText-103,
16 x 256 tokens, 600 steps, 50-step linear warm-up for every optimizer, 3 seeds, lrs 6e-4 / 1.5e-3 (Muon 0.01 /
0.02 with AdamW 1.5e-3 on the rest).
29. light10 beats AdamW by 2-6 % at equal steps (best lr vs best lr), 3/3 seeds.
30. light50 is within 0.5 % of light10 at <= 3 % extra time, so it also wins at equal time (-1.5..-5 %): passes.
31. Muon beats both by a further 2-5 % at equal time (her own stand: Muon -33 % vs Light -4..-17 %).
If 29 fails, DSC Light gives nothing measurable on GPT-2 at this scale and the line closes for this package.

## bfloat16 weights with stochastic rounding in `direct-stream` (written ~14:05 before the laptop run)

At 2 x 1024 tokens the remaining memory is mostly the fp32 weights (3.1 GB of 3.93 GB for GPT-2 large). Keeping
the weights in bfloat16 without an fp32 copy and rounding every update stochastically (unbiased) halves weights
and activations. Known technique: Optimi trains bfloat16 weights with Kahan summation (one extra bf16 buffer);
bf16 + stochastic rounding is published (e.g. Zamirai et al. 2020). The bar is Optimi bf16 + gradient release.
CPU check (tiny model, 60 steps): held-out loss gap to fp64 SGD 0.003 of a 0.71 drop; bf16 round-to-nearest 0.028.
32. Peak, GPT-2 large, 2 x 1024, checkpointing + chunked loss: `direct-stream` bf16 ~2.0-2.3 GB vs LOMO fp32 4.11,
    Optimi bf16 (Kahan) ~3.4-3.7, LOMO bf16 ~2.2-2.5 (LOMO bf16 has no compensation: updates below bf16 resolution
    are lost, so its quality is the question, not its memory).
33. Short (1 x 128, checkpointing): `direct-stream` bf16 ~1.6 GB for large vs 3.10 fp32.
34. Step time bf16 vs fp32 on the RTX 4050: 0.5-0.6x (tensor cores), stochastic rounding adds <= 5 %.
35. Quality (Colab, real GPT-2 + WikiText, later): bf16 SR within 0.5 % of fp32 SGD held-out loss; LOMO bf16 worse.
Job F (quality, T4, real GPT-2 small, WikiText-103, 4 x 512, 200 SGD steps, seeds 0 1, lr 1e-3 and 1e-4):
fp32 torch SGD, fp32 `direct-stream` (must equal it), `direct-stream` bf16 SR, Optimi bf16 (Kahan), LOMO bf16,
torch SGD bf16 (round to nearest). Expected held-out loss gap to fp32: SR and Kahan <= 0.5 %, LOMO / nearest bf16
clearly worse at lr 1e-4 (updates below bf16 resolution vanish), close at 1e-3.

## Cloud card, real open models (job G, `cloud_mem.py`, T4 16 GB; written ~14:50 before the run)

`direct-stream` now works for any model built from nn.Linear / nn.Embedding (exact vs torch SGD on MLP and Llama
tests, tied and untied, with checkpointing). Full fine-tuning, 4 x 1024 tokens, checkpointing + chunked loss.
Weights + update state alone: Qwen2.5-0.5B / 1.5B / 3B = 0.49 / 1.54 / 3.09 G parameters.
36. fp32 torch SGD fits 0.5B and 1.5B (12.4 GB + activations, tight), not 3B. fp32 AdamW: only 0.5B.
37. bf16 torch AdamW (no Kahan): 1.5B fits, 3B does not (6.2 x 3 = 18.5 GB). Optimi AdamW bf16 (Kahan + release):
    1.5B fits, 3B does not.
38. `direct-stream` bf16: 3B fits at ~7-8 GB (weights 6.2 GB + activations), the only SGD-style method below
    LOMO bf16 by 0.1-0.5 GB; `direct-stream` fp32: 3B fits at ~13-14 GB where fp32 torch SGD does not.
39. T4 has no bfloat16 tensor cores: bf16 step times are not representative; memory is.

## Job H: Adafactor without matrix gradients (laptop RTX 4050, written 2026-12-22 15:30 before any GPU run)

Streamed Adafactor (no momentum) = the transformers update exactly (fp64 tests pass, max diff < 1e-11); on CPU fp32
GPT-2 tiny, 5 steps, losses equal to 4 decimals. Methods: hf_adafactor (dense gradients), adalomo (fused in
backward, one dense gradient at a time), dsc_stream_adafactor; fp32 and bf16; GPT-2 medium and large, 1 x 128 and
2 x 1024, checkpointing + chunked loss.

40. Peak memory, large 1 x 128: stream Adafactor ~3.4 GB fp32 (stream SGD 3.10 + one dense buffer for the tied
    embedding, 0.26 GB); AdaLomo ~3.8 GB (like LOMO 3.73); hf_adafactor fp32 runs out of memory (weights + gradients
    6.2 GB). bf16: stream Adafactor ~1.75 GB, AdaLomo bf16 ~2.1 GB.
41. At 2 x 1024 the stream and AdaLomo are within 0.1 GB of each other (activations dominate), as for SGD.
42. Step time: stream Adafactor 1.5-2.0x stream SGD (three passes over each weight-gradient product), and slower
    than AdaLomo at 2 x 1024.
43. Decision: if 40 holds, the method is "adaptive update in SGD memory"; the saving over AdaLomo is mainly the
    head of an UNTIED model (vocabulary x width), which the cloud job measures on a model without tied weights.

## Job I: GRPO-shaped step, shared prompt x memory-light updates (laptop RTX 4050 6 GB, written 2026-12-22 16:00)

One prompt of 2,048 tokens, 8 completions of 256, Qwen2.5-0.5B and 1.5B configurations (random weights, bf16,
checkpointing). `separate` = 8 sequences of 2,304 tokens (18,432 tokens through every layer); `shared` = 4,096.
Shared log-probs and gradients equal separate ones in fp64 tests.

44. 0.5B: separate + torch AdamW ~5.5 GB (likely OOM at 6 GB); shared + AdamW ~4.5 GB; separate + stream ~2.7 GB;
    shared + stream ~1.5 GB; shared + stream Adafactor ~1.6 GB; AdaLomo ~0.3 GB above stream in both layouts
    (its dense embedding-size gradient, 272 MB in bf16).
45. The two savings multiply only partly: shared cuts activations ~4.5x, stream cuts gradients/states; the
    combination is the lowest of all rows by >= 1 GB against either alone.
46. Step time: shared 2-3x faster than separate with the same optimizer (4.5x fewer tokens through projections;
    attention to the prompt is the same work).
47. 1.5B (3.1 GB of bf16 weights): only shared + stream / stream Adafactor / LOMO fit in 6 GB.
48. Decision: if 45 holds, the combined path is the package's main use; the next bar is Unsloth GRPO on Colab T4.

## Job J: streamed Adafactor builds each matrix gradient once (laptop RTX 4050, written 2026-12-22 17:10)

Change: a matrix gradient of at most 256 MiB (every projection of Qwen2.5-0.5B/1.5B; not the tied
vocabulary matrix, which already has a dense buffer) is built once and kept for the three Adafactor passes,
instead of being rebuilt in row blocks for each pass. Exactness tests unchanged (both paths tested).

49. 1.5B shared, stream Adafactor: step 12.2 s -> 5-6.5 s (SGD 4.2 s + the elementwise passes); peak 4.36 GB ->
    at most +0.1 GB (one 55 MB MLP gradient plus one clone).
50. 0.5B shared, stream Adafactor: step 2.39 s -> 1.8-2.1 s; peak 1.79 GB -> at most 1.85 GB.
51. 1.5B shared, LOMO and AdaLomo fit (LOMO ~4.3 GB, AdaLomo ~4.6 GB: its dense vocabulary gradient,
    233 M x 2 bytes). 1.5B separate is not run: every 0.5B separate row was already out of memory.
52. Decision: if 49 holds, the Adafactor speed note in the README becomes "about 1.3x SGD"; if the step stays
    above 8 s, profile before any further change.

## Job H: GRPO training curves, real Qwen2.5-0.5B-Instruct (Colab T4, fp32, written 2026-12-22 17:40)

Task "What is a * b?" (a, b two-digit), reward 1 for the exact product; 4 prompts x 8 samples per step, 500
steps, greedy accuracy on 300 held-out problems every 50 steps. Same log-probabilities, problems and seed in every
run; only the update differs (benchmarks/gpu/grpo_curve.py).

53. Start accuracy 10-40 % (the model often gets two-digit products wrong).
54. AdamW 3e-6 gains >= 10 points in 500 steps.
55. Streamed Adafactor 3e-6 (no momentum) ends within 5 points of AdamW 3e-6: its update is RMS-normalised like
    Adam's, and with one update per batch momentum matters little.
56. Streamed SGD: the best of 0.03 / 0.1 / 0.3 ends 5+ points below AdamW (no per-weight scaling); a learning rate
    that is too high shows as collapse of the reward, not as a slow rise.
57. Decision: if 55 holds, the README recommends streamed Adafactor for RL fine-tuning and shows the curve; if 56
    holds, plain SGD is described as the memory floor, not the default.

## Job H2: GRPO curves for SGD at usable learning rates (written 2026-12-22 21:20, after job H)

Same setting as job H. In H, SGD at 0.03 / 0.1 / 0.3 collapsed to 0 % within 50 steps (no gradient clipping).
Grid 1e-4, 3e-4, 1e-3, 3e-3.
58. At least one of these does not collapse; 3e-3 still collapses.
59. The best SGD ends 5-15 points below AdamW 1e-6 (58 %), i.e. at 43-53 %: one global step size for all weights
    is a poor fit when gradient scales differ by layer.
60. Decision: if 59 holds, README keeps "SGD = memory floor, Adafactor = default"; if SGD matches AdamW, the README
    says so and the 0.7 GB difference becomes the headline.

## Job H3: GRPO with the per-layer step guard, `SGD(max_change=c)` (Colab T4, written 2026-12-23 10:50 before the run)

Same setting as jobs H / H2. The guard scales a layer's step down so that RMS(step) <= c * max(RMS(weight), 1e-3)
(LARC's clipping mode, per weight, formed inside the stream). Runs: lr 1e-4 and 1e-3, each with c = 3e-5 and
1e-4; streamed Adafactor 1e-6 again as the same-session control. For scale: Adafactor at lr 1e-6 moves an element
by at most ~1e-6 a step, about 5e-5 of a typical Qwen2.5-0.5B projection RMS (~0.02).

61. At least one guarded setting does not collapse: accuracy >= 40 % at every evaluation from step 100 to 500.
62. The best guarded setting ends 3-12 points below the Adafactor control (no per-weight scaling, no second
    moments).
63. At lr 1e-3, c = 3e-5 clips > 90 % of update pieces (it behaves like layer-normalised SGD); at lr 1e-4,
    c = 1e-4 clips < 20 %.
64. The guard adds <= 20 % to the update time of plain SGD (0.17-0.20 s in H2 at lr 1e-4) and no memory
    (peak within 0.05 GB of plain SGD's 4.54 GB). Note from H2: plain SGD and Adafactor peak alike here (4.54 vs
    4.56 GB, activations set the peak), so in this GRPO setting the guard buys stability, not memory.
65. Decision: if 61 holds and 62 is at most 5 points, README says guarded SGD trains GRPO and is the memory floor
    where the update sets the peak (3B: 8.17 vs 8.80 GB); otherwise streamed Adafactor stays the only
    recommendation and the guard is documented as a stabiliser.

## Job T: whole OASST1 conversation trees, prefix tree vs separate threads (Colab T4, written 2026-12-23 10:50)

`tree_oasst.py`: 300 English OASST1 conversations with more than one thread (3 more for warm-up), threads cut at
1,024 tokens, trees over 4,096 nodes skipped (counted). Real Qwen2.5-0.5B-Instruct, fp32, checkpointing, one
forward + backward per conversation; `padded` = all threads in one padded batch, `each` = one thread at a time,
`tree` = dsc_core prefix tree (dense node mask). The job-D scan found 35 % repeated tokens with GPT-2 tokens.

66. Positions: tree / each = 0.60-0.70; padded / each = 1.3-2.0.
67. Time: tree = 0.60-0.80 x each and 0.35-0.60 x padded (the linear layers dominate at these lengths, so time
    follows positions; the dense mask costs little below 4k nodes).
68. Peak extra memory (gradients included, ~2 GB fp32 for every method): each lowest; tree within 1.5x of each;
    padded >= 1.2x tree.
69. Tree loss equals padded loss to <= 1e-5 relative on every conversation.
70. Decision: if 67 holds, README adds conversation trees as a measured use case (OASST1-style data, where no
    simpler layout removes the repeats); if tree is not faster than `each`, prefix trees stay documented for GRPO
    groups only.

## Job M: the usual trainer with micro-batches (laptop RTX 4050, written 2026-12-23 11:45, after the QA review)

QA pointed out that the README's "8 separate sequences run out of memory" puts all 8 sequences in one batch, while
real trainers use micro-batches with gradient accumulation. `grpo_mem.py --layouts separate_mb1`: Qwen2.5-0.5B shape,
bf16, checkpointing, prompt 2,048 + 8 x 256, one sequence per micro-batch, one optimizer step.

71. AdamW bf16, micro-batch 1: fits, 4.1-4.6 GB (weights 1 + gradients 1 + moments 2 GB + one sequence), i.e. about
    the same as AdamW with the shared prompt (4.10 GB): the shared prompt does not decide whether AdamW fits.
72. torch SGD bf16, micro-batch 1: 2.2-2.7 GB, 0.4-0.9 GB above `direct-stream` with the shared prompt (1.76 GB).
73. Time: micro-batch 1 runs 8 x 2,304 = 18,432 positions against 4,096 shared, so its step is 3-5x slower than the
    same update with the shared prompt.
74. Decision: the README headline becomes compute and memory against micro-batch 1 (no "out of memory" claim for
    a trainer that accumulates); the one-batch column is renamed "8 sequences in one batch".
75. (added 2026-12-23 12:02, after H3, before job M) `direct-stream` with the guard (`SGD(max_change=3e-5)`, bf16, shared prompt)
    peaks within 0.05 GB of plain `direct-stream` (1.76 GB) and its step is at most 20 % slower.


## Job M2: split the memory gain, and larger micro-batches (laptop RTX 4050, written 2026-12-23 14:56, after QA re-check 3)

Same shape as job M, memory in GiB, step = median of steps 2-4. Runs: `torch` SGD bf16 with the shared prompt
(prompt once, gradients stored); `torch` SGD bf16 with 2 and 4 sequences per micro-batch; `direct-stream` and
micro-batch 1 again as same-session references.

76. `torch` SGD with the shared prompt peaks at 2.1-2.4 GiB (shared AdamW 4.10 minus its two bf16 moments, 1.84).
    So of the 3.38 -> 1.76 GiB gain, prompt sharing gives 1.0-1.3 GiB and streaming (no stored gradients) 0.3-0.6.
77. Micro-batch 2: peak 0.3-0.7 GiB above micro-batch 1, step 0.55-0.75x of micro-batch 1's.
78. Micro-batch 4: peak 1.0-2.0 GiB above micro-batch 1 (may run out of memory), step 0.4-0.6x of micro-batch 1's.
    The time ratio to `direct-stream` with the shared prompt then stays above the 4.5x that positions alone explain.
79. Decision: README states both steps of the memory gain, and the time gap against the fastest micro-batch that
    fits instead of micro-batch 1.
