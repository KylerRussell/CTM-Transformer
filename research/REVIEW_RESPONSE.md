# Response to the external review (2026-11-21)

Tracks every concern in the review of `research/PAPER_DRAFT.md`, what settles it, and its status. Tests that can make
others unnecessary run first.

## Settled from existing data (no new runs)

- **Recall floor (minor).** Guessing uniformly among the distinct values present gives 19.3%; guessing by their frequency
  21.1% (N uniform on 2-16, 16 values). The draft's "about 32%, choosing among the values present" is wrong: unbound runs
  score about 50% at N = 2-4 and about 20% at N >= 10, so they partly solve small N. Fix the text.
- **Time to bind (concern 1).** Log-rank tests on updates to 90%, censored at 10,000: seeds 5-14 z = 2.86, p = 0.004;
  seeds 15-24 z = 3.25, p = 0.001; pooled confirmatory seeds 5-24 p = 1.2e-5. Binding happens at 4,000-5,000 updates or
  not at all (one Dans run bound at 9,000), so the fixed budget does not turn slow binders into failures.
- **Confirmatory p-value (concern 1).** Report the phase-5 replication alone (8/10 vs 1/10, p = 0.003) and seeds 5-24
  (15/20 vs 2/20), not the 25-seed total that includes the exploratory seeds 0-4.
- **CTsqS's learning rate (concern 1).** It went through the same phase-4 grid (3e-4, 1e-3, 2e-3) as Dans and CTsq.
- **Serial parity fit (concern 8).** With an intercept: slope 0.59, intercept -5.9; a quadratic term is significant
  (F = 41.4, p = 0.0007), so ticks per bit rise with length. On that curve 120 bits needs about 70 ticks; the 81-120 band's
  90% at 64 ticks is an average over the band. Report the curvature; drop "0.5 ticks per bit" as a constant.
- **Backprop through ticks (concern 4).** Not truncated in any model (`backprop_steps` None).
- **Lifelong task cue (minor).** Each task has its own start token (20-25), so forgetting is not the correct behaviour
  for an uncued input. State it, with the seed count (5).
- **The CMM's recall (concern 2).** The CMM paper's associative recall is a different task: N 2-6 items of three 6-bit
  vectors, about 200,000 updates (1,000 epochs of 6,400 episodes, batch 32), 500K-parameter models. Our CMM-task grid
  (N 2-16, 64 keys, 16 values, 5,000 updates) is not "the CMM budget"; fix the draft. The CMM paper itself reports the
  CTM behind the Transformer on recall (loss 3.2e-2 vs 2.7e-4) and copy (3.1e-1 vs near zero). The CMM code linked
  from the paper (github.com/SakanaAI/continuous-memory-machines) is not public as of 2026-11-21.

## Done (2026-11-23)

- **Recall controls (concern 1):** CTsqS 15/20 vs sink alone 1/20, first-order query 3/20 (both Holm p < 0.001); Dans with a
  small-tick sampler 5/20 vs Dans 2/20 (p = 0.20). The gain is second-order synchronization's. `recall_memory/CONTROL.md`.
- **LM learning-rate grid (concern 3):** 2e-3 best for Dans, CTsq, CTsqS, T8, T20 on a sqrt(2) grid.
- **One evaluation set (concern 5) and the state measure (concern 8):** the loss plateaus by 8 ticks, but the state keeps
  moving about 0.2% per tick to tick 96. `lm_unified/LM_UNIFIED.md`.
- **Writing:** revision draft with equations, variant legend, related work, corrected numbers, confirmatory statistics,
  figures 1-3 redrawn and figure 5 added (commit 6e48bb6).

## Done (2026-11-27)

- **Five LM seeds, TOST (concern 3):** CTsq +0.0062 and CTsqS +0.0091 against Dans; both meet the rule for "worse"
  (Holm p 0.039, 0.030) and both 90% CIs lie inside the 0.02 equivalence margin. The rules did not say which verdict
  takes precedence; the draft reports both. `lm_revision/LM_REVISION.md`.
- **Compute matching (concern 4):** T8x (Dans's parameters and training compute, 3.36B tokens, 3 seeds) 3.167, 0.408
  better than Dans; Dans does not beat it, so the T8 margin is per parameter only. T20 beats Dans at 4 ticks by 0.0135.
- **One evaluation set, five seeds (concern 5):** all 16 new checkpoints scored on the 1,024 windows; Figure 1 redrawn.
- **Reference CTM (concern 2):** the official code at our budgets binds recall in 0/15 (lr grid) and 0/20 (seeds 5-24),
  and learns none of copy, sort, parity. `reference_ctm/REFERENCE_CTM.md`.
- **Writing:** draft updated with all of the above (commit f3d0156).

- **Recall probes (concern 1, 2026-11-28):** retraining reproduced every seed's outcome (20/20 each). Binding is the
  formation of one retrieval head. P1: the bound CTsqS solution does not need the sync query (100.0 to 99.2%). P2 holds
  (update 1,000: CTsqS 0.015 vs Dans 0.009, p = 0.004) but is small and does not predict which runs bind (AUROC 0.32).
  `recall_probes/PROBES.md`.

- **Selective prediction (concern 8, 2026-11-29):** max-probability AUROC Dans 0.8179, CTsq 0.8179, CTsqS 0.8176; no
  difference by the rules (Holm p >= 0.2). CTM certainty is worse than max probability for every model (0.798 vs 0.818).
  AUROC tracks quality (T8 0.816, T8x 0.824). `lm_selective/SELECTIVE.md`.
- **Appendix C (concern 10, 2026-11-29):** 43 tests; 39 rules committed before the first run, 4 committed 1-5 minutes
  after launch but before any result; reused runs disclosed. `scripts/appendix_c.py`.

- **Parity reproduction (concern 2, 2026-12-01):** the official script reproduces the published result: seeds 1 and 2 at
  100% test accuracy, seed 0 at 92.6% (rule: 2 of 3 at 99%, holds). R1-R3 stand as validated.

- **Second size (concern 7, 2026-12-02):** d384, 14.2M non-embedding, lr grid and five seeds per arm. Seed spread is 5x
  d704's, so the rules give CTsq and CTsqS inconclusive (CTsqS -0.001; paired, exploratory: 90% CI -0.013 to +0.012).
  Dans leads T8 by only 0.018 (0.056 at d704; change -0.038, CI -0.069 to -0.006); T8x 0.709 ahead. `lm_size/LM_SIZE.md`.

- **Warm start (concern 2b, 2026-12-03):** CTsqSW 3.5850 (3 seeds) vs CTsqS 3.5837: +0.0012 (95% CI -0.011 to +0.014), no
  difference. CTnlmW (2 seeds) -0.0009 vs CTnlm, but relies on its neuron-level models ~15x more (removal cost
  0.13-0.15 vs 0.007-0.009): initialization sets mechanism use, not loss. `lm_warm/LM_WARM.md`.
- **Harder recall in text (concern 9, 2026-12-03):** reassigned keys, up to 96 assignments, five independent bases per arm. Not
  at ceiling (OOD 87-96%). CTsqS vs Dans: ID 100.0 vs 99.8, OOD 91.8 vs 91.2 (+0.5, 95% CI -4.0 to +5.1); no rule met; T8
  level. `recall_interference/RECALL_INTERFERENCE.md`.

## Running

| Concern | Test | Status |
|---|---|---|

## Not yet designed (marked Pending in the draft)


---

# Response to the second external review (2026-12-04)

Scope agreed with the user (2026-12-04): all cheap fixes and analyses; CTnlm as a first-class arm; the CTM loss with
truncated backpropagation; a Transformer matched to Dans's training FLOPs on the same tokens; narrow the official-CTM
comparison. Not run: the 1-2B-token rerun (stated as a limitation), DeltaNet/Mamba/UT-ACT baselines (out of scope).

## Where the review is mistaken or the draft already answers
- **Plain CTsq "absent" from the confirmatory seeds:** CTsq at lr 1e-3 ran on seeds 5-14 (phase 3) and bound 6/10
  against Dans 1/10; the draft omits it. Seeds 15-24 at 1e-3 were never run. Phase 8 reruns all 20 fresh.
- **"Poisson(e)", "sigma unspecified":** the source has e^tau and sigma = 0.5; the reviewer's PDF dropped the
  superscript. The clipped CTnlmA equation and garbled LR-table header are rendering faults too: fix the rendering.
- **d384 "maybe 458 updates":** 917 updates of 131,072 tokens. Not stated in the paper: add it.
- **NLMs "dormant":** answered by the warm start (warm CTnlm relies on its NLMs ~15x more, same loss). Cite it.
- **Data reuse, precedence, simulated adaptive compute:** already disclosed; add the fixes below anyway.

## Experiments (rules in the scripts' docstrings, committed before any run)
- **Recall phase 8** (`scripts/recall_memory.py`; launcher `scripts/launch/recall_phase8.sh`): CTsq (no sink) fresh on
  seeds 5-24; CTsq0S (no accumulation, gamma = 0); CTsqMS / CTsqM0S (learned silu feature, with / without
  accumulation); DansF (per-tick FiLM = step embedding); DansT2 (fixed 2 ticks); probe retrains of DansS and CTsq1S.
- **LM** (`scripts/lm_review2.py`): CTnlm lr grid + five seeds (CTnlm16, history 16, three seeds, extended if ahead);
  CTM-loss pilots with truncated backprop (k = 8, 4; CTM + final-tick, k = 8), the best passing one at 400M tokens on two
  seeds; T67 (67 layers, Dans's training FLOPs on the same 400M tokens), lr grid + five seeds.

## Results
- **Recall phase 8 (2026-12-06; `recall_memory/CONTROL2.md`):** F1 holds (CTsq 10/20 vs Dans 2/20, Holm 0.021); A1 fails
  (CTsqS 15/20 vs CTsq0S 11/20, Holm 0.32): the gain belongs to pairwise products of the state, not accumulation over
  ticks; A2, A3 hold (learned feature 1/20, with or without accumulation); R1 fails (DansF 4/20); R2 holds (DansT2
  14/20, Holm 0.0005) and CTsqS does not beat it (p = 0.5): a simple RDT fix closes the gap. Paper rewritten to match.
- **19 recall runs lost to OOM (2026-12-04)** when I co-scheduled the benchmark scorer on GPU 1; relaunched, all complete.
- **CTsqLT4 pilot crashed (2026-12-06):** truncated backprop + checkpointing under bf16 autocast raised CheckpointError;
  fixed by turning the autocast cast cache off for backprop_steps runs only (7b4abc2); pilot rerun.

## Analyses on existing data
- Paired-by-seed tests as a secondary analysis (d704 and d384); results under a +-0.005 margin; the LM comparison on
  fresh seeds 3-5 only (separating reused runs); binomial 95% intervals on Figure 3.
- Systems table: FLOPs per token, peak memory, compiled throughput for every LM arm.
- LAMBADA (last-word accuracy) and BLiMP on the existing 400M-token checkpoints.
- Early exit with real state freezing (per-token budget code), replacing the simulated exits.
- The 90-bit point of the serial parity run.

## Writing
- Strip script paths from the prose; condense Appendices A and C into a reproducibility statement (full tables in a
  supplement); add the recipe-study, task-grid, capability-breakdown and FiLM/MTP/deep-tick tables; define CTsqH;
  report plain CTsq at 1e-3; give d384's training settings; move Figure 2 to an appendix; fix figure order; fold
  §5.6 in or cut it; reword "consistent with these results" for d384; narrow the official-CTM comparison to recall
  (copy/sort/parity to an appendix, with the parallel-readout caveat); state the undertrained regime as a limitation.

# Response to the third external review (2026-12-16)

Authors' decisions: run every requested experiment (recall controls; T8 on repeated data; the mixed CTM loss in full;
tuned all-mechanism arm; compute-optimal length), and recast the paper as an audit rather than an architecture proposal.

## Where we disagree, with evidence
- **Concern 4, zero-initialization saddle.** At initialization only the learned feature's inner W gets zero gradient;
  the query projection gets first-order gradient from step 1 (0.0017 against 0.0024 for the products), so the
  learned-feature cell starts as the fixed random feature the review asks for. The real confound was scale (feature
  RMS 0.58 against 0.99). Phase 9 tested scale-matched (1/20), fixed (5/20) and warm-started (2/20) features: the
  products still win (Holm <= 0.006).
- **Concern 4, gradient pathology.** Truncating the RDT's gradients to the last 2 or 4 ticks leaves it at 3/20
  (against 2/20; Holm p = 1.0). Its failure is not untruncated backpropagation; training at fewer ticks fixes it.
- **Concern 3, width-scaled iso-FLOP Transformer.** Any one-pass Transformer with the RDT's training FLOPs per token
  has about 400M parameters whatever its shape (FLOPs ~ 6 x parameters per token). The fair fixed-data control is
  multi-epoch T8 (T8-epochs), now running; its first grid points are about 0.33 nats ahead of the RDT.
- **Concern 5, the 0.02 margin.** It was pre-registered and cannot be changed after the fact; the paper now leads
  with differences and intervals and reports the 0.005 margin for every comparison.

## Accepted and done (2026-12-17)
- Contradictions (CTsqS as "best", Discussion/Conclusion citing only the synchronization cost) fixed; RDT+NLM is the
  best arm throughout.
- Repository paths and review-round commentary removed; abstract 246 words; compositional names (Appendix I maps them).
- Section 5.6 claims limited to what 20 seeds support (accumulation and sink "not shown to add", with intervals);
  80-seed tests with a 15-point bound running.
- h, u and per-layer neuron-level models defined; the pair sampling stated (704 random pairs, about 0.3%).
- Interval conventions stated; results labelled confirmatory, partly confirmatory or exploratory.
- State drift measured (exploratory): late updates partly reverse (cosine -0.34), net 16-tick displacement 0.29%, in
  about 23 dimensions, and the coda reads them normally (1.23x a random direction). The earlier "directions the coda
  ignores" was wrong and is corrected.
- Early exit plotted against inference FLOPs (Figure 2).
- Unverified leak channel removed; official-CTM "loses no ability" claim removed; homeostasis moved to Appendix F.
- Limitations now cover fidelity (small NLMs, 0.3% random pairs, no CMM memory), a baseline tuned for itself, and
  missing comparators (linear attention, state-space layers, ACT/PonderNet).

## Not done
- Linear-attention / state-space / ACT baselines; structured or larger synchronization pairings; a recipe search for
  the mechanisms; reasoning benchmarks in language at this scale (near chance). Stated as limitations.
