# Do Continuous Thought Machine Mechanisms Help Recurrent-Depth Transformers? A Pre-registered Audit at Small Scale

*Revision draft, 2026-12-17, after three external reviews. Every number is from a committed result, and each test's rules were fixed before its results existed (Appendix C). Items marked **[Pending]** await runs in progress.*

---

## Abstract

Recurrent-depth Transformers (RDTs) reuse a block of layers over internal ticks; the Continuous Thought Machine (CTM) adds neuron-level models, synchronization of neuron pairs over ticks, a loss over ticks and certainty-based halting. We test whether these mechanisms improve a tuned RDT when merged into its layers, each starting at zero so the untrained model is the RDT. Every arm gets a learning-rate grid and replicate seeds, and every test's rule was fixed before its runs.

At 47M parameters and 400M tokens, no mechanism improves language modelling. The best arm, with neuron-level models, ties the RDT (−0.002 nats; 90% CI −0.006 to +0.003) at 2.8 times the training time. Synchronization queries cost 0.006–0.009 nats. **[Pending: all mechanisms combined, tuned; training to the compute-optimal length.]** Certainty is not a usable halting signal, even with real state freezing. The CTM loss destabilizes the recurrence unless mixed with the final-tick loss and truncated **[Pending: that mix trained in full]**. The RDT's lead over a parameter-matched Transformer (0.056 nats) is per parameter only: at the same training compute, the Transformer trained on more data is 0.41 nats better. **[Pending: on repeated data.]**

On controlled key-value binding, a bilinear query feature of the RDT's state raises the share of runs that learn the task from 2/20 to 15/20. Controls tie this to the pair products themselves, not to a learned feature of equal scale, and not to gradient depth. Training the RDT at 2 ticks does as well. Larger scales are untested.

---

## 1. Introduction

**Background.** Recurrent-depth Transformers (RDTs) apply a block of layers repeatedly, so that test-time compute can grow without new parameters (Dehghani et al., 2019; Geiping et al., 2025). The Continuous Thought Machine (CTM; Darlow et al., 2025) proposes three further ideas:
- each neuron should have its own temporal dynamics (neuron-level models);
- the representation should be the synchronization of neurons over internal time, rather than their instantaneous activation;
- a model should be trained at its best and most certain internal step, and can halt when certain.

The Continuous Memory Machine (CMM; Regan et al., 2026) adds an explicit long-term memory, a tick-independent normalization of synchronization, and an attention sink.

**The question.** Do these mechanisms add anything to a Transformer that already has a well-tuned recurrence? An earlier version of this project attached a CTM head to a Transformer backbone. Diagnostics showed that the head's ticks contributed nothing: every gain came from products of a token-conditioned start state (Appendix A). A head can be bypassed, so here each mechanism is merged into the RDT's own thinking layers and zero-initialized. The untrained model is then exactly the RDT, and any difference after training is attributable to the mechanism.

**What this paper is.** An audit of one family of mechanisms at small scale, not a proposal of an architecture. We hold every arm to the same standard: matched size, a learning-rate grid, replicate seeds, and rules fixed before the runs. We test:
1. language modelling at 47M parameters, against the RDT and against Transformers matched in parameters, in training compute (with fresh or repeated data) and in FLOPs (§5.1–5.2);
2. the CTM's own claims: certainty-based halting, calibration and the CTM loss (§5.4);
3. whether thinking longer pays, in language and in algorithmic tasks (§5.3, §5.5);
4. one positive effect, on learning key-value binding, which we locate with controls (§5.6).

**Scope.** We use two CMM components (the normalization and the sink), not its long-term memory. Our neuron-level models and synchronization are adapted to the residual stream of an RDT, so our conclusions concern the mechanisms as merged here (§6, Limitations). Our language models are 14M and 47M non-embedding parameters at about 8 tokens per parameter **[Pending: and at 20 tokens per parameter]**.

Most tests find no advantage for the mechanisms over a tuned RDT. Appendix B lists every pre-registered test and its outcome.

---

## 2. Background and related work

**Continuous Thought Machine** (Darlow et al., 2025). The CTM's main elements are:
- an internal recurrence over ticks;
- neuron-level models (NLMs): private per-neuron MLPs over each neuron's recent pre-activation history;
- synchronization representations: decayed inner products of neuron pairs' activations over ticks, read out for actions (attention queries) and outputs;
- a loss combining the minimum-loss tick and the most certain tick;
- certainty as a label-free signal for adaptive compute.

The CTM is evaluated on images, mazes, parity, sorting and reinforcement learning, not on language modelling.

**Continuous Memory Machine** (Regan et al., 2026). The CMM pairs the CTM's short-term history with an explicit long-term memory, which we do not use. We use two of its mechanisms:
- a synchronization normalization (α/β) whose scale does not depend on the tick count;
- an attention sink.

Its associative recall task differs from ours: 2–6 items of three 6-bit vectors, about 200,000 updates and 500K-parameter models. On that task it reports the CTM well behind a Transformer (loss 3.2 × 10⁻² against 2.7 × 10⁻⁴), as also on copying.

**Looped and universal Transformers.** Universal Transformers share one block across depth and halt per position with Adaptive Computation Time (Dehghani et al., 2019; Graves, 2016). PonderNet makes halting probabilistic (Banino et al., 2021). Saunshi et al. (2025) show that looped Transformers can match much deeper models on reasoning, while lagging on perplexity at matched parameters. Huginn (Geiping et al., 2025) scales an RDT with a prelude, a looped core and a coda, trained with a randomized number of iterations. Our RDT follows Huginn's structure, with recipe choices tuned at our scale (§3.1).

**Length generalization by thinking longer.** Recurrent networks trained on easy instances can solve harder ones by running more iterations (Schwarzschild et al., 2021). A recall-and-progressive-loss recipe prevents "overthinking" (Bansal et al., 2022). Looped Transformers generalize in length when their iteration count scales with the input, including on parity (Fan et al., 2025). Recurrent blocks with suitable position embeddings extrapolate arithmetic (McLeish et al., 2024).

**Synchronization as a second-order state.** The CTM's synchronization is a decayed running sum of products of neuron pairs over ticks: a second-order statistic of the state's trajectory, related to fast-weight programmers and linear attention (Schlag et al., 2021). Here the accumulation runs over internal ticks within one position, not over tokens.

**Attention sinks.** Language models place large attention weight on initial tokens, which act as sinks; StreamingLLM keeps them to stabilize streaming attention (Xiao et al., 2024). Sinks emerge as a way for heads to attend to nothing (Gu et al., 2025). The CMM's learned sink with a zero value makes this explicit.

---

## 3. Models

### 3.1 The reference RDT

**The recurrence.** Let x be the token embeddings, P the prelude (2 pre-norm Transformer layers), C the thinking block (4 layers) and D the coda (2 layers), all at width d = 704, with SwiGLU feed-forward networks (Shazeer, 2020) and RoPE. The RDT computes

$$e = P(x), \qquad s_0 = 0, \qquad s_t = C\big(\mathrm{RMSNorm}(s_{t-1}) + e\big)\quad (t = 1, \dots, T), \qquad \hat y = W_{\text{head}}\,\mathrm{RMSNorm}\big(D(s_T)\big).$$

**The tick count.** In training it is drawn per update:

$$T = \min(1 + N, 48), \qquad N \sim \mathrm{Poisson}(e^{\tau}), \qquad \tau \sim \mathcal{N}(\ln 15 - \sigma^2/2,\ \sigma^2), \qquad \sigma = 0.5.$$

This has mean 15.8; evaluation uses T = 16. Backpropagation runs through every tick. A forward pass applies 2 + 4T + 2 layers per token: 68 at 16 ticks, against 8 for the 8-layer Transformer (T8). At one tick, the RDT is exactly T8.

**How it was chosen.** The RDT is the outcome of a recipe study at this scale, run before any CTM experiment (Appendix D). We compared Huginn's sandwich norm, pre-norm, concatenation and additive injection, random and zero initial states, and coda norms, each at three learning rates with its one-tick twin. A recipe was adopted only if its randomized-depth loss beat the best earlier RDT and was at least 0.04 nats below its own one-tick twin, so that the recurrence still pays. The adopted recipe is pre-norm, zero initial state, additive injection, no coda norm, and an RMSNorm on the recurrent state.

The recipe study selected for the plain RDT. A recipe tuned for the mechanisms might suit them better; we did not search one (§6, Limitations).

### 3.2 The mechanisms

Each mechanism below is added to the four thinking layers, starts at zero, and has its own parameters in each layer.

**Synchronization.** Let z_t = RMSNorm(s_t) be the normalized state after tick t. A synchronization module has P = 704 random neuron pairs (l_i, r_i), drawn once at initialization (about 0.3% of all pairs), and a learned decay γ_i = exp(−softplus(ρ_i)), with softplus(ρ_i) initialized to 0.01. It keeps

$$\alpha_{t,i} = \gamma_i\,\alpha_{t-1,i} + z_{t,l_i} z_{t,r_i}, \qquad \beta_{t,i} = \gamma_i\,\beta_{t-1,i} + 1, \qquad S_{t,i} = \alpha_{t,i} / \beta_{t,i},$$

starting from α₁ = z₁,ₗ z₁,ᵣ and β₁ = 1. This is the CMM's normalization; the CTM divides by √β. The softplus keeps the decay's gradient nonzero, where the CTM clamps it at zero. There are separate modules for action (S^act) and output (S^out).

**Synchronization queries (+SQ).** Let h be the residual stream entering thinking layer ℓ at tick t ≥ 2. Its attention query is

$$q_{t,\ell} = W_q^{\ell}\,\mathrm{RMSNorm}(h) + W_S^{\ell}\, S^{\text{act}}_{t-1}, \qquad W_S^{\ell} = 0 \text{ at initialization.}$$

The same S^act_{t−1}, computed from the state at the end of tick t − 1, feeds all four layers of tick t.

**Synchronization output (+SO).** The coda reads s_T + W_O S^out_T, with W_O = 0 at initialization.

**The attention sink (+Sink).** Each head of each thinking layer has a learned sink key k_sink with a zero value. Let y_sink be the head's attention output with the sink prepended to the keys, and y_attn the output without it. The head's output is

$$y = y_{\text{attn}} + g\,(y_{\text{sink}} - y_{\text{attn}}),$$

with a per-head gate g = 0 at initialization.

**Neuron-level models (+NLM).** In each thinking layer, each of the 1,856 SwiGLU gate neurons j keeps its own pre-activations a over the last M = 4 ticks. A private MLP f_j (M → 8 → GLU → 4 → 2 → GLU → 1) maps that history to m_{t,j}. Let u be the normalized input to the layer's feed-forward network. The feed-forward output is

$$W_{\text{down}}\big[(\mathrm{silu}(a_t) + c \odot m_t) \odot W_{\text{up}} u\big],$$

where a_t = W_gate u is the gate pre-activation and the per-neuron scale c is 0 at initialization. Two variants: NLM16 keeps M = 16 ticks; NLM-act uses m_t as the activation itself, as in the CTM, without zero initialization.

**The CTM loss.** Per token, the mean of the cross-entropy at the minimum-loss tick and at the most certain tick, where certainty is 1 − H(p_t)/log V. The mixed loss averages it with the final-tick cross-entropy.

**Exactness.** Unit tests check that the untrained model equals the RDT at any tick count and T8 at one tick, that every mechanism receives gradient, and that checkpointed and plain execution agree.

### 3.3 Arms and cost

We name arms by composition: RDT+SQ is the RDT with synchronization queries, RDT+SQ+Sink adds the sink, and so on. The recall controls of §5.6 are defined there. Appendix I maps every name to its code name.

| Arm | What it is | Where |
|---|---|---|
| RDT | the reference RDT (§3.1) | all |
| T8, T20, T67 | 8-, 20- and 67-layer Transformers at width 704 | §5.1 |
| T8-data | T8 trained on 8.4 times the tokens: the RDT's training compute, fresh data | §5.1 |
| T8-epochs | T8 trained for 8.4 epochs of the RDT's 400M tokens: the RDT's training compute, the same data | §5.1 |
| RDT+SQ, RDT+SQ+Sink, RDT+SO, RDT+NLM | one mechanism (plus the sink) | §5.1–5.6 |
| RDT+NLM16, RDT+NLM-act | neuron-level-model variants | §5.1, App. F |
| RDT+All | RDT+NLM+SQ+SO+Sink, tuned | §5.1 |
| RDT+SQ (CTM loss) | RDT+SQ trained with the CTM loss, its detached form, or the mixed loss with truncation | §5.4 |

**Size and cost** (Table 1). Training FLOPs per token are three times the forward pass (embeddings excluded, recomputation not counted), at the mean training depth of 15.8 ticks. Memory and throughput are measured from the training runs on one RTX 3090.

*Table 1. Parameters and cost at d704 (400M tokens).*

| Model | Non-embedding parameters | Training GFLOPs per token | Peak memory (GiB) | Throughput (tokens/s) | Hours per run |
|---|---:|---:|---:|---:|---:|
| T8 | 47.2M | 0.46 | 3.6 | 50,800 | 2.2 |
| T20 | 118.1M | 0.93 | 5.1 | 32,500 | 3.4 |
| T67 | 395.6M | 2.80 | 11.3 | 11,200 | 10.2 |
| RDT | 47.2M | 2.81 | 15.7 | 12,100 | 10.2 |
| RDT+SQ, RDT+SQ+Sink (compiled) | 49.2M | 3.09 | 17.8 | 8,400–9,200 | 13.6–14.8 |
| RDT+NLM | 47.6M | 2.81 | 19.0 | 4,400 | 28.6 |
| RDT+All | **[Pending]** | | 20.8 | | |

- T8-data and T8-epochs are T8 run 8.4 times longer (about 15–18 hours).
- The synchronization query adds about 10% of FLOPs as implemented (the pair products are matrix products with one-hot selectors).
- The neuron-level models add almost no FLOPs, but are memory-bound: RDT+NLM trains 2.8 times slower than the RDT. RDT+NLM16 takes about 78 hours a run.

---

## 4. Protocol

**Language modelling.**
- **Data:** FineWeb-Edu (Penedo et al., 2024) with a 32k-token BPE vocabulary.
- **Schedule:** sequences of 1,024 tokens; 262,144 tokens per update; 1,526 updates (400M tokens, about 8 tokens per non-embedding parameter); warmup 100, then cosine decay to 10%.
- **Optimizer:** AdamW (Loshchilov and Hutter, 2019; β = 0.9, 0.95; weight decay 0.1); gradient clip 1; bf16.
- **Learning rate:** every main arm is tuned on a √2 grid; a grid's best rate on seed 1234 is selected, and the grid is extended when the best is at an edge.
- **Seeds:** five (1234, 2–5) for the main arms; three for T8-data and T8-epochs; two for screens. The seed changes initialization, data order and the tick sequence.
- **Evaluation:** held-out loss on the same 1,024 validation windows (1,048,576 tokens) throughout, at 16 ticks unless stated.
- **Second size (d384):** width 384, 6 heads of 64, SwiGLU 1,024, the same layer counts; 14.2M non-embedding parameters; 917 updates of 131,072 tokens (120M tokens, the same tokens per parameter), warmup 60.

**Controlled tasks.**
- **Models:** the same architectures at width 128 (1.6M parameters; 4 heads of 32; SwiGLU 336), trained from scratch on fresh examples from a per-seed generator.
- **Training:** AdamW (β = 0.9, 0.95; weight decay 0.1), warmup 200, cosine to 10%, batch 128, clip 1. Recurrent models use the language model's tick sampler and are evaluated at 16 ticks unless stated.
- **Task formats:** Table 2.

*Table 2. Controlled-task formats.*

| Task | Sequence → answer | Train | Test ID / OOD | Budget |
|---|---|---|---|---|
| Copy | BOS s₁..s_L SEP → s₁..s_L (16 symbols) | L 1–32 | 1–32 / 33–64 | 5,000 updates |
| Recall (grid) | BOS k₁v₁..k_Nv_N, then 4 × (QUERY k → v) (64 keys, 16 values) | N 2–16 | 2–16 / 17–32 | 5,000 |
| Recall (binding study) | as above, curriculum N 2..min(16, 2 + ⌊step/700⌋) | | 2–16 / 17–32 | 10,000 |
| Sort | BOS p₁v₁..p_Nv_N SEP → values by priority | N 4–16 | 4–16 / 17–50 | 5,000 |
| Parity | BOS b₁..b_n SEP → parity | n 1–40 | 1–40 / 41–80 (to 120 in App. E) | 5,000 (10,000 with a curriculum) |
| Lifelong | copy, reverse, sort, increment in turn, each with its own start token | 1,000 per phase | – | 8,000 |

**Statistics.**
- **Tests:** one-sided where a test was pre-registered as directional (Fisher exact on counts, Welch on losses), two-sided otherwise. Primary tests are Holm-adjusted within each pre-registered family (Appendix B). Time to bind uses log-rank tests censored at the budget.
- **Intervals:** 95% unless marked 90%. 90% intervals appear only where a decision is one-sided or an equivalence (two one-sided tests, TOST).
- **Equivalence margin.** The language-model rules use ±0.02 nats, fixed before the runs. It is generous: about a third of the RDT's lead over T8 (0.056). We therefore lead with the difference and its interval, and also report each comparison against ±0.005.
- **Paired analyses.** A seed fixes initialization, data order and the tick sequence, so arms are correlated across seeds. The pre-registered tests are unpaired; we report paired tests as secondary, and say where they differ.
- **Binary outcomes.** With 20 runs per arm, a binding-rate difference of 20 points is detected with low power (about 27% for 75% against 55%). A test that fails to reject is reported as such, with its interval, and never as "no effect".

**Pre-registration.** Every test's decision rule, thresholds and seeds were committed to version control before any of its results existed (Appendix C). Results are labelled:
- **confirmatory:** fresh runs under rules fixed before them;
- **partly confirmatory:** fresh runs compared with earlier runs whose outcomes were known when the rules were written (Appendix C lists them);
- **exploratory:** no pre-registered rule.

Where a rule was later found to be flawed, we say so (Appendix A) and do not reinterpret the outcome.

---

## 5. Results

### 5.1 Language modelling at 400M tokens

**Learning rate.** Every arm was tuned on a √2 grid (seed 1234):

| Arm | 1e-3 | 1.4e-3 | 2e-3 | 2.8e-3 | 4e-3 |
|---|---:|---:|---:|---:|---:|
| RDT | 3.660 | 3.597 | **3.569** | 3.585 | 3.657 |
| RDT+SQ | 3.666 | 3.603 | **3.584** | 3.609 | 3.714 |
| RDT+SQ+Sink | – | 3.606 | **3.579** | 3.603 | – |
| RDT+NLM | – | 3.596 | **3.570** | 3.587 | – |
| T8 | – | 3.655 | **3.618** | 3.636 | 3.674 |
| T20 | 3.649 | 3.589 | **3.562** | 3.582 | 3.718 |
| T67 | 3.659 | **3.591** | 3.606 | – | – |
| RDT+All | **[Pending]** | | | | |
| T8-epochs | – | 3.247 | 3.241 | **[Pending]** | – |

For every arm but T67, 2e-3 is best, and the neighbouring half-steps are 0.016–0.030 nats worse.

**Loss** (five seeds unless stated):

| Model | Per seed (1234, 2, 3, 4, 5) | Mean [95% CI] | vs RDT |
|---|---|---|---:|
| **RDT** | 3.569, 3.579, 3.580, 3.574, 3.572 | **3.575** [3.569, 3.580] | – |
| RDT+NLM | 3.570, 3.574, 3.577, 3.572, 3.572 | 3.573 [3.570, 3.577] | −0.002 |
| RDT+SQ | 3.584, 3.579, 3.588, 3.576, 3.577 | 3.581 [3.575, 3.587] | +0.006 |
| RDT+SQ+Sink | 3.579, 3.593, 3.588, 3.581, 3.579 | 3.584 [3.576, 3.591] | +0.009 |
| RDT+All | **[Pending]** | | |
| T8 (parameters matched) | 3.618, 3.638, 3.636, 3.633, 3.626 | 3.630 [3.620, 3.640] | +0.056 |
| T20 | 3.562, 3.571, 3.584, 3.574, 3.571 | 3.572 [3.563, 3.582] | −0.002 |
| T67 (FLOPs matched, same data) | 3.591, 3.593, 3.622, 3.607, 3.615 | 3.606 [3.589, 3.623] | +0.031 |
| T8-data (compute matched, fresh data; 3 seeds) | 3.160, 3.170, 3.171 | 3.167 [3.152, 3.182] | −0.408 |
| T8-epochs (compute matched, same data; 3 seeds) | **[Pending]** | | |
| RDT+SO (screen, 2 seeds) | 3.571, 3.580 | 3.576 | +0.001 |
| RDT+NLM+SQ+SO (screen, 2 seeds) | 3.586, 3.590 | 3.588 | +0.013 |
| RDT+NLM16 (2 seeds) | 3.568, 3.586 | 3.577 | +0.002 |

Screens are compared with the RDT without a test.

**The CTM mechanisms against the RDT** (partly confirmatory: some seeds and grid points predate the rules; Appendix C).
- **RDT+NLM ties the RDT.** The difference is −0.0015 (90% CI −0.006 to +0.003): equivalent by the pre-registered ±0.02 rule, and neither better nor worse. Paired by seed it is lower on four of five seeds (−0.0015; one-sided p for "worse" 0.90). It costs 2.8 times the RDT's training time.
- **The synchronization arms are slightly worse.** RDT+SQ +0.006 (90% CI +0.001 to +0.012; Holm p = 0.039 for "worse") and RDT+SQ+Sink +0.009 (90% CI +0.003 to +0.015; Holm p = 0.030). Each is worse on all five seeds paired by seed. Each is also inside the ±0.02 equivalence margin; the rules did not rank the two verdicts, so we report both. Against ±0.005, neither is equivalent. On the seeds run after the rules (3–5) alone, paired: +0.005 (p = 0.052) and +0.007 (p = 0.001).
- **A 16-tick neuron history does not help** (two seeds, no test): +0.005 against RDT+NLM on the same seeds. The pre-registered extension to five seeds needed it to be 0.005 lower.
- **RDT+All** (all mechanisms with the sink, tuned): **[Pending]**.

**The RDT against Transformers.**
- **Per parameter, the RDT wins.** It beats T8 by 0.056 nats (95% CI 0.046 to 0.066), but trains with about 8.4 times T8's compute (67 against 8 layer applications per token).
- **Per unit of training compute, with fresh data, it loses.** T8-data, the same T8 trained on 8.4 times the tokens (3.36B), is 0.408 nats better (95% CI 0.396 to 0.419).
- **Per unit of training compute, on the same data:** **[Pending: T8-epochs, T8 for 8.4 epochs over the RDT's own 400M tokens, three seeds; rule ±0.02.]** Its first two grid points (3.247 and 3.241, seed 1234) are about 0.33 nats ahead of the RDT.
- **A one-pass Transformer with the RDT's FLOPs per token** needs about 400M parameters, whatever its shape, because a one-pass Transformer's training FLOPs are about six times its parameters per token. T67 is such a model. It is 0.031 nats worse than the RDT (90% CI 0.018 to 0.044), inconclusive by the rule since the lead is not shown to exceed 0.02, and worse on all five seeds paired (p = 0.003). It is also 0.033 nats worse than T20, at three times T20's compute: at about one token per parameter, 400M tokens cannot use its depth. It is a weak control for data-limited training; T8-epochs is the fair one.
- **At the RDT's 4-tick compute,** T20 (2.5 times the parameters) is 0.014 nats ahead of the RDT at 4 ticks (95% CI 0.004 to 0.023), and the RDT does not overtake it at 16 ticks (3.575 against 3.572).

**Downstream benchmarks** (confirmatory for RDT+SQ and RDT+SQ+Sink; reported for the rest). LAMBADA (OpenAI test set, 5,153 passages): the last word counts as right only if every one of its tokens is the top-1 prediction. BLiMP (67,000 minimal pairs): a pair counts as right if the grammatical sentence gets the higher log-probability.

| Arm | Seeds | LAMBADA accuracy (%) | LAMBADA NLL | BLiMP accuracy (%) |
|---|---:|---:|---:|---:|
| RDT | 5 | 13.17 | 6.761 | 75.34 |
| RDT+NLM | 5 | 13.10 | 6.768 | 75.45 |
| RDT+SQ | 5 | 13.45 | 6.772 | 75.50 |
| RDT+SQ+Sink | 5 | 13.13 | 6.751 | 75.35 |
| RDT+NLM16 | 2 | 13.08 | 6.773 | 75.85 |
| T8 | 5 | 12.08 | 7.001 | 73.93 |
| T20 | 5 | 12.41 | 6.798 | 75.44 |
| T67 | 5 | 9.53 | 7.106 | 74.83 |
| T8-data | 3 | 24.08 | 4.851 | 78.60 |

- **No CTM arm differs from the RDT.** Differences against the RDT (95% CI): RDT+SQ +0.29 points on LAMBADA (−0.32 to +0.89) and +0.16 on BLiMP (−0.91 to +1.24); RDT+SQ+Sink −0.03 (−0.90 to +0.84) and +0.01 (−1.19 to +1.22), all Holm p = 1.0; RDT+NLM −0.07 (−1.25 to +1.11) and +0.11 (−1.16 to +1.39).
- **The baselines keep their language-modelling order.** T8 is behind the RDT (LAMBADA −1.08, 95% CI −2.25 to +0.08; BLiMP −1.41, −2.49 to −0.33). T8-data is far ahead (+10.9 and +3.3 points). T67 is far behind on LAMBADA (−3.63, −4.49 to −2.77), below even T8 although its loss is better: it does worse on long-range prediction than its average loss suggests.

**A second size** (partly confirmatory). At d384 (14.2M non-embedding parameters, 120M tokens), every arm had its own grid and five seeds.

| Model (d384) | Learning rate | Mean [95% CI] | vs RDT |
|---|---:|---|---:|
| **RDT** | 4e-3 | **4.239** [4.199, 4.279] | – |
| RDT+SQ | 2.8e-3 | 4.250 [4.219, 4.281] | +0.011 |
| RDT+SQ+Sink | 4e-3 | 4.238 [4.202, 4.274] | −0.001 |
| T8 | 4e-3 | 4.256 [4.240, 4.273] | +0.018 |
| T8-data | 4e-3 | 3.530 [3.521, 3.539] | −0.709 |

- **Seeds matter far more at this size.** The recurrent arms' seed-to-seed standard deviation is 0.025–0.032 nats, against 0.005–0.006 at d704, and the worst seeds are shared across recurrent arms: the small models are sensitive to their tick sequence.
- **The CTM arms are inconclusive against the RDT** (90% intervals about ±0.035). Paired by seed (exploratory), RDT+SQ+Sink is −0.001 (90% CI −0.013 to +0.012).
- **The RDT does not beat T8 at d384** (+0.018 for T8; 95% CI −0.022 to +0.057). The RDT's per-parameter lead is smaller at the smaller size.

**The mechanisms are used.** Removing a mechanism at evaluation from the final checkpoint costs 0.063–0.070 nats for synchronization queries, 0.011 for the synchronization output, and 0.005–0.010 for the neuron-level models.

**Zero initialization changes how much a mechanism is used, not the loss** (partly confirmatory). We warm-started RDT+SQ+Sink, giving each addition the ordinary initialization of its kind:
- warm-started, it scores 3.5782, 3.5908 and 3.5859 (seeds 1234, 2, 3), against 3.5791, 3.5925 and 3.5874 zero-initialized: +0.0012 against its five zero-initialized seeds (95% CI −0.011 to +0.014), no difference by the rule;
- warm-started RDT+NLM (two seeds, no test): 3.5712 against 3.5720.

The cost of removing each mechanism at evaluation, two seeds each:

| Model | Mechanism removed | Zero-initialized | Warm-started |
|---|---|---:|---:|
| RDT+NLM | neuron-level models | +0.007, +0.009 | **+0.133, +0.146** |
| RDT+SQ+Sink | synchronization query | +0.069, +0.071 | +0.069, +0.087 |
| RDT+SQ+Sink | attention sink | +0.005, +0.005 | +0.015, +0.023 |

The warm-started model routes about 15 times more through its neuron-level models and reaches the same loss. The neuron-level models are therefore interchangeable with the feed-forward path they modulate: the model can use them or not, at no change in quality. We have not analysed what they compute when used.

**Capability breakdown.** Split by repeated (copyable) and novel tokens, by distance to the previous occurrence up to 1,023 tokens, and by position, neither synchronization arm differs from the RDT in any category by the rule (Table F2).

### 5.2 Training to the compute-optimal length

**[Pending: the RDT, RDT+NLM, RDT+SQ+Sink and T8 at about 20 tokens per non-embedding parameter (944M tokens; three seeds each; each arm at its 400M-token rate), with the same rules, and each gap compared with its value at 400M tokens.]**

### 5.3 Does thinking longer pay in the language model?

**The loss plateaus by about 8 ticks** (Figure 1a; five-seed means):

| Ticks | 1 | 2 | 4 | 8 | 16 | 32 | 96 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RDT | 3.873 | 3.652 | 3.586 | 3.575 | 3.575 | 3.575 | 3.575 |
| RDT+SQ | 3.925 | 3.668 | 3.593 | 3.582 | 3.581 | 3.581 | 3.581 |
| RDT+SQ+Sink | 3.914 | 3.669 | 3.596 | 3.584 | 3.584 | 3.584 | 3.584 |

From 8 to 96 ticks, the loss changes by less than 0.0005 for every recurrent model. Three training changes aimed at the plateau leave it in place (Table F1): per-tick modulation of the injected input, multi-token prediction, and deeper training ticks (mean 32).

**The state circulates instead of settling** (exploratory; RDT, five seeds, 32,768 tokens). Its relative change per tick falls to about 0.2% by tick 16 and stays there (Figure 1b), yet the output does not change. Three measurements explain this:
- **The late updates partly reverse.** Consecutive updates between ticks 17 and 48 have mean cosine −0.34, so sixteen ticks of 0.2% moves displace the state by only 0.29% net (s₃₂ against s₁₆).
- **They span few directions:** the updates of one position over ticks 17–48 have an effective rank of about 23 (of 704).
- **The coda is not blind to them.** The output change caused by the 16–32 drift is 1.23 times that of a random direction of the same size, and the same as for an early update rescaled to that size. The output barely changes because the net movement is tiny, not because the coda ignores it.

So the late state moves within a small, low-dimensional region rather than converging to a point. Further ticks re-visit that region instead of computing more.

![Figure 1](figures/fig1_fixed_point.png)

*Figure 1. (a) Held-out loss against the number of ticks at evaluation, 400M-token models, 1,024 windows; lines are five-seed means and bands the range over the five seeds. The horizontal line is T8's five-seed mean. (b) The state's mean relative change per tick, from tick 2 (tick 1 starts from the zero state).*

Web-text loss is dominated by tokens that need no extra computation, so this plateau need not hold on reasoning tasks or at larger scale, where Huginn reports gains (Geiping et al., 2025). Our evaluation does not include multi-step reasoning in language at this scale, where such benchmarks sit near chance; §5.5 tests reasoning on controlled tasks.

### 5.4 The CTM's own claims: the CTM loss, halting and calibration

**The CTM loss destabilizes the recurrence as merged here.** It fails alone at lr 2e-3 and 1e-3, with a final-tick term, and with a normalized coda input. In each case the recurrent state's RMS grows to 40–2,000 (against 4–7 in healthy runs), gradient norms reach 10²–10¹¹ before clipping, and predictions fall to near the unigram distribution. The gradient through ticks 2 and later is 30–200 times larger than in a healthy model. Stopping the CTM loss's gradient at each tick's state (the detached form) ends the instability, which identifies the per-tick gradient into the recurrence as the cause; it costs 0.27 nats (3.840 against 3.574).

**Truncation** (confirmatory). We tried the standard stabilizer for deep recurrence, backpropagating through the last k ticks only (as in Huginn), in three 200-update pilots. The pre-registered pilot rule asked for a training loss over updates 191–200 within 0.1 of RDT+SQ's (5.394, same seed and tick counts) and no gradient norm above 10 after update 100.

| Pilot | Train loss, updates 191–200 | Max gradient norm after 100 | Passes |
|---|---:|---:|---|
| CTM loss, k = 8 | 7.041 | 16.9 | no |
| CTM loss, k = 4 | 7.296 | 1.5 | no |
| mixed loss, k = 8 | 5.929 | 1.5 | no |

Truncation to 4 ticks bounds the gradients, but the model barely learns. The mixed loss with k = 8 is stable and learns, 0.54 nats behind RDT+SQ at update 200. The CTM loss may converge more slowly early on, so a 200-update rule can reject a loss that would catch up.

**The mixed loss trained in full** (a stated deviation from the pilot plan; Appendix A): **[Pending: RDT+SQ with the mixed loss and k = 8 at 400M tokens, a learning-rate grid and two seeds; its certainty exit, calibration and selective prediction under the same rules as every other arm.]** Until then, our conclusions about certainty concern models trained with the final-tick loss or the detached CTM loss.

**Halting and adaptive compute** (confirmatory). Exits are real. One tick-synchronous pass, up to 32 ticks, tests every position after each tick and freezes any position that meets the criterion; later positions read only states that were paid for. A threshold that is never met reproduces the fixed 32-tick pass exactly, and one that is always met reproduces the 1-tick pass.
- **Convergence exit** (stop once KL between successive ticks' predictions falls below ε) reaches within 0.01 nats of the 16-tick loss at a mean of 3.83 ticks for the RDT, 3.97 for RDT+SQ and 3.95 for RDT+SQ+Sink, against 5 for a fixed budget. Neither CTM arm uses ticks more efficiently than the RDT (Holm p = 1.0).
- **The CTM's certainty threshold** needs about 27.6 ticks to reach the same loss, in every model. At a mean of 4 ticks it is 0.24–0.28 nats worse than running 4 ticks (rule: usable within 0.02). Certainty is not a usable stopping signal for any model we trained.
- **In FLOPs** (Figure 2), the exits gain little: at equal inference FLOPs, the convergence-exit curves lie barely below the fixed-tick curves, and the synchronization arms' curves lie above the RDT's everywhere, since they cost about 10% more per tick (and about 1.4 times the time per tick as implemented). A one-pass T20 at 0.31 GFLOPs per token (3.572) is below the RDT's whole exit curve, with 2.5 times the parameters.

![Figure 2](figures/fig6_exit_flops.png)

*Figure 2. Held-out loss against forward GFLOPs per token at inference (1,024 windows; five-seed means). Solid: fixed tick counts 1–16. Dashed: real convergence exit over seven thresholds. Squares: one-pass Transformers.*

**Calibration and selective prediction** (confirmatory). Token-level expected calibration error (Guo et al., 2017) is 0.004–0.007 at 16 ticks for every model, including T8. The max-probability AUROC for separating right from wrong top-1 predictions is 0.8179 for the RDT, 0.8179 for RDT+SQ and 0.8176 for RDT+SQ+Sink: neither CTM arm differs (Holm p ≥ 0.2). The CTM's certainty is a worse confidence signal than the maximum probability for every model (0.798 against 0.818). AUROC tracks model quality instead: T8 0.8162, T20 0.8182, T8-data 0.8244.

**Per-token tick budgets** (confirmatory). Giving harder tokens more ticks, with difficulty measured label-free as the entropy of a 2-tick prediction, changes the loss by less than 0.001 at two and four times the budget.

**The sink and the neuron-level activation.** The sink's gates open (0.4–0.8), but it receives little attention weight; removing it costs 0.004–0.006 nats. Using the neuron-level models as the activation itself (RDT+NLM-act) is within 0.003 nats of the RDT at 100M tokens, at 2.2 times the time.

### 5.5 Thinking longer on algorithmic tasks

**The task grid from scratch** (confirmatory; Table 2; 5,000 updates, 3 seeds; Table E1).
- The RDT extrapolates copy and sort to longer inputs better than both Transformers (copy OOD 10.4% against 4.5% for T8). T20 is no better than T8, so the gain comes from the recurrence.
- No CTM arm beats the RDT on any OOD split.
- No model learns associative recall in this budget.

**Input-scaled ticks make extrapolation common, with or without the CTM mechanisms** (confirmatory). As Fan et al. (2025) found for looped Transformers, parity extrapolation becomes common when training ticks grow with the input (⌈0.75 L⌉ + U{0..8}):

| Setting | RDT+SQ | RDT |
|---|---:|---:|
| Parity, length-scaled ticks | 2 / 10 | 4 / 10 |
| With a curriculum | 4 / 10 | 2 / 10 |
| Parity inside text, per-token budgets | 4 / 10 | 2 / 10 |

Every seed that fits the trained lengths extrapolates, some to four times the trained length. No CTM arm reaches the pre-registered margin over the RDT. Under the ordinary tick sampler, one RDT+SQ+Sink run in 40 synchronization-query runs (and none of 30 without) found a serial solution whose ticks grow with the input (p = 0.57; Appendix E).

**Reasoning inside text** (confirmatory; d704, 100M tokens of continued pretraining with reversed addition, variable tracking, parity and nested expressions written into FineWeb-Edu text). Only addition is learned, in distribution, at 58–99%, and ticks pay on no task, including with input-scaled budgets.

### 5.6 A located effect: learning key-value binding

**The task.** The context holds N key-value pairs (64 keys, 16 values), followed by 4 queries. Models train on N 2–16 under a curriculum (Table 2; 10,000 updates) and are tested on N 17–32. The curriculum lets T8 learn the binding (90% within 3,000–4,000 updates); without it, T8 stays at 31–40% even at 40,000 updates.

**Runs are all-or-nothing.** Each run either binds keys to values, reaching about 100% in distribution and 73–92% on N 17–32, or stays at about 31%. The measure is the number of runs that bind (query accuracy at least 90% in distribution).

**The finding** (confirmatory). RDT+SQ+Sink emerged from an exploratory phase (seeds 0–4). On fresh seeds it binds in 7/10 (seeds 5–14) and, in a pre-registered replication, 8/10 (seeds 15–24) against the RDT's 1/10 and 1/10: 15/20 against 2/20 (p = 3 × 10⁻⁵; log-rank p = 0.004 and 0.001 for the two halves). Both models are at their tuned rate (1e-3). The plain Transformer binds in 19/20.

**Controls** (seeds 5–24; one-sided Fisher tests, Holm within each family; partly confirmatory, since RDT+SQ+Sink, RDT and T8 are the runs above). The cells:

| Cell | What it changes | Bound (of 20) | Test | Holm p |
|---|---|---:|---|---:|
| RDT+SQ+Sink | – | 15 | – | – |
| RDT | – | 2 | – | – |
| T8 | – | 19 | – | – |
| *Is it the sink or an extra pathway?* | | | | |
| RDT+Sink | the sink alone | 1 | RDT+SQ+Sink > it | < 0.001 |
| RDT+SQ1+Sink | the query carries a first-order running mean of single neurons (same parameters) | 3 | RDT+SQ+Sink > it | < 0.001 |
| RDT+SQ | the query without the sink | 10 | it > RDT | 0.021 |
| *Is it accumulation over ticks?* | | | | |
| RDT+SQ0+Sink | the previous tick's pair products alone, not accumulated | 11 | RDT+SQ+Sink > it | 0.32 |
| *Is it the products, or any nonlinear feature?* | | | | |
| RDT+MQ+Sink | a learned feature silu(W z) in place of the products | 1 | RDT+SQ+Sink > it | < 0.001 |
| RDT+MQ0+Sink | the same, not accumulated | 1 | RDT+SQ+Sink > it | < 0.001 |
| RDT+MQu+Sink | the learned feature scaled to the products' size (RMS 0.97 against 0.58) | 1 | RDT+SQ+Sink > it | < 0.001 |
| RDT+FQu+Sink | that scaled feature, fixed at its random initialization | 5 | RDT+SQ+Sink > it | 0.006 |
| RDT+MQ+Sink, warm | the learned feature with warm-started query projections | 2 | RDT+SQ+Sink > it | < 0.001 |
| *Is it a weakness of the RDT's training?* | | | | |
| RDT@4 | trained with a mean-4 tick sampler (at most 16), evaluated at 4 | 5 | it > RDT | 0.20 |
| RDT@2 | trained and evaluated at a fixed 2 ticks | 14 | it > RDT | < 0.001 |
| RDT+FiLM | a per-tick scale and shift of the injected input | 4 | it > RDT | 0.33 |
| RDT/k2, RDT/k4 | gradients through the last 2 or 4 ticks only | 3, 3 | it > RDT | 1.0, 1.0 |

What the controls show:
- **It is not the sink or an extra query pathway.** The sink alone binds in 1/20 and a first-order query of the same size in 3/20. The synchronization query without the sink binds in 10/20, more than the RDT (Holm p = 0.021).
- **It is the pair products specifically.** A learned nonlinear feature of the same width binds in 1/20, accumulated or not. The scale confound does not explain this: scaled to the products' size it binds in 1/20, fixed at random in 5/20, and with warm-started query projections in 2/20, all fewer than the products (Holm p ≤ 0.006).
- **Accumulation over ticks is not shown to add.** The previous tick's products alone bind in 11/20 against 15/20 (one-sided p = 0.16; 90% CI of the difference −5 to +42 points). Twenty seeds cannot rule out a substantial contribution. **[Pending: 80 seeds per cell, with a pre-registered 15-point bound, for accumulation and for the sink.]**
- **The sink is not shown to add**, for the same reason (10/20 against 15/20; two-sided p = 0.19). **[Pending: the same 80-seed test.]**
- **Gradient depth does not explain the RDT's failure.** Truncating its gradients to the last 2 or 4 ticks leaves it at 3/20.
- **Training at fewer ticks does.** The RDT trained at a fixed 2 ticks binds in 14/20, and the products do not beat it (one-sided p = 0.5). A per-tick input modulation does not help (4/20), and a mean-4 sampler helps only a little (5/20). The RDT's difficulty grows quickly with its training tick count, and a pair-product query works around it.

**The official CTM on the same task** (confirmatory). The CTM from its authors' code (1.5–2.0M parameters, 32 ticks), with its own readout (it reads the whole input and predicts every answer in parallel at each tick), loss and certainty-based scoring, on the same examples, curriculum and budget, binds in 0 of 15 tuning runs and 0 of 20 confirmatory runs (query accuracy 26%). Its code reproduces its published parity result with 200,000 updates, 40 times our budget (Appendix H). So at our budget and with its own readout it does not learn the task; this is not a matched comparison, and it says nothing about the CTM under long training.

**Time to bind** (Figure 4). Runs bind at 3,000–5,000 updates or not at all (one RDT run bound at 9,000), so the fixed budget does not turn slow binders into failures.

**What is gained is learning, not capacity.** Bound runs generalize to N 17–32 about equally whatever the model (mean OOD of bound runs 79–88% per cell). More ticks do nothing (64 against 16: within ±0.04 points).

**How the products help** (confirmatory probes; every cell retrained on seeds 5–24 with weight snapshots; every retrained run reproduced its original outcome). Synchronization accumulates within one position, so it cannot store key-value pairs across tokens; binding has to happen through attention. We measure the attention on the matching value minus the mean attention on the other values (the retrieval score of the best head over ticks and layers).
- **Binding is the formation of a retrieval head.** In bound runs of every cell one head puts most of its attention on the matching value (mean score 0.46–0.92); in unbound runs none does (0.01–0.03).
- **The bound solution does not need the products.** Removing the synchronization query at evaluation moves bound RDT+SQ+Sink runs from 100.0% to 99.2%. The query supplies about 40% of the matching value's logit advantage at the retrieval head, but the ordinary query alone suffices. The products help the model find the solution and are not part of it.
- **An early attention tilt is not the cause.** At update 1,000, while every run is at chance, RDT+SQ+Sink's retrieval score is above the RDT's (0.015 against 0.009; p = 0.004) and above RDT+Sink's (0.010; p = 0.002), so it does not come from the sink. But the tilt appears in every cell with an extra query pathway, including cells that almost never bind (first-order 0.018, learned features 0.020), and does not predict which RDT+SQ+Sink runs will bind (AUROC 0.32). Bound and unbound runs separate only from update 1,250, when the retrieval head starts to grow.

![Figure 3](figures/fig3_binding.png)

*Figure 3. Share of runs that learn key-value binding (query accuracy at least 90% on N 2–16), confirmatory seeds only, with Wilson 95% intervals. (a) Width 128, seeds 5–24. (b) Width 256, test seeds 5–14, each model at its tuned rate.*

![Figure 4](figures/fig5_time_to_bind.png)

*Figure 4. Share of runs bound by each update (checked every 1,000 updates), width 128, seeds 5–24.*

**Where the effect ends.**
- **Width 256** (6.3–6.5M parameters; tuned; fresh seeds 5–14): RDT+SQ+Sink 9/10, RDT 6/10 (p = 0.15), so the rule does not hold. The RDT binds in 11 of 15 runs at this width, over tuning and test seeds.
- **Pretrained language models** (d704; 100M tokens of continued pretraining with recall problems in text). The RDT and RDT+SQ+Sink both reach 100% in distribution and 97–100% on N 17–32, with recall emerging after 50–75 updates in both (Figure 5). Both measures are at ceiling, so pretraining supplies the binding; this does not test for a difference.
- **A harder version in text** (confirmatory; up to 48 assignments in training and 96 out of distribution, over keys that are reassigned; each arm continues from its five independently pretrained models). No arm is at ceiling. RDT+SQ+Sink and the RDT are level: 91.8% against 91.2% out of distribution (+0.5 points, 95% CI −4.0 to +5.1); T8 scores 93.6%. Every model solves overwriting (fewer than 1% of answers are a key's earlier value), and more ticks do not help.
- **Two-hop recall** (A→B, B→value): every model stays at about 33%.

![Figure 5](figures/fig4_recall_emergence.png)

*Figure 5. Recall accuracy on N 2–16 during continued pretraining of the 400M-token d704 models, every 25 updates (6.6M tokens), first 200 updates. Both cross 80% after 50–75 updates and stay at 99–100% from update 125 to the end (update 381).*

---

## 6. Discussion

**The mechanisms as merged.** The CTM's mechanisms can be merged into a Transformer's layers exactly and cheaply, and the model relies on them. At 47M parameters and 400M tokens, the best of them (neuron-level models) ties a tuned RDT at 2.8 times the training time, and synchronization queries cost 0.006–0.009 nats. **[Pending: all mechanisms combined; the compute-optimal length.]** They leave unchanged the CTM properties we tested: certainty-based halting, calibration, selective prediction and tick-scaling generalization. They do not help lifelong learning on interfering tasks either (Appendix G).

**Recurrence and compute.** At this scale the RDT's advantage over the Transformer is per parameter. Spent on more fresh tokens, its training compute makes the same 8-layer Transformer 0.41 nats better; spent at inference, a 20-layer Transformer with a third of its training FLOPs matches it. **[Pending: spent on more epochs of the same tokens (T8-epochs).]** The usual argument for recurrence is test-time scaling at fixed parameters (Geiping et al., 2025), and on web text at our scale that does not pay beyond 8 ticks: the late state circulates in a small region rather than computing more.

**Thinking longer.** On controlled serial tasks, thinking longer pays when training ticks scale with the problem, for the RDT as much as for the CTM arms. This is the known behaviour of looped networks (Schwarzschild et al., 2021; Fan et al., 2025).

**What the binding result is.** Our one robust advantage is in learning key-value binding at small width, and the controls narrow it down. It is not the sink, an extra pathway, a learned nonlinearity of the same scale, or the RDT's gradient depth: a bilinear feature of the state in the attention query is what helps. Whether its accumulation over ticks adds is not settled at 20 seeds **[Pending: 80 seeds]**. It is not a capability the RDT lacks: trained at 2 ticks, the RDT binds as reliably. The many-tick training that gives the RDT its per-parameter language-modelling lead also makes binding hard to find at width 128, and the products work around that. The advantage is about finding the solution, not its quality; it shrinks with width and is absent once pretraining has formed in-context recall.

**Limitations.**
- **Scale and regime.** Our language models are 14M and 47M non-embedding parameters at about 8 tokens per parameter **[Pending: and 20]**. Over that range the CTM arms' gap to the RDT does not change detectably, while the RDT's per-parameter lead over the Transformer grows with size (0.018 to 0.056). The mechanisms, and recurrence, may behave differently at larger scale.
- **Fidelity to the CTM.** Our neuron-level models are small (4-tick history, width 4; a 16-tick history did not help) and modulate the feed-forward gate rather than driving the state. Our synchronization uses 704 random pairs (about 0.3% of all pairs) and is held fixed within a tick. Structured or learned pairings and larger pair counts are untested. We use the CMM's normalization and sink, not its long-term memory.
- **The baseline was tuned for itself.** The RDT recipe was selected for the plain RDT (for example, Huginn's sandwich norm hurt it at this scale). A recipe searched for the mechanisms could favour them.
- **The CTM loss and certainty.** **[Pending: the mixed loss trained in full.]** Our certainty results concern models trained with the final-tick loss or the detached CTM loss.
- **Baselines not run.** Linear-attention and state-space layers (the closest relatives of a second-order running statistic) and Universal Transformers with learned halting (ACT, PonderNet).
- **Evaluation.** Web-text loss, LAMBADA and BLiMP mostly test lexical and local prediction. We test multi-step computation only on controlled tasks.
- **The reference CTM** learns none of our tasks at our budgets with its own readout; how it compares under long training is untested.
- **Learning rates at 944M tokens** are carried over from 400M tokens, not re-tuned.
- **Reproducibility:** compiled kernels make runs reproducible only to about 1e-4 in loss.

---

## 7. Conclusion

Merged into a tuned recurrent-depth Transformer at 47M parameters and 400M tokens, the Continuous Thought Machine's mechanisms do not improve language modelling. The best of them, neuron-level models, ties the RDT at 2.8 times the training time; synchronization queries cost a little. **[Pending: all mechanisms combined; compute-optimal length.]** Certainty is not a usable halting signal, and the CTM loss is unstable unless mixed and truncated **[Pending: the mix trained in full]**. The RDT's own advantage over a Transformer is per parameter: with the same training compute, a Transformer trained on more data is far better **[Pending: on repeated data]**. The one positive effect we found is narrow and located: a bilinear query feature of the state helps a small RDT trained with many ticks learn key-value binding, and training that RDT at 2 ticks does as well.

---

## Appendix A. Corrections and deviations

- **The CTM loss trained in full (deviation).** No truncation pilot passed its pre-registered rule, so no full run was planned. After the third review, at the authors' direction, the stable mixed-loss pilot is trained to 400M tokens with a learning-rate grid (§5.4). Its rules were fixed before its runs.
- **Mixed-loss comparison (CTM-loss pilots).** An early pilot rule compared logged losses that included CTM loss terms against a final-tick-only loss. We report the like-for-like final-tick comparison alongside the rule's outcome.
- **Relative efficiency (exit calibration).** A rule measured tick efficiency relative to each model's own 16-tick loss. The detached CTM loss passed it only because its loss was 0.27 nats worse. We do not report this as an advantage.
- **Label leak (per-token budgets).** Budgets ranked by each token's own cross-entropy leaked the target, and RDT+SQ learned to exploit it: 4.090 with label-ranked budgets, 0.67 nats below its sampler arm, and 8.8 (near unigram) when the budgets were then made label-free. We did not identify the channel. The label-free rerun is the reported result.
- **Learning-rate tie-break (recall).** RDT+SQ's selected rate (2e-3) won a 5-seed tie-break on OOD accuracy and proved worse on fresh seeds (2/10 bound). At 1e-3 it bound in 6/10, and rerun fresh on seeds 5–24, 10/20. We report the rule's outcome as negative.
- **The state's late drift.** An earlier version said the state moves "presumably in directions the coda ignores". The measurement in §5.3 shows the opposite.
- **Simulated exits.** Earlier versions simulated exits from full passes, in which later tokens still attended to exited positions' later ticks. Real exits (§5.4) need 0.04–0.09 ticks more for convergence exit and about 0.9 more for certainty exit; the conclusions are unchanged.
- **Interruptions and crashes.** Power cuts and a machine restart stopped runs in progress; they resumed from durable checkpoints, and one run whose checkpoint had been emptied was rerun from update 0 with the same seed. One run crashed when concurrent workers corrupted a shared compile cache, and 19 recall runs ran out of GPU memory when an evaluation job was co-scheduled; all were rerun with the same seeds.
- **The earlier CTM head.** An earlier, unpublished language model attached a CTM head per position to a Transformer backbone. Its ticks contributed nothing: every gain came from products of a token-conditioned start state, the tick states were about 30 times smaller than that start state, and the synchronization decays were stuck at zero. It motivated the merge.

## Appendix B. Every pre-registered test, by family

| Family | Test | Outcome |
|---|---|---|
| LM | Learning-rate grids (RDT, RDT+SQ, RDT+SQ+Sink, RDT+NLM, T8, T20, T67) | 2e-3 best for every arm but T67 (1.4e-3) |
| LM | Mechanism screens, 400M tokens (two seeds) | No variant beats the RDT |
| LM | RDT+SQ, RDT+SQ+Sink against the RDT, five seeds | Worse (+0.006, +0.009; Holm p 0.039, 0.030) and inside the ±0.02 margin |
| LM | RDT+NLM, tuned, five seeds | Equivalent (−0.0015, 90% CI −0.006 to +0.003); RDT+NLM16 no better (two seeds) |
| LM | RDT against T8 and T8-data | Beats T8 by 0.056; T8-data 0.41 better |
| LM | T67 (FLOPs matched, same data) | Inconclusive: 0.031 worse (90% CI 0.018 to 0.044); worse on 5/5 seeds |
| LM | RDT at 4 ticks against T20 (reported) | T20 0.014 better |
| LM | Warm-started RDT+SQ+Sink | No difference from zero-initialized (+0.0012, 95% CI −0.011 to +0.014) |
| LM | Second size, d384 | CTM arms inconclusive; RDT does not beat T8 |
| LM | LAMBADA and BLiMP | No CTM arm differs from the RDT (Holm p = 1.0) |
| LM | Capability breakdown | No category differs |
| LM | CTM loss (four forms) | Collapse, or stable at +0.27 nats |
| LM | CTM loss, truncation pilots | None passes |
| LM | Real early exit | CTM arms not more efficient (Holm p = 1.0); certainty not usable |
| LM | Calibration, selective prediction | No difference; certainty worse than max probability |
| LM | Per-token budgets (label-free) | Ticks do not pay |
| LM | Tick contribution (FiLM, MTP, deeper ticks) | Plateau unchanged |
| LM | T8-epochs; RDT+All; mixed CTM loss in full; 944M tokens | **[Pending]** |
| Algorithmic | Task grid from scratch | No CTM win; recurrence beats Transformers on copy and sort OOD |
| Algorithmic | Parity tick-scaling (sampler, ticks, curriculum, training changes, homeostasis, NLM sizes) | Serial solution 1 in 40; common with length-scaled ticks, for RDT and CTM arms alike |
| Algorithmic | Reasoning in text, d704 | Only addition learned; no CTM win |
| Recall | Comparison, confirmation, learning-rate check, replication | RDT+SQ+Sink 15/20 against RDT 2/20 |
| Recall | Controls: sink, first-order query, tick sampler | Not the sink, the first-order pathway or a mean-4 sampler |
| Recall | Attribution: no sink, no accumulation, learned features, RDT fixes | Sink and accumulation not shown to add (20 seeds); learned features 1/20; RDT@2 closes the gap |
| Recall | Scale-matched, fixed and warm-started features; truncated RDT | Products specifically stands (Holm ≤ 0.006); truncation does not rescue the RDT |
| Recall | Accumulation and sink at 80 seeds | **[Pending]** |
| Recall | Width 256 | Does not hold (9/10 against 6/10) |
| Recall | Probes | Bound solution does not need the products; early tilt not a cause |
| Recall | In text; harder in text; two-hop | At ceiling; level (+0.5 points); not learnable |
| Recall | Official CTM (lr grid, seeds 5–24) | 0/15 and 0/20 bound |
| Algorithmic | Official CTM, task grid; its published parity result | None learned at our budget; parity reproduced with 200,000 updates |
| Lifelong | Without and with replay | No CTM win |

## Appendix C. Pre-registration

Each test's rules (decision rule, thresholds, seeds) were written into its script's documentation and committed to version control before its results existed. A script recomputes, from git and the run records, the commit time of each test's rules and the start of its first run; the table is in the supplementary material, with an anonymized copy of the repository.

**Four tests' rules were committed 1–5 minutes after their first run started**, all before any result existed: the language-model mechanism screens, the CTM-loss pilots (about 4 of 200 updates in; the rule judges updates 191–200), the task grid, and the parity base cells.

**Runs reused under later rules** (the "partly confirmatory" results):
- **The main language-model comparison** reuses 16 runs: the earlier learning-rate grid and seeds 1234 and 2 of the RDT, RDT+SQ, RDT+SQ+Sink and T8. Its default, keeping 2e-3 unless another rate was lower by at least 0.005, was set knowing that 2e-3 was best in the earlier grid. Seeds 3–5 are fresh, and §5.1 reports them alone.
- **The RDT+NLM study** reuses its two runs at 2e-3; its rate rule has no default.
- **The recall controls** are compared with the RDT+SQ+Sink, RDT and T8 runs on the same seeds, whose outcomes were known; the control cells are fresh. The probe retrains reproduce every outcome.

## Appendix D. The RDT recipe study

Every recipe ran at 400M tokens with its one-tick twin. A recipe was adopted if its randomized-depth loss (at 16 ticks) was below the earlier RDT's 3.783 and at least 0.04 below its own one-tick twin.

*Table D1. Recipes tried (held-out loss; one seed).*

| Recipe | Changes | Randomized depth | One tick | Adopted |
|---|---|---:|---:|---|
| Earlier RDT | sandwich norm in every block, unit-scale embeddings, concatenation adapter | 3.783 | 3.828 | – |
| B | pre-norm prelude and coda, sandwich norm in the core, zero state | collapsed | collapsed | no (design error) |
| C | pre-norm; RMSNorm on the injected input and the core exit; random state (Huginn) | 4.078 | 4.464 | no |
| E | C with a zero state | – | 5.353 | no |
| D | pre-norm, zero state, concatenation adapter, shared coda norm | – | 4.123 | no |
| Dan | additive injection, no coda norm (one tick = T8) | 3.617 | 3.618 | no |
| **Dans (the RDT)** | Dan + RMSNorm on the recurrent state | **3.569** | 3.618 | **yes** |
| DansC | Dans + state carry | 3.567 | – | no (not 0.02 better) |
| DansN | Dans + neuron-level models | 3.574 | – | no |

At 100M tokens, the shared coda norm cost about 0.59 nats and the concatenation adapter about 0.27 at one tick, roughly additively: every norm on the main path between the embeddings and the output hurt at this scale. Huginn's sandwich norm was introduced for stability at 3.5B parameters, and Huginn truncates backpropagation to the last 8 iterations; we train through every tick (§3.1), and §5.4 tests truncation with the CTM loss.

## Appendix E. Algorithmic tasks

*Table E1. Task grid from scratch: sequence accuracy (%), mean of 3 seeds, 5,000 updates (16 ticks for recurrent models).*

| Task, split | T8 | T20 | RDT | RDT+SQ | RDT+NLM | RDT+SO | RDT+NLM+SQ+SO | RDT+SQ+Sink |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Copy, ID | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Copy, OOD | 4.5 | 0.8 | 10.4 | 10.4 | 11.0 | 11.8 | 9.6 | 9.0 |
| Recall, ID | 2.3 | 2.2 | 2.5 | 2.3 | 2.1 | 2.5 | 2.5 | 2.3 |
| Recall, OOD | 0.1 | 0.2 | 0.1 | 0.1 | 0.0 | 0.0 | 0.1 | 0.0 |
| Sort, ID | 99.3 | 97.6 | 99.5 | 99.8 | 99.3 | 99.5 | 99.6 | 99.6 |
| Sort, OOD | 2.2 | 4.1 | 8.7 | 9.1 | 7.9 | 9.0 | 9.5 | 8.7 |
| Parity, ID | 85.0 | 99.7 | 74.5 | 79.7 | 85.2 | 65.4 | 68.6 | 89.1 |
| Parity, OOD | 51.1 | 60.3 | 49.9 | 46.7 | 52.5 | 47.4 | 51.5 | 49.9 |

Recall is scored here per sequence (every query right), so its numbers are far below the per-query accuracy of §5.6. By the pre-registered rules, the RDT beats T8 on copy and sort OOD; T8, RDT+SQ and RDT+SQ+Sink beat the RDT on parity ID; the RDT beats RDT+NLM+SQ+SO on parity ID. More ticks (32, 64) change OOD accuracy by under 0.3 points for every model except one RDT+SQ+Sink parity run (49.9, 61.5, 64.5 at 16, 32, 64 ticks).

**The serial parity solution.** That run (seed 1) needs more ticks for longer inputs: the first tick reaching 90% accuracy is 2, 6, 12, 17, 22, 28, 35, 42, 49 and 55 for 10–100 bits (Figure E1). A linear fit gives 0.60 ticks per bit; a quadratic term is significant (F = 42.1, p = 0.0003), the ticks per bit rising from about 0.46 to 0.74. It passes 90% at every length up to 100 bits (trained up to 40); at 110 and 120 bits it peaks at 87% and 83% and never reaches 90% within 128 ticks. Ablating the synchronization queries drops it to chance; ablating the sink changes nothing. It is rare: 1 of 40 runs with synchronization queries and 0 of 30 without (p = 0.57). More training ticks, a length curriculum, the progressive loss of Bansal et al. (2022), a monotone loss across ticks and width 256 did not make it common (0 of 10 runs each, for RDT+SQ and the RDT). It is not evidence for synchronization.

![Figure E1](figures/fig2_serial_parity.png)

*Figure E1. The serial RDT+SQ+Sink parity run: the first tick at which accuracy on inputs of a given length reaches 90%, inside and beyond the trained range (shaded), with linear and quadratic fits. The evidence is behavioural; we have not probed whether the running parity is decodable at a matching tick.*

## Appendix F. Language-model tables

*Table F1. Can ticks beyond 8 contribute? Three training changes, 100M-token screen, held-out loss by evaluation ticks (one seed).*

| Arm | 1 | 4 | 8 | 16 | 96 | Reference at 16 | Passes |
|---|---:|---:|---:|---:|---:|---:|---|
| RDT + FiLM per tick | 4.777 | 4.745 | 4.744 | 4.744 | 4.744 | 4.747 | no |
| RDT+SQ + FiLM per tick | 4.821 | 4.742 | 4.741 | 4.741 | 4.741 | 4.731 | no |
| RDT + multi-token prediction | 4.842 | 4.817 | 4.817 | 4.817 | 4.817 | 4.747 | no |
| RDT+SQ + multi-token prediction | 4.871 | 4.811 | 4.811 | 4.811 | 4.811 | 4.731 | no |
| RDT, mean 32 training ticks | 4.815 | 4.787 | 4.786 | 4.786 | 4.786 | 4.747 | no |
| RDT+SQ, mean 32 training ticks | 4.826 | 4.762 | 4.761 | 4.761 | 4.761 | 4.731 | no |

A change passes if ticks beyond 8 lower its loss and it is not worse than its reference. In every arm the loss is flat from 8 ticks.

*Table F2. Held-out loss by token category (two-seed means at 2e-3; T20 one seed).*

| Category | T8 | T20 | RDT | RDT+SQ | RDT+SQ+Sink | RDT+NLM | RDT+SO | RDT+NLM+SQ+SO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All tokens | 3.630 | 3.562 | 3.575 | 3.583 | 3.587 | 3.572 | 3.577 | 3.590 |
| Repeated (copyable) | 1.441 | 1.395 | 1.414 | 1.414 | 1.416 | 1.409 | 1.417 | 1.426 |
| Novel | 5.139 | 5.061 | 5.076 | 5.083 | 5.093 | 5.071 | 5.076 | 5.089 |
| Distance 1–32 | 1.065 | 1.032 | 1.043 | 1.041 | 1.038 | 1.040 | 1.043 | 1.045 |
| Distance 129–512 | 1.782 | 1.727 | 1.754 | 1.754 | 1.764 | 1.746 | 1.758 | 1.770 |
| Distance 513–1023 | 2.386 | 2.302 | 2.342 | 2.348 | 2.349 | 2.335 | 2.343 | 2.368 |
| Position 0–63 | 4.042 | 3.987 | 3.996 | 4.010 | 4.007 | 3.999 | 4.005 | 4.008 |
| Position 512–1023 | 3.582 | 3.514 | 3.526 | 3.534 | 3.538 | 3.523 | 3.529 | 3.542 |

"Repeated" tokens occurred earlier in the window; distance is to the previous occurrence. By the pre-registered rule, neither RDT+SQ nor RDT+SQ+Sink differs from the RDT in any category; T8 is worse in every category.

**Homeostasis** (Leon, 2026; a screen). Each gate neuron of each thinking layer gets a threshold θ_j, not trained by gradient: the activation becomes silu(a_j − θ_j), and after each optimizer step θ_j ← clip(θ_j + 0.01 (r_j − 0.12), −2, 2), where r_j is the fraction of tokens and ticks at which a_j > θ_j. RDT+SQ+H scores 3.584 on two seeds (+0.009 against the RDT, the same as RDT+SQ+Sink). Homeostasis and structural plasticity sparsify feed-forward activity by about a quarter with no change in loss.

## Appendix G. Lifelong learning

At width 128, four tasks (copy, reverse, sort, increment), each with its own start token, are trained in turn for 1,000 updates each, over two cycles. Without replay every model forgets completely (97–100% to 0–1% after the next phase). With 1% replay (the rate chosen by a pre-registered pilot to make forgetting partial), forgetting in points (5 seeds; mean [95% CI]):

| Model | T8 | RDT | RDT+SQ+Sink | RDT+NLM-act |
|---|---:|---:|---:|---:|
| Forgetting | 39.5 [36.8, 42.2] | 45.3 [40.7, 49.8] | 49.7 [33.8, 65.5] | 50.3 [31.3, 69.3] |

By the pre-registered rule (at least 10 points lower and lower on at least 4 of 5 paired seeds), neither CTM cell differs from the RDT, and T8 forgets less than both.

## Appendix H. The official CTM on our tasks

The official CTM reads the whole input (answers removed) and predicts every answer in parallel at each tick, trained with its own loss and scored at its most certain tick. Our models predict the next token under teacher forcing. The comparison is at our budgets and with each model's own readout, so it is not matched.

| Task (3 seeds, 5,000 updates, sequence accuracy in distribution) | Official CTM | Our models |
|---|---:|---:|
| Copy | 12% | 100% |
| Sort | 0.1% | 98–100% |
| Parity | 49% (chance) | 65–100% |

- **The installation is sound.** With its authors' parity script and settings (75 ticks, d_model 1024, 200,000 updates), the same code reproduces the published result: 100% for two of three seeds and 92.6% for the third, as the CTM paper reports two of three runs perfect.
- **What this shows:** the CTM does not learn these tasks at our budgets with its own readout. It can learn parity given 200,000 updates, 40 times our parity budget, so these are failures at our budget, not evidence that it cannot learn the tasks.

## Appendix I. Names used in the code

| Paper | Code | Paper | Code |
|---|---|---|---|
| RDT | Dans | RDT+Sink | DansS |
| T8-data | T8x | RDT+SQ1+Sink | CTsq1S |
| T8-epochs | T8e | RDT+SQ0+Sink | CTsq0S |
| RDT+SQ | CTsq | RDT+MQ+Sink | CTsqMS |
| RDT+SQ+Sink | CTsqS | RDT+MQ0+Sink | CTsqM0S |
| RDT+SO | CTso | RDT+MQu+Sink | CTsqMSu |
| RDT+NLM | CTnlm | RDT+FQu+Sink | CTsqFSu |
| RDT+NLM16 | CTnlm16 | RDT+MQ+Sink, warm | CTsqMSw |
| RDT+NLM-act | CTnlmA | RDT@4, RDT@2 | DansT4, DansT2 |
| RDT+NLM+SQ+SO | CTfull | RDT+FiLM | DansF |
| RDT+All | CTfullS | RDT/k2, RDT/k4 | DansK2, DansK4 |
| RDT+SQ+H | CTsqH | RDT+SQ, CTM loss | CTsqL, CTsqLD (detached), CTsqLT8/LT4/LFT8 (pilots), CTsqLF8 (mixed, full) |

## References

- Banino, A., Balaguer, J., and Blundell, C. (2021). PonderNet: Learning to Ponder. *8th ICML Workshop on Automated Machine Learning*. arXiv:2107.05407.
- Bansal, A., Schwarzschild, A., Borgnia, E., Emam, Z., Huang, F., Goldblum, M., and Goldstein, T. (2022). End-to-end Algorithm Synthesis with Recurrent Networks: Extrapolation without Overthinking. *NeurIPS 2022*. arXiv:2202.05826.
- Darlow, L., Regan, C., Risi, S., Seely, J., and Jones, L. (2025). Continuous Thought Machines. *NeurIPS 2025* (spotlight). arXiv:2505.05522.
- Dehghani, M., Gouws, S., Vinyals, O., Uszkoreit, J., and Kaiser, Ł. (2019). Universal Transformers. *ICLR 2019*. arXiv:1807.03819.
- Fan, Y., Du, Y., Ramchandran, K., and Lee, K. (2025). Looped Transformers for Length Generalization. *ICLR 2025*. arXiv:2409.15647.
- Geiping, J., McLeish, S., Jain, N., Kirchenbauer, J., Singh, S., Bartoldson, B. R., Kailkhura, B., Bhatele, A., and Goldstein, T. (2025). Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach. *NeurIPS 2025*. arXiv:2502.05171.
- Graves, A. (2016). Adaptive Computation Time for Recurrent Neural Networks. arXiv:1603.08983.
- Gu, X., Pang, T., Du, C., Liu, Q., Zhang, F., Du, C., Wang, Y., and Lin, M. (2025). When Attention Sink Emerges in Language Models: An Empirical View. *ICLR 2025* (spotlight). arXiv:2410.10781.
- Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML 2017*.
- Leon, F. (2026). Biologically Inspired Mechanisms for Facilitating Grokking in Multilayer Perceptrons. arXiv:2608.28184.
- Loshchilov, I., and Hutter, F. (2019). Decoupled Weight Decay Regularization. *ICLR 2019*. arXiv:1711.05101.
- McLeish, S., Bansal, A., Stein, A., Jain, N., Kirchenbauer, J., Bartoldson, B. R., Kailkhura, B., Bhatele, A., Geiping, J., Schwarzschild, A., and Goldstein, T. (2024). Transformers Can Do Arithmetic with the Right Embeddings. *NeurIPS 2024*. arXiv:2405.17399.
- Penedo, G., Kydlíček, H., Ben allal, L., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., and Wolf, T. (2024). The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale. *NeurIPS 2024 Datasets and Benchmarks Track*. arXiv:2406.17557.
- Regan, C., Arulkumaran, K., Darlow, L., Druga, S., Risi, S., and Jones, L. (2026). Continuous Memory Machines. *NeurIPS 2026 Workshop on Personalized, Aligned, Long-Term Memory for AI Systems (PALM)*. arXiv:2610.07907.
- Saunshi, N., Dikkala, N., Li, Z., Kumar, S., and Reddi, S. J. (2025). Reasoning with Latent Thoughts: On the Power of Looped Transformers. *ICLR 2025*. arXiv:2502.17416.
- Schlag, I., Irie, K., and Schmidhuber, J. (2021). Linear Transformers Are Secretly Fast Weight Programmers. *ICML 2021*. arXiv:2102.11174.
- Schwarzschild, A., Borgnia, E., Gupta, A., Huang, F., Vishkin, U., Goldblum, M., and Goldstein, T. (2021). Can You Learn an Algorithm? Generalizing from Easy to Hard Problems with Recurrent Networks. *NeurIPS 2021*. arXiv:2106.04537.
- Shazeer, N. (2020). GLU Variants Improve Transformer. arXiv:2002.05202.
- Xiao, G., Tian, Y., Chen, B., Han, S., and Lewis, M. (2024). Efficient Streaming Language Models with Attention Sinks. *ICLR 2024*. arXiv:2309.17453.
