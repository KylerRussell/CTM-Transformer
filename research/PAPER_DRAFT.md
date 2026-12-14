# Thinking Inside the Transformer: A Controlled Study of Continuous Thought Machine Mechanisms in Language Models

*Revision draft, 2026-12-14, after two external reviews; every study is complete. Every number is from a committed result, and each test's rules were fixed before its results existed (Appendix C).*

---

## Abstract

Do the mechanisms of the Continuous Thought Machine (CTM) and the Continuous Memory Machine (CMM) add anything to a well-tuned recurrent-depth Transformer (RDT)? Those mechanisms are:
- per-neuron models of each neuron's recent activation history;
- representations built from the synchronization of neuron pairs over internal ticks;
- attention driven by that synchronization, and an attention sink.

We merge them into the Transformer's own components, rather than attaching a CTM as a separate module. Each addition is zero-initialized, so the untrained model equals the RDT reference (Dans) at any tick count and the plain Transformer at one tick. Every comparison is held to the same standard: matched size, tuned learning rates on a √2 grid, replicate seeds, and rules fixed before the runs. All claims are about the mechanisms *as merged here*, at 50M parameters and 400M tokens for language modelling, and at 1.6M parameters for controlled tasks.

**Language modelling.** No variant is better than Dans. The CTM Transformer's best arm, with neuron-level models (CTnlm, tuned on a learning-rate grid, five seeds), is level with Dans: 0.0015 nats lower (90% CI −0.006 to +0.003), equivalent within the 0.02-nat margin, and lower on four of five seeds paired by seed. The two synchronization arms are slightly worse: CTsq by 0.006 nats and CTsqS by 0.009 (Holm p = 0.039 and 0.030), each worse on all five seeds paired by seed. That cost is small: inside a 0.02-nat equivalence margin, though not inside 0.005. The mechanisms are used: removing synchronization from the queries costs 0.06–0.07 nats. Dans beats the parameter-matched 8-layer Transformer by 0.056 nats, but only per parameter:
- spending Dans's training compute on 8.4 times the tokens instead, the same 8-layer Transformer is 0.41 nats better than Dans;
- at Dans's 4-tick compute, a 20-layer Transformer is 0.014 nats better than Dans at 4 ticks;
- spending Dans's training compute on depth instead, on the same tokens, a 67-layer Transformer (8.4 times the parameters) is 0.031 nats worse than Dans, on all five seeds, and worse than the 20-layer Transformer. On fixed data, Dans is ahead of a FLOP-matched Transformer, though the rule's 0.02-nat margin is not established (90% CI 0.018 to 0.044).

On LAMBADA and BLiMP the CTM arms are level with Dans (within ±0.3 points), and the language-modelling ordering of the baselines carries over.

Held-out loss stops improving by about 8 ticks in every recurrent model, although the state keeps changing by about 0.2% per tick. Warm-starting the mechanisms instead of zero-initializing them changes the loss by at most 0.001 nats. At a second size (14M parameters) the comparison with Dans is inconclusive, because seed-to-seed variation is five times larger there. A 16-tick neuron-level history (CTnlm16) does not improve on 4 ticks (two seeds).

**The CTM's training claims**, as merged here: certainty is not a usable stopping signal, even with real exits that freeze a token's state (about 28 ticks to reach the loss that a convergence exit reaches in 4, for every model), calibration does not distinguish the models, and the CTM loss destabilizes the recurrence; backpropagating through the last 4 or 8 ticks only does not make it trainable at the pace of the final-tick loss.

**Key-value binding: an effect of pairwise products, which a simpler RDT fix matches.** At width 128, synchronization-driven queries with an attention sink (CTsqS) learn key-value binding in 15 of 20 confirmatory runs, against 2 of 20 for Dans (p = 3 × 10⁻⁵). Pre-registered controls locate the effect:
- it does not need the sink: the synchronization query alone binds in 10 of 20;
- it does not need accumulation over ticks: the previous tick's pair products alone bind in 11 of 20, not detectably fewer;
- it needs the products: a learned nonlinear feature of the same size binds in 1 of 20, as does a first-order running mean (3 of 20) and the sink alone (1 of 20).

So the gain belongs to a bilinear feature of the state in the query, not to synchronization over internal time. And it repairs a weakness of Dans's many-tick training rather than adding a capability: Dans trained at a fixed 2 ticks binds in 14 of 20, level with CTsqS (p = 0.5).

Probes show that binding is the formation of a single retrieval head, and that the bound model no longer needs the synchronization query: the products help the model learn the binding, but are not part of the solution.

The plain Transformer binds in 19 of 20. The official CTM, trained from its authors' code on the same task and budget, binds in 0 of 20. The advantage over Dans narrows at width 256 and is absent in pretrained language models.

We conclude that, at this scale, a Transformer can host the CTM's mechanisms and uses them, but on language modelling they cost a little against a tuned RDT rather than helping, and the RDT's own advantage over the Transformer holds per parameter, not per unit of compute. The one positive effect we found is not synchronization over time: it is a bilinear query feature, and fewer training ticks do as well.

---

## 1. Introduction

**Background.** Recurrent-depth Transformers (RDTs) apply a block of layers repeatedly, so that compute at test time can grow without new parameters (Dehghani et al., 2019; Geiping et al., 2025). The Continuous Thought Machine (CTM; Darlow et al., 2025) goes further. It proposes that:
- internal time should be decoupled from the data;
- each neuron should have its own temporal dynamics (neuron-level models);
- the representation should be the synchronization of neurons over internal time, rather than their instantaneous activation.

The Continuous Memory Machine (CMM; Regan et al., 2026) extends these ideas with explicit memory, and reports gains on associative recall, copying, sorting and parity.

**The question.** Do these mechanisms add anything once a Transformer already has a well-tuned recurrence? Our own earlier CTM language model attached a CTM head to a Transformer backbone, and diagnostics showed the head's ticks contributed nothing (Appendix A):
- every gain came from products of a token-conditioned start state;
- the tick states were about 30 times smaller than that start state;
- the synchronization decays were stuck at zero.

A head can be bypassed. We therefore **merge** the mechanisms into the thinking layers of an RDT. Each addition is zero-initialized, so any difference from the RDT reference is attributable to the mechanisms.

**Contributions:**
1. **The CTM Transformer:** a merge of CTM and CMM mechanisms into a Transformer's own components that is exact at initialization (§3).
2. **A pre-registered comparison** with a tuned RDT and the plain Transformer on language modelling (§5.1–5.3), with:
   - a √2 learning-rate grid for every arm;
   - five seeds and equivalence tests;
   - Transformers matched in parameters, in training compute (more tokens) and in training FLOPs on the same tokens;
   - downstream benchmarks (LAMBADA, BLiMP) and early exit with real state freezing;
   - ablations and liveness checks;
   - tests of the CTM's adaptive-compute, calibration and training-loss claims.
3. **A located effect on learning key-value binding** in small recurrent models (§5.5): controls place it in a bilinear query feature of the state, not in the sink, a learned nonlinearity or accumulation over ticks, and show that the RDT trained at 2 ticks matches it. We also map where it ends, and train the official CTM on the same task.

We also confirm, in our setting, the known result that extrapolation by thinking longer belongs to recurrence trained with input-scaled ticks (§5.4; Schwarzschild et al., 2021; Bansal et al., 2022; Fan et al., 2025), for the CTM variants as for the RDT.

Most of our tests find no advantage for the CTM mechanisms over a tuned RDT, and we report every one (Appendix B).

---

## 2. Background and related work

**Continuous Thought Machine** (Darlow et al., 2025). The CTM's main elements are:
- an internal recurrence over ticks;
- neuron-level models (NLMs): private per-neuron MLPs over each neuron's recent pre-activation history;
- synchronization representations, the decayed inner products of neuron pairs' activations over ticks, read out for actions (attention queries) and outputs;
- a loss combining the minimum-loss tick and the most certain tick;
- certainty as a label-free signal for adaptive compute.

The CTM is evaluated on images, mazes, parity, sorting and reinforcement learning, not on language modelling.

**Continuous Memory Machine** (Regan et al., 2026). The CMM pairs the CTM's short-term history with an explicit long-term memory. We take two of its mechanisms:
- a synchronization normalization (α/β) whose scale does not depend on the tick count;
- an attention sink.

Its associative recall task differs from ours: 2–6 items of three 6-bit vectors, about 200,000 updates and 500K-parameter models. On that task it reports the CTM well behind a Transformer (loss 3.2 × 10⁻² against 2.7 × 10⁻⁴), as also on copying.

**Looped and universal Transformers.** Universal Transformers share one block across depth and halt per position with Adaptive Computation Time (Dehghani et al., 2019; Graves, 2016). PonderNet makes halting probabilistic (Banino et al., 2021). Saunshi et al. (2025) show that looped Transformers can match much deeper models on reasoning, while lagging on perplexity at matched parameters. Huginn (Geiping et al., 2025) scales a recurrent-depth Transformer, with a prelude, a looped core and a coda, trained with a randomized number of iterations. Our RDT recipe follows Huginn's structure, with recipe choices tuned at our scale (§3).

**Length generalization by thinking longer.** Recurrent networks trained on easy instances can solve harder ones by running more iterations (Schwarzschild et al., 2021). A recall-and-progressive-loss recipe prevents "overthinking" (Bansal et al., 2022). Looped Transformers generalize in length when their iteration count scales with the input, including on parity (Fan et al., 2025). Recurrent blocks with suitable position embeddings extrapolate arithmetic (McLeish et al., 2024). Our §5.4 confirms these findings in our setting.

**Synchronization as a second-order state.** The CTM's synchronization is a decayed running sum of products of neuron pairs over ticks. That makes it a second-order, fast-weight-like statistic of the state's trajectory, related to fast-weight programmers and linear attention (Schlag et al., 2021). Here, though, the accumulation runs over internal ticks within one position, not over tokens.

**Attention sinks.** Language models place large attention weight on initial tokens, which act as sinks; StreamingLLM keeps them to stabilize streaming attention (Xiao et al., 2024). Sinks emerge as a way for heads to attend to nothing (Gu et al., 2025). The CMM's learned sink with a zero value makes this explicit.

---

## 3. The CTM Transformer

### 3.1 The reference RDT (Dans)

**The recurrence.** Let x be the token embeddings, P the prelude (2 pre-norm Transformer layers), C the thinking group (4 layers) and D the coda (2 layers), all at width 704 with SwiGLU feed-forward networks (Shazeer, 2020) and RoPE. Dans computes

$$e = P(x), \qquad s_0 = 0, \qquad s_t = C\big(\mathrm{RMSNorm}(s_{t-1}) + e\big)\quad (t = 1, \dots, T), \qquad \hat y = W_{\text{head}}\,\mathrm{RMSNorm}\big(D(s_T)\big).$$

**The tick count.** In training it is drawn per update:

$$T = \min(1 + N, 48), \qquad N \sim \mathrm{Poisson}(e^{\tau}), \qquad \tau \sim \mathcal{N}(\ln 15 - \sigma^2/2,\ \sigma^2), \qquad \sigma = 0.5.$$

This has mean 15.8; evaluation uses T = 16. Backpropagation runs through every tick, with no truncation. A forward pass applies 2 + 4T + 2 layers per token: 68 at 16 ticks, against 8 for the 8-layer Transformer (T8).

**How Dans was chosen.** Dans is the outcome of a recipe study at this scale, run before any CTM experiment. We compared Huginn's sandwich norm, pre-norm, concatenation and additive injection, random and zero initial states, and coda norms. Each variant ran at lr 1e-3, 2e-3 and 4e-3 with its one-tick twin. A recipe was adopted only if its randomized-depth loss beat the best earlier RDT and was at least 0.04 nats below its own one-tick twin, so that the recurrence still pays. The name records the choices: variant D (pre-norm, zero state), **a**dditive injection, **n**o coda norm, and an RMSNorm on the recurrent **s**tate. At one tick, Dans is exactly T8. Table D1 (Appendix D) gives every recipe tried.

### 3.2 The mechanisms

**Synchronization.** Let z_t = RMSNorm(s_t) be the normalized state after tick t. A synchronization module has P = 704 random neuron pairs (l_i, r_i) and a learned decay γ_i = exp(−softplus(ρ_i)), with softplus(ρ_i) initialized to 0.01. It keeps

$$\alpha_{t,i} = \gamma_i\,\alpha_{t-1,i} + z_{t,l_i} z_{t,r_i}, \qquad \beta_{t,i} = \gamma_i\,\beta_{t-1,i} + 1, \qquad S_{t,i} = \alpha_{t,i} / \beta_{t,i},$$

starting from α₁ = z₁,ₗ z₁,ᵣ and β₁ = 1. This is the CMM's normalization; the CTM divides by √β. The softplus keeps the decay's gradient nonzero, where the CTM clamps it at zero. There are separate modules for action (S^act) and output (S^out).

**Synchronization queries (CTsq).** In thinking layer ℓ at tick t ≥ 2, the attention query is

$$q_{t,\ell} = W_q^{\ell}\,\mathrm{RMSNorm}(h) + W_S^{\ell}\, S^{\text{act}}_{t-1}, \qquad W_S^{\ell} = 0 \text{ at initialization.}$$

**Synchronization output (CTso).** The coda reads s_T + W_O S^out_T, with W_O = 0 at initialization.

**The attention sink (CMM).** Each head of each thinking layer has a learned sink key k_sink with a zero value. Let y_sink be the head's attention output with the sink prepended to the keys, and y_attn the output without it. The head's output is

$$y = y_{\text{attn}} + g\,(y_{\text{sink}} - y_{\text{attn}}),$$

with a per-head gate g = 0 at initialization.

**Neuron-level models (CTnlm, CTnlmA).** Each of the 1,856 SwiGLU gate neurons j keeps its pre-activations over the last M = 4 ticks. A private MLP f_j (M → 8 → GLU → 4 → 2 → GLU → 1) maps that history to m_{t,j}. The feed-forward output is

$$\text{CTnlm:}\quad W_{\text{down}}\big[(\mathrm{silu}(a_t) + c \odot m_t) \odot W_{\text{up}} u\big],$$

$$\text{CTnlmA:}\quad W_{\text{down}}\big[m_t \odot W_{\text{up}} u\big],$$

where a_t is the gate pre-activation and the per-neuron scale c is 0 at initialization. CTnlmA follows the CTM and is not zero-initialized. CTnlm16 is CTnlm with a history of M = 16 ticks.

**Homeostasis (CTsqH; Leon, 2026).** Each gate neuron j of each thinking layer has a threshold θ_j, which is not trained by gradient and starts at 0. The gate activation becomes silu(a_j − θ_j). After each optimizer step,

$$\theta_j \leftarrow \mathrm{clip}\big(\theta_j + \eta\,(r_j - \rho),\ -2,\ 2\big), \qquad \eta = 0.01,\ \rho = 0.12,$$

where r_j is the fraction of the step's tokens and ticks at which a_j > θ_j. CTsqH is CTsq with these thresholds.

**The first-order control (CTsq1S, §5.5).** Identical to CTsqS, except that the products are replaced by single neurons:

$$\alpha_{t,i} = \gamma_i\,\alpha_{t-1,i} + z_{t,l_i}.$$

It has the same parameter count.

**Second-review controls (§5.5).** All are CTsqS with the query feature changed:
- **CTsq0S:** no accumulation over ticks. The query at tick t carries the products z_{t−1,l_i} z_{t−1,r_i} of the previous tick alone (α = products, β = 1).
- **CTsqMS:** the products are replaced by a learned nonlinear feature silu(W z_t), with W of size d × P, accumulated as in CTsqS. With the query projection this is a two-layer query MLP (1% more parameters at width 128).
- **CTsqM0S:** CTsqMS without accumulation.

Two fixes to the RDT itself: **DansF**, Dans with a per-tick scale and shift of the injected input (zero-initialized; the shift is a per-tick step embedding), and **DansT2**, Dans trained and evaluated at a fixed 2 ticks.

**Exactness.** Unit tests check that:
- the untrained model equals Dans at any tick count, and T8 at one tick;
- every mechanism receives gradient;
- checkpointed and plain execution agree.

### 3.3 Variants

| Name | Mechanisms | Zero-init (equals Dans untrained) | Where |
|---|---|---|---|
| **Dans** | RDT reference | – | all |
| **T8**, **T20**, **T8x** | 8- and 20-layer Transformers (T20: Dans's compute at 4 ticks; T8x: T8 trained on 8.4× the tokens, Dans's training compute) | – | all |
| CTsq | synchronization queries | yes | §5.1, 5.4, 5.5 |
| **CTsqS** | CTsq + CMM sink (the CTM Transformer's best) | yes | all |
| CTso | synchronization output | yes | §5.1 |
| CTnlm | neuron-level models, added to the activation | yes | §5.1, 5.4 |
| CTnlmA | neuron-level models as the activation | no | §5.2, 5.4, App. G |
| CTfull | CTnlm + CTsq + CTso | yes | §5.1, 5.4 |
| CTsqH | CTsq + homeostatic thresholds (Leon, 2026) | yes | §5.1, 5.2 |
| CTsqL, CTsqLD | CTsq trained with the CTM loss; LD on detached readouts | yes (objective differs) | §5.2 |
| DansS, DansT4, CTsq1S | controls: Dans + sink; Dans with a mean-4 tick sampler; first-order query + sink | yes | §5.5 |
| CTsq0S, CTsqMS, CTsqM0S, DansF, DansT2 | second-review controls (above) | yes | §5.5 |
| CTnlm16 | CTnlm with a 16-tick history | yes | §5.1 |
| CTsqLT8, CTsqLT4, CTsqLFT8 | CTsq with the CTM loss and backpropagation through the last 8 or 4 ticks (LF: plus the final-tick loss) | yes (objective differs) | §5.2 |
| **T67** | 67-layer Transformer: Dans's training FLOPs per token on the same 400M tokens | – | §5.1 |

**Size and cost** (Table 1). Training FLOPs per token are counted as three times the forward pass (embeddings excluded, activation recomputation not counted) at the mean training depth of 15.8 ticks. Peak memory and throughput are measured from the training runs, on one RTX 3090.

*Table 1. Parameters and cost at d704 (400M tokens).*

| Model | Non-embedding parameters | Training GFLOPs per token | Peak memory (GiB) | Throughput (tokens/s) | Hours per run |
|---|---:|---:|---:|---:|---:|
| T8 | 47.2M | 0.46 | 3.6 | 50,800 | 2.2 |
| T20 | 118.1M | 0.93 | 5.1 | 32,500 | 3.4 |
| T67 | 395.6M | 2.80 | 11.3 | 11,200 | 10.2 |
| Dans | 47.2M | 2.81 | 15.7 | 12,100 | 10.2 |
| CTsq, CTsqS (compiled) | 49.2M | 3.09 | 17.8 | 8,400–9,200 | 13.6–14.8 |
| CTnlm | 47.6M | 2.81 | 19.0 | 4,400 | 28.6 |

- T8x is T8 run 8.4 times longer (18.3 hours).
- The synchronization query adds about 10% of FLOPs as implemented (the pair products are matrix products with one-hot selectors).
- CTnlm adds almost no FLOPs, but its per-neuron MLPs are memory-bound, which makes it 2.7 times slower than Dans.
- CTnlm16 needs micro-batches of 8 at every depth (peak 18.7 GiB at 48 ticks), about 78 hours a run.

---

## 4. Protocol

**Language modelling.**
- **Data:** FineWeb-Edu (Penedo et al., 2024) with a 32k-token BPE vocabulary.
- **Schedule:** sequences of 1,024 tokens; 262,144 tokens per update; 1,526 updates (400M tokens, about 8 tokens per parameter); warmup 100, then cosine decay to 10%.
- **Optimizer:** AdamW (Loshchilov and Hutter, 2019; β = 0.9, 0.95; weight decay 0.1); gradient clip 1; bf16.
- **Learning rate:** every main arm (Dans, CTsq, CTsqS, T8, T20) is tuned on a √2 grid around 2e-3 (§5.1).
- **Seeds:** 1234 and 2–5 (five) for Dans, CTsq, CTsqS, T8 and T20; 1234, 2 and 3 for T8x; 1234 and 2 for the untuned screens. The seed changes initialization, data order and the tick sequence.
- **Evaluation set:** a single set throughout. Every language-model number is held-out loss on the same 1,024 validation windows (1,048,576 tokens), at 16 ticks unless stated.
- **Second size (d384):** width 384, 6 heads of 64, SwiGLU 1,024, the same layer counts; 14.2M non-embedding parameters. 917 updates of 131,072 tokens (micro-batch 16 × 1,024, accumulation 8; 120M tokens, the same 8.5 tokens per parameter), warmup 60, cosine to 10%; otherwise as at d704.
- **Regime:** about 8 tokens per non-embedding parameter, 2.5 times below the compute-optimal ratio of about 20. Our models are undertrained by that standard, and every language-model conclusion is for this regime.

**Controlled tasks.**
- **Models:** the same architectures at width 128 (1.6M parameters; 4 heads of 32; SwiGLU 336), trained from scratch with fresh examples each step from a per-seed generator.
- **Training:** AdamW (β = 0.9, 0.95; weight decay 0.1), warmup 200, cosine to 10%, batch 128, clip 1.
- **Ticks:** recurrent models train with the language model's tick sampler and are evaluated at 16 ticks unless stated.
- **Task formats** are in Table 2.

*Table 2. Controlled-task formats.*

| Task | Sequence → answer | Train | Test ID / OOD | Budget |
|---|---|---|---|---|
| Copy | BOS s₁..s_L SEP → s₁..s_L (16 symbols) | L 1–32 | 1–32 / 33–64 | 5,000 updates |
| Recall (grid) | BOS k₁v₁..k_Nv_N, then 4 × (QUERY k → v) (64 keys, 16 values) | N 2–16 | 2–16 / 17–32 | 5,000 |
| Recall (binding study) | as above, curriculum N 2..min(16, 2 + ⌊step/700⌋) | | 2–16 / 17–32 | 10,000 |
| Sort | BOS p₁v₁..p_Nv_N SEP → values by priority | N 4–16 | 4–16 / 17–50 | 5,000 |
| Parity | BOS b₁..b_n SEP → parity | n 1–40 | 1–40 / 41–80 (to 120 in §5.4) | 5,000 (10,000 with a curriculum) |
| Lifelong | copy, reverse, sort, increment in turn, each with its own start token | 1,000 per phase | – | 8,000 |

**Statistics.**
- **Directional tests:** where a test was pre-registered as directional ("A binds more reliably than B"), we use one-sided Fisher exact tests on counts and one-sided Welch tests on losses. Comparisons without a declared direction are two-sided.
- **Multiple testing:** within each pre-registered family, primary tests are Holm-adjusted. The families are listed in Appendix B.
- **Equivalence:** claimed only by TOST with a stated margin.
- **Time to bind:** log-rank tests, censored at the budget.
- **Uncertainty:** we report 95% intervals.
- **Paired analyses.** A seed fixes initialization, data order and the tick sequence, so arms are correlated across seeds. The pre-registered tests are unpaired (Welch). We report paired tests on the same seeds as a secondary analysis, and say where they differ.
- **The equivalence margin.** 0.02 nats is about a third of Dans's lead over T8 (0.056). We also report each comparison against a margin of 0.005.
- **Reused runs.** Some tests reuse runs whose results were known when their rules were written (Appendix C). For the main language-model comparison we also report the result on the seeds run after the rules (3–5) alone.

**Pre-registration.** Every test's decision rule, thresholds and seeds were committed to version control before any of its results existed. Four rules were committed 1–5 minutes after their first run started, before any result; Appendix C gives the details and the reused runs. Wins were confirmed on fresh seeds before being reported. Where a rule was later found to be flawed, we say so (Appendix A) and do not reinterpret the outcome.

---

## 5. Results

### 5.1 Language modelling at 400M tokens

**Learning rate.** The arms were tuned on a √2 grid (seed 1234; 1,024 windows; 16 ticks):

| Arm | 1e-3 | 1.4e-3 | 2e-3 | 2.8e-3 | 4e-3 |
|---|---:|---:|---:|---:|---:|
| Dans | 3.660 | 3.597 | **3.569** | 3.585 | 3.657 |
| CTsq | 3.666 | 3.603 | **3.584** | 3.609 | 3.714 |
| CTsqS | – | 3.606 | **3.579** | 3.603 | – |
| T8 | – | 3.655 | **3.618** | 3.636 | 3.674 |
| T20 | 3.649 | 3.589 | **3.562** | 3.582 | 3.718 |

For every arm, 2e-3 is best, and the neighbouring half-steps are 0.016–0.030 nats worse. Every main comparison is therefore at each arm's tuned rate.

**Loss** (1,024 windows, 16 ticks):

| Model | Seeds | Per seed (1234, 2, 3, 4, 5) | Mean [95% CI] | vs Dans |
|---|---:|---|---|---:|
| **Dans (RDT)** | 5 | 3.569, 3.579, 3.580, 3.574, 3.572 | **3.575** [3.569, 3.580] | – |
| CTsq | 5 | 3.584, 3.579, 3.588, 3.576, 3.577 | 3.581 [3.575, 3.587] | +0.006 |
| CTsqS | 5 | 3.579, 3.593, 3.588, 3.581, 3.579 | 3.584 [3.576, 3.591] | +0.009 |
| CTnlm (tuned, lr 2e-3) | 5 | 3.570, 3.574, 3.577, 3.572, 3.572 | 3.573 [3.570, 3.577] | −0.002 |
| 8-layer Transformer (T8, parameter-matched) | 5 | 3.618, 3.638, 3.636, 3.633, 3.626 | 3.630 [3.620, 3.640] | +0.056 |
| 20-layer Transformer (T20, Dans's compute at 4 ticks) | 5 | 3.562, 3.571, 3.584, 3.574, 3.571 | 3.572 [3.563, 3.582] | −0.002 |
| 8-layer Transformer, compute-matched (T8x) | 3 | 3.160, 3.170, 3.171 | 3.167 [3.152, 3.182] | −0.408 |
| CTso (untuned screen) | 2 | 3.571, 3.580 | 3.576 | +0.001 |
| CTsqH (untuned screen) | 2 | 3.584, 3.584 | 3.584 | +0.009 |
| CTfull (untuned screen) | 2 | 3.586, 3.590 | 3.588 | +0.013 |

The screens are compared with the five-seed Dans mean without a test.

**Results.**
- **No variant is better than Dans, and the two tuned synchronization arms are slightly worse** (CTnlm, tuned under the same rules, is level with Dans; below). The pre-registered rules (Welch tests on per-seed losses, Holm over CTsq and CTsqS):
  - CTsq: +0.0062 nats (90% CI +0.0005 to +0.0120; Holm p = 0.039 for "worse");
  - CTsqS: +0.0091 nats (90% CI +0.0027 to +0.0154; Holm p = 0.030);
  - neither comes near the superiority margin (0.02 below Dans).
- **Both differences are worse and, at the same time, equivalent.** Each meets the rule for "worse than Dans", and each 90% interval also lies inside the ±0.02 equivalence margin. The rules did not say which verdict takes precedence when both hold, so we report both: the cost is detectable, and smaller than the margin. No screened variant is ahead of Dans by more than 0.003.
- **Paired by seed** (secondary), the verdicts are sharper. Both CTM arms are worse than Dans on all five seeds: CTsq +0.0062 (90% CI +0.0005 to +0.0120; one-sided p = 0.041), CTsqS +0.0091 (+0.0064 to +0.0118; p = 0.001).
  - Against a 0.005 margin, neither is equivalent to Dans. CTsqS is worse by more than 0.005.
  - On the seeds run after the rules (3–5) alone, paired: CTsq +0.0052 (p = 0.052), CTsqS +0.0072 (p = 0.001).
- **The recurrent models beat the parameter-matched Transformer, per parameter only.**
  - Dans beats T8 by 0.056 nats (95% CI 0.046 to 0.066), CTsq by 0.049 and CTsqS by 0.047. But Dans trains with about 8.4 times T8's compute (67 against 8 layer applications per token at the mean training depth).
  - T8x matches Dans in both parameters and training compute: T8 trained on 8.4 times the tokens (3.36B; 12,812 updates). It reaches 3.167, 0.408 nats better than Dans (95% CI 0.396 to 0.419). By the pre-registered rule, the T8 margin is therefore not a gain per unit of compute.
  - T8x also sees 8.4 times the data, at about 70 tokens per non-embedding parameter against 8. It shows how best to spend a compute budget at this scale, not which architecture is better on fixed data.
  - At Dans's compute at 4 ticks, the 20-layer Transformer (2.5 times the parameters) is 0.0135 nats ahead of Dans at 4 ticks (3.572 against 3.586; 95% CI 0.004 to 0.023). Even at 16 ticks, four times that compute, Dans does not reach it (3.575).
  - **A Transformer with Dans's training FLOPs on the same data** (T67; rules fixed before the runs). T20 matches Dans only at 4 ticks, and T8x sees more data. T67 is a 67-layer Transformer at d704, matching Dans's 67.2 layer applications per token at its mean training depth (2.80 against 2.81 training GFLOPs per token), trained on the same 400M tokens. Its grid picks 1.4e-3 (3.659 at 1e-3, 3.591 at 1.4e-3, 3.606 at 2e-3; seed 1234).
    - Five seeds: 3.591, 3.593, 3.622, 3.607, 3.615; mean 3.606, 0.031 nats worse than Dans (95% CI 0.014 to 0.048). By the pre-registered rule the comparison is inconclusive: Dans is ahead, but its lead is not shown to exceed the 0.02 margin (90% CI 0.018 to 0.044).
    - Paired by seed (secondary), T67 is worse on all five seeds (one-sided p = 0.003); on seeds 3–5 alone by 0.040 (p = 0.003).
    - T67 is also 0.033 nats worse than T20 (95% CI 0.016 to 0.050), at three times T20's compute. With 396M parameters and about one training token per parameter, it is far past the depth that 400M tokens can use.
    - So on fixed data, the RDT's per-parameter lead is also a lead over the most direct FLOP-matched Transformer. It is not a lead over the best Transformer at that data: T20, with a third of the FLOPs, is level with Dans at 16 ticks (−0.002).

**The neuron-level models as a first-class arm** (rules fixed before the runs; `research/results/lm_review2/LM_REVIEW2.md`). CTnlm was the best screened CTM variant, but untuned. On the same √2 grid as the other arms, 2e-3 is best (3.596 at 1.4e-3, 3.570 at 2e-3, 3.587 at 2.8e-3; seed 1234), so the two earlier runs at 2e-3 count as seeds 1234 and 2.
- **CTnlm is equivalent to Dans** by the pre-registered rule: 3.5731 against 3.5747, a difference of −0.0015 (90% CI −0.0061 to +0.0030; 95% CI −0.0073 to +0.0042), inside the ±0.02 margin. It is neither better (far from 0.02 lower) nor worse.
- **Paired by seed** (secondary): −0.0015, lower than Dans on four of five seeds (per seed +0.0010, −0.0050, −0.0021, −0.0012, −0.0004); the one-sided test for "worse" gives p = 0.90. On the seeds run after the rules (3–5) alone: −0.0012.
- So, unlike the synchronization arms, the neuron-level models carry no detectable cost. They are the CTM Transformer's best arm, and its comparison with the RDT's best is a tie at this scale, at 2.8 times Dans's training time (28.6 against 10.2 hours; Table 1).
- **A 16-tick history does not help** (CTnlm16, reported without a test, two seeds): 3.568 and 3.586, against CTnlm's 3.570 and 3.574 on the same seeds (+0.005 in the mean). The pre-registered extension to seeds 3–5 required CTnlm16 to be at least 0.005 lower, so it was not run. CTnlm16 takes about 78 hours a run.
- **On LAMBADA and BLiMP, CTnlm is level with Dans** (§5.1, downstream benchmarks).

**Downstream benchmarks** (rules fixed before scoring; `research/results/lm_benchmarks/LM_BENCHMARKS.md`). LAMBADA (OpenAI test set, 5,153 passages): the last word counts as right only if every one of its tokens is the top-1 prediction. BLiMP (67,000 minimal pairs): a pair counts as right if the grammatical sentence gets the higher log-probability. Recurrent models run at 16 ticks.

| Arm | Seeds | LAMBADA accuracy (%) | LAMBADA NLL | BLiMP accuracy (%) |
|---|---:|---:|---:|---:|
| Dans | 5 | 13.17 | 6.761 | 75.34 |
| CTsq | 5 | 13.45 | 6.772 | 75.50 |
| CTsqS | 5 | 13.13 | 6.751 | 75.35 |
| T8 | 5 | 12.08 | 7.001 | 73.93 |
| T20 | 5 | 12.41 | 6.798 | 75.44 |
| T8x | 3 | 24.08 | 4.851 | 78.60 |
| CTnlm | 5 | 13.10 | 6.768 | 75.45 |
| CTnlm16 | 2 | 13.08 | 6.773 | 75.85 |
| T67 | 5 | 9.53 | 7.106 | 74.83 |

- **The CTM arms do not differ from Dans** on either benchmark. CTsq: +0.29 points on LAMBADA (95% CI −0.32 to +0.89) and +0.16 on BLiMP (−0.91 to +1.24). CTsqS: −0.03 (−0.90 to +0.84) and +0.01 (−1.19 to +1.22). All four Holm p = 1.0. The held-out losses differ by 0.006–0.009 nats, too little to show at five seeds.
- **The language-modelling ordering carries over.** Dans is ahead of T8 (LAMBADA −1.08 points for T8, p = 0.063; BLiMP −1.41, p = 0.017). T20 is level on BLiMP and 0.76 points behind on LAMBADA (p = 0.043). The compute-matched T8x is far ahead (+10.9 and +3.3 points), as its 0.41-nat loss lead predicts.
- **CTnlm is level with Dans** here too (reported under the primary rule's test, unadjusted): LAMBADA −0.07 points (95% CI −1.25 to +1.11), BLiMP +0.11 (−1.16 to +1.39).
- **T67 is far behind on LAMBADA** (−3.63 points, 95% CI −4.49 to −2.77; p < 0.001), and level on BLiMP (−0.51, p = 0.24). Its LAMBADA accuracy (9.5%) is below even T8's (12.1%), although T8's held-out loss is worse (3.630 against 3.606). LAMBADA needs the passage's long-range context, and there T67 does worse than its average loss would suggest.

**A second size** (rules fixed before the runs). We repeated the comparison at d384 (§4): 14.2M non-embedding parameters (0.30×) and 120M tokens, the same tokens per parameter. Every arm had its own learning-rate grid, with no default rate, and five seeds; the same rules apply.

| Model (d384) | Learning rate | Mean [95% CI] | vs Dans |
|---|---:|---|---:|
| **Dans** | 4e-3 | **4.239** [4.199, 4.279] | – |
| CTsq | 2.8e-3 | 4.250 [4.219, 4.281] | +0.011 |
| CTsqS | 4e-3 | 4.238 [4.202, 4.274] | −0.001 |
| T8 | 4e-3 | 4.256 [4.240, 4.273] | +0.018 |
| T8x (Dans's training compute) | 4e-3 | 3.530 [3.521, 3.539] | −0.709 |

- **Seeds matter far more at this size.** The recurrent arms' seed-to-seed standard deviation is 0.025–0.032 nats, against 0.005–0.006 at d704. The effect is shared across recurrent arms of the same seed: seeds 2 and 4 are the worst for Dans, CTsq and CTsqS alike, but not for T8. The seed fixes the data order and the tick sequence, so the small recurrent models are sensitive to their tick sequence.
- **CTM arms against Dans: inconclusive by the pre-registered rules** (CTsq +0.011, CTsqS −0.001; 90% intervals about ±0.035).
  - Exploratory, not pre-registered: paired by seed, CTsqS minus Dans is −0.001 (90% CI −0.013 to +0.012), inside the 0.02 margin. CTsqS shares Dans's rate, and so its tick sequence. CTsq does not share Dans's rate, and pairing does not narrow its interval.
- **Dans does not beat T8 at d384.** It is 0.018 nats ahead (95% CI −0.022 to +0.057), against 0.056 at d704. The advantage is smaller at the smaller size (change −0.038; 95% CI −0.069 to −0.006).
- **The compute-matched Transformer is far ahead:** T8x is 0.709 nats better than Dans (0.408 at d704).
- **Across sizes,** the CTM arms' gaps to Dans do not change detectably (CTsq +0.005, 95% CI −0.032 to +0.041; CTsqS −0.010, 95% CI −0.048 to +0.029).

**The mechanisms are used.** At the final checkpoint, removing a mechanism at evaluation costs:
- synchronization queries: 0.063 and 0.070 nats;
- output synchronization: 0.011;
- neuron-level models: 0.005–0.010.

The neuron-level models were unused at step 500 and came into use late.

**Zero initialization is not what holds the CTM Transformer level with Dans** (rules fixed before the runs). Every CTM addition starts at zero, so training starts in Dans's basin. We warm-started CTsqS instead, giving each addition the ordinary initialization of its kind (projections and sink keys normal(0, init_std), sink gates 0.5); every other parameter, the data order and the tick sequence were unchanged.
- Warm-started CTsqS scores 3.5782, 3.5908 and 3.5859 on seeds 1234, 2 and 3, against 3.5791, 3.5925 and 3.5874 zero-initialized.
- Against CTsqS's five seeds, the difference is +0.0012 (95% CI −0.011 to +0.014): no difference by the pre-registered rule. It stays 0.010 behind Dans.
- **Warm-started CTnlm** (two seeds, reported without a test): 3.5712 against 3.5720 zero-initialized (−0.0009).
- **Warm starts change how much a mechanism is used, not the loss.** The cost of removing each mechanism at evaluation (same 1,024 windows, 16 ticks):

| Model | Mechanism removed | Zero-initialized (2 seeds) | Warm-started (2 seeds) |
|---|---|---:|---:|
| CTnlm | neuron-level models | +0.007, +0.009 | **+0.133, +0.146** |
| CTsqS | synchronization query | +0.069, +0.071 | +0.069, +0.087 |
| CTsqS | attention sink | +0.005, +0.005 | +0.015, +0.023 |

- **So there is a basin effect, but it is in mechanism use, not loss.** Zero-initialized CTnlm barely uses its neuron-level models, while the warm-started model relies on them about 15 times more and the sink about 3–5 times more.
- **Both reach the same loss.** Initialization decides how much the model routes through a mechanism, not how well it predicts.
- **This answers the step-500 observation** above: the neuron-level models came into use late because they started at zero, and using them more does not help.

**Capability breakdown.** We split held-out loss by repeated (copyable) and novel tokens, by retention distance up to 1,023 tokens, and by position (Table F2, Appendix F). Neither tuned CTM arm differs from Dans on any category by the rule.

### 5.2 The CTM's own training mechanisms

**The CTM loss destabilizes the recurrence as merged here.** The loss is, per token, the mean of the cross-entropy at the minimum-loss tick and at the most certain tick. It fails in every form we tried:
- alone at lr 2e-3 or 1e-3;
- with a final-tick term;
- with a normalized coda input.

In each case:
- the recurrent state's RMS grows steadily, to 40–2,000, against 4–7 in healthy runs;
- gradient norms reach 10²–10¹¹ before clipping;
- predictions fall to near the unigram distribution.

The gradient through ticks 2 and later is 30–200 times larger than in a healthy model. Stopping the CTM loss's gradient at each tick's state (CTsqLD) ends the instability, which identifies the per-tick gradient into the recurrence as the cause. It costs 0.27 nats (3.840 against 3.574), and it does not make certainty a usable stopping signal.

The collapse may be specific to our additive, normalized-state recurrence. **Truncated backpropagation does not rescue it** (rules fixed before the runs; `research/results/lm_review2/LM_REVIEW2.md`). We tried the standard stabilizer for deep recurrence, backpropagating through the last k ticks only (as in Huginn), in three 200-update pilots under the same pilot rule: training loss over updates 191–200 within 0.1 of CTsq's (5.394, same seed and tick counts), and no gradient norm above 10 after update 100.

| Pilot | Train loss, updates 191–200 | Max gradient norm after 100 | Passes |
|---|---:|---:|---|
| CTM loss, k = 8 | 7.041 | 16.9 | no |
| CTM loss, k = 4 | 7.296 | 1.5 | no |
| mean of CTM and final-tick loss, k = 8 | 5.929 | 1.5 | no |

Truncation to 4 ticks keeps the gradients bounded, but the model barely learns. The mixed loss with k = 8 is stable and learns, but is 0.54 nats behind CTsq at update 200. No pilot passes, so none was run at 400M tokens. Our conclusions about certainty therefore concern models trained with the final-tick cross-entropy, or with the detached CTM loss: as merged here, we found no way to train with the CTM loss that keeps up with the final-tick loss.

**The CMM attention sink** opens (gates 0.4–0.8) but receives little attention weight in the language model. Removing it costs 0.004–0.006 nats.

**Making the neuron-level models the gate activation** (CTnlmA, as in the CTM) is within 0.003 nats of Dans at 100M tokens, at 2.2× the time.

**Homeostasis and structural plasticity** (Leon, 2026), applied to the thinking layers' gate neurons, sparsify feed-forward activity by about a quarter with no change in loss.

### 5.3 Does thinking longer pay in the language model?

**The loss plateaus by about 8 ticks** (Figure 1a). Five-seed means:

| Ticks | 1 | 2 | 4 | 8 | 16 | 32 | 96 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dans | 3.873 | 3.652 | 3.586 | 3.575 | 3.575 | 3.575 | 3.575 |
| CTsq | 3.925 | 3.668 | 3.593 | 3.582 | 3.581 | 3.581 | 3.581 |
| CTsqS | 3.914 | 3.669 | 3.596 | 3.584 | 3.584 | 3.584 | 3.584 |

- From 8 to 96 ticks, the loss changes by less than 0.0005 for every recurrent model.
- **The state does not reach a fixed point.** Its relative change per tick, ‖s_t − s_{t−1}‖ / ‖s_{t−1}‖, falls to about 0.2% by tick 16 and stays there out to tick 96 (Figure 1b). The output stops changing while the state keeps moving, presumably in directions the coda ignores.
- Three training changes, each aimed at a different cause, leave the plateau in place (Table F1): per-tick modulation of the injected input (FiLM), multi-token prediction, and deeper training ticks (mean 32).

![Figure 1](figures/fig1_fixed_point.png)

*Figure 1. (a) Held-out loss against the number of ticks at evaluation, 400M-token models, 1,024 windows; lines are five-seed means and bands the range over the five seeds. The 8-layer Transformer line is its five-seed mean. (b) The state's mean relative change per tick, from tick 2 (tick 1 starts from the zero state).*

Web-text loss is dominated by tokens that need no extra computation, so this plateau need not hold on reasoning tasks or at larger scale, where Huginn reports gains (Geiping et al., 2025).

**Adaptive compute and calibration.** The exits are real (rules fixed before scoring; `research/results/lm_real_exit/LM_REAL_EXIT.md`). One tick-synchronous pass, up to 32 ticks, tests every position after each tick and freezes any position that meets the exit criterion. Later positions then read only states that were paid for, and a position's compute is its exit tick. A threshold that is never met reproduces the fixed 32-tick pass exactly, and one that is always met reproduces the 1-tick pass. Earlier drafts simulated exits from full passes, in which later tokens still attended to exited positions' later ticks; the real convergence exits need 0.04–0.09 ticks more than that simulation gave (two seeds), and real certainty exits about 0.9 more (27.6 against 26.7).
- **Convergence exit** stops a token once its prediction changes little between ticks (KL from the previous tick below ε). It comes within 0.01 nats of the 16-tick loss at a mean of 3.83 ticks for Dans, 3.97 for CTsq and 3.95 for CTsqS, against 5 ticks for a fixed budget. By the pre-registered rule, neither CTM arm uses ticks more efficiently than Dans (Holm p = 1.0).
- **The CTM's certainty threshold** needs about 27.6 ticks to reach the same loss, in every model. At a mean of 4 ticks it is 0.24–0.28 nats worse than simply running 4 ticks (rule: usable within 0.02). On language modelling, certainty is not a usable stopping signal, for the CTM Transformer or for Dans.
- **Calibration:** token-level expected calibration error (Guo et al., 2017) is 0.004–0.007 at 16 ticks for every model, including T8. It does not distinguish the models.
- **Selective prediction** (rules fixed before scoring): how well a token's confidence separates right from wrong top-1 predictions, measured as AUROC (five seeds; T8x three).
  - Max-probability AUROC is 0.8179 for Dans, 0.8179 for CTsq and 0.8176 for CTsqS. By the pre-registered rules, neither CTM arm differs from Dans (Holm p ≥ 0.2), and neither comes near the 0.005 margin.
  - The CTM's certainty (1 − normalized entropy) is a worse confidence signal than the maximum probability for every model: 0.798 against 0.818.
  - AUROC tracks model quality instead: T8 0.8162, T20 0.8182, T8x 0.8244 (T8 and T8x differ from Dans, two-sided p < 0.001).

**Per-token tick budgets** (real budgets, which freeze a position's state after its last tick). We gave harder tokens more ticks, with difficulty measured label-free as the entropy of a 2-tick prediction. Doubling or quadrupling every token's budget changes the loss by less than 0.001 in both models. A first design leaked labels through the budget (Appendix A).

### 5.4 Thinking longer on algorithmic tasks

**The CMM-style task grid from scratch** (Table 2; 5,000 updates, 3 seeds; full results in Table E1, Appendix E).
- Dans extrapolates copy and sort to longer inputs better than both Transformers (copy OOD 10.4% against 4.5% for T8). T20 is no better than T8, so the gain comes from the recurrence.
- No CTM variant beats Dans on any OOD split.
- No model learns associative recall in this budget, which is far smaller than the CMM's (about 200,000 updates on an easier task).

**A serial parity solution.** Of 72 recurrent runs in the grid, one CTsqS run solved parity serially: the ticks it needs grow with the input length, and it extrapolates beyond the trained length at more ticks (Appendix E, Figure E1). It needs the synchronization queries. But it appears in 1 of 40 runs with synchronization queries and 0 of 30 without (p = 0.57), and no training change we tried made it common, so it is not evidence for synchronization.

**Input-scaled ticks make extrapolation common, with or without the CTM.** As Fan et al. (2025) found for looped Transformers, extrapolation becomes common when training ticks grow with the input (⌈0.75 L⌉ + U{0..8}). Extrapolating seeds:

| Setting | CTsq | Dans |
|---|---:|---:|
| Parity, length-scaled ticks | 2 / 10 | 4 / 10 |
| With a curriculum | 4 / 10 | 2 / 10 |
| Parity inside text, per-token budgets | 4 / 10 | 2 / 10 |

- Across the three settings, CTsq has 10 of 30 extrapolating runs and Dans 8 of 30.
- Every seed that fits the trained lengths extrapolates, some to four times the trained length.
- Each CTM variant extrapolates on 0–4 of 10 seeds. None reaches the pre-registered win margin over Dans.

**Reasoning tasks inside text** (d704, 100M tokens of continued pretraining with problems written into FineWeb-Edu text: reversed addition, variable tracking, parity, nested expressions).
- Only addition is learned, in-distribution, at 58–99%.
- Ticks pay on no task, including with input-scaled budgets.
- CTsq learned addition in 9 of 10 continued-training runs and Dans in 6 of 10. All runs continue from two base checkpoints per model, so the effective sample size is about two, and the failures trace to one Dans checkpoint. We draw no conclusion from this difference.

### 5.5 Synchronization and key-value binding

**The task.** The context holds N key-value pairs (64 keys, 16 values), followed by 4 queries. Models train on N 2–16 under a curriculum (Table 2; 10,000 updates) and are tested on N 17–32. The curriculum was chosen because it lets T8 learn the binding (90% within 3,000–4,000 updates); the uncurriculated task, even at 40,000 updates, leaves T8 at 31–40%.

**Runs are all-or-nothing.** Each run either binds keys to values, reaching about 100% in distribution and 73–92% on N 17–32, or stays at about 31%. The primary measure is the number of runs that bind (query accuracy at least 90% in distribution).

**The finding, on confirmatory seeds only.** CTsqS emerged from an exploratory phase (seeds 0–4). On fresh seeds:
- seeds 5–14: CTsqS 7/10, Dans 1/10;
- seeds 15–24, a pre-registered replication: 8/10 against 1/10 (p = 0.003);
- together, 15/20 against 2/20 (p = 3 × 10⁻⁵).

Both models are at their tuned learning rates. CTsqS was tuned in the same grid (3e-4, 1e-3, 2e-3) as Dans and CTsq, and 1e-3 is best for both.

**Synchronization queries without the sink.** Plain CTsq at the same rate (1e-3) bound in 6 of 10 runs on seeds 5–14, against Dans's 1 of 10. Its tuning rule picked 2e-3 by a tie-break, where it bound in only 2 of 10 (Appendix A). Rerun fresh at 1e-3 on all of seeds 5–24 (below), it binds in 10 of 20.

**Controls** (pre-registered; seeds 5–24, paired with the runs above; Holm-adjusted one-sided Fisher tests; Figure 2a):

| Cell | What it tests | Bound | Test | p (Holm) | Log-rank p |
|---|---|---:|---|---:|---:|
| CTsqS | synchronization query + sink | 15/20 | – | – | – |
| DansS | the sink alone | 1/20 | CTsqS > DansS | < 0.001 | < 0.001 |
| CTsq1S | the same query pathway carrying a first-order running mean (same parameters) | 3/20 | CTsqS > CTsq1S | < 0.001 | < 0.001 |
| DansT4 | Dans with a smaller tick sampler (mean 4, at most 16; evaluated at 4) | 5/20 | DansT4 > Dans | 0.20 | 0.20 |
| Dans | – | 2/20 | – | – | – |
| T8 | – | 19/20 | – | – | – |
| CTsq | the synchronization query without the sink | 10/20 | CTsq > Dans (F1) | 0.021 | 0.005 |
| CTsq0S | no accumulation over ticks: the previous tick's pair products alone | 11/20 | CTsqS > CTsq0S (A1) | 0.32 | 0.11 |
| CTsqMS | a learned nonlinear feature in place of the products, accumulated | 1/20 | CTsqS > CTsqMS (A2) | < 0.001 | < 0.001 |
| CTsqM0S | the same, not accumulated (an instantaneous query MLP) | 1/20 | CTsqS > CTsqM0S (A3) | < 0.001 | < 0.001 |
| DansF | Dans with per-tick FiLM (a per-tick step embedding) | 4/20 | DansF > Dans (R1) | 0.33 | 0.37 |
| DansT2 | Dans at a fixed 2 ticks (evaluated at 2) | 14/20 | DansT2 > Dans (R2) | < 0.001 | < 0.001 |

The second-review cells (from CTsq down) are one pre-registered family, Holm-adjusted over its six tests. The gain is attributed to temporal second-order synchronization only if A1, A2 and A3 all hold. If A1 fails, it belongs to the pair products, not their accumulation. A simple RDT fix closes the gap if R1 or R2 holds and CTsqS does not bind more reliably than that cell.

- **The gain is not the sink.**
- **It is not an extra query pathway, or tick history as such.** It requires the second-order (pairwise-product) statistic.
- **It is not a handicapped baseline.** A sampler better suited to width 128 does not rescue Dans.
- Synchronization passes these three tests.
- **It is not accumulation over ticks** (A1 fails). The previous tick's pair products alone bind in 11 of 20, against 15 of 20 with accumulation (one-sided p = 0.16). By the rule fixed before the runs, the gain is attributed to pairwise products of the state, not to their accumulation over ticks.
- **It is the products, not any learned nonlinearity** (A2, A3 hold). A learned feature silu(W z) of the same width binds in 1 of 20, with or without accumulation.
- **The sink is not needed** (F1 holds). The synchronization query alone binds in 10 of 20 against Dans's 2 of 20; with the sink, 15 of 20 (CTsqS against CTsq, two-sided p = 0.19).
- **A simple RDT fix closes the gap** (R2 holds; CTsqS against DansT2, p = 0.5). Dans trained and evaluated at a fixed 2 ticks binds in 14 of 20. A per-tick step embedding does not (DansF, 4 of 20). The weakness CTsqS repairs is specific to Dans trained with many ticks at this width; DansT4 (mean 4 ticks, up to 16) binds in only 5 of 20, so it appears quickly as training ticks grow.
- The plain Transformer still binds more often than CTsqS (19/20 against 15/20; two-sided p = 0.18).

**The official CTM on the same task** (rules fixed before its runs).
- **Setup:**
  - the CTM from its authors' code (commit 4a6c9c3), sized to our models: 1.5–2.0M parameters, 32 ticks, d_model 512, 32 output and 32 action synchronization neurons, memory length 10, and deep neuron-level models;
  - it reads the whole input (answers removed) through its attention, predicts every answer at each tick as in its parity task, trains with its own loss, and is scored at its most certain tick;
  - same examples, curriculum, budget and evaluation draws as our models; a learning-rate grid (1e-4, 3e-4, 1e-3) on seeds 0–4, then the confirmatory seeds 5–24.
- **It binds in 0 of 15 tuning runs and 0 of 20 confirmatory runs.** Its in-distribution query accuracy is 26% (OOD 14%), against CTsqS 15/20 (two-sided Fisher p < 0.001) and Dans 2/20 (p = 0.49).
- **Its readout differs from ours.** It reads the whole input and predicts every answer in parallel at each tick, while our models predict the next token under teacher forcing. Its result is therefore at our budget and with its own readout, not a matched comparison. It learns none of copy, sort or parity at our budgets either (Appendix H), although its code reproduces its published parity result with 200,000 updates. The merge loses no ability the CTM shows at our budgets; how the two compare with long training is not tested.

**Time to bind** (Figure 3). Runs bind at 3,000–5,000 updates or not at all (one Dans run bound at 9,000), so the fixed budget does not turn slow binders into failures. Log-rank tests on confirmatory seeds: CTsqS against Dans, p = 0.004 (seeds 5–14) and p = 0.001 (seeds 15–24).

**What is gained is learning, not capacity.** Bound runs generalize to N 17–32 about equally whatever the model: mean OOD of bound runs is 79–88% per cell and phase. More ticks do nothing (64 against 16 ticks: within ±0.04 points).

**How synchronization helps** (rules fixed before the runs). Synchronization accumulates over ticks within one position, so it cannot store key-value pairs across tokens; binding has to happen through attention. We retrained CTsqS and Dans on seeds 5–24 with weight snapshots. Every retrained run reproduced its original outcome (20 of 20 seeds for each model). At each query we measure the attention on the matching value minus the mean attention on the other values (the retrieval score: the best head over ticks and layers).
- **Binding is the formation of a retrieval head.** In bound runs of every cell, one head at the query puts most of its attention on the matching value (mean score 0.46–0.92 per cell at the final weights); in unbound runs no head does (0.01–0.03). The all-or-nothing outcomes have an all-or-nothing mechanism.
- **The bound solution does not need synchronization (P1).** Removing the synchronization query at evaluation moves bound CTsqS runs from 100.0% to 99.2%. The query supplies about 40% of the matching value's logit advantage at the retrieval head, but the ordinary query alone suffices. Synchronization helps the model find the solution and is not part of it, which fits bound runs generalizing equally whatever the model.
- **A small early difference (P2).** At update 1,000, while every run is still at chance, CTsqS's retrieval score is higher than Dans's (0.015 against 0.009; one-sided Mann–Whitney p = 0.004). Removing the synchronization query at evaluation narrows it (0.014 to 0.011). The pre-registered rule holds, but the difference is small, and it does not pick out the CTsqS runs that will bind (AUROC 0.32). It is a general tilt of CTsqS's attention towards the matching value, not an early sign of a particular run's success. Bound and unbound CTsqS runs separate from update 1,250, when the retrieval head starts to grow.
- **The early tilt is not the cause of binding** (snapshots of every control cell; `research/results/recall_probes/PROBES.md`). It does not come from the sink: CTsqS's update-1,000 score is above DansS's (0.015 against 0.010, p = 0.002, the pre-registered rule). But it appears in every cell with an extra query pathway, including cells that almost never bind: the first-order query (0.018; binds 3/20), the learned features (0.020 each; 1/20) and the instantaneous products (0.019; 11/20). Dans at 2 ticks shows the largest tilt (0.028; 14/20), and DansF none (0.012; 4/20). So the tilt marks an extra or shorter route to the attention queries, not a sign that binding will follow. What separates the products from the learned feature lies later, in whether a retrieval head forms. The retrained DansS and CTsq1S runs reproduced their phase-7 outcomes in 20 of 20 seeds.

![Figure 2](figures/fig3_binding.png)

*Figure 2. Share of runs that learn key-value binding (query accuracy at least 90% on N 2–16), confirmatory seeds only, with Wilson 95% intervals. (a) Width 128, seeds 5–24: CTsqS, Dans and T8 from the confirmation and replication phases, the controls from their pre-registered phases (7 and 8). (b) Width 256, test seeds 5–14, each model at its tuned rate.*

![Figure 3](figures/fig5_time_to_bind.png)

*Figure 3. Share of runs bound by each update (checked every 1,000 updates), width 128, seeds 5–24.*

**Where the benefit ends.**
- **Width 256** (6.3–6.5M parameters; tuned; fresh seeds 5–14): CTsqS 9/10, Dans 6/10 (p = 0.15), so the rule does not hold. Dans binds 11 of 15 runs at this width over tuning and test seeds, against 2 of 20 at width 128.
- **Pretrained language models** (d704; 100M tokens of continued pretraining with recall problems in text, from the 400M-token checkpoints):
  - both Dans and CTsqS reach 100% in distribution and 97–100% on N 17–32;
  - snapshots every 25 updates show recall emerging after 50–75 updates in both (Figure 4).
  - Both measures are at ceiling, and the replicates share two base checkpoints per model, so this shows only that pretraining supplies the binding. It does not test for a difference.
- **A harder version in text** (rules fixed before the runs):
  - **The task:** up to 48 assignments in training and up to 96 out of distribution, over keys that are reassigned, so the query asks for a key's latest value and its earlier values are wrong answers in context.
  - **The replication:** each arm continues from its five independently pretrained 400M-token models, so its five runs share no base checkpoint.
  - **No arm is at ceiling** (OOD 87–96%), so the comparison is informative.
  - **CTsqS and Dans are level:** in distribution 100.0% against 99.8%; out of distribution 91.8% against 91.2% (difference +0.5 points, 95% CI −4.0 to +5.1). Neither beats the other by the pre-registered 5 points.
  - **T8** scores 100.0% and 93.6%, not detectably different from either.
  - **Overwriting is solved by every model:** fewer than 1% of answers are a key's earlier value. Errors come from length (accuracy falls at the longest problems), and more ticks do not help (CTsqS seed 1234: 93.6% at 4 ticks, 93.9% at 64).
- **Two-hop recall** (A→B, B→value): T8, Dans and CTsqS all stay at about 33% through 40,000 (T8) and 20,000 (recurrent) updates. Ticks do not help.

![Figure 4](figures/fig4_recall_emergence.png)

*Figure 4. Recall accuracy on N 2–16 during continued pretraining of the 400M-token d704 models, scored every 25 updates (6.6M tokens), shown for the first 200 updates. Both models cross 80% after 50–75 updates, and every run stays at 99–100% from update 125 to the end of training (update 381).*

## 6. Discussion

**What transfers.** The CTM's mechanisms can be merged into a Transformer exactly and cheaply, and the model relies on them. As merged, at 50M parameters and 400M tokens, they cost a tuned RDT 0.006–0.009 nats on language modelling, an amount inside our equivalence margin. They also leave unchanged the CTM properties we tested: certainty-based adaptive compute, calibration, selective prediction, and tick-scaling generalization. They do not help lifelong learning on interfering tasks either (Appendix G).

**Recurrence and compute.** At this scale the RDT's advantage over the Transformer is in parameters, not compute. Spent on more tokens, Dans's training compute makes the same 8-layer Transformer 0.41 nats better. Spent on depth, its 4-tick compute buys a 20-layer Transformer that beats Dans at 4 ticks and that Dans does not overtake at any tick count we tried, with 2.5 times the parameters. The usual argument for recurrence is test-time scaling at fixed parameters (Geiping et al., 2025). On web text at our scale that does not pay beyond 8 ticks, so neither argument favours recurrence here.

**Thinking longer.** On web text the output stops improving by about 8 ticks, although the state keeps moving. On controlled serial tasks, thinking longer pays when training ticks scale with the problem, for the RDT as much as for the CTM Transformer. This is the known behaviour of looped networks (Schwarzschild et al., 2021; Fan et al., 2025).

**What the binding result is.** Our one robust advantage is in learning key-value binding at small width, and the controls locate it precisely. It is not the sink, not an extra query pathway, not any learned nonlinearity, and not accumulation over ticks: a bilinear feature of the previous tick's state, in the attention query, is enough. It is also not a capability Dans lacks: trained at 2 ticks, Dans binds as reliably as CTsqS, while a mean-4 sampler does not rescue it. So the many-tick training that gives Dans its per-parameter language-modelling lead also makes binding hard to find at width 128, and a pair-product query works around that. The advantage is about finding the solution, not its quality. It shrinks with width and is absent once pretraining has formed in-context recall. A plain Transformer at the same width binds at least as reliably. Probes show the products act during learning: bound models form the same kind of retrieval head with or without them, and no longer need them once bound.

**Limitations.**
- **Scale and regime:** our language models are 14M and 47M non-embedding parameters at about 8 tokens per parameter, 2.5 times below the compute-optimal ratio. Over that range the CTM arms' gap to Dans does not change detectably, while Dans's per-parameter lead over the Transformer grows with size (0.018 to 0.056). We did not repeat the comparison at 1–2B tokens, which would take our two GPUs several weeks. The CTM's benefits, and recurrence's, may appear only with more data or more parameters.
- **Data-constrained training:** recurrence is also motivated where data, not compute, is scarce (several epochs over fixed data). We did not test that regime. T67 (same tokens, Dans's FLOPs) is the closest comparison we make.
- **Baselines:** we compare with Transformers and one tuned RDT. We did not compare with linear-attention or state-space layers (the closest relatives of a second-order running statistic) or with Universal Transformers with learned halting.
- **The reference CTM.** At our budgets, and with its own parallel readout rather than teacher forcing, the official CTM learns none of our tasks, although the same code reproduces its published parity result with its own 200,000-update budget. How the two compare under long training is not tested. Our conclusions concern the mechanisms as merged: a pre-norm residual state, additive injection, 4-tick neuron histories of width 4, and AdamW.
- **Initialization:** zero initialization keeps the models from relying on the mechanisms (warm-started CTnlm depends on its neuron-level models about 15 times more), but warm-starting changes the loss by at most 0.001 nats.
- **Seeds:** five for the main language-model arms, three for T8x and two for the untuned screens, whose comparisons are untested.
- **Training setup:** we used AdamW throughout, while Leon (2026) reports SGD for the biological mechanisms.
- **Reproducibility:** compiled kernels make runs reproducible only to about 1e-4 in loss.

---

## 7. Conclusion

A Transformer can take on the Continuous Thought Machine's mechanisms in its own layers, exactly and at little extra cost, and it uses them. As merged here, at 50M parameters and 400M tokens, they do not improve on a well-tuned recurrent-depth Transformer at language modelling; they cost it 0.006–0.009 nats. That RDT's own advantage over a Transformer is per parameter: given the same compute, a Transformer trained on more tokens is far better. The behaviours we tested either belong to recurrence trained with enough ticks (solving harder inputs by thinking longer) or did not appear (certainty-based adaptive compute, better calibration). The clearest positive result is narrow: a bilinear feature of the state in the attention query helps a small recurrent model trained with many ticks learn key-value binding. Accumulating it over ticks adds nothing detectable, training the same RDT at 2 ticks does as well, and the effect fades with width and pretraining.

---

## Appendix A. Corrections and deviations

- **Mixed-loss comparison (CTsqL pilots).** A pilot rule compared logged losses that included CTM loss terms against a final-tick-only loss. We report the like-for-like final-tick comparison alongside the rule's outcome.
- **Relative efficiency (exit calibration).** A rule measured tick efficiency relative to each model's own 16-tick loss. CTsqLD passed it only because its loss was 0.27 nats worse. We do not report this as an advantage.
- **Label leak (per-token budgets).** Budgets ranked by each token's own cross-entropy leaked the target, and CTsq learned to exploit it:
  - with label-ranked budgets it scored 4.090, 0.67 nats below its sampler arm;
  - with label-free budgets it scored 8.8, close to the unigram level, which shows it had come to depend on the leak;
  - the likely channel is the synchronization normalization's per-position tick count, which Dans lacks; this channel is not verified;
  - the label-free rerun is the reported result.
- **Learning-rate tie-break (recall).** CTsq's selected rate (2e-3) won a 5-seed tie-break on OOD accuracy and proved worse on fresh seeds. We report the rule's outcome as negative.
- **Interruptions.** Two power cuts and a machine restart stopped runs in progress. They resumed from their checkpoints; one run whose checkpoint had been left empty by the restart was rerun from update 0 with the same seed. Checkpoint saves were then made durable (forced to disk before and after the rename); training was not changed.
- **Crashes.** One run crashed twice when concurrent workers corrupted a shared autotune cache; it was rerun with a private cache. Runs lost to crashes or restarts were rerun with the same seeds.
- **The earlier CTM head.** Our earlier language model attached a CTM head per position to a Transformer backbone. Its ticks contributed nothing (see §1). It is unpublished, and it motivated the merge.

## Appendix B. Every pre-registered test, by family

| Family | Test | Outcome |
|---|---|---|
| LM | Language modelling, 400M tokens (CTfull, CTsq, CTso, CTnlm, CTsqS, CTsqH) | No variant beats Dans; all beat T8 per parameter |
| LM | Learning rate, √2 grid (Dans, CTsq, CTsqS, T8, T20) | 2e-3 best for every arm |
| LM | Five seeds, TOST (CTsq, CTsqS against Dans) | Worse than Dans (+0.006, +0.009; Holm p 0.039, 0.030) and inside the 0.02 equivalence margin |
| LM | Dans against T8 and compute-matched T8x | Beats T8 by 0.056; does not beat T8x (T8x 0.41 better) |
| LM | Dans at 4 ticks against T20 (reported) | T20 0.0135 better |
| LM | Warm-started CTsqS (three seeds) | No difference from zero-initialized CTsqS (+0.0012, 95% CI −0.011 to +0.014) |
| LM | Second size, d384 (lr grid, five seeds, same rules) | CTsq, CTsqS inconclusive against Dans (CTsqS −0.001; paired, exploratory: inside the margin); Dans does not beat T8 (lead 0.018, smaller than at d704) or T8x |
| LM | CTM loss (four forms) | Collapse, or stable at +0.27 nats |
| LM | Adaptive compute, calibration | No advantage over Dans |
| LM | Selective prediction (AUROC; max probability, CTM certainty) | No difference from Dans; certainty worse than max probability for every model |
| LM | Per-token budgets (label-free) | Ticks do not pay |
| LM | Tick contribution (FiLM, MTP, deeper ticks) | All fail; plateau unchanged |
| Algorithmic | CMM-style tasks from scratch | No CTM win; recurrence beats Transformers on copy and sort OOD |
| Algorithmic | Parity tick-scaling (sampler, more ticks, curriculum, four training changes, Leon mechanisms, NLM sizes) | Serial solution once in 40 sync-query runs; common with length-scaled ticks, for Dans and CTM alike |
| Algorithmic | Reasoning in text, d704 (three experiments) | Only addition learned; no CTM win |
| Recall | Comparison, confirmation, learning-rate check, replication | CTsqS binds more reliably than Dans (15/20 vs 2/20, confirmatory); plain CTsq not robust to tuning |
| Recall | Controls: sink, first-order query, tick sampler | Not the sink, the first-order pathway or a mean-4 sampler |
| Recall | Width 256 | Does not hold (9/10 vs 6/10) |
| Recall | Probes: sync-query use (P1), retrieval precursor (P2) | Bound solution does not need the sync query; small early attention tilt (p = 0.004) that does not predict which runs bind |
| Recall | Probes of every control cell (second review) | Tilt not from the sink (p = 0.002), but present in every extra-query cell, binding or not: not a cause |
| Recall | In text, and its emergence, d704 | Both at ceiling |
| Recall | Harder in text (reassigned keys, up to 96 assignments; five base models per arm) | No difference (CTsqS − Dans OOD +0.5 points, 95% CI −4.0 to +5.1); T8 level |
| Recall | Two-hop | Not learnable by any model |
| Recall | Reference CTM, recall (lr grid, seeds 5–24) | 0/15 and 0/20 bound; CTsqS binds more reliably |
| Algorithmic | Reference CTM, copy, sort, parity | None learned at 5,000 updates |
| Algorithmic | Reference CTM, published parity result (official script, 200,000 updates) | Reproduced: 2 of 3 seeds at 100% (third 92.6%) |
| Lifelong | Without and with replay | No CTM win |
| LM | CTnlm: lr grid and five seeds; CTnlm16 (second review) | CTnlm equivalent to Dans (−0.0015, 90% CI −0.006 to +0.003; lower on 4/5 seeds); CTnlm16 no better (+0.005, two seeds) |
| LM | T67, Dans's training FLOPs on the same tokens (second review) | Inconclusive by rule: T67 0.031 worse (90% CI 0.018 to 0.044), worse on 5/5 seeds; also 0.033 worse than T20 |
| LM | CTM loss with truncated backpropagation: pilots, then two seeds (second review) | No pilot passes (k = 8: gradient norm 16.9; k = 4: loss 7.30; mixed loss k = 8: stable but 0.54 behind CTsq); no full runs |
| LM | LAMBADA and BLiMP (second review) | CTsq, CTsqS do not differ from Dans (all Holm p = 1.0); Dans ahead of T8; T8x far ahead |
| LM | Real early exit (second review) | Convergence exit: 3.8–4.0 ticks for every arm, CTM arms not more efficient (Holm p = 1.0); certainty not usable (+0.24 to +0.28 nats at 4 ticks) |
| Recall | Phase 8: CTsq without sink; no accumulation; learned query feature; DansF, DansT2 (second review) | Gain belongs to pairwise products, not accumulation over ticks (CTsq0S 11/20 vs CTsqS 15/20); learned features 1/20; sink not needed (CTsq 10/20); Dans at 2 ticks closes the gap (14/20) |

## Appendix C. Pre-registration

Each test's rules (decision rule, thresholds, seeds) were written into its script's documentation and committed to version control before its results existed. A script recomputes, from git and the run records, the commit time of each test's rules and the start of its first run; the full table, one row per test, is in the supplementary material, with an anonymized copy of the repository.

**Four tests' rules were committed after their first run started**, all by 1–5 minutes, and all before any result existed:
- LM ablations (CTsq, CTnlm, CTso): rules 5 minutes after launch; first result 15 hours later.
- CTM loss fixes (pilots): rules 5 minutes after launch, about 4 of 200 updates in; the rule judges updates 191–200.
- CMM-style task grid: rules 1 minute after launch; first result 9 minutes after the rules.
- Parity, base cells: rules 2 minutes after launch; first result 93 minutes later.

**Runs reused under later rules.** Some tests reuse earlier runs whose results were known when their rules were written:
- **The language-model revision** reuses 16 runs: the earlier learning-rate grid (1e-3, 2e-3, 4e-3 for Dans and CTsq; 2e-3 and 4e-3 for T8; 1e-3, 2e-3 and 4e-3 for T20) and seeds 1234 and 2 of Dans, CTsq, CTsqS and T8 at 2e-3. Its default, keeping 2e-3 unless another rate is lower by at least 0.005, was set knowing that 2e-3 was best in the earlier grid. The new grid points, seeds 3–5, T20's seeds 2–5 and T8x are fresh; §5.1 reports the comparison on seeds 3–5 alone.
- **The CTnlm study** (second review) reuses CTnlm's two runs at 2e-3; its rate rule has no default.
- **The recall controls** (phases 7 and 8) are compared with the CTsqS, Dans and T8 runs of phases 3 and 5 on the same seeds, whose outcomes were known; the control cells are fresh. The probes retrain those seeds and reproduce every outcome.

## Appendix D. The RDT recipe study

Every recipe ran at 400M tokens with its one-tick twin. A recipe was adopted if its randomized-depth loss (evaluated at 16 ticks) was below the earlier RDT's 3.783 and at least 0.04 below its own one-tick twin.

*Table D1. Recipes tried for the reference RDT (held-out loss; one seed unless stated).*

| Recipe | Changes | Randomized depth | One tick | Adopted |
|---|---|---:|---:|---|
| Earlier RDT | sandwich norm in every block, unit-scale embeddings, concatenation adapter | 3.783 | 3.828 | – |
| B | pre-norm prelude and coda, sandwich norm in the core, zero state | collapsed | collapsed | no (design error) |
| C | pre-norm; RMSNorm on the injected input and the core exit; random state (Huginn) | 4.078 | 4.464 | no |
| E | C with a zero state | – | 5.353 | no |
| D | pre-norm, zero state, concatenation adapter, shared coda norm | – | 4.123 | no |
| Dan | additive injection, no coda norm (one tick = T8) | 3.617 | 3.618 | no |
| **Dans** | Dan + RMSNorm on the recurrent state | **3.569** | 3.618 | **yes** |
| DansC | Dans + state carry | 3.567 | – | no (not 0.02 better) |
| DansN | Dans + neuron-level models | 3.574 | – | no |

At 100M tokens, the shared coda norm cost about 0.59 nats and the concatenation adapter about 0.27 at one tick, roughly additively: every norm on the main path between the embeddings and the output hurt at this scale. Huginn's sandwich norm was introduced for stability at 3.5B parameters; Huginn also truncates backpropagation to the last 8 iterations. We train through every tick (§3.1); §5.2 tests truncation with the CTM loss.

## Appendix E. Algorithmic tasks

*Table E1. The CMM-style task grid trained from scratch: sequence accuracy (%), mean of 3 seeds, 5,000 updates (16 ticks for recurrent models).*

| Task, split | T8 | T20 | Dans | CTsq | CTnlm | CTso | CTfull | CTsqS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Copy, ID | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Copy, OOD | 4.5 | 0.8 | 10.4 | 10.4 | 11.0 | 11.8 | 9.6 | 9.0 |
| Recall, ID | 2.3 | 2.2 | 2.5 | 2.3 | 2.1 | 2.5 | 2.5 | 2.3 |
| Recall, OOD | 0.1 | 0.2 | 0.1 | 0.1 | 0.0 | 0.0 | 0.1 | 0.0 |
| Sort, ID | 99.3 | 97.6 | 99.5 | 99.8 | 99.3 | 99.5 | 99.6 | 99.6 |
| Sort, OOD | 2.2 | 4.1 | 8.7 | 9.1 | 7.9 | 9.0 | 9.5 | 8.7 |
| Parity, ID | 85.0 | 99.7 | 74.5 | 79.7 | 85.2 | 65.4 | 68.6 | 89.1 |
| Parity, OOD | 51.1 | 60.3 | 49.9 | 46.7 | 52.5 | 47.4 | 51.5 | 49.9 |

Recall is scored here per sequence (every query right), so its numbers are far below the per-query accuracy of §5.5. By the pre-registered rules, Dans beats T8 on copy and sort OOD; T8, CTsq and CTsqS beat Dans on parity ID; Dans beats CTfull on parity ID. More ticks (32, 64) change OOD accuracy by under 0.3 points for every model, except the one serial CTsqS parity run (parity OOD 49.9, 61.5, 64.5 at 16, 32, 64 ticks).

**The serial parity solution.** Of 72 recurrent runs in the grid, exactly one gained accuracy with more ticks, a CTsqS run. We reproduced it and analysed it.
- **The ticks it needs grow with the input** (Figure E1): the first tick reaching 90% accuracy is 2, 6, 12, 17, 22, 28, 35, 42, 49 and 55 ticks for 10–100 bits.
  - A linear fit with an intercept gives 0.60 ticks per bit.
  - A quadratic term is significant (F = 42.1, p = 0.0003): the ticks needed per bit rise from about 0.46 at 10 bits to about 0.74 at 100.
- **It reaches 2.5 times the trained length.** It passes 90% at every length up to 100 bits (trained up to 40). At 110 and 120 bits it peaks at 87% and 83% (by tick 79 and 109) and never reaches 90% within 128 ticks. An earlier draft extrapolated its reach to about 110 bits from the fitted curve; the measurement replaces that.
- **It depends on the synchronization queries:** ablating them drops it to chance, while ablating the sink changes nothing.
- **It is rare:** under the usual tick sampler it appears in 1 of 40 runs with synchronization queries and 0 of 30 without (p = 0.57). It is therefore not evidence for synchronization.
  - More training ticks do not make it more common.
  - A length curriculum makes training fit reliably, but produces fixed-reach solutions, which Dans finds as often.
  - Three further training changes do not produce it either (0 of 10 runs each, for CTsq and for Dans): the progressive loss of Bansal et al. (2022), a monotone loss across ticks, and width 256.

![Figure E1](figures/fig2_serial_parity.png)

*Figure E1. The extrapolating CTsqS parity run (seed 1): the first tick at which accuracy on inputs of a given length reaches 90%, inside and beyond the trained range (shaded), with least-squares linear (with intercept) and quadratic fits. At 110 bits and beyond it never reaches 90%. The evidence is behavioural; we have not probed whether the running parity is decodable at a matching tick.*

## Appendix F. Language-model tables

*Table F1. Can ticks beyond 8 contribute? Three training changes, 100M-token screen, held-out loss by evaluation ticks (one seed).*

| Arm | 1 | 4 | 8 | 16 | 96 | Reference at 16 | Passes |
|---|---:|---:|---:|---:|---:|---:|---|
| Dans + FiLM per tick | 4.777 | 4.745 | 4.744 | 4.744 | 4.744 | 4.747 | no |
| CTsq + FiLM per tick | 4.821 | 4.742 | 4.741 | 4.741 | 4.741 | 4.731 | no |
| Dans + multi-token prediction | 4.842 | 4.817 | 4.817 | 4.817 | 4.817 | 4.747 | no |
| CTsq + multi-token prediction | 4.871 | 4.811 | 4.811 | 4.811 | 4.811 | 4.731 | no |
| Dans, mean 32 training ticks | 4.815 | 4.787 | 4.786 | 4.786 | 4.786 | 4.747 | no |
| CTsq, mean 32 training ticks | 4.826 | 4.762 | 4.761 | 4.761 | 4.761 | 4.731 | no |

A change passes if ticks beyond 8 lower its loss and it is not worse than its reference. In every arm the loss is flat from 8 ticks.

*Table F2. Held-out loss by token category (two-seed means at 2e-3; T20 one seed).*

| Category | T8 | T20 | Dans | CTsq | CTsqS | CTnlm | CTso | CTfull |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All tokens | 3.630 | 3.562 | 3.575 | 3.583 | 3.587 | 3.572 | 3.577 | 3.590 |
| Repeated (copyable) | 1.441 | 1.395 | 1.414 | 1.414 | 1.416 | 1.409 | 1.417 | 1.426 |
| Novel | 5.139 | 5.061 | 5.076 | 5.083 | 5.093 | 5.071 | 5.076 | 5.089 |
| Distance 1–32 | 1.065 | 1.032 | 1.043 | 1.041 | 1.038 | 1.040 | 1.043 | 1.045 |
| Distance 129–512 | 1.782 | 1.727 | 1.754 | 1.754 | 1.764 | 1.746 | 1.758 | 1.770 |
| Distance 513–1023 | 2.386 | 2.302 | 2.342 | 2.348 | 2.349 | 2.335 | 2.343 | 2.368 |
| Position 0–63 | 4.042 | 3.987 | 3.996 | 4.010 | 4.007 | 3.999 | 4.005 | 4.008 |
| Position 512–1023 | 3.582 | 3.514 | 3.526 | 3.534 | 3.538 | 3.523 | 3.529 | 3.542 |

"Repeated" tokens occurred earlier in the window; distance is to the previous occurrence. By the pre-registered rule, neither CTsq nor CTsqS differs from Dans in any category; T8 is worse in every category.

## Appendix G. Lifelong learning

**Setup.** At width 128, four tasks are trained in turn: copy, reverse, sort and increment. Each has its own start token, so the task is always identifiable from the input. Each trains for 1,000 updates, over two cycles.

**Without replay, every model forgets completely.** Each task falls from 97–100% to 0–1% after the next phase. Since the task cue is present, this is catastrophic forgetting, not correct behaviour for an ambiguous input.

**With 1% replay** (the rate chosen by a pre-registered pilot to make forgetting partial), forgetting in points is (5 seeds, 1–5; mean [95% CI]):

| Model | T8 | Dans | CTsqS | CTnlmA |
|---|---:|---:|---:|---:|
| Forgetting | 39.5 [36.8, 42.2] | 45.3 [40.7, 49.8] | 49.7 [33.8, 65.5] | 50.3 [31.3, 69.3] |

**Rule outcomes.** The pre-registered rule: A forgets less than B if its mean is at least 10 points lower and lower on at least 4 of 5 paired seeds.
- Neither CTM cell differs from Dans.
- T8 forgets less than CTsqS and CTnlmA.

The CTM mechanisms do not help here.

## Appendix H. The official CTM on our tasks

The official CTM reads the whole input (answers removed) and predicts every answer in parallel at each tick, trained with its own loss and scored at its most certain tick. Our models predict the next token under teacher forcing. The comparison is at our budgets and with each model's own readout, so it is not matched.

- **On the task grid** (3 seeds, 5,000 updates, sequence accuracy in distribution) it learns none of the tasks:

| Task | Official CTM | Our models |
|---|---:|---:|
| Copy | 12% | 100% |
| Sort | 0.1% | 98–100% |
| Parity | 49% (chance) | 65–100% |

- **What this shows:** at these budgets the CTM learns none of the four tasks, so the merge loses no ability the CTM shows here.
- **The installation is sound.** Run with its authors' parity script and settings (75 ticks, d_model 1024, 200,000 updates), the same code reproduces the published result: test accuracy at the most certain tick is 100% for two of three seeds and 92.6% for the third, as the CTM paper reports two of three runs perfect. The pre-registered rule (at least 2 of 3 seeds at 99%) holds.
- **What it does not show:** the CTM can learn parity given 200,000 updates, 40 times our parity budget. Its failures here are failures at our budgets, not evidence that it cannot learn these tasks.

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
