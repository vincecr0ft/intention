# The Intention Mechanism: A Complete Learning Suite

## 17 Notebooks from First Principles to Hybrid LLMs

This suite teaches the Intention mechanism — a closed-form alternative to softmax
attention for structured and tabular data — through a carefully sequenced progression
that builds every concept from scratch before applying it. The pedagogical style is
inspired by Scardapane's *Alice's Adventures in a Differentiable Wonderland* (2024):
intuitive first, mathematical second, code always.

The core formula:

```
Intention(Q, K, V) = Q (K'K + αI)⁻¹ K'V
```

This is regularised least squares (ridge regression) embedded as a differentiable
layer inside a transformer architecture. Everything in this suite flows from that
one equation.

### Setup

```bash
pip install torch numpy pandas matplotlib seaborn scikit-learn scipy xgboost shap jupyter
```

Run notebooks in numerical order. Each builds on the previous.

---

## Part I: Foundations — Why Intention Exists (Notebooks 01–03)

Before touching any model code, these three notebooks build the conceptual
foundation. By the end of Part I you should understand *why* someone would
replace attention with ridge regression, and feel that the idea is obvious
rather than exotic.

**01 — From Linear Models to Intention**
Starts with ordinary least squares, watches it break in high dimensions,
fixes it with ridge regularisation, then asks the question: what if we
made regression itself a neural network layer? Proves algebraically that
Intention and ridge regression are identical computations. Demonstrates
that Intention can extrapolate where attention cannot.
*(Inspired by Scardapane Ch 4: Linear Models)*

**02 — MLPs and the Tabular Failure Mode**
Builds multilayer perceptrons from scratch and demonstrates three concrete
failure modes on tabular data: the smoothness catastrophe (MLPs approximate
thresholds with sigmoids), feature pollution (noise features degrade MLPs
but not trees), and the gap between universal approximation in theory and
learnability in practice. A decision tree with 4 nodes beats a 128×3 MLP.
*(Inspired by Scardapane Ch 5: Fully-Connected Layers)*

**03 — From Soft Dictionaries to Intention**
Presents attention as a differentiable dictionary lookup (Scardapane's
framing), builds multi-head attention, then shows exactly where the softmax
constraint limits it: positive weights summing to 1 force convex combinations,
which cannot represent the threshold-based patterns tabular data is full of.
The Intention swap removes this constraint.
*(Inspired by Scardapane Ch 10–11: Transformer Models)*

## Part II: The Mechanism — How It Works (Notebooks 04–06)

Now we go deeper into the mathematics and engineering. These notebooks cover
the spectral interpretation of regularisation, how gradients flow through a
matrix solve, and the practical machinery (residuals, normalisation, schedules)
that makes deep models trainable.

**04 — Intention Mathematics and Data Exploration**
The full mathematical derivation: the ridge regression closed form, spectral
damping of the Gram matrix eigenvalues, and what α controls geometrically.
Explores the credit risk dataset and analyses its eigenspectrum to motivate
the choice of regularisation strength.

**05 — Differentiating Through a Matrix Solve**
How does PyTorch backpropagate through `torch.linalg.solve`? This notebook
explains the implicit function theorem for linear systems, verifies gradient
flow through every parameter (including learnable α), and connects this to
why Intention attribution works — the gradient is the *exact* sensitivity of
the output to each input feature.
*(Inspired by Scardapane Ch 6: Automatic Differentiation)*

**06 — Engineering Deep Models**
The degradation problem, residual connections as gradient highways, pre-norm
vs post-norm layer normalisation, learning rate schedules (cosine annealing,
warmup), and Xavier initialisation. None of this is glamorous, but without it
even a perfect architecture fails. Shows each technique's impact empirically.
*(Inspired by Scardapane Ch 9: Scaling Up the Models)*

## Part III: First Application — Credit Risk (Notebooks 07–08)

Theory meets data. We build baseline models, train the TabularInformer, and
compare everything with MLflow-style experiment tracking.

**07 — Credit Risk Baselines**
Logistic regression, random forest, and XGBoost on credit data. Establishes
the performance targets: XGBoost at ~70–80% accuracy sets the bar. Covers
cross-validation, ROC curves, precision-recall, and calibration — the
evaluation toolkit for the Databricks ML certification.

**08 — TabularInformer Training and Tracking**
Implements and trains the full TabularInformer (embedding → Intention blocks
→ pooling → classification head). Compares against a standard transformer
baseline. Includes an MLflow-style experiment tracker that mirrors the
Databricks model management workflow. Extracts gradient-based feature
importance from the trained model.

## Part IV: Scaling to the Limit (Notebooks 09–11)

How far can we push each mechanism before it breaks?

**09 — Computational Complexity and Profiling**
Derives the complexity of Intention (O(nd² + d³)) vs attention (O(n²d)),
builds a profiling framework, and measures wall-clock scaling across
sequence lengths. Analyses memory usage: attention's O(n²) vs Intention's
constant O(d²) — a 16,000× advantage at 4096 features.

**10 — Scaling Experiments**
Systematic benchmarks across three axes: number of rows (data pipeline
throughput), number of features (where the architectural difference shows),
and model size (hidden dimension × depth). Uses synthetic data with
controllable complexity.

**11 — Breaking Point Analysis**
Numerical stability vs α, OOM boundary detection, chunked Gram matrix
computation for memory-constrained environments, and mixed-precision
training. Maps these concepts to Databricks distributed training patterns.

## Part V: Interpretable AI — Fraud Detection (Notebooks 12–14)

A complete applied project in a regulated domain where explainability is
mandatory. Covers the full ML lifecycle: data → model → explanation → monitoring.

**12 — Fraud Detection and Class Imbalance**
Generates realistic fraud data (0.5–1% fraud rate, 11 features with different
statistical signatures for legitimate vs fraudulent transactions). Demonstrates
why accuracy is meaningless for extreme imbalance and introduces AUPRC as the
right metric.

**13 — The Interpretability Showdown**
Trains XGBoost and TabularInformer side by side, then compares SHAP (post-hoc,
sampling-based) with Intention's gradient attribution (built-in, exact). Measures
both ranking correlation and computational cost. Includes individual prediction
explanations for regulatory compliance.

**14 — Production Monitoring and Drift**
Simulates production deployment with gradual feature drift and concept drift.
Implements KS-test-based drift detection, performance degradation alerts, and
a monitoring dashboard. Maps to Databricks Lakehouse Monitoring concepts.

## Part VI: The Hybrid LLM (Notebooks 15–17)

The endgame: integrating Intention into a language model.

**15 — Transformer from Scratch**
Builds a complete GPT-style character-level language model: token embeddings,
positional encoding, causal multi-head self-attention, feed-forward networks,
residual connections. Trains it on text and generates samples. This is the
architecture we're about to modify.

**16 — Hybrid LLM with Intention Layers**
Implements a causal Intention layer (respecting autoregressive masking) and
builds a configurable hybrid model where any layer can be either attention or
Intention. Trains three variants (all-attention, last-2-Intention, last-4-Intention)
and compares convergence.

**17 — Structured Reasoning Evaluation**
Designs evaluation tasks that specifically test structured reasoning: arithmetic
sequences (function extraction), pattern completion (structure detection), and
tabular lookup (the exact capability Intention is built for). Compares all-attention
vs hybrid architectures on each task.

---

## Project Structure

```
Intention/
├── README.md
├── intention_core.py              # Shared module (all notebooks import from here)
├── data/
│   ├── credit_data_processed.pkl  # Generated by NB04, used by NB07–08
│   ├── fraud_data_processed.pkl   # Generated by NB12, used by NB13–14
│   └── baseline_results.pkl       # Generated by NB07, used by NB08
├── tracking/                      # MLflow-style experiment logs
│   └── credit_risk_intention/
├── part1_foundations/              # Notebooks 01–03
│   ├── figures/
│   └── *.ipynb
├── part2_mechanism/               # Notebooks 04–06
│   ├── figures/
│   └── *.ipynb
├── part3_credit_risk/             # Notebooks 07–08
│   ├── figures/
│   └── *.ipynb
├── part4_scaling/                 # Notebooks 09–11
│   ├── figures/
│   └── *.ipynb
├── part5_fraud_detection/         # Notebooks 12–14
│   ├── figures/
│   └── *.ipynb
└── part6_hybrid_llm/              # Notebooks 15–17
    ├── figures/
    └── *.ipynb
```

## Files

| File | Purpose |
|------|---------|
| `intention_core.py` | Shared module: IntentionLayer, IntentionBlock, TabularEmbedding, TabularInformer, TabularTransformer |
| `data/credit_data_processed.pkl` | Preprocessed credit risk data (load with pickle) |
| `data/fraud_data_processed.pkl` | Preprocessed fraud detection data (load with pickle) |
| `data/baseline_results.pkl` | Baseline model results from NB07 (load with pickle) |

## Key References

- Garnelo & Czarnecki (2023), *Exploring the Space of Key-Value-Query Models with Intention* — arxiv.org/abs/2305.10203
- Scardapane (2024), *Alice's Adventures in a Differentiable Wonderland* — arxiv.org/abs/2404.17625
- Grinsztajn et al. (2022), *Why do tree-based models still outperform deep learning on tabular data?*
- Raschka (2024), *Build a Large Language Model from Scratch*
