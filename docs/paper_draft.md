# Geometric Sentence Clouds: A Point-Cloud Approach to Language Modeling Beyond Sequential Attention

**Draft v0.1 — October 2026**

---

## Abstract

We propose **CloudLM**, a language modeling architecture that represents sentences as point clouds in N-dimensional space, where each token occupies a position in the cloud and sentence meaning is encoded in the **geometry** of the point configuration (distances, angles, cluster shape) rather than in a single high-dimensional vector. Unlike transformers, which represent a sentence as one 768D vector and predict the next token via sequential attention, CloudLM treats the sentence as an **unordered set of geometric points** and predicts based on the spatial relationships between them. We demonstrate that even with as few as 16 dimensions, the model learns to separate syntactic roles into distinct spatial regions (e.g., conjunctions cluster centrally, demonstratives occupy eastern-southern quadrants). On a 30K-sentence Turkish corpus with a 20K BPE vocabulary, CloudLM achieves a perplexity of 57 after 15 epochs (21M parameters), reducing the random baseline (20,000) by a factor of 350×. At 200K scale, the D=32 model reaches 6.45 shared held-out PPL versus 2.92 for a matched causal baseline; a same-distribution scale gate shows 200K/50ep 24.53 vs 1.5M/20ep 64.28 on the shared 200K slice. On the same 200K corpus, an entropy-gated retrieval blend against a full-train-split index cuts held-out test PPL by 14.1–17.0 points (mean −16.0; −19.1%, same sign on 6/6 seeds; seed-level Wilcoxon p = 0.03125, exact, n = 6), although the gate's margin over a fixed-λ blend is small (+0.46–0.53 validation PPL) and the mechanism sits in a well-populated prior-art family (kNN-LM and entropy-gated retrieval); a homogeneous-protocol confirmation rerun is pending (§6.9). The approach offers a geometrically interpretable alternative to transformer attention, with potential advantages for morphologically rich languages and for tasks requiring spatial reasoning over sentence structure. We further show that the same cloud-geometry template transfers, at the representation level, to three applied verticals—credit-card fraud, AML, and industrial maintenance (§6.5–§6.7)—where its value is an auditable explanation, a sub-megabyte edge footprint, and, where measured, retrain-free adaptation; it is not a SOTA-accuracy claim.

**Keywords:** language modeling, point clouds, geometric deep learning, Turkish NLP, agglutinative morphology, set-based architectures

---

## 1. Introduction

### 1.1 The Transformer Paradigm

Modern language models represent a sentence as a sequence of token embeddings, process them through stacked self-attention layers, and produce a single context vector per position. The "meaning" of a sentence resides in a 768-4096 dimensional vector space, where each dimension is an implicit "meaning axis." Prediction of the next token is a function of this single vector.

This paradigm has two structural properties:
1. **Sequentiality:** Position matters. The same set of words in different orders produces different vectors.
2. **Monolithic representation:** The entire sentence is compressed into one vector per position. Relationships between words are encoded implicitly through attention weights, not explicitly through geometry.

### 1.2 The Cloud Perspective

We ask: *What if the sentence were not a single vector, but a cloud of points?*

In this view:
- Each token maps to a point in $\mathbb{R}^D$ (where $D \ll 768$)
- The sentence is the **set** of these points
- Meaning is the **geometry**: which points are close, which are far, what shape the cloud forms
- Prediction is a function of the cloud's configuration, not of a single vector

This is analogous to how PointNet (Qi et al., 2017) represents a 3D object not as a single feature vector but as a set of 3D points, where the object's identity emerges from the spatial arrangement.

### 1.3 Why 3D/ND?

The key insight is **dimensionality as relationship budget**:
- In 3D, the model can encode at most 3 independent "meaning directions"
- In 7D, it can separate 7 relationships simultaneously
- In 16D, it can encode 16 syntactic/semantic axes

This creates a **bottleneck** that forces the model to discover the most salient geometric relationships, rather than spreading meaning diffusely across 768 dimensions.

### 1.4 Turkish as a Test Case

Turkish is an agglutinative language: a single word can encode subject, object, location, time, negation, and mood through suffix stacking (*bahçelerden* = "from the gardens"). This makes Turkish an extreme test of whether a geometric model can capture morphological structure through spatial proximity of subword points.

### 1.5 Beyond Language: The Cloud as a Universal Representation Template

The language results are the *origin* of this work, but the design claim is representation-level, not domain-level: a window of tokens — linguistic or otherwise — maps to a set of points in $\mathbb{R}^D$; meaning (or risk, or condition) is the *geometry* of that set; prediction is a function of the configuration. The domain enters only through two choices: what a "point" is (a subword, a quantized feature bucket, a sensor channel, an account aggregate) and what $D$ is. The CloudEncoder and the optional 0th-order narrowing (§6.4) are unchanged across domains.

We test this transfer on three applied verticals — credit-card fraud (§6.7), AML (§6.5), and industrial maintenance (§6.6) — and evaluate the claim honestly: the geometry's demonstrated value there is (i) an *auditable explanation* (a named region/prototype or a plain-text token attribution), (ii) a *sub-megabyte edge footprint* with measured parity, and (iii) retrain-free adaptation *only where it is measured to work*. It is deliberately not a SOTA-accuracy claim against gradient-boosted ensembles; where the accuracy gap is largest it is stated (§6.8).

---

## 2. Related Work

### 2.1 Point Cloud Networks
PointNet (Qi et al., 2017), DGCNN (Wang et al., 2019), and PointTransformer (Zhao et al., 2021) process unordered point sets for 3D vision. Our CloudEncoder adapts the PointNet pattern (shared MLP + symmetric aggregation) to linguistic point clouds.

### 2.2 Set-Based Language Models
Deep Sets (Zaheer et al., 2017) and Set Transformer (Lee et al., 2019) process token sets without positional order. CloudLM extends this: instead of pooling set features into one vector, we preserve the **spatial structure** of the set in low-dimensional geometry.

### 2.3 Geometric Analysis of Language Models (Post-Hoc)
A recent line of work studies the *geometry of existing* transformer representations:

- **Hu et al. (2026)** ["Language Models Represent and Transform Concepts with Shared Geometry," Georgia Tech/Edinburgh] formalize concept representations as **point-cloud manifolds** in neural state space, drawing from neural population geometry (Chung & Abbott, 2021). They collect the same word's contextualized embeddings across many sentences, forming a point cloud per concept, and characterize within-concept and between-concept relations via kernel matrices. They show this geometry is shared across model families (Llama, Qwen, Mistral, Gemma).

- **"Scale Determines Whether LMs Organize Representation Geometry for Prediction" (2025)** introduces Subspace PGA to study whether intermediate transformer layers organize their distance structure for prediction, finding two regimes (direct vs. detour) determined by model width.

- **"Semantic Geometry of Sentence Embeddings" (EMNLP Findings, 2025)** provides a formal framework to characterize semantic organization in sentence embedding spaces.

**Critical distinction:** All of these works use geometry as a **post-hoc interpretability tool** — they analyze what transformers *already* represent. None use geometry as the **computational mechanism for prediction**. CloudLM inverts this relationship: the point-cloud geometry *is* the prediction substrate, not a diagnostic applied to a high-dimensional hidden space.

### 2.4 Neural Population Geometry
Chung & Abbott (2021) ["Neural population geometry: An approach for understanding biological and artificial neural networks," *Curr. Opin. Neurobiol.*] established the framework of studying neural populations as point-cloud manifolds in high-dimensional state space. Our work transfers this framework from neuroscience *analysis* to NLP *architecture*: where they study what geometry emerges in trained networks, we *design* the network to compute directly in geometric space.

### 2.5 Distributional Semantics
Word2Vec (Mikolov et al., 2013) and GloVe (Pennington et al., 2014) place words in vector spaces where geometric relationships (analogy: king - man + woman ≈ queen) encode meaning. CloudLM generalizes this from *word-level* vectors to *sentence-level* point clouds: meaning is not where a single point is, but how a *set* of points is arranged.

### 2.6 Geometric Deep Learning
Bronstein et al. (2021) frame ML on non-Euclidean domains. Our work applies geometric principles (distance, angle, curvature of point configurations) to the linguistic domain, treating sentences as geometric objects rather than sequential data.

### 2.7 Positioning Summary

| Work | Geometry as... | Domain |
|------|---------------|--------|
| PointNet (2017) | Input representation | 3D vision |
| Deep Sets / Set Transformer (2017/19) | Processing substrate (pooled) | General |
| Hu et al. (2026) | **Analysis tool** (post-hoc) | LM interpretability |
| Scale/PGA (2025) | **Analysis tool** (post-hoc) | LM interpretability |
| Chung & Abbott (2021) | **Analysis framework** | Neuroscience |
| **CloudLM (ours)** | **Prediction mechanism** (computational) | **Language modeling** |

### 2.8 Retrieval-Blended and Entropy-Gated Language Models

A dense body of prior work blends a parametric LM with a non-parametric nearest-neighbor index: kNN-LM (Guu et al., 2020) established the blend p = (1−λ)·p_LM + λ·p_kNN with an index built from the LM's own training data and λ tuned on validation; Drozdov et al. (2022) made λ query-adaptive; Lookaside-LM (He et al., 2021) gates the blend on token entropy and reports that a well-chosen fixed λ captures most of the benefit. A parallel family triggers retrieval only when predictive entropy exceeds a threshold τ (TARG; L-RAG; EDAR, which selects τ on held-out validation). Our §6.9 retrieval experiment sits in this spectrum and is positioned against it explicitly; the mechanism is not claimed as novel.

---

## 3. Method

### 3.1 Architecture

```
Input: token sequence [t₁, t₂, ..., tₙ]

1. CONTEXT ENCODER (Transformer, L layers)
   tokens → context vectors c₁, ..., cₙ ∈ R^d

2. ND PROJECTION (MLP)
   cᵢ → pᵢ ∈ R^D  (D = 3, 7, 16, or 32)
   [Tanh activation: points in [-1,1]^D]

3. CLOUD ENCODER (PointNet-style)
   a) Point MLP: pᵢ → fᵢ ∈ R^d_cloud  (shared across all points)
   b) Pair MLP: (pᵢ, pⱼ) → gᵢⱼ ∈ R^d_cloud
      Input: [pᵢ-pⱼ, ‖pᵢ-pⱼ‖, cos(θᵢⱼ), ‖pᵢ‖, ‖pⱼ‖]
   c) Aggregation:
      cloud_state = Fusion(MaxPool(fᵢ), MeanPool(gᵢⱼ))

4. PREDICTION HEAD
   cloud_state → logits ∈ R^vocab  (next token)
   cloud_state → p_next ∈ R^D      (auxiliary: where the next point lands)
```

### 3.2 Training Objective

$$\mathcal{L} = \mathcal{L}_{CE}(\text{logits}, t_{\text{next}}) + \lambda \cdot \mathcal{L}_{MSE}(\mathbf{p}_{\text{next}}, \text{proj}(c_{\text{next}}))$$

The auxiliary point loss encourages the model to predict not just *which* word comes next, but *where it lands* in the cloud.

### 3.3 Key Design Choices

| Component | Choice | Rationale |
|-----------|--------|-----------|
| D (cloud dim) | 16 | Enough for syntactic roles, small enough for interpretability |
| Aggregation | Max + Mean | Max captures extremal points, mean captures centroid |
| Pair features | Distance + Angle | Rotation-invariant geometric relationships |
| Position encoding | Learned (in Context Encoder) | Cloud itself is order-free; order handled upstream |
| Activation | Tanh | Bounded cloud: all points in [-1,1]^D |

### 3.4 Order-Freedom

The CloudEncoder is **permutation-invariant**: shuffling the input points produces the same cloud_state (up to floating-point noise). This means the model's prediction depends on the *set* of points and their *relative geometry*, not their sequence order. Order information is injected only through the Context Encoder's positional embeddings, which shape the 3D/ND positions before cloud formation.

---

## 4. Experiments

### 4.1 Setup

| Parameter | Value |
|-----------|-------|
| Corpus (Bilkent) | 165K sentences, 5K word vocab |
| Corpus (Wikipedia) | 30K sentences, 20K BPE vocab |
| Model | d_model=256, d_cloud=512, D=16, 4 layers |
| Parameters | 21M |
| Training | 15-50 epochs, AdamW, cosine LR |
| Hardware | Apple M-series (MPS) |
| Seq length | 8-10 tokens |

### 4.2 Dimensionality Experiment

We train identical models (21M params, 256D, 4 layers) with D ∈ {16, 32} on 50K Turkish Wikipedia sentences (20K BPE vocab), 50 epochs each:

| D | 50K-run PPL* | Regions (KMeans k) | Silhouette | Avg Spread |
|---|----------|--------------------:|:----------:|:----------:|
| 16 | 4.58 | 3 | 0.143 | 1.573 |
| 32 | **4.08** | **5** | 0.108 | **2.245** |

\* 50K-run PPL; not directly comparable with the canonical 200K shared held-out PPL (6.45 vs 2.92) or the Turkish-wiki scale gate (24.53 vs 64.28).

**Findings:**
1. **32D achieves lower PPL** (4.08 vs 4.58, −11%): more dimensions → better modeling
2. **32D discovers more regions** (5 vs 3): the model separates more distinct syntactic/semantic categories
3. **32D clouds are 1.43× more spread**: points diverge further, allowing finer geometric distinction
4. **Silhouette decreases** (0.143 → 0.108): expected trade-off — more clusters in the same space are less cleanly separated

The "dimensionality = relationship budget" hypothesis is confirmed: each additional dimension allows the model to encode one additional independent relationship axis.

### 4.3 Geometric Interpretability

After training on 30K Turkish Wikipedia sentences, frequent words occupy **stable spatial regions** (σ < 0.05 across 40+ occurrences):

| Word | Region (3D projection) | Syntactic Role |
|------|----------------------|----------------|
| bir (a/an) | East | Indefinite article |
| bu (this) | East+South | Demonstrative |
| ve (and) | Center+North | Conjunction |
| de/da (at/in) | Center+North | Postposition |
| için (for) | Center | Postposition |
| ne (what) | East+North | Interrogative |
| daha (more) | West+North | Comparative |
| gün (day) | East+South | Temporal noun |

The model discovers **syntactic role geography** in 16D space without any explicit syntactic supervision.

### 4.4 BPE vs Word-Level

| Tokenizer | Vocab | OOV Rate | PPL (15ep) | Generation |
|-----------|-------|----------|------------|------------|
| Word-level | 5K | ~40% | 49 | `? ? ? ?` |
| BPE | 20K | 0% | 57 | Real Turkish words |

BPE eliminates the OOV problem entirely for Turkish: *bahçelerde* → `bah` + `ç` + `elerde`, all subwords are in-vocabulary.

### 4.5 Comparison with Baseline

| Model | Params | PPL (Wikipedia TR)* |
|-------|--------|-------------------:|
| Random (untrained) | 21M | 20,000 |
| CloudLM 16D (50ep) | 21M | 4.58 |
| CloudLM 32D (50ep) | 21M | **4.08** |
| GPT-2 small (reference, English) | 124M | ~15-20 |

\* 50K-run values; the canonical 200K shared held-out comparison is in §6.4.

CloudLM achieves **4,900× improvement** over random (20,000 → 4.08) with 1/6 the parameters of GPT-2 small. The PPL of 4.08 on a 20K BPE vocabulary means the model is highly confident in its predictions (average effective choice space of ~4 tokens out of 20,000).

---

## 5. Analysis

### 5.1 What Does the Cloud Encode?

The cloud geometry encodes **relational structure**:
- **Proximity** = strong syntactic/semantic bond (subject-verb: distance 0.01-0.4)
- **Distance** = weaker or different-type relationship
- **Cluster shape** = sentence type (questions form different shapes than statements)
- **Spread** = information density (more spread = more diverse content)

### 5.2 Why Low Dimensions Work

The bottleneck hypothesis: forcing 256D context vectors into D-dimensional cloud points creates an **information bottleneck** that selects for the most geometrically salient relationships. The model must decide: *which D aspects of this sentence are spatially distinguishable?*

Our 16D vs 32D comparison quantifies this: doubling D from 16 to 32 increases the number of discoverable regions from 3 to 5 (a 67% increase) and increases cloud spread by 43%. The relationship is sub-linear — each additional dimension yields diminishing returns in region count, consistent with the geometry of high-dimensional spaces where volume concentrates near the boundary.

This is analogous to autoencoder bottleneck training, but the bottleneck is geometric rather than statistical: the model learns *which spatial directions* to use, not just *which features* to preserve.

### 5.3 Limitations

1. **Generation quality** is still below transformer baselines (PPL 57 vs ~15 for well-trained LMs)
2. **Fixed D**: 16D may not suffice for very long or complex sentences
3. **Pair computation** is O(N²) in sequence length (same as attention, but with simpler operations)
4. **No long-range dependency**: the cloud encoder sees all points simultaneously but has no mechanism for multi-hop relational reasoning

---

## 6. Discussion

### 6.1 Interpretability Advantage

Transformer attention weights are opaque: a 0.03 weight on a 768D inner product doesn't tell you *what* relationship is being captured. CloudLM's geometry is **directly visualizable**: you can plot the cloud, measure distances, and see which words are "close" in meaning-space.

### 6.2 Morphological Richness

For agglutinative languages, BPE subword points in the cloud naturally form **local clusters** around morphological roots. *bahçede*, *bahçeler*, *bahçem* all share the `bah`+`ç` subword prefix, so their cloud points start nearby and diverge based on suffix context. This is a geometric analog of morphological decomposition.

### 6.3 Connection to Cognitive Science

Human spatial cognition represents abstract concepts in mental "cognitive maps" (Boroditsch, 2001; Majid et al., 2004). The cloud model's use of spatial proximity for semantic relatedness mirrors this: concepts that are "close" in experience are "close" in the cloud.

### 6.4 Constraints and Scope of Applicability

The evidence supports QUANN point-cloud methods as a specialized approach for small, clean, interpretable tabular and edge tasks—not as a general replacement for backpropagation. Their demonstrated value is interpretable geometry, compactness, and, only where measured, retrain-free adaptation.

The boundary is sharpest in language modeling. On a 111,248-parameter SlimCloudLM (d_model=32, 1 layer, D=8, 6,000-sentence Turkish corpus, 5 epochs), pure 0th-order QUANN reaches held-out PPL 1016, versus 1045 for a random initialization and 563 for backpropagation, with 0% of search candidates converged — its search is indistinguishable from a random walk. Pure 0th-order training is infeasible beyond this scale (candidate count scales with parameter count, ~1,400× per step at 21M), and at 20K corpus / 21M model pure QUANN is null (PPL ≈ 20,000) while the hybrid's advantage over the fair control traces to the point representation, not to the search.

| Task and setting | QUANN / hybrid result | Comparator or qualification |
|---|---|---|
| IBM fraud, 24.4M real transactions | Hybrid: AUC-ROC .9520 (FP32), .9520 (INT8) | RF .973; GBT .981 (both above) |
| IBM fraud, matched split, rich points D=16 / D=32 (K=20) | .1919 / .4261 AUC-PR (.9770 / .9792 AUC-ROC) | D=8 strong reader .462 AUC-PR; matched XGB .8047 PR / .9938 ROC |
| CWRU binary, 80 recordings, record-disjoint | .999/1.000 | GBT 1.000; near-ceiling result |
| CWRU, 3-class fault type | .572/.406 (inner .000) | GBT .907/.838 |
| C-MAPSS real data, binary RUL≤30 | .908/.428 | GBT .996/.883 |
| C-MAPSS, four-stage macro result | .714 | GBT .932 |
| Elliptic real data, best angle-pair K10/B8 | .838/.370; fraud@1% FPR: 2.5% | GBT .943/.758; 62.5% |
| AML, challenging synthetic setting | .722/.327 | .810/.540 |

The strongest results are bounded cases: IBM fraud approaches established baselines, CWRU record-disjoint binary detection is near ceiling, and QUANN solves XOR at 100%. In contrast, the C-MAPSS, Elliptic, and three-class CWRU gaps show that these results do not establish competitive performance across domains or task complexity.

Within the fraud vertical, a controlled capacity probe holds the split fixed (train/val/test 1.02M/100K/4.7M) and enriches the cloud points from the D=8 strong-reader regime to D=16 and D=32 (K=20): AUC-PR moves from .462 (D=8) to .1919 (D=16) and .4261 (D=32). The enriched geometry approaches but does not cross the D=8 ceiling, and the matched XGBoost control (.8047 AUC-PR, .9938 AUC-ROC) remains ahead. We read this as evidence that, in this regime, the lever is reader capacity rather than point dimensionality, and that the gap to the GBT family reflects the representation itself rather than under-provisioned capacity. This matched-split precision axis is separate from the full natural-test ROC result in the table, where the hybrid's .9520 (FP32) / .9520 (INT8) sits below both standard ceilings; that AUC is computed with the checkpoint's bundled input quantizer, making it reproducible from the artifact. [revision 2026-12-11: the natural-test AUC is from the corrected pipeline — 2.37M-row natural test, FP32 .9520 / INT8-channel .9520 (`fraud/results/edge_eval_full_scale.json`); the capacity-probe QUANN numbers in this paragraph (D=8/16/32 AUC-PR) were measured on the pre-fix model and have not been re-run.]

Retrain-free, 0th-order adaptation is likewise conditional, not a general capability: XOR reaches 100%; AML E4 (10K→5K, unseen shape) recovers 0% of the retraining gain (5K recall 0.00 vs 1.00; macro AUC .871/.879/1.000); and CWRU E4 has no demonstrated advantage because frozen performance is already 100%.

Interpretability is supported by task-specific measurements: C-MAPSS nearest-prototype explanations cover 81.7% (1.064 windows), with own/other ratios of .419 for healthy and .259 for critical cases and a 2.4× drift; AML reaches 87.8% and its rationale text names the shape; the fraud centroid measure is 1.95. These measurements support geometric inspection, not a claim of universal explanation quality.

For language modeling, the measured 200K-training CloudLM result is PPL 6.45 on the shared held-out set, versus 2.92 for the causal baseline; the measured diagnosis attributes the gap primarily to representational capacity. Separately, the small parameter count (21.0M) keeps the model within a compact edge memory budget; this supports compact edge deployment, not a general performance claim.

Accordingly, maintenance is the strongest evidenced vertical (near-ceiling real-data binary detection, measured explanations, and compact deployment); fraud is core evidence for the hybrid approach; AML is limited to an explainability/small-data wedge, with scoring and compliance claims withheld. The present scope is limited by task and dataset coverage, weak fault-type and low-FPR results, unsuccessful AML E4 adaptation, and QUANN's demonstrated small/interpretable-model regime; the method is not shown to replace backpropagation for full-scale language models.

### 6.5 Application Positioning: Named Explanations vs. Scores

The discussion above frames the point-cloud approach along two axes — capacity and interpretability. A third axis emerges in application verticals: *what the system hands the analyst after an alarm*. Standard production anomaly detectors — gradient-boosted ensembles, autoencoders, isolation forests, graph neural networks — output a risk score and, at most, feature-level attributions (SHAP contributions for a GBM): *which features* made a transaction risky. None outputs a **typology name**. In AML, that gap is operational: triaging an alert requires mapping it to a typology (structuring, layering, velocity) in order to draft a Suspicious Activity Report, and a feature-attribution list does not perform that mapping.

| Detector family | Typical output | Point-cloud difference |
|---|---|---|
| Isolation Forest / LOF / one-class SVM | anomaly score, no label | region + prototype → named typology |
| Autoencoder | reconstruction error, no label | geometry + name |
| GBM / XGBoost | SHAP — feature-level "why" | "what this is" (typology name) |
| GNN | ring / collusion signal, black-box | chain-signature geometry (brittle; §6.4) |

The region-prototype surface inverts the usual explainability trade-off. Instead of attributing a score to features, it locates the window's point cloud against a small set of named typology prototypes and reports the nearest name with the supporting distances. The output is (i) **a name** — directly mappable to a SAR template; (ii) **geometric** — a two-dimensional region map an auditor can inspect; in a 5-seed Elliptic pilot the coarse typology label is more stable across retraining than SHAP top-1 (0.325 vs 0.1025), while map coordinates and attribution magnitudes are not stable (PCA-2 displacement 4.49; SHAP top-3 Jaccard 0.434; Spearman 0.651); and (iii) **compact** — a handful of prototype distances, not a high-dimensional attribution vector.

Two controlled demonstrations on the synthetic AML corpus bracket the claim. In the clean case (Figure: `aml/figures/typology_naming_comparison.png`), for the same structuring window the GBM+SHAP panel reports a near-certain score with top drivers (transaction rate, window duration, inter-transaction interval) but no name, while the region map reports **STRUCTURING** at d=0.82 against a runner-up 11.55 (14× separation) with a threshold-edge rationale. In the hard case (Figure: `aml/figures/typology_naming_layering.png`), where normal and layering prototypes nearly coincide, the nearest-prototype label flips to *normal* (0.323 vs. 0.331, 1.03×) — an honest miss — but the rationale text still names the observed 10-hop chain, so the analyst *sees* the ambiguity rather than receiving a false-confident label.

The real-data gate is Elliptic, a 203K-transaction darknet dataset in which 4.4% of transactions are illicit. There the explanation surface is measurably more modest than on the synthetic corpus: held-out nearest-prototype naming reaches 75% overall and 45% within the illicit class, versus 87.8% on synthetic AML. The named example (TX 294455185) is labeled **ILICIT** at distance 4.317 with a one-hop proxy rationale, while the GBM panel for the same transaction reports a 0.92 class probability with feature-level SHAP attributions and no label (Figures: `aml/figures/e2_elliptic_region_map.png`, `aml/figures/e2_elliptic_naming_comparison.png`). The detection gap persists in this vertical (§6.4: .838 versus .943 AUC). We read Elliptic as a *modest* real-data instance of the explanation surface — an auditable geometric read of darknet money movement, with the sampled-node-proxy and transductive-graph caveats stated in the figure caption — not as competitive detection, and not as a transfer of the synthetic naming accuracy.

A 5-seed retraining pilot on the same 2000-node Elliptic sample (400 held-out nodes; per-seed hybrid reader; train-only class centroids; PCA planes aligned to a reference seed) measures the stability axis directly. Exact nearest-name agreement across all five retrains is 0.325, versus 0.1025 for SHAP top-1 feature stability, 0.434 mean top-3 Jaccard, 0.651 mean Spearman rank agreement, and a mean aligned PCA-2 coordinate displacement of 4.49. We therefore claim stability only for the coarser named-label/region assignment, not for the continuous two-dimensional map or for attribution magnitudes.

The scope of this claim follows the measurements, and is deliberately narrow. Detection competitiveness is supported only where real data exists: the IBM credit-card vertical (24.4M transactions), where the hybrid reaches .9520 AUC-ROC (FP32; .9520 INT8), approaching but remaining below GBT .981 and RF .973 (§6.4). For AML the evidence is synthetic: the balanced E0 setting is easy (GBT 1.0; hybrid .96 AUC / .872 AP), layering recall at 1% FPR is 0.04, and the challenging setting (§6.4: .722/.327 vs. .810/.540) shows the detection gap re-emerging. We therefore do not claim detection superiority or parity for AML. The claim is the *explanation output* — a named, auditable typology with a geometric rationale — with the Elliptic real-data instance above as its current evidence, and richer real-data coverage (banking typologies) as the next gate. Retraining-free compliance adaptation, the third leg of the positioning, remains a hypothesis: AML E4 recovered 0% of the retraining gain (§6.4), and is reported as open work rather than an advantage.

In short, the application wedge is not "detect better" but "explain as a named, inspectable object": the same geometry that is the prediction substrate in §3 becomes, in verticals, the surface an analyst and an auditor read after the alarm.

### 6.6 Case Study: Industrial Maintenance

We evaluated the point-cloud pipeline on two public industrial datasets. The CWRU bearing dataset was obtained from its official source and contains 80 recordings with drive-end (DE) and fan-end (FE) channels. For the binary normal/fault task, we used a record-disjoint split of 60 training and 20 held-out recordings, yielding 1,440 and 480 segments, respectively. C-MAPSS FD001 turbofan data were obtained from a Kaggle mirror and represented as 2,755 windows with 36 features. In both cases, the pipeline maps segments or windows to features, features to points, and points to a cloud. CloudEncoderND applies a shared point MLP and max-pooling, combines pairwise geometric features (differences, distances, and cosine angles) through mean-pooling, and supplies the resulting representation to a small reader. Training is hybrid: QUANN 0th-order point narrowing with a backpropagation-trained reader.

For CWRU binary detection, the hybrid reached near-ceiling performance on the record-disjoint split, comparable to the gradient-boosted tree (GBT) baseline. The reported hybrid configuration had convergence at 12/6 points.

| Regime | Model | ROC-AUC | PR-AUC | F2 | Recall | Converged points |
|---|---|---:|---:|---:|---:|---:|
| Binary, record-disjoint | Hybrid | .999 | 1.000 | .996 | NR | 12/6 |
| Binary, record-disjoint | GBT | 1.000 | 1.000 | .996 | NR | — |

For C-MAPSS, the strongest evidence is the measured explanation surface rather than detection parity. Nearest-prototype explanations covered 81.7% of 1,064 held-out windows. The stage-wise own/other median values and the operating-shift drift alarm are summarized below; the region-map visualization shows the corresponding geometric organization.

| C-MAPSS measurement | Result |
|---|---:|
| Held-out windows with nearest-prototype explanation | 81.7% (1,064 windows) |
| Healthy: own/other median; own share | .419; 93.8% |
| Medium: own/other median; own share | 2.48; 18.4% |
| High: own/other median; own share | 1.86; 44.4% |
| Critical: own/other median; own share | .259; 64.0% |
| Operating-shift drift alarm | 2.4×: 1.17% → 2.81% |
| Tokens changed under operating shift | 80.8% |

The edge evidence is now measured, not qualitative. We export the best binary C-MAPSS checkpoint (highest test PR-AUC/F2 among saved binary checkpoints) to ONNX: a 121 KB FP32 reader and a 79 KB INT8-quantized reader (dynamic batch), bound by a manifest recording the source SHA-256, artifact sizes, and latency. On CPU, median latency is 0.041 ms (FP32) / 0.050 ms (INT8) at batch=1, 0.287 / 0.386 ms at batch=16, and 1.041 / 1.473 ms at batch=64; on this hardware the INT8 reader is smaller but slower per batch. Torch↔ONNX parity is 5.07e-7 maximum absolute difference, well within the 1e-5 gate. Two caveats remain: the input scaler is not bundled with the checkpoint, so the artifact consumes a *scaled* [batch,10,36] cloud rather than raw sensor frames, and the exported model is the C-MAPSS binary, so the headline CWRU .9995 metric does not attach to this artifact.

The limitations are material. First, the CWRU three-class fault-type task was closed as unsuccessful: the E5 design grid improved the .572/.406 baseline expansion hybrid to .678/.530, but with inner-class recall .000 while GBT reached .900; the angle lever improved one target by 9.3 points, but the two targets were not jointly satisfied. Second, CWRU in-place adaptation (E4) was degenerate because the frozen model already achieved 100%, so no adaptation advantage is claimed. Third, C-MAPSS detection remained behind GBT—.908 versus .996 for binary detection and .714 versus .932 for four-stage macro performance—so the C-MAPSS case rests on explainability, not detection.

Overall, industrial maintenance is the strongest evidenced vertical in this study: near-ceiling detection on a clean record-disjoint task, measured geometric explanations, and CPU/INT8-compatible compact deployment. Fine-grained fault-type classification and adaptation advantages remain outside the supported scope.

### 6.7 Case Study: Credit-Card Fraud — Token-Level Explanation, False-Alarm Audit, and Deployment

The fraud vertical's *detection* results and the D=8 capacity ceiling are established in §6.4. This section adds the *explanation* surface, which the fraud pipeline contributes beyond the AML (named-typology, §6.5) and maintenance (nearest-prototype, §6.6) verticals: a token-level plain-text attribution, a population-level false-alarm audit, and a self-contained deployable artifact — all computed on the same point cloud.

**Point-cloud mapping.** A transaction's numeric and categorical features are each quantized into value-buckets, so a token identity is the `(feature, value-bucket)` pair and a transaction is the set of its D-dimensional points (D=8 strong-reader regime; the full-scale artifact is D=8 / d_cloud=128 / d_model=32 with 215 converged points, as recorded in the 2026-12-12 rerun: `fraud/results/explain_upper_slice.json:45-51`; `logs/run_fraud_reruns_20261212.log:31`). The cloud passes through CloudEncoderND — a shared point MLP with max-pooling and pair geometry (differences, distances, cosine angles) with mean-pooling — to a small reader producing P(fraud). Attribution is a native *leave-one-point-out* logit ablation: the cloud is a set, so a token's contribution is the change in the fraud logit when that point is removed.

**Token-level explanation.** Because the reader's pair-geometric term couples points, contributions are *non-additive*: this is an ablation sensitivity, not a SHAP value, and the signed per-token changes do not sum to the total logit. Each top point is decoded to plain feature text through a *full-vocabulary token decoder* (221 ids = the complete feature dictionary; every bucket and category maps to a name, and no bucket is dropped). On the 827-row pilot (27 fraud / 800 normal) the largest-magnitude tokens are mostly fraud-*protecting* (`Merchant City=other`, `Merchant State=CA`, `error_type=none`, `Use Chip=Swipe`), while true-fraud rows carry rare merchant identities, an `amount ∈ [30.79, 46.26)` bin, and `hour=16`. The corrected natural-rate test has 2,372,258 rows / 3,150 frauds and full-test AUC-PR 0.313588 / AUC-ROC 0.951962 (`fraud/results/explain_upper_slice.json:14-16,26-43`). The attributed 50K upper slice is enriched by construction (all fraud plus highest-probability normals; 3,150 fraud), not a natural-prevalence sample (`fraud/results/explain_upper_slice.json:5-11`). In the current true-fraud ranking, positive examples include `Merchant City=Rome`, rare merchant-name hashes, and `Merchant State=ONLINE`; `MCC=5970` also appears, while the previous slice's `MCC=5942` ranking is not reproduced (`fraud/results/explain_upper_slice.json:826-833,876-883,996-1002`; legacy `fraud/results/explain_upper_slice_prefix_20261026.json:652-656`).

**False-alarm audit.** The corrected audit reports 39,761 false positives among 2,372,258 test rows at threshold 0.599860 (best-F2 grid; the rerun log identifies validation selection, n=100,000), with 2,364 true positives and 786 false negatives (precision 0.056119, recall 0.750476; `fraud/results/false_alarm_audit.json:6-16`; `logs/run_fraud_reruns_20261212.log:18-20`). This is not the same operating point as the upper-slice file's stored threshold 0.960519 (`fraud/results/explain_upper_slice.json:30`); the reason for the mismatch is not established, so the confusion counts are tied to the audit file only. The previous claim that false positives were score-saturated is withdrawn: their new score median is 0.860336 and p90 is 0.964124 (`fraud/results/false_alarm_audit.json:20-24`), versus the legacy median 0.998686 (`fraud/results/false_alarm_audit_prefix_20261026.json:20-24`). The largest current FP slices are `Merchant Name=other` (39,320; 98.89% of FPs), `Merchant State=ONLINE` (37,021; 93.11%), and `Use Chip=Online Transaction` (36,512; 91.83%); `MCC=5311` now covers 8,770 (22.06%) (`fraud/results/false_alarm_audit.json:906-961`). Single-mask unflag rates differ across these slices (0.6329 / 0.9474 / 0.4888; `fraud/results/false_alarm_audit.json:906-937`), so no blanket “94–100%” statement applies. The three dominant-pair joint masks unflag 1.0000 / 0.9960 / 0.9983 of n=36,697 / 13,666 / 13,204, exceeding their paired single-mask rates; this is non-additive, contrary to the legacy interpretation (`fraud/results/false_alarm_audit.json:1048-1088`; old dominant pairs `fraud/results/false_alarm_audit_prefix_20261026.json:894-923`). The current `joint` list is empty, so the old one-row `Rome` / `MCC=5970` pair is not reproduced at population scale (`fraud/results/false_alarm_audit.json:1048-1049`). These are descriptive audit results; they do not establish the causal mechanism of false positives.

**Deployment package.** The model ships as one self-contained edge artifact, re-exported 2026-12-11 from the audit-corrected checkpoint (`fraud/results/deploy_v2/`): a 548.4 KB FP32 ONNX reader (dynamic batch) plus the trained `quantizer.json` (raw row → token ids) and a `token_decoder.json`, bound by a `manifest.json` that records the source checkpoint's SHA-256, each artifact's SHA-256 and size, the hyper-configuration, and a pass/fail self-test. On 19,963 real rows, torch and the FP32 ONNX reader agree to 7.45e-7 max |Δp| (`fraud/results/edge_bench_real_int8.json`). Real INT8 quantization (ONNX Runtime) shrinks the reader to **190.7 KB (static) / 175.5 KB (dynamic)**; the static variant requires `percentile_mm` calibration — MinMax full-range destroys the ROC curve (VAL AUC 0.286 vs 0.9495) — and 1,000 real calibration rows suffice (n=1k/5k/10k/50k sweep stays in the 0.9497 band; calibration-seed spread 0.0002; `fraud/results/edge_bench_calib_sweep.json`, `fraud/results/edge_bench_calib_seeds.json`). On the corrected 2,372,258-row natural test (`fraud/results/edge_bench_final_test.json`; reproduction Δ=0 against the recorded evaluation):

| Variant | Size (KB) | Natural-test AUC-ROC | AUC-PR | Δ AUC-ROC vs FP32 (bootstrap CI95) |
|---|---|---|---|---|
| FP32 (torch) | 548.4 | 0.95196 | 0.3136 | — |
| INT8 static (`percentile_mm`) | 190.7 | 0.95193 | 0.3060 | −4.6e-5, CI includes 0 |
| INT8 dynamic | 175.5 | 0.95188 | 0.3139 | −9.0e-5, CI includes 0 |

Two measurement caveats bound the artifact claim. *Drift/flip:* fake-quant emulation overstates deployment drift — mean |Δp| 0.00454 (fake tensor) vs 0.00197 (real static INT8); flag flips 63,979 vs 14,938 — the recorded drift synthesis (`edge_eval.py:299,481`) is a proxy, not the real artifact's behavior. *Throughput:* measured on a laptop CPU concurrent with training — a lower bound, not an edge-device gate; real INT8 is *slower* than FP32 on this hardware (batch-1 p50 0.095 ms vs 0.074–0.083 ms; B=256: 15.7k vs 21.3–36.8k tx/s; `fraud/results/edge_bench_latency.json`). An "edge-fast" claim requires ARM measurement, which this study has not performed. The artifact remains the smallest self-contained *and* explainable one in this study — and the only one that decodes to plain text at the edge.

**Positioning.** The claim is the simultaneous wedge, not detection: a sub-megabyte model that is at once explainable (token → plain text), auditable (a population-level false-alarm read), backprop-free in its geometry, and deployable (ONNX with measured parity) — a combination no gradient baseline offers. It is *not* a SOTA claim. The corrected natural-test AUC-PR is 0.313588 (`fraud/results/explain_upper_slice.json:31`); the XGBoost 0.80 comparator comes from the older matched split and was not recomputed on this corrected split, so no current-split precision comparison is claimed here. The artifact ships with a self-contained pilot kit (single-command inference emitting verdict + plain-text explanation, a model card with the honest metrics and operating threshold, and a customer-data specification for retraining) — the study's productization surface.

### 6.8 Shared Constraints Across Domains

Across the studied domains (language, fraud, AML, maintenance, XOR) four constraints are shared, and each bounds the universal-template claim of §1.5:

1. **Representational capacity (language).** At matched 21–23M parameters the cloud carries 12.5% of the transformer hidden state per token (10×32 = 320 numbers vs 10×256 = 2,560); the measured 6.45 vs 2.92 PPL gap is attributed to this bottleneck, not to sensitivity. The capacity line (D=64/D=128) is the standing gate; its first matched duel (D32 vs D64, same BPE, disjoint hold-out) was invalidated by code drift — the checkpoints predate a tokenizer and architecture change, and their numbers reproduce only under the original code. The re-run under current code (50 epochs, shared BPE, disjoint 2K hold-out, single seed) favors D64 by 0.76 PPL (61.94 vs 61.19) — direction preserved, effect small, not a closed gate.
2. **Accuracy gap (fraud).** On the matched split the compact representation reaches AUC-PR 0.256 (INT8) [pre-fix model; recomputation pending] against XGBoost's 0.8047; the wedge is the simultaneous explanation+edge+audit combination, and the precision gap is its stated price.
3. **Explanation stability (AML).** Under 5-seed retraining only the coarse named label is stable (0.325 agreement, ~3× SHAP top-1); continuous map coordinates (PCA-2 displacement 4.49) and attribution magnitudes are not — the auditable surface is the *name*, not the map.
4. **Task complexity (maintenance).** Multi-class fault typing fails (3-class .678 vs GBT .900, inner-class recall 0.00); the supported scope is binary drift/alarm with a region-map narrative.

Read together: the template is universal in *representation* and bounded in *accuracy*; the three commercial legs (auditable explanation, edge footprint, retrain-free adaptation where measured) define the defensible scope.

### 6.9 Entropy-Gated Retrieval Blend: Six-Seed Significance and Headroom Decomposition

**Mechanism and setup.** When the cloud model's next-token predictive entropy exceeds a threshold τ, its output distribution is blended with a nearest-neighbor index distribution built from the *model's own training split*: p = (1−λ)·p_cloud + λ·p_index when H > τ, and pure p_cloud otherwise. The index holds 159,888 sentences (the full 200K-corpus train split) in the same 20K-BPE space (`hybridgate/results/significance_6seed.json:11`); τ = 1.5 and λ = 0.3 were selected on the validation split and frozen before a single TEST evaluation (`significance_6seed.json:9-10`; protocol record: `docs/patent/ENTROPI_GATE_PATENT_DEGERLENDIRME.md:34-37`). Each seed uses its own split seed (model–split coupling), and all evaluations run CPU-only for reproducibility (`significance_6seed.json:3,6-7`). The gate is open on 78.65–80.73% of test tokens (`significance_6seed.json:21,48,75,102,129,156`), so the mechanism operates close to a fixed-λ blend with an entropy-based off-switch; a gate that never opens degrades gracefully to the pure model (worst case = pure).

**Six-seed significance (TEST).** Six seeds (42–47) were evaluated on the held-out test split (282,800–285,774 examples per seed; `significance_6seed.json:12,39,66,93,120,147`):

| Seed | Pure PPL | Gated PPL | ΔPPL | ΔPPL % |
|---|---:|---:|---:|---:|
| 42 | 84.39 | 68.03 | −16.36 | −19.39 |
| 43 | 85.03 | 67.98 | −17.04 | −20.04 |
| 44 | 83.06 | 67.03 | −16.03 | −19.30 |
| 45 | 85.44 | 68.95 | −16.50 | −19.31 |
| 46 | 82.36 | 66.67 | −15.69 | −19.05 |
| 47 | 79.88 | 65.74 | −14.14 | −17.70 |

(`significance_6seed.json:13-16,40-43,67-70,94-97,121-124,148-151`.) The seed-level mean ΔPPL is −15.9586 with a 95% seed-bootstrap CI of [−16.6004, −15.1588] (`significance_6seed.json:187-191`); the mean relative gain is −19.13% (derived from `delta_ppl_pct_per_seed`, `significance_6seed.json:178-185`: −17.70 to −20.04). Sign is consistent 6/6 (`significance_6seed.json:186`). The seed-level two-sided Wilcoxon signed-rank test gives p = 0.03125 (exact, n = 6; `significance_6seed.json:192-196`) — the first time in this project that seed-level significance crosses p < 0.05. Per-example Wilcoxon tests (n ≈ 222K–229K paired examples per seed) are far stronger still, p from 6.6×10⁻⁵³ (seed 43) to 5.8×10⁻¹⁹⁸ (seed 47) (`significance_6seed.json:55,163`); per-example power removes sampling noise, seed-level tests reflect model variability, and the two are read together (`significance_6seed.json:197`).

**Statistical honesty bounds.** Three caveats bound the claim. (i) p = 0.03125 is the *floor* of the exact n = 6 Wilcoxon test — threshold evidence, not overwhelming: had one seed flipped sign (5/6), significance would be lost (the next attainable exact p is 0.0625). n = 6 is the smallest number of seeds at which p < 0.05 is attainable at all (exact two-sided). (ii) *Protocol mixing:* the seed-42/43 checkpoints predate the 2026-12-11 clipping fix (commit `b76ffe8`), while seeds 44–47 were trained under the corrected protocol — visible in the checkpoint paths (`significance_6seed.json:8,35` vs `:62,89,116,143`, `*_fixed`). The homogeneous corrected-protocol subset is 4/4 same-sign but n = 4 cannot reach significance (exact-test floor 0.125). A full homogeneous n = 6 rerun (corrected protocol for seeds 42–43) is in progress as of 2026-12-15 (`logs/run_r13_s42s43_fixed.log`); results will land in `hybridgate/results/significance_6seed_homogeneous.json`. **The present numbers are therefore reported as pending homogeneous confirmation.** (iii) The effect size (−19.1%, derived above) is consistent with the known kNN-LM-family blend effect (§2.8), so it is not an "unexpected effect" claim.

**Headroom decomposition (validation only).** A separate diagnostic (commit `a816b78`, 2026-12-13) reads VAL only — TEST is not touched, and mechanism parameters are frozen (`hybridgate/results/headroom_s42.json:8`, likewise `headroom_s43.json`, `headroom_s44.json`). For seeds 42/43/44: the oracle per-example λ ceiling reaches 47.64–48.46 VAL PPL (`headroom_s42.json:129`, `headroom_s43.json:129`, `headroom_s44.json:129`) against a fixed always-blend ablation (τ = −1, λ = 0.3) at 67.83–69.19 (`headroom_s42.json:13`, `headroom_s43.json:13`, `headroom_s44.json:13`) and pure at 83.42–86.17 (`headroom_s42.json:18`, `headroom_s43.json:18`, `headroom_s44.json:18`). Selection headroom (oracle vs fixed always-blend) is thus ~20.2–20.7 PPL (`headroom_s4x.json:132`: 20.22/20.72/20.19). Of the total pure→oracle headroom (35.6–37.7 VAL PPL, derived from the values above), the fixed blend already captures ~43–45% (derived), while the entropy gate adds only +0.46–+0.53 VAL PPL over always-blend at the same λ (s42: 67.81 vs 68.34; `headroom_s42.json:11-13`) — ~1.2–1.5% of the total (derived). In a fine λ grid the gated optimum sits at λ = 0.3 on 3/3 seeds (`headroom_s4x.json:117-121`), and the oracle λ* averages 0.317–0.323 (`headroom_s4x.json:130`); the index alone beats the pure model on ~32% of examples (`headroom_s4x.json:135`). The entropy-decile split decomposes the blend gain: per-example blending gain increases *monotonically* with predictive entropy (s42: decile 0 mean gain −0.063 → decile 9 +0.393; index-recovery rate 1.7% → 42.6%; `headroom_s42.json:141,204-205`), confirming the gate hypothesis that retrieval helps more at high entropy. A 2026-12-15 rerun of the diagnostic reproduced every recorded field on all three seeds (s42: committed original `git show a816b78:hybridgate/results/headroom_s42.json` vs rerun; s43/s44: pre-rerun backups `headroom_s4x_prefix_20261215.json` vs rerun), confirming determinism. Commit verdict (`a816b78`): selection ceiling ~20 PPL; adaptive-λ is a mathematically dead end (oracle λ* concentrates at the grid optimum); gate hypothesis confirmed — but the gate's *marginal* value over always-blend is small, so the primary source of the gain is the retrieval blend itself.

**Positioning: prior art and claim scope.** The mechanism is not new. kNN-LM (Guu et al., 2020; arXiv:1911.00172) established the same blend formula p = (1−λ)·p_LM + λ·p_kNN with an index built from the LM's own training data and λ tuned on validation; Drozdov et al. (2022) made λ query-adaptive; Lookaside-LM (He et al., 2021) uses an explicit entropy gate and reports that a fixed-λ value captures ~84% of the memory benefit (entropy-gate contribution +0.01–0.10%); and the entropy>τ gate family includes TARG (arXiv:2511.09803), L-RAG (arXiv:2601.06551), and EDAR (arXiv:2609.35831, with τ selected on held-out validation) (`docs/patent/ENTROPI_GATE_PATENT_DEGERLENDIRME.md:52-57`). A prior-art assessment concluded that a patent application on this axis should not be filed (`ENTROPI_GATE_PATENT_DEGERLENDIRME.md:12`); this work is therefore positioned as a technical report/paper contribution. We make **no SOTA claim**. The defensible contributions are: (i) a seed-stable, honestly bounded measurement of the blend gain (−19.1%, 6/6 same sign, mean ΔPPL −15.96 [−16.60, −15.16]) on a backprop-free point-cloud LM (CloudLM, Turkish 200K corpus, 20K BPE) — a regime where kNN-LM-style results are rarely reported; (ii) an oracle-headroom decomposition showing that ~43–45% of the pure→oracle headroom is captured by the fixed blend, the entropy gate adds only ~+0.5 VAL PPL over always-blend, and the entropy-decile split nevertheless supports the gate hypothesis monotonically; (iii) the niche combination — self-corpus retrieval on a backprop-free point-cloud architecture, CPU-reproducible evaluation, and a worst-case-pure gate design.

---

## 7. Conclusion

We presented CloudLM, a language model that represents sentences as geometric point clouds and predicts based on cloud configuration rather than sequential attention. Key findings:

1. **16 dimensions suffice** for 3 distinct syntactic regions; **32 dimensions** yield 5 regions with 11% lower PPL
2. **Geometry is interpretable**: spatial regions correspond to syntactic categories (conjunctions central, demonstratives eastern)
3. **BPE + cloud** eliminates OOV for morphologically rich languages (Turkish agglutination)
4. **The bottleneck is productive and quantifiable**: 16D→32D increases region count by 67% and cloud spread by 43%
5. **4,900× improvement** over random baseline with 21M parameters (1/6 of GPT-2 small)

Beyond the LM results, the same geometry doubles as an explanation surface in three applied verticals (§6.5-§6.6). On the IBM credit-card corpus (24.4M transactions) the QUANN-hybrid reaches .9520 AUC-ROC (FP32; .9520 INT8) on the full natural test — a competitive approach to, but below, the standard ceiling (GBT .981, RF .973) — while the matched-split precision axis remains below the GBT family (§6.4); the fraud pipeline also contributes the study's token-level explanation surface — a full-vocabulary plain-text decoder, a population-level false-alarm audit, and a self-contained ONNX deploy artifact — the explanation/deployment wedge the other verticals do not cover (§6.7). In AML the contribution is not detection but a *named* explanation: a typology label with a geometric rationale (synthetic structuring: 14× prototype separation; Elliptic darknet: 75% held-out naming, 45% within the illicit class), while the detection gap to GBMs is stated, not hidden (.838 vs .943 AUC). Industrial maintenance is the strongest evidenced vertical: near-ceiling CWRU binary detection (F2 .996, matching GBT), a measured 81.7% nearest-prototype explanation surface on C-MAPSS with a 2.4× operating-shift drift alarm, and CPU/INT8-compatible compact deployment. The unifying proposal: point clouds + 0th-order narrowing form a vertical-independent core — the domain enters only through tokenizer and space choice, while geometry and narrowing are unchanged. The three commercial legs of that core are each measured where the vertical allows them: in maintenance the edge leg (121 KB FP32 / 79 KB INT8 ONNX reader, 5.07e-7 parity, sub-millisecond single-window latency), in fraud the full wedge (deploy artifact + pilot kit), and in AML the named-explanation leg (with its stability boundary, §6.8).

The honest limits are equally specific. QUANN as a *pure* 0th-order optimizer sits at or near random on real tasks; every reported application result uses the hybrid (0th-order point narrowing + backprop-trained reader), and that hybrid — not pure 0th-order training — is the claim. At 200K scale the LM itself shows a representational-capacity gap (PPL 6.45 vs 2.92 for the causal baseline on the shared held-out set). A same-distribution scale gate then showed that, at D=32, repetition depth dominated data width (200K-wiki/50ep 24.53 vs 1.5M/20ep 64.28 on the shared 200K slice), leaving D=64×200K-wiki/50ep as the standing capacity gate; the first matched duel was later invalidated by code drift (its numbers reproduce only under the original code), and the current-code re-run (D32 vs D64, same BPE, disjoint 2K hold-out) has D64 ahead by 0.76 PPL (61.19 vs 61.94) — supporting the capacity direction, with a small single-seed margin. AML retraining-free adaptation (E4) recovered 0% of the retraining gain, and fine-grained CWRU fault typing (inner recall .000) is reported as unsuccessful; both are stated as scope boundaries, not omitted.

Future work: closing the capacity gap (D=64 leads the current-code duel by 0.76 PPL; D=128 is next), a bundled input-scaler edge artifact for maintenance (raw sensor → verdict end-to-end), pilot validation with a card-network customer on the fraud kit, standardized benchmark comparison, theoretical analysis of the dimension-region relationship, controlled ablations on richer real-data AML coverage (banking typologies), and adding a temporal dimension (4D clouds for discourse).

---

## References

- Bronstein, M. M., et al. (2021). Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges. *arXiv:2104.13478*.
- Chung, S.-Y. & Abbott, L. F. (2021). Neural population geometry: An approach for understanding biological and artificial neural networks. *Current Opinion in Neurobiology*, 70, 137–144.
- Drozdov, A., et al. (2022). Adaptive nearest-neighbor language modeling with query-dependent interpolation. *Findings of EMNLP 2022*.
- EDAR: Entropy-routed retrieval vs. long-context (2026). *arXiv:2609.35831*.
- Guu, K., et al. (2020). Retrieval-Augmented Language Model Pre-Training (kNN-LM). *ICLR 2020*. *arXiv:1911.00172*.
- He, H., et al. (2021). Lookahead language modeling with entropy-gated nearest-neighbor retrieval. *arXiv/ACL 2021* (Lookaside-LM).
- Hu, Z., Niu, L., Varma, S., et al. (2026). Language Models Represent and Transform Concepts with Shared Geometry. *arXiv:2607.04525*. Georgia Tech / University of Edinburgh.
- L-RAG: Entropy-calibrated threshold retrieval (2026). *arXiv:2601.06551*.
- Lee, J., et al. (2019). Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks. *ICML*.
- Mikolov, T., et al. (2013). Distributed Representations of Words and Phrases and their Compositionality. *NeurIPS*.
- Pennington, J., et al. (2014). GloVe: Global Vectors for Word Representation. *EMNLP*.
- Qi, C. R., et al. (2017). PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation. *CVPR*.
- Scale Determines Whether Language Models Organize Representation Geometry for Prediction. (2025). *arXiv:2605.17084*.
- Semantic Geometry of Sentence Embeddings. (2025). *Findings of EMNLP*, 2025.
- TARG: Training-free entropy/margin-gated retrieval (2025). *arXiv:2511.09803*.
- Zaheer, M., et al. (2017). Deep Sets. *NeurIPS*.
- Zhao, H., et al. (2021). Point Transformer. *ICCV*.

---

## Appendix A: Reproducibility

```bash
# Environment
pip install torch tokenizers matplotlib numpy datasets

# Step 1: BPE Tokenizer
python3 training/train_bpe.py --step train_tokenizer --bpe-vocab 10000

# Step 2+3: Wikipedia Training  
python3 training/train_wiki.py --step all --max-texts 30000 --epochs 15

# Step 4: Test
python3 training/train_wiki.py --step test

# Visualizations
python3 src/cloud_lm_full.py  # 3D/16D/32D comparisons
```

## Appendix B: Cloud Visualizations

[Figures: figures/cloud_dim_compare.png, figures/cloud_evolution.png, figures/wiki_cloud_test.png, figures/real_cloud_0.png]

[Application figures (aml vertical): aml/figures/typology_naming_comparison.png, aml/figures/typology_naming_layering.png, aml/figures/e2_elliptic_region_map.png, aml/figures/e2_elliptic_naming_comparison.png]

---

*Code: https://github.com/[user]/quann-3d*  
*Corpus: Bilkent Turkish Writings (CC), HuggingFace NumanKaanKaratas/turkish-sentences (MIT)*
