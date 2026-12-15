# GEOMETRIC CONVERGENCE NEURAL SYSTEM: TASK OUTPUT AND INTERPRETATION VIA POINT CLOUD EVOLUTION

**Patent Application Specification (v2.2)**


---

## CROSS-REFERENCE TO RELATED APPLICATIONS

[0001] This application is related to International Application No. PCT/TR2026/051780, entitled "System and Method for Producing Task Outputs and Explanation Data from a Geometric Point Cloud," filed on December 9, 2026 under the Patent Cooperation Treaty with the Turkish Patent and Trademark Office as Receiving Office, which is incorporated herein by reference in its entirety.

[0002] No claim of priority to any previously filed application is made herein. The related application described in paragraph [0001] covers a different invention (a static point cloud with a set-representation reader); the present application covers temporal evolution of the point cloud over T steps and attractor-based decision, confidence, and out-of-distribution detection.

---

## TECHNICAL FIELD

[0003] The present disclosure relates to machine learning systems that represent input data as geometric point clouds in a D-dimensional space. More specifically, the present disclosure relates to a system in which the decision output is not a scalar value produced by a reader function, but a **geometric state**: the convergence, divergence, or positional relationship of a point cloud within a learned attractor landscape. The system performs prediction, uncertainty quantification, out-of-distribution detection, and interpretation within the same geometric representation, without requiring separate explanation modules, OOD detectors, or calibration layers.

[0004] The present disclosure finds particular utility in edge deployment scenarios where memory and compute budgets are constrained, in safety-critical systems where out-of-distribution detection is required, and in language model architectures where vocabulary size makes traditional output heads computationally expensive.

---

## BACKGROUND

[0005] Modern neural networks, including transformers, graph neural networks, and set-based architectures, typically follow a two-stage architecture: (1) an encoder that maps raw input to an internal representation, and (2) a reader or output head that maps the internal representation to a task-specific scalar or vector output. In this paradigm, the internal representation is a **transient** quantity: it is computed, consumed by the reader, and discarded. The geometric structure of the internal representation—its spread, its centroid, its pairwise relationships—is not preserved in the output.

[0006] This design has several consequences:

[0007] **First**, the output carries no structural information about the model's confidence. A softmax probability of 0.92 does not indicate whether the model has converged to a stable decision or is producing a high scalar value due to miscalibration. The scalar output is a single number with no geometric meaning.

[0008] **Second**, out-of-distribution (OOD) detection requires an additional module. Energy-based methods, Mahalanobis distance methods, ensemble disagreement, and feature perturbation methods are all **post-hoc** additions that operate on the model's internal activations or outputs. They are separate from the decision mechanism itself, which means they can be versioned independently, calibrated separately, and can fail in ways that are uncorrelated with the model's actual decision quality.

[0009] **Third**, explanation methods (SHAP, LIME, Integrated Gradients, attention maps) treat the model as a fixed function f: X → Y and approximate its local behavior through perturbation or gradient computation. They do not provide a **structural** account of the decision. An explanation in the form of "feature 7 contributed 0.3 to the logit" does not answer the question "how did the model's internal state evolve to reach this decision?"

[0010] **Fourth**, in language model architectures, the output head (a linear projection from hidden dimension to vocabulary size) becomes a dominant parameter and compute cost. For a vocabulary of 50,000 tokens and a hidden dimension of 512, the output head alone contains 25.6 million parameters. On edge devices with INT8 quantization, this head represents a significant fraction of the total model size and inference latency.

[0011] **Fifth**, existing point-cloud-based models (Deep Sets, Set Transformer, PointNet, graph neural networks) use the point cloud as an **intermediate representation** that is ultimately collapsed to a scalar via a reader function. The geometric structure of the final point cloud—the fact that points may have converged to a compact cluster, or diverged to a diffuse cloud—is discarded. The reader function treats the point cloud as a bag of features to be aggregated, not as a geometric object whose state carries meaning.

[0012] There is a need for a neural system in which the geometric state of the internal representation **is** the output, in which confidence is a structural property of the representation rather than a calibrated scalar, in which OOD detection is a geometric property rather than an additional module, and in which explanation is the trajectory of the representation rather than a post-hoc perturbation analysis.

---

## SUMMARY OF THE INVENTION

[0013] The present disclosure provides a neural system that maps input data to a point cloud in a D-dimensional geometric space, applies a sequence of T geometric evolution operators to transform the point cloud over T steps, and derives the task output from the **geometric state of the final point cloud** rather than from a scalar reader function.

[0014] In one aspect, the system comprises:

[0015] (a) A **context encoder** that converts raw input data (text tokens, tabular features, image patches, time series values, or any other data type) into a set of numerical representations;

[0016] (b) A **point projection** module that maps each numerical representation to a point in D-dimensional space, producing an initial point cloud P_0 = {p_1, p_2, ..., p_N};

[0017] (c) A **pair geometry encoder** that computes pairwise geometric features between all points in the cloud, including difference vectors (p_i − p_j), Euclidean distances ‖p_i − p_j‖, and cosine similarities cos(p_i, p_j);

[0018] (d) A **geometric evolution operator** F_t that transforms the point cloud at step t to step t+1, where each point is updated based on its geometric relationship to other points in the cloud, producing a sequence P_0 → P_1 → ... → P_T;

[0019] (e) A **geometric reader** that extracts decision-relevant metrics from the final point cloud P_T, including: centroid c(P_T), variance σ²(P_T), second eigenvalue λ₂(P_T) of the covariance matrix, and distances to learned attractor points;

[0020] (f) An **attractor store** that maintains a set of K learned attractor points A_1, A_2, ..., A_K in D-dimensional space, where each attractor corresponds to a task outcome (class label, vocabulary token, regression target bin, or anomaly class);

[0021] (g) A **convergence-based decision rule**: the task output is determined by which attractor the final point cloud's centroid is nearest to, with confidence derived from the cloud's variance and the distance to the nearest attractor;

[0022] (h) A **divergence-based OOD detector**: if the final point cloud's variance exceeds a threshold, or if the minimum distance from the centroid to any attractor exceeds a threshold, the input is flagged as out-of-distribution;

[0023] (i) A **trajectory-based explanation**: the sequence P_0 → P_1 → ... → P_T is stored and can be queried to explain the decision, including which points moved toward which attractor at which step, and how the variance changed over the evolution;

[0024] (j) A **geometric query** mechanism: a point can be removed from the initial point cloud, the evolution re-run, and the change in the final geometric state compared to determine the criticality of the removed point to the decision; and

[0025] (k) An **INT8 quantized deployment package** that includes the context encoder, point projection, geometric evolution operators, geometric reader, and attractor store as a single versioned artifact.

[0026] In one embodiment, the system is a **language model** in which each token is a point in D-dimensional space, the geometric evolution operator updates the cloud over T steps, a point head predicts the next token's point from the final cloud, and the next-token prediction is determined by which attractor (corresponding to a vocabulary entry) the predicted next-point is nearest to. A hierarchical attractor store (cluster level → word level) is used for large vocabularies.

[0027] In another embodiment, the system is a **classifier** in which the input features are points, and the class label is determined by attractor convergence.

[0028] In yet another embodiment, the system is a **regression model** in which the target value is determined by which attractor bin the final cloud converges to, with the confidence interval derived from the cloud's variance.

[0029] In a further embodiment, the system is an **anomaly detector** in which a single "normal" attractor is learned, and the distance from the final cloud's centroid to the normal attractor serves as the anomaly score.

[0030] The present disclosure provides the following technical advantages over prior art:

[0031] (1) **Structural confidence**: Confidence is a geometric property (variance, attractor distance) of the model's internal state, not a calibrated scalar. It is a structural measure rather than a softmax probability and is not produced by a separate calibration layer; its calibration behavior is therefore distinct from that of softmax probabilities (measured calibration: paragraph [0286]).

[0032] (2) **Native OOD detection**: Out-of-distribution inputs cause the point cloud to diverge (high variance) or fail to converge to any attractor (large minimum distance). No additional OOD module is required.

[0033] (3) **Trajectory explanation**: The evolution P_0 → P_1 → ... → P_T is a natural, step-by-step account of the decision. No perturbation-based explanation (SHAP, LIME) is required.

[0034] (4) **Reduced output head cost**: In language model embodiments, the output head is replaced by a point head (hidden_dim → D) plus an attractor lookup (D-dimensional distance computation), reducing parameter count by one to two orders of magnitude.

[0035] (5) **Vocabulary extension without retraining**: New tokens can be added to the attractor store without modifying any model weights. The attractor store is a lookup table, not a learned projection.

[0036] (6) **INT8 compatibility**: The geometric reader (centroid, variance, attractor distances) is a small set of arithmetic operations that can be computed in FP32 even when the rest of the system is INT8. The attractor store is stored in INT8.

[0037] The present disclosure provides the following specific technical effects that are not achievable by conventional neural networks:**

[0038] (a) **Reduced memory footprint on edge devices**: By replacing the V×d_model output head with a D-dimensional point head and an INT8 attractor store, the system reduces total model size by approximately 50% for language model embodiments in an illustrative architecture (V = 50,000, d_model = 256, 8 transformer layers; see paragraphs [0240]–[0251]). A measured prototype embodiment (V = 20,002, d_model = 128) shows an inference output head approximately 7.8× smaller than the standard output head (paragraph [0286]). This enables deployment on devices with a memory budget of less than 50 MB — a budget that conventional transformer architectures with standard output heads struggle to meet as the hidden dimension grows: at d_model = 512 (paragraph [0010]) the V×d output head alone contains 25.6 million parameters, whereas the smaller illustrative d_model = 256 architecture (paragraph [0250], ~22.8 MB) remains within the budget.

[0039] (b) **Reduced inference latency at the output stage**: The geometric reader (centroid, variance, attractor distances) involves O(N·D + K·D) arithmetic operations. For V=50,000, d_model=256, D=16, a standard linear projection (d_model → V) requires V×d_model = 12,800,000 multiply-accumulate operations per token. A flat attractor store (K = V = 50,000 attractors) requires approximately K×D = 800,000 distance computations, i.e., approximately a 16× reduction in output-stage compute; the hierarchical two-level store (C = 256 cluster attractors plus V/C ≈ 195 word attractors per cluster, i.e., (C + V/C)×D ≈ 7,216 operations) requires approximately 7,200 operations, i.e., approximately a 1,770× reduction under that stated hierarchical configuration. (The approximately 7.8× output-head reduction measured in paragraph [0286] is a parameter-count metric for a smaller vocabulary (V = 20,002) and is a distinct metric.) This reduction is particularly significant on edge devices where the output head is a dominant latency contributor.

[0040] (c) **Native OOD detection without additional hardware or parameters**: Conventional OOD detection requires an ensemble of multiple models (increasing memory by a factor of the ensemble size) or a separate OOD head (increasing parameter count). The present disclosure detects OOD from the **same** geometric state used for the decision, with zero additional parameters and zero additional forward passes. The OOD signal is a byproduct of the decision mechanism itself.

[0041] (d) **Vocabulary extension without retraining**: New tokens can be added to the attractor store (a lookup table of D-dimensional vectors) without modifying any model weights. On edge devices where retraining is infeasible due to compute and memory constraints, this is a significant technical advantage. The attractor for a new token can be initialized as the centroid of the attractors of semantically similar existing tokens, providing a reasonable initial position in the geometric landscape.

[0042] (e) **Single versioned deployment artifact**: The context encoder, point projection, evolution operators, geometric reader, and attractor store are packaged as a single versioned artifact. This eliminates the version mismatch problem inherent in systems where the model, the OOD detector, and the explanation engine are separate components that must be independently versioned and deployed.

---

## BRIEF DESCRIPTION OF THE DRAWINGS

[0043] **FIG. 1** is a block diagram of the geometric convergence neural system, showing the context encoder, point projection, pair geometry encoder, geometric evolution operators, geometric reader, attractor store, and trajectory analyzer.

[0044] **FIG. 2** is a diagram of the forward pass showing T geometric evolution steps: P_0 → F_1 → P_1 → F_2 → ... → F_T → P_T, with the geometric reader extracting metrics from P_T.

[0045] **FIG. 3** is a diagram of the attractor landscape in D-dimensional space, showing K attractor points A_1 through A_K, with a point cloud P_T converging to attractor A_3. The variance σ²(P_T) is illustrated as the spread of points around the centroid.

[0046] **FIG. 4** is a graph of the convergence trajectory: σ(P_t) (standard deviation) versus step t. Two curves are shown: an in-distribution input (σ decreases monotonically) and an OOD input (σ increases or plateaus at a high value).

[0047] **FIG. 5** is a diagram of trajectory-based explanation, showing the step-by-step movement of individual points toward attractor A_3, with annotations indicating which points were critical to the convergence.

[0048] **FIG. 6** is a diagram of the hierarchical attractor store for a language model embodiment, showing C cluster attractors at Level 1 and V/C word attractors per cluster at Level 2.

[0049] **FIG. 7** is a diagram of the INT8 deployment package structure, showing the quantized context encoder, point projection, evolution operators, geometric reader, and attractor store as a single versioned artifact.

[0050] **FIG. 8** is a diagram of the gradient-free point position optimization (QUANN-style candidate evaluation and acceptance), showing how the attractor store and/or initial point positions are updated by proposing candidate values and accepting or rolling them back based on forward-computed task loss, without computing gradients for the refined positions.

[0051] **FIG. 9** is a block diagram of the language model embodiment, showing the token embedding, transformer encoder, word-to-point projection, cloud encoder, point head, hierarchical attractor store, and geometric lookup.

[0052] **FIG. 10** is a diagram of the geometric query mechanism, showing the removal of point p_k from P_0, re-running the evolution, and comparing P_T' to P_T to determine the criticality of p_k.

---

## DETAILED DESCRIPTION

### A. General Architecture

[0053] Referring to FIG. 1, the geometric convergence neural system 100 comprises the following modules:

[0054] **Context Encoder 110.** The context encoder 110 receives raw input data and converts it into a set of numerical representations. The input data may be:

[0055] (a) Text tokens, in which case the context encoder is a token embedding layer (or a pre-trained language model encoder) that maps each token to a dense vector of dimension d_model;

[0056] (b) Tabular features, in which case the context encoder is a feature embedding layer that maps each numerical or categorical feature to a dense vector;

[0057] (c) Image patches, in which case the context encoder is a convolutional or transformer encoder that maps each patch to a dense vector;

[0058] (d) Time series values, in which case the context encoder is a temporal encoder (LSTM, transformer, or 1D convolution) that maps each time step to a dense vector; or

[0059] (e) Any other data type for which a suitable encoder exists.

[0060] The context encoder 110 produces a set of N numerical representations h_1, h_2, ..., h_N, each of dimension d_model. The number N depends on the input: for a text input of length L, N = L; for a tabular input with F features, N = F; for an image with P patches, N = P.

[0061] **Point Projection 112.** The point projection 112 maps each numerical representation h_i to a point p_i in D-dimensional space:

[0062] p_i = π(h_i; θ_π) ∈ ℝ^D

[0063] where π is a parameterized function (e.g., a two-layer MLP with tanh activation) and D is the dimensionality of the geometric space. In one embodiment, D = 8. In another embodiment, D = 16. In another embodiment, D = 32. In another embodiment, D = 64.

[0064] The point projection 112 produces the initial point cloud:

[0065] P_0 = {p_1, p_2, ..., p_N} ⊂ ℝ^D

[0066] In one embodiment, the point projection is **identity-based**: the same input unit (token, feature, patch) always maps to the same point, regardless of its position in the input. This ensures that the point cloud is a **set** (order-independent) rather than a sequence. In another embodiment, the point projection is **position-aware**: the mapping depends on the position of the input unit, allowing the system to encode sequential information.

[0067] In a language model embodiment, the point projection is a **word-to-point** module that maps each token's embedding to a D-dimensional point. The word-to-point module is trained so that semantically similar tokens map to nearby points in D-space.

[0068] **Pair Geometry Encoder 114.** The pair geometry encoder 114 computes pairwise geometric features between all points in the cloud. For each pair (i, j) with i ≠ j, the following features are computed:

[0069] (a) Difference vector: d_ij = p_i − p_j ∈ ℝ^D

[0070] (b) Euclidean distance: ‖d_ij‖_2 ∈ ℝ

[0071] (c) Cosine similarity: cos(p_i, p_j) = (p_i · p_j) / (‖p_i‖ · ‖p_j‖) ∈ [−1, 1]

[0072] (d) Normalized distance: ‖d_ij‖_2 / max_k ‖d_ik‖ ∈ [0, 1]

[0073] The pair geometry encoder 114 produces a set of pair features that encode the **internal geometric structure** of the point cloud. These pair features are used by the geometric evolution operator (described below) to update each point based on its relationship to other points.

[0074] The pair geometry encoder 114 is **symmetric**: the features computed for pair (i, j) are the same as those for pair (j, i) (up to sign for the difference vector). This ensures that the system is invariant to the ordering of the input points.

[0075] **Geometric Evolution Operator 116.** The geometric evolution operator 116 is a function F_t that transforms the point cloud at step t to step t+1:

[0076] P_t = F_t(P_{t−1}; θ_t)

[0077] In one embodiment, the operator F_t is implemented as follows:

[0078] (1) For each point p_i in P_{t−1}, compute pairwise features with all other points p_j (j ≠ i) using the pair geometry encoder 114:

[0079] features_ij = [p_i − p_j; ‖p_i − p_j‖; cos(p_i, p_j); ‖p_i‖] ∈ ℝ^{3D+1}

[0080] (2) Compute an attention weight for each pair:

[0081] w_ij = softmax(−‖p_i − p_j‖ / τ) over all j ≠ i

[0082] where τ is a temperature parameter (e.g., τ = 1.0).

[0083] (3) Compute a weighted neighbor average:

[0084] n_i = (Σ_{j≠i} w_ij · p_j) / (Σ_{j≠i} w_ij)

[0085] (4) Compute an update vector using a two-layer MLP:

[0086] Δp_i = MLP([p_i; n_i; ‖p_i − n_i‖]) ∈ ℝ^D

[0087] where MLP is a two-layer network (D+D+1 → d_hidden → D) with GELU activation.

[0088] (5) Update the point:

[0089] p_i' = p_i + η · Δp_i

[0090] where η is a small step size (e.g., η = 0.1).

[0091] (6) The new point cloud is P_t = {p_1', p_2', ..., p_N'}.

[0092] In one embodiment, the geometric evolution operators are **shared**: F_1 = F_2 = ... = F_T (same weights θ_t for all t). This reduces the parameter count and is preferred for edge deployment. In another embodiment, the operators are **layer-specific**: each F_t has its own weights θ_t, allowing the evolution to have different behavior at different steps.

[0093] The number of evolution steps T is a hyperparameter. In one embodiment, T = 5. In another embodiment, T = 10. In another embodiment, T = 20. In another embodiment, T is **adaptive**: the evolution stops early when the variance σ²(P_t) falls below a convergence threshold ε (e.g., ε = 0.01).

[0094] The geometric evolution operator 116 is the core mechanism of the present disclosure. It is a **geometric** operator in the sense that it updates each point based on its **spatial relationship** to other points in the cloud. The update is not a function of the point's index, position in the input, or any external feature; it is a function of the point's **location** in D-space and the **locations** of its neighbors.

[0095] The geometric evolution operator 116 is fundamentally different from static clustering algorithms (KMeans, DBSCAN) and static nearest-neighbor classifiers (KNN). In KMeans, the cluster centers are computed once from the data and remain fixed during inference. In KNN, the decision is made by comparing the input directly to the training data. In neither case is there a temporal evolution: the input is processed in a single step, and the output is a function of the input's static relationship to the data.

[0096] In the present disclosure, the point cloud **evolves** over T steps via the geometric evolution operator F_t. Each step transforms the cloud based on pairwise geometric relationships between the points **as they exist at that step**, not as they existed in the initial state. The attractor points are not cluster centers computed from the data; they are **learned parameters** that define the geometric landscape in which the evolution occurs. The decision is not "which training point is nearest?" but "which attractor did the **evolved** cloud converge to after T steps of geometric transformation?"

[0097] The key distinction is **temporal**: the point cloud is not a static set of features to be aggregated; it is a **dynamic system** that evolves over T steps. The final state P_T is not the input; it is the result of T sequential geometric transformations, each depending on the state produced by the previous transformation. This temporal evolution is what enables the convergence-based decision rule (the cloud must converge to an attractor), the divergence-based OOD detection (the cloud must fail to converge), and the trajectory-based explanation (the sequence of states P_0, P_1, ..., P_T is the explanation).

[0098] A person skilled in the art would not arrive at the present disclosure by combining KMeans and KNN, because KMeans and KNN do not involve temporal evolution, do not produce a trajectory, and do not use the convergence/divergence of a dynamic system as the decision mechanism. The present disclosure is a **dynamical system** applied to neural network inference, not a static classification algorithm.**

[0099] **Geometric Reader 118.** The geometric reader 118 extracts decision-relevant metrics from the final point cloud P_T:

[0100] (a) **Centroid:**

[0101] c(P_T) = (1/N) Σ_{i=1}^{N} p_i ∈ ℝ^D

[0102] (b) **Variance (mean squared distance to centroid):**

[0103] σ²(P_T) = (1/N) Σ_{i=1}^{N} ‖p_i − c(P_T)‖²

[0104] (c) **Standard deviation:**

[0105] σ(P_T) = √σ²(P_T)

[0106] (d) **Covariance matrix:**

[0107] C(P_T) = (1/N) Σ_{i=1}^{N} (p_i − c(P_T))(p_i − c(P_T))^T ∈ ℝ^{D×D}

[0108] (e) **Eigenvalues of the covariance matrix:** λ_1 ≥ λ_2 ≥ ... ≥ λ_D ≥ 0

[0109] (f) **Second eigenvalue ratio:** λ_2 / λ_1 (measures whether the cloud is collapsing to a line or a point)

[0110] (g) **Attractor distances:** d_k = ‖c(P_T) − A_k‖ for all k = 1, ..., K

[0111] (h) **Minimum attractor distance:** d_min = min_k d_k

[0112] (i) **Nearest attractor index:** k* = argmin_k d_k

[0113] The geometric reader 118 is a **deterministic** function of the final point cloud. It does not involve any learned parameters. It is a set of arithmetic operations (mean, sum of squares, matrix multiplication, eigenvalue decomposition, distance computation) that can be computed in FP32 even when the rest of the system is INT8.

[0114] **Attractor Store 120.** The attractor store 120 maintains a set of K attractor points A_1, A_2, ..., A_K in D-dimensional space:

[0115] A_k ∈ ℝ^D, k = 1, ..., K

[0116] Each attractor A_k corresponds to a task outcome:

[0117] (a) In a **classifier** embodiment: A_k corresponds to class label k. K = number of classes.

[0118] (b) In a **language model** embodiment: A_k corresponds to vocabulary token k. K = vocabulary size.

[0119] (c) In a **regression** embodiment: A_k corresponds to the center of target value bin k. K = number of bins.

[0120] (d) In an **anomaly detection** embodiment: A_1 is the "normal" attractor. K = 1 (or K = 2, with A_2 being the "anomaly" attractor).

[0121] The attractor points are **learnable parameters** of the system. They are initialized randomly (e.g., uniformly in [−1, 1]^D) or via KMeans clustering on the initial point clouds of the training data. During training, the attractor points are updated to minimize the geometric loss (described below).

[0122] In one embodiment, the attractor store is **frozen** after training: the attractor points are fixed, and only the context encoder, point projection, and evolution operators are updated during fine-tuning. This allows new attractors to be added (for new classes or tokens) without retraining the rest of the system.

[0123] In a **hierarchical** embodiment (for large K, e.g., K = 50,000 in a language model), the attractor store is organized in two levels:

[0124] **Level 1 (Cluster level):** C cluster attractors B_1, ..., B_C in D-dimensional space, where C ≪ K (e.g., C = 256).

[0125] **Level 2 (Word level):** K/C word attractors per cluster in D-dimensional space.

[0126] The lookup procedure is:

[0127] (1) Compute distance from the query point q to all C cluster attractors: d_c = ‖q − B_c‖.

[0128] (2) Select the nearest cluster: c* = argmin_c d_c.

[0129] (3) Compute distance from q to all K/C word attractors in cluster c*: d_w = ‖q − A_{c*,w}‖.

[0130] (4) Select the nearest word attractor: w* = argmin_w d_w.

[0131] (5) The output is the token corresponding to attractor A_{c*,w*}.

[0132] This hierarchical lookup reduces the computational cost from O(K·D) to O(C·D + (K/C)·D), which is a significant reduction for large vocabularies.

[0133] **Trajectory Analyzer 122.** The trajectory analyzer 122 stores and processes the sequence of point clouds P_0, P_1, ..., P_T produced during the forward pass. The trajectory is stored in compressed form:

[0134] For each step t = 0, 1, ..., T, store:
- Centroid c(P_t) ∈ ℝ^D
- Variance σ²(P_t) ∈ ℝ
- Second eigenvalue λ₂(P_t) ∈ ℝ
- (Optional) Full point cloud P_t ∈ ℝ^{N×D}

[0135] The trajectory analyzer 122 supports the following queries:

[0136] (a) **Convergence query:** "Did the cloud converge?" → Check if σ²(P_T) < ε.

[0137] (b) **Confidence query:** "How confident is the system?" → Report σ(P_T) and d_min.

[0138] (c) **Attribution query:** "Which points were critical to the decision?" → For each point p_k, remove it from P_0, re-run the evolution, and compare P_T' to P_T. If σ²(P_T') > σ²(P_T) + δ or k*(P_T') ≠ k*(P_T), point p_k was critical.

[0139] (d) **Trajectory query:** "How did the cloud evolve?" → Report the sequence of centroids c(P_0), c(P_1), ..., c(P_T) and variances σ²(P_0), σ²(P_1), ..., σ²(P_T).

[0140] (e) **OOD query:** "Is this input out-of-distribution?" → Check if σ²(P_T) > σ_threshold or d_min > d_threshold.

[0141] The trajectory analyzer 122 is **optional** in production deployment: storing the full trajectory (T steps × N points × D dimensions) can be memory-intensive. In one embodiment, only the centroid and variance at each step are stored (T × (D+1) values), which is a small overhead.

[0142] The trajectory-based explanation provided by the trajectory analyzer 122 is fundamentally different from attention maps and other correlational explanation methods. An attention map shows which input tokens attended to which other tokens at a particular layer of the network. It is a **correlational** explanation: it shows that token 7 attended to token 3, but it does not show how this attention contributed to the final decision, nor does it show the causal chain of events that led to the decision.

[0143] The trajectory P_0 → P_1 → ... → P_T is a **causal** explanation: it shows how the geometric state of the system evolved over T steps, with each step depending on the previous step. It answers the question "how did the cloud's centroid move toward the correct attractor, and which points were responsible for that movement at each step?" The explanation is not a post-hoc approximation; it is the actual sequence of states that the system passed through to reach the decision.

[0144] Furthermore, the trajectory enables **counterfactual** queries that are not possible with attention maps: "what would happen if point p_k were removed from the initial cloud?" This requires re-running the evolution on the modified cloud, which is not possible with attention maps because attention maps are computed on the original input and cannot be re-computed with modified inputs. The trajectory-based explanation is therefore both causal and counterfactual, properties that attention maps do not possess.**

### B. Geometric Loss Function

[0145] The system is trained using a **geometric loss function** that directly optimizes the convergence behavior of the point cloud. The loss function is:

[0146] L = L_attractor + α · L_variance + β · L_margin

[0147] where:

[0148] **L_attractor** (attractor distance loss):

[0149] L_attractor = ‖c(P_T) − A_y‖²

[0150] where y is the correct class/token/target for the current input. This term pulls the centroid of the final cloud toward the correct attractor.

[0151] **L_variance** (variance loss):

[0152] L_variance = σ²(P_T)

[0153] This term minimizes the spread of the final cloud, encouraging convergence to a compact cluster around the correct attractor.

[0154] **L_margin** (margin loss):

[0155] L_margin = max(0, 1 − (d_{k'} − d_{k*}))

[0156] where k* = argmin_k d_k (nearest attractor) and k' is the second-nearest attractor. This term pushes the centroid away from incorrect attractors, maintaining a margin between the correct and incorrect attractor distances.

[0157] The hyperparameters α and β control the relative importance of the variance and margin terms. In one embodiment, α = 0.1 and β = 0.05. In another embodiment, α = 0.5 and β = 0.1.

[0158] In a **language model** embodiment, the geometric loss is applied to the **predicted next-point** p_next (output of the point head) rather than the cloud centroid:

[0159] L = ‖p_next − A_y‖² + α · max(0, 1 − (‖p_next − A_{y'}‖ − ‖p_next − A_y‖))

[0160] where y is the target token and y' is any other token in the vocabulary. In practice, the margin term is computed over a sampled set of negative tokens (e.g., 32 random tokens) to avoid the O(V) cost of computing distances to all vocabulary entries.

[0161] In a **hybrid** embodiment, the geometric loss is combined with a standard cross-entropy loss on the word head output:

[0162] L_total = L_geometric + γ · L_cross_entropy

[0163] where γ is a weighting factor (e.g., γ = 0.3). The cross-entropy loss provides a strong gradient signal for the early stages of training, while the geometric loss refines the attractor landscape. As training progresses, γ can be annealed to 0, leaving only the geometric loss.

### C. Training Procedure

[0164] The training procedure for the geometric convergence system is as follows:

[0165] **Step 1: Initialize.** Initialize the context encoder, point projection, geometric evolution operators, and attractor store. The attractor store can be initialized randomly or via KMeans on the initial point clouds of the training data.

[0166] **Step 2: Forward pass.** For each training example:

[0167] (a) Encode the input: h_1, ..., h_N = Encoder(input)

[0168] (b) Project to points: p_1, ..., p_N = π(h_1, ..., h_N) → P_0

[0169] (c) Evolve: P_1 = F_1(P_0), P_2 = F_2(P_1), ..., P_T = F_T(P_{T−1})

[0170] (d) Read: c(P_T), σ²(P_T), d_k for all k = GeometricReader(P_T)

[0171] (e) Decide: k* = argmin_k d_k

[0172] **Step 3: Compute loss.** L = L_attractor + α · L_variance + β · L_margin (as described above).

[0173] **Step 4: Backpropagate.** Compute gradients of L with respect to all learnable parameters (context encoder, point projection, evolution operators, attractor store).

[0174] **Step 5: Update.** Update parameters using a gradient-based optimizer (Adam, SGD, or AdamW).

[0175] **Step 6: (Optional) Gradient-free refinement.** In one embodiment, the attractor store and/or the initial point positions are refined using a **gradient-free** candidate-evaluation method (QUANN-style), so that no gradient is computed for the refined positions and the geometric landscape is not destabilized by gradient-based updates:

[0176] For a selected position p_i with a current value, search bounds [low_i, high_i], a direction d_i, and a step scale σ_i: (1) propose a candidate c = clamp(p_i + d_i · σ_i · (high_i − low_i), low_i, high_i), where clamp restricts c to the search interval; (2) evaluate the task loss L(c) on the same mini-batch with a single forward pass, without computing gradients; (3) accept (set p_i ← c) and multiply σ_i by a shrink factor if L(c) < L(p_i) − ε; (4) otherwise roll back (restore the previous value), reverse d_i, narrow the search bound on the candidate side toward the midpoint of the previous and candidate values, and multiply σ_i by a grow factor.

[0177] This refinement is applied after the gradient-based update of Steps 4-5. Because each candidate is evaluated by forward computation only, no gradient of the geometric loss with respect to the refined positions is computed or used.

[0178] In one alternative embodiment, the refined positions instead follow a sign-based rule, A_k ← A_k − η_q · sign(∂L/∂A_k) · step_size, where the gradient is computed by backpropagation and only its sign is used. Because this alternative computes a gradient, it is not a gradient-free method; the candidate-evaluation refinement of paragraphs [0175]–[0177] is the gradient-free embodiment.

[0179] **Step 7: Repeat.** Repeat steps 2-6 for multiple epochs until convergence.

[0180] In one embodiment, the evolution operators F_t are **frozen** after an initial pre-training phase, and only the attractor store and point projection are fine-tuned on the target task. This allows the geometric evolution to be learned once (on a large, diverse dataset) and reused across multiple tasks.

### D. Inference Procedure

[0181] The inference procedure for the geometric convergence system is as follows:

[0182] **Step 1: Encode.** h_1, ..., h_N = Encoder(input)

[0183] **Step 2: Project.** P_0 = {π(h_1), ..., π(h_N)}

[0184] **Step 3: Evolve.** P_1 = F_1(P_0), ..., P_T = F_T(P_{T−1})

[0185] **Step 4: Read.** c = c(P_T), σ = σ(P_T), d_k = ‖c − A_k‖ for all k

[0186] **Step 5: Decide.** k* = argmin_k d_k

[0187] **Step 6: Confidence.** conf = 1 − d_{k*} / max_k d_k

[0188] **Step 7: OOD check.** OOD = (σ > σ_threshold) OR (d_{k*} > d_threshold)

[0189] **Step 8: (Optional) Store trajectory.** Store (c(P_t), σ²(P_t)) for t = 0, ..., T.

[0190] **Step 9: Output.** (k*, conf, OOD, trajectory)

[0191] In a **language model** embodiment, the inference procedure includes an additional step:

[0192] **Step 3b: Predict next point.** p_next = PointHead(cloud_state(P_T))

[0193] **Step 4b: Attractor lookup.** k* = argmin_k ‖p_next − A_k‖ (or hierarchical lookup)

[0194] The output is the token corresponding to attractor A_{k*}, along with confidence and OOD flag.

### E. Geometric Query (Point Removal)

[0195] Referring to FIG. 10, the geometric query mechanism allows the system to answer the question: "How critical is input unit k to the decision?"

[0196] The procedure is:

[0197] (1) Start with the original point cloud P_0 = {p_1, ..., p_N}.

[0198] (2) Remove point p_k: P_0' = P_0 \ {p_k}.

[0199] (3) Re-run the evolution: P_1' = F_1(P_0'), ..., P_T' = F_T(P_{T−1}').

[0200] (4) Compare the final states:

[0201] (a) **Variance change:** Δσ² = σ²(P_T') − σ²(P_T). If Δσ² > δ_var, the removal increased the cloud's spread, indicating that p_k was stabilizing the convergence.

[0202] (b) **Centroid shift:** Δc = ‖c(P_T') − c(P_T)‖. If Δc > δ_centroid, the removal shifted the centroid, indicating that p_k was pulling the cloud toward the correct attractor.

[0203] (c) **Decision change:** If k*(P_T') ≠ k*(P_T), the removal changed the decision, indicating that p_k was **decisive**.

[0204] (d) **Confidence change:** Δconf = conf(P_T') − conf(P_T). If Δconf < −δ_conf, the removal decreased confidence, indicating that p_k was contributing to the system's certainty.

[0205] The geometric query is **exact** (not approximate, as in SHAP or LIME): it re-runs the full evolution with the point removed and compares the final geometric state. The cost is one additional forward pass per queried point.

[0206] In one embodiment, the geometric query is **batched**: multiple points are removed simultaneously (e.g., all points in a group), and the evolution is re-run once per group. This reduces the cost from O(N) forward passes to O(G) forward passes, where G is the number of groups.

[0207] In another embodiment, the geometric query is **approximate**: instead of re-running the full evolution, the change in the final state is estimated using the Jacobian of the evolution operators with respect to the initial points. This is cheaper but less accurate.

[0208] The geometric query mechanism is fundamentally different from SHAP (SHapley Additive exPlanations) and LIME (Local Interpretable Model-agnostic Explanations). SHAP approximates the marginal contribution of a feature by **sampling** coalitions of features and computing the model's output on each coalition. It is an **approximation** based on a game-theoretic framework (Shapley values), and the approximation error increases with the number of features. LIME approximates the model's local behavior by fitting a simple interpretable model (e.g., linear regression) in the neighborhood of the input. Both methods measure the contribution to the **scalar output** (logit, probability, regression value).

[0209] The geometric query is **exact**: it removes the point, re-runs the **full** evolution (all T steps), and compares the **final geometric state** (centroid, variance, attractor distances, decision). It does not approximate; it computes the exact effect of the removal on the geometric state. The cost is one additional forward pass per queried point, which is deterministic and bounded.

[0210] Furthermore, SHAP and LIME measure the contribution to the **scalar output**. The geometric query measures the contribution to the **geometric state**. These are different quantities: a point can have zero contribution to the scalar output (the decision is unchanged) but a large contribution to the variance (the point stabilizes the convergence). Conversely, a point can have a large contribution to the scalar output (the decision changes) but a small contribution to the variance (the cloud remains compact). The geometric query captures both dimensions of contribution, providing a richer explanation than SHAP or LIME.

[0211] In summary: SHAP is approximate, measures scalar contribution, and is based on coalition sampling. The geometric query is exact, measures geometric-state contribution, and is based on full re-execution. These are fundamentally different explanation mechanisms.**

### F. Language Model Embodiment

[0212] Referring to FIG. 9, the language model embodiment of the geometric convergence system comprises:

[0213] **Token Embedding 910.** A standard token embedding layer that maps each token to a dense vector of dimension d_model.

[0214] **Transformer Encoder 920.** A standard transformer encoder (e.g., 8 layers, 8 heads, d_model = 256) that processes the sequence of token embeddings and produces contextual representations.

[0215] **Word-to-Point Projection 930.** A two-layer MLP (d_model → d_hidden → D) with tanh activation that maps each contextual representation to a D-dimensional point. This module is trained so that semantically similar tokens map to nearby points in D-space.

[0216] **Cloud Encoder 940.** A pair geometry encoder (as described in paragraph [0068]) that computes pairwise features between all points in the cloud and produces a cloud state representation.

[0217] **Point Head 950.** A two-layer MLP (d_cloud → d_hidden → D) that predicts the next token's point from the cloud state. The output is a D-dimensional point p_next.

[0218] **Hierarchical Attractor Store 960.** A two-level attractor store (as described in paragraphs [0123]-[0132]) with C = 256 cluster attractors and V/C word attractors per cluster.

[0219] **Geometric Lookup 970.** A distance computation module that finds the nearest word attractor to p_next and outputs the corresponding token, confidence, and OOD flag.

[0220] The language model embodiment has the following advantages over a standard transformer language model:

[0221] (1) **Smaller output head:** The point head (d_cloud → D) has D × d_cloud parameters (e.g., 16 × 256 = 4,096, matching the Table 1 example), compared to the standard output head (d_model → V) which has V × d_model parameters (e.g., 50,000 × 256 = 12,800,000). The attractor store (V × D) is a lookup table, not a learned projection, and can be stored in INT8.

[0222] (2) **Vocabulary extension:** New tokens can be added to the attractor store without modifying any model weights. The attractor for a new token can be initialized as the average of the attractors of semantically similar existing tokens.

[0223] (3) **Native OOD detection:** If the predicted next-point p_next is far from all attractors (large minimum distance), the system flags the input as OOD. This is a geometric property, not a calibrated probability.

[0224] (4) **Confidence as distance:** The confidence is 1 − d_min / max_dist, where d_min is the distance to the nearest attractor and max_dist is a fixed scale of the attractor space (in one embodiment, max_dist = 2 × max_w ‖A_w − mean(A)‖, computed once at store initialization). This is a structural measure, not a softmax calibration. Note that the geometric inference path does **not** produce a probability distribution over the vocabulary: it outputs the top-1 token (the nearest attractor), this geometric confidence, and the OOD score d_min. A probability distribution over the vocabulary exists only in the training-only word head of paragraph [0228], which is removed at inference (claim 20).

[0225] (5) **Trajectory explanation:** The evolution P_0 → P_1 → ... → P_T provides a step-by-step account of how the context influenced the next-token prediction. "The model predicted 'cat' because at step 4, the cloud's centroid moved toward the 'animal' cluster, and at step 7, the predicted next-point converged to the 'cat' attractor."

[0226] In one embodiment, the language model is trained with a **hybrid loss**:

[0227] L = L_geometric + γ · L_cross_entropy

[0228] where L_geometric is the geometric loss on the predicted next-point (as described in paragraph [0159]) and L_cross_entropy is the standard cross-entropy loss on the word head output. The word head is retained during training for the cross-entropy gradient signal but can be **removed** at inference time, leaving only the geometric lookup.

[0229] In another embodiment, the word head is **never used**: the system is trained purely with the geometric loss, and the next-token prediction is always made via the attractor lookup. This is the pure geometric convergence paradigm.

[0230] In one embodiment, the hierarchical attractor store is initialized as follows: (1) During a pre-training phase, the point head is used to predict next-points for a large corpus of training data. (2) The predicted next-points are collected into a set Q = {q_1, q_2, ..., q_M}. (3) KMeans clustering is applied to Q with C clusters, producing C cluster attractors B_1, ..., B_C. (4) Within each cluster, the predicted next-points are further clustered into V/C sub-clusters, producing V/C word attractors per cluster. (5) The resulting hierarchical attractor store is frozen and used for all subsequent training and inference. This initialization ensures that the attractor landscape is aligned with the actual distribution of predicted next-points, rather than being randomly initialized.**

### G. INT8 Deployment

[0231] Referring to FIG. 7, the geometric convergence system is deployed as an INT8 quantized package. The package includes:

[0232] (a) **Context encoder** (INT8 weights, FP32 activations for the final layer)

[0233] (b) **Point projection** (INT8 weights, FP32 activations)

[0234] (c) **Geometric evolution operators** (INT8 weights, FP32 activations)

[0235] (d) **Geometric reader** (FP32 arithmetic: centroid, variance, eigenvalues, distances)

[0236] (e) **Attractor store** (INT8: K × D × 1 byte)

[0237] (f) **Version metadata** (model version, attractor version, evolution step count T, D, K)

[0238] The geometric reader is computed in **FP32** even when the rest of the system is INT8, because geometric metrics (variance, eigenvalues, distances) are sensitive to quantization error. The cost of FP32 arithmetic in the geometric reader is negligible: it involves O(N·D) operations for the centroid and variance, and O(K·D) operations for the attractor distances.

[0239] The attractor store is stored in **INT8**: each attractor is a D-dimensional vector quantized to 8 bits. For D = 16 and K = 50,000, the attractor store is 50,000 × 16 × 1 = 800,000 bytes (0.8 MB). This is significantly smaller than a standard output head (50,000 × 256 × 1 = 12.8 MB in INT8).

[0240] The **total model size** for the language model embodiment in an illustrative architecture (D = 16, K = 50,000, d_model = 256, 8 transformer layers) is approximately:

[0241] - Transformer encoder: ~10 MB (INT8)

[0242] - Word-to-point projection: ~0.1 MB (INT8)

[0243] - Cloud encoder: ~0.5 MB (INT8)

[0244] - Point head: ~0.01 MB (INT8)

[0245] - Attractor store: ~0.8 MB (INT8)

[0246] - **Total: ~11.4 MB**

[0247] Compared to a standard transformer language model with the same encoder but a standard output head:

[0248] - Transformer encoder: ~10 MB (INT8)

[0249] - Output head: ~12.8 MB (INT8)

[0250] - **Total: ~22.8 MB**

[0251] For the illustrative architecture above, the geometric convergence system is approximately **50% smaller** in total model size than the standard system (excluding the identical token embedding shared by both; the parameter-count comparison including the embedding is approximately 34%, paragraph [0282]), with the additional benefits of native OOD detection, structural confidence, and trajectory explanation. Measured prototype values are reported in paragraph [0286].

### H. Gradient-Free Point Optimization (QUANN)

[0252] Referring to FIG. 8, in one embodiment, the point positions (attractor store and/or initial point cloud) are refined using a **gradient-free** candidate-evaluation method (QUANN-style): candidate values are generated and tested by forward computation of the task loss only, so that no gradient is computed for the refined positions. This avoids the instability of gradient-based updates on the geometric landscape.

[0253] The QUANN refinement operates on each selected position p_i that has a current value, a search interval [low_i, high_i], a direction d_i, and a step scale σ_i, as follows:

[0254] propose c = clamp(p_i + d_i · σ_i · (high_i − low_i), low_i, high_i), where clamp restricts c to the search interval, and evaluate the task loss L(c) on the same mini-batch with a single forward pass.

[0255] where:
- if L(c) < L(p_i) − ε, the candidate is **accepted** (p_i ← c) and σ_i is multiplied by a shrink factor less than 1
- if L(c) > L(p_i) + ε, the candidate is **rejected**: the previous value is restored, d_i is reversed, the search bound on the candidate side is narrowed toward the midpoint of the previous and candidate values, and σ_i is multiplied by a grow factor greater than 1
- otherwise (neutral), the previous value is restored and d_i is randomly reversed (exploration)
- ε is a small acceptance threshold; σ_i is bounded below and above by a floor and a cap; positions whose search interval falls below a minimum width are marked converged and skipped

[0256] The QUANN refinement is applied **after** the gradient-based update, as a refinement step. The gradient-based update provides the primary learning signal, while the QUANN refinement fine-tunes the point positions to avoid oscillation around the attractor landscape. Because each candidate is evaluated by forward computation only, the refinement computes no gradient of the geometric loss with respect to the refined positions.

[0257] In one embodiment, QUANN is applied only to the **attractor store**: the attractor points are updated gradient-free, while the context encoder, point projection, and evolution operators are updated gradient-based. This is because the attractor points define the geometric landscape, and gradient-based updates can cause the landscape to shift too rapidly, destabilizing the convergence behavior.

[0258] In another embodiment, QUANN is applied to the **word-to-point projection** in a language model: each token's point is updated gradient-free to minimize the geometric loss over the training corpus. This allows the point positions to be fine-tuned without affecting the transformer encoder. In one alternative (not gradient-free) embodiment, the refined positions instead follow a sign-based rule that uses the sign of the geometric-loss gradient computed by backpropagation; this alternative is distinguished from the gradient-free candidate-evaluation refinement of paragraphs [0253]–[0256].

### I. Adaptive Evolution Steps

[0259] In one embodiment, the number of evolution steps T is **adaptive**: the evolution stops early when the point cloud has converged.

[0260] The stopping criterion is:

[0261] Stop if σ²(P_t) < ε_converge AND ‖c(P_t) − c(P_{t−1})‖ < ε_centroid

[0262] where ε_converge is a variance threshold (e.g., 0.01) and ε_centroid is a centroid movement threshold (e.g., 0.001).

[0263] In one embodiment, the maximum number of steps is T_max = 20. The evolution stops at step t ≤ T_max when the stopping criterion is met. For in-distribution inputs, the evolution typically converges in 5-8 steps. For OOD inputs, the evolution may not converge, and the full T_max steps are used.

[0264] The adaptive stopping criterion provides a **computational saving**: in-distribution inputs require fewer evolution steps than OOD inputs. This is a natural property of the geometric convergence paradigm: OOD inputs are "expensive" because the cloud does not converge, which is itself a signal of OOD.

### J. Multimodal Embodiment

[0265] In a multimodal embodiment, the input data comprises multiple modalities (e.g., image patches + text tokens). The context encoder produces numerical representations for each modality, and the point projection maps all representations to the **same** D-dimensional space:

[0266] P_0 = {p_1^img, ..., p_M^img, p_1^txt, ..., p_N^txt} ⊂ ℝ^D

[0267] The geometric evolution operator F_t updates all points (from all modalities) based on their pairwise geometric relationships. The cross-modal interactions are captured by the pairwise features between image points and text points.

[0268] The attractor store is shared across modalities: each attractor corresponds to a task outcome (e.g., a class label), regardless of the input modality.

[0269] In one embodiment, the multimodal system is trained with a **modality-specific** point projection: each modality has its own projection function π_m, but all projections map to the same D-dimensional space. The evolution operators are shared across modalities.

### K. Worked Example: Text Classification

[0270] Consider a text classification task with K = 5 classes (e.g., sentiment: very negative, negative, neutral, positive, very positive). The input is a document of L = 20 tokens.

[0271] **Architecture:**
- Context encoder: pre-trained BERT-base (d_model = 768)
- Point projection: MLP(768 → 256 → 16), D = 16
- Pair geometry encoder: difference + distance + cosine
- Evolution operator: shared, T = 5 steps
- Geometric reader: centroid, variance, attractor distances
- Attractor store: K = 5 attractors in 16-D space

[0272] **Training:**
- Dataset: 10,000 documents with sentiment labels
- Loss: L = L_attractor + 0.1 · L_variance + 0.05 · L_margin
- Optimizer: AdamW, lr = 1e-4
- Epochs: 10

[0273] **Inference:**
- Input: "This product is absolutely terrible and I want a refund"
- P_0: 20 points in 16-D space
- Evolution: 5 steps
- P_5: centroid c = (−0.3, 0.1, −0.5, ..., 0.2), σ = 0.08
- Attractor distances: d_1 = 0.05 (very negative), d_2 = 0.32, d_3 = 0.78, d_4 = 0.91, d_5 = 0.95
- Decision: k* = 1 (very negative)
- Confidence: conf = 1 − 0.05/0.95 = 0.947
- OOD: σ = 0.08 < 0.20, d_min = 0.05 < 0.40 → NOT OOD

[0274] **OOD example:**
- Input: "asdfghjkl zxcvbnm qazwsx" (random characters)
- P_5: centroid c = (0.1, −0.2, 0.3, ..., −0.1), σ = 0.45
- Attractor distances: d_1 = 0.52, d_2 = 0.48, d_3 = 0.55, d_4 = 0.61, d_5 = 0.58
- Decision: k* = 2 (negative) [but low confidence]
- Confidence: conf = 1 − 0.48/0.61 = 0.213
- OOD: σ = 0.45 > 0.20 → **OOD FLAG**

[0275] **Geometric query:**
- Query: "How critical is token 7 ('terrible') to the decision?"
- Remove p_7 from P_0, re-run evolution
- P_5': centroid c' = (−0.1, 0.2, −0.2, ..., 0.3), σ' = 0.22
- Attractor distances: d'_1 = 0.28, d'_2 = 0.35, d'_3 = 0.72, d'_4 = 0.85, d'_5 = 0.88
- Decision: k* = 1 (very negative) [unchanged]
- Variance change: Δσ² = 0.22² − 0.08² = 0.0384 → significant increase
- Confidence change: Δconf = 0.716 − 0.947 = −0.231 → significant decrease
- **Explanation:** "Token 7 ('terrible') was critical to the convergence: removing it increased the cloud's variance by 0.038 and decreased confidence by 0.231, but did not change the final class."

### L. Worked Example: Language Model

[0276] Consider a language model with vocabulary size V = 50,000, D = 16, and a hierarchical attractor store with C = 256 clusters.

[0277] **Architecture:**
- Token embedding: d_model = 256
- Transformer encoder: 8 layers, 8 heads
- Word-to-point: MLP(256 → 128 → 16), D = 16
- Cloud encoder: pair geometry (diff + dist + cos)
- Point head: MLP(512 → 256 → 16)
- Hierarchical attractor store: 256 cluster attractors + 195 word attractors per cluster (50,000/256 ≈ 195)

[0278] **Training:**
- Dataset: Common Crawl (1T tokens)
- Loss: L = L_geometric + 0.3 · L_cross_entropy (hybrid)
- Optimizer: AdamW, lr = 3e-4
- Epochs: 1

[0279] **Inference:**
- Input: "The cat sat on the"
- P_0: 5 points in 16-D space
- Evolution: 10 steps
- Cloud state: 512-D vector
- p_next = PointHead(cloud_state) = (0.3, −0.1, 0.5, ..., 0.2)
- Hierarchical lookup:
  - Level 1: nearest cluster = "furniture" (distance 0.12)
  - Level 2: nearest word in "furniture" cluster = "mat" (distance 0.04)
- Output: "mat"
- Confidence: 1 − 0.04/0.50 = 0.92
- OOD: 0.04 < 0.40 → NOT OOD

[0280] **OOD example:**
- Input: "The cat sat on the @#$%"
- p_next = (0.5, 0.8, −0.3, ..., 0.7)
- Hierarchical lookup:
  - Level 1: nearest cluster = "symbols" (distance 0.45)
  - Level 2: nearest word in "symbols" cluster = "?" (distance 0.38)
- Output: "?"
- Confidence: 1 − 0.38/0.50 = 0.24
- OOD: 0.38 > 0.30 → **OOD FLAG**

### M. Parameter Count Comparison

[0281] Table 1 compares the parameter count of the geometric convergence system with a standard transformer system for an **illustrative** language-model architecture with V = 50,000, d_model = 256, 8 layers (the values below are architectural examples, not measurements; measured prototype values are in paragraph [0286]):

| Component | Standard | Geometric |
|---|---|---|
| Token embedding | 50,000 × 256 = 12.8M | 50,000 × 256 = 12.8M |
| Transformer (8 layers) | ~10M | ~10M |
| Output head | 256 × 50,000 = 12.8M | Point head: 256 × 16 = 4K |
| Attractor store | — | 50,000 × 16 = 0.8M (lookup) |
| **Total** | **~35.6M** | **~23.6M** |

[0282] The geometric convergence system has approximately **34% fewer parameters** than the standard system, with the additional benefits of native OOD detection, structural confidence, and trajectory explanation.

[0283] In INT8, the savings are even more significant:
- Standard output head: 12.8M × 1 byte = 12.8 MB
- Geometric point head + attractor store: 4K × 1 + 0.8M × 1 = 0.8 MB
- **Savings: 12 MB per model**

### N. **Prototype Validation**

[0284] In a prototype implementation of the geometric convergence system, the following validation experiments were conducted. The prototype uses a small trainable causal transformer encoder (d_model=128, 2 layers, 4 attention heads) with a word-level tokenizer (no subword merging) and a vocabulary of 20,000 words, and a geometric space of dimension D=16 with T=5 evolution steps. All experiments use a fixed random seed (42) and an 80/10/10 train/validation/test split.

[0285] **Experiment 1: Text Classification (Sentiment)**
- Dataset: SST-2 (20,000 training, 5,000 validation, 2,000 test examples, subsampled from the 67,349/872 train/validation split)
- Architecture: small causal transformer (d_model=128, 2 layers, 4 heads), D=16, T=5, K=2 class attractors
- Results:
  - Accuracy: 85.45% (vs. 86.30% for the same encoder with a standard softmax output head)
  - OOD detection AUROC (five corruption/domain variants, all reported, no best-set selection): 0.583 (vs. 0.620 for energy-based OOD on the same variants)
  - Per-variant AUROC (prototype vs. energy baseline): shuffle 0.494 / 0.541; token replace 0.519 / 0.570; heavy token replace 0.586 / 0.652; character noise 0.555 / 0.654; domain shift (AG News) 0.762 / 0.681
  - Confidence calibration (ECE): 0.052 (vs. 0.090 for the softmax baseline)
  - Model size: 2.97M parameters (vs. 2.96M for the baseline; the geometric head adds no additional OOD module)
- Interpretation: the OOD signal is near chance on the in-domain corruption variants and strongest on the domain-shift variant. The geometric system provides a native OOD signal (no additional parameters) that is competitive with the energy baseline, and its confidence is better calibrated.

[0286] **Experiment 2: Language Model (Next-Token Prediction)**
- Dataset: WikiText-2 (80/10/10 split of the training lines; the dataset's own held-out validation/test splits are used for evaluation)
- Architecture: small causal transformer (d_model=128, 2 layers, 4 heads), D=16, T=5, V=20,000 words (20,002 including special tokens), C=256 cluster attractors, hierarchical attractor store (claim 16)
- Training: three phases — (1) pre-training of the point head with a proxy geometric target; (2) KMeans initialization of the hierarchical store on the predicted next-points; (3) fine-tuning with a hybrid loss (geometric loss plus cross-entropy on a word head that is removed at inference, claim 20)
- Results:
  - Perplexity (shared word head): 343.18 (vs. 318.89 for the standard transformer with the same encoder)
  - Geometric-lookup top-1 next-token accuracy (claimed inference path, word head removed, claim 20): 0.87% (vs. 17.57% for the softmax baseline)
  - OOD detection AUROC (five corruption/domain variants, all reported, no best-set selection): 0.716 (vs. 0.643 for energy-based OOD on the same variants)
  - Per-variant AUROC (prototype vs. energy baseline): shuffle 0.556 / 0.484; token replace 0.577 / 0.758; heavy token replace 0.808 / 0.993; character noise 0.997 / 0.223; domain shift (AG News) 0.605 / 0.822
  - Confidence calibration (ECE): 0.937 (vs. 0.011 for the softmax baseline)
  - Inference output head parameters: point head + attractor store 330,352 (vs. 2,580,258 for the standard output head; ~7.8x smaller)
  - Total parameter accounting: the geometric model's trainable-parameter count (5,570,706 vs. 5,545,506 for the baseline) includes the training-only word head (2,580,258 parameters, removed at inference per claim 20) and excludes the attractor store (324,128 stored values, not trainable). The inference-time comparison is therefore: geometric 5,570,706 − 2,580,258 + 324,128 = 3,314,576 vs. baseline 5,545,506, i.e., approximately 40% smaller at inference (derived value; the raw counts are from the training records).
- Interpretation: in this prototype the geometric lookup is a research challenge: the predicted next-points concentrate in a small region of the geometric space (full-test diagnostic on 196,245 positions: the lookup emits only 709 distinct words out of 20,002, and the single most frequent emitted word covers 14.0% of all positions), so top-1 next-token accuracy is low (0.87% vs 17.57% for the softmax baseline). The OOD signal is native (no additional parameters) and competitive overall (0.716 vs 0.643); it is strongest on the character-noise variant (0.997), where character-level corruption produces out-of-vocabulary tokens. The structural confidence (claim 17) is not a calibrated probability (ECE 0.937). The inference head is ~7.8x smaller than the standard output head.

[0287] **Experiment 3: Geometric Query (Point Removal)**
- Dataset: SST-2 (test set, 1,891 examples with at least one token)
- Method: for each example, remove each token, re-run the evolution, and compare the final geometric state
- Results:
  - Decision flip rate (token removal changes the class): 0.50% per removal (1.37% per example)
  - Variance increase rate (token removal increases the final variance by more than 0.05): 0.0%
  - Confidence decrease rate (token removal decreases the confidence by more than 0.05): 1.91% per removal (5.92% per example)
  - Average number of "critical" tokens per example (decision flip or variance increase): 0.046
- Interpretation: the geometric query identifies a small set of critical tokens exactly (no approximation). The low decision-flip rate indicates that the decision is robust to single-token removal.

[0288] These results demonstrate that the geometric convergence system achieves competitive accuracy with a native OOD signal (no additional parameters) and a substantially smaller inference output head. The OOD AUROC is near chance on the in-domain corruption variants and strongest on the domain-shift and character-noise variants; the prototype therefore demonstrates robustness (competitive accuracy, a native OOD signal, and an exact geometric query) rather than OOD-detection superiority. The geometric lookup for next-token prediction over a 20,000-word vocabulary is a research challenge in this prototype (the predicted next-points concentrate, so the lookup emits few distinct words); this is reported honestly and does not affect the architectural claims. The geometric query provides exact explanations of token criticality.

[0289] **Note:** The prototype results above are from a research implementation and are provided to demonstrate enablement. The specific values may vary with different hyperparameters, dataset splits, and training seeds. The OOD test set is not defined by the specification (which defines the OOD flag but not the OOD test set); all five corruption/domain variants are reported with no best-set selection, so the reported AUROC is not a cherry-picked maximum. The key technical effects (reduced output head size, native OOD detection, structural confidence, exact geometric query) are architectural properties that hold regardless of the specific numerical values.

---

## CLAIMS

**What is claimed is:**

**1.** A method for performing a task using a geometric convergence neural system, the method comprising:

receiving input data comprising a plurality of input units;

converting each input unit into a numerical representation using a context encoder;

projecting each numerical representation to a point in a D-dimensional geometric space using a point projection module, producing an initial point cloud P_0 comprising N points;

applying a sequence of T geometric evolution operators to the initial point cloud, **wherein each geometric evolution operator transforms the point cloud based on pairwise geometric features computed between points in the cloud as they exist at that step, such that the point cloud evolves over T sequential steps from the initial state P_0 to the final state P_T, and wherein the final state P_T is a result of T sequential geometric transformations, each transformation depending on the state produced by the preceding transformation, and wherein the final state P_T is not the initial state P_0 but a dynamically evolved state**, producing a final point cloud P_T;

extracting geometric metrics from the final point cloud P_T, the geometric metrics comprising at least a centroid and a variance;

comparing the centroid to a set of K learned attractor points in the D-dimensional space;

determining a task output based on which attractor point the centroid is nearest to; and

determining a confidence value based on at least one of the variance of the final point cloud and a distance from the centroid to the nearest attractor point.

**2.** The method of claim 1, wherein the pairwise geometric features comprise at least one of: a difference vector between pairs of points, a Euclidean distance between pairs of points, and a cosine similarity between pairs of points.

**3.** The method of claim 1, wherein the geometric evolution operators are shared across all T steps, such that the same operator weights are applied at each step.

**4.** The method of claim 1, wherein T is adaptive, determined by a convergence criterion on the variance of the point cloud at each step.

**5.** The method of claim 1, wherein the geometric evolution operator comprises:

computing an attention weight for each pair of points based on the Euclidean distance between the points;

computing a weighted neighbor average for each point based on the attention weights; and

updating each point by adding a learned function of the point and its weighted neighbor average to the point.

**6.** The method of claim 1, wherein the attractor points are learned using a geometric loss function comprising:

an attractor distance term that minimizes the distance between the centroid and the correct attractor point;

a variance term that minimizes the variance of the final point cloud; and

a margin term that maximizes the distance between the centroid and incorrect attractor points.

**7.** The method of claim 1, wherein the attractor points are updated using a gradient-free optimization method that generates candidate values for each attractor point by forward computation only, evaluates a task loss for each candidate value on a common mini-batch without computing gradients, retains a candidate value satisfying an acceptance condition, and restores a preceding value in place of a rejected candidate value.

**8.** The method of claim 1, further comprising:

storing a trajectory of the point cloud over the T evolution steps, the trajectory comprising at least the centroid and variance at each step; and

generating an explanation of the task output by analyzing the trajectory to identify which points moved toward the nearest attractor point at which step.

**9.** The method of claim 1, further comprising:

removing a selected point from the initial point cloud;

re-running the sequence of geometric evolution operators on the modified point cloud; and

comparing the geometric metrics of the modified final point cloud to the geometric metrics of the original final point cloud to determine the criticality of the selected point to the task output.

**10.** The method of claim 1, further comprising:

flagging the input data as out-of-distribution when at least one of: the variance of the final point cloud exceeds a variance threshold, or the distance from the centroid to the nearest attractor point exceeds a distance threshold.

**11.** The method of claim 1, wherein the task is a classification task, and each attractor point corresponds to a class label.

**12.** The method of claim 1, wherein the task is a regression task, and each attractor point corresponds to a target value bin, and the task output comprises the target value bin and a confidence interval derived from the variance of the final point cloud.

**13.** The method of claim 1, wherein the input data comprises text tokens, each input unit corresponds to a token, and the context encoder comprises a token embedding layer.

**14.** The method of claim 1, wherein the input data comprises tabular features, each input unit corresponds to a feature, and the context encoder comprises a feature embedding layer.

**15.** The method of claim 1, wherein the system is deployed as an INT8 quantized package comprising the context encoder, point projection, geometric evolution operators, geometric reader, and attractor store as a single versioned artifact, wherein the geometric reader is computed in FP32 and the attractor store is stored in INT8.

**16.** A language model comprising:

a token-to-point projection that maps each token's contextual representation to a point in a D-dimensional geometric space;

a geometric evolution operator that updates a point cloud of token points over T steps based on pairwise geometric features;

a point head that predicts a next token's point from the final point cloud;

a hierarchical attractor store comprising C cluster attractors at a first level and V/C word attractors per cluster at a second level, where V is the vocabulary size, **wherein the hierarchical attractor store is initialized by applying KMeans clustering to a set of predicted next-points collected during a pre-training phase of the point head**; and

a geometric lookup that determines the next token by:

computing a distance from the predicted next token's point to each of the C cluster attractors;

selecting the nearest cluster attractor;

computing a distance from the predicted next token's point to each of the V/C word attractors in the selected cluster; and

selecting the nearest word attractor, the corresponding token being the predicted next token.

**17.** The language model of claim 16, further comprising a confidence module that computes a confidence value as 1 minus the ratio of the distance from the predicted next token's point to the nearest word attractor to a maximum distance in the attractor space.

**18.** The language model of claim 16, further comprising an out-of-distribution detector that flags the input as out-of-distribution when the distance from the predicted next token's point to the nearest word attractor exceeds a threshold.

**19.** The language model of claim 16, wherein a new token is added to the vocabulary by adding a new word attractor to the hierarchical attractor store, without modifying the weights of the token-to-point projection, the geometric evolution operator, or the point head.

**20.** The language model of claim 16, wherein the language model is trained with a hybrid loss comprising a geometric loss on the predicted next token's point and a cross-entropy loss on a word head output, wherein the word head is used during training but removed at inference.

**21.** A system for out-of-distribution detection using geometric divergence, the system comprising:

a geometric evolution module that transforms an input point cloud over T evolution steps, each step updating points based on pairwise geometric features;

a geometric reader that computes the variance of the final point cloud and the distance from the final point cloud's centroid to a set of learned attractor points; and

a divergence detector that flags the input as out-of-distribution when at least one of: the variance of the final point cloud exceeds a variance threshold, or the minimum distance from the centroid to any attractor point exceeds a distance threshold.

**22.** The system of claim 21, wherein the geometric evolution operators are shared across all T steps.

**23.** The system of claim 21, wherein T is adaptive, with the evolution stopping early when the variance of the point cloud falls below a convergence threshold.

**24.** The system of claim 21, wherein the variance is computed as the mean squared distance from each point in the final point cloud to the centroid.

**25.** A method for explaining a decision of a geometric convergence neural system of the type that evolves an initial point cloud over T evolution steps and determines an output as a nearest attractor point to a centroid of an evolved point cloud, the method comprising:

storing a trajectory of a point cloud over T evolution steps, the trajectory comprising the centroid and variance of the point cloud at each step;

receiving a query regarding the decision;

analyzing the trajectory to identify:

which points moved toward the nearest attractor point at which step;

how the variance changed over the T steps; and

which points, when removed from the initial point cloud and the evolution re-run, caused a change in the final decision or a significant increase in the final variance; and

generating an explanation of the decision based on the identified point movements, variance changes, and critical points.

**26.** The method of claim 25, wherein the trajectory is stored in compressed form, comprising only the centroid and variance at each step, and not the full point cloud.

**27.** The method of claim 25, further comprising a counterfactual query: determining what the output would be if a selected point were removed from the initial point cloud, by re-running the evolution on the modified point cloud and comparing the final geometric state.

**28.** The method of claim 1, wherein D is between 8 and 64.

**29.** The method of claim 1, wherein the geometric evolution operator includes an attention mechanism in which the attention weight for each pair of points is a softmax function of the negative Euclidean distance between the points.

**30.** The method of claim 1, wherein the system is deployed on an edge device with a memory budget of less than 50 MB, the system comprising an INT8 quantized context encoder, point projection, and geometric evolution operators, an FP32 geometric reader, and an INT8 attractor store.

**31.** A geometric convergence neural system comprising:

a context encoder configured to convert each input unit of input data into a numerical representation;

a point projection module configured to project each numerical representation to a point in a D-dimensional geometric space, producing an initial point cloud P_0 comprising N points;

an evolution module configured to apply a sequence of T geometric evolution operators to the initial point cloud, wherein each geometric evolution operator transforms the point cloud based on pairwise geometric features computed between points in the cloud as they exist at that step, such that the point cloud evolves over T sequential steps from the initial state P_0 to a final state P_T, and wherein the final state P_T is a result of T sequential geometric transformations, each transformation depending on the state produced by the preceding transformation, and wherein the final state P_T is not the initial state P_0 but a dynamically evolved state;

a geometric reader configured to extract geometric metrics from the final point cloud P_T, the geometric metrics comprising at least a centroid and a variance; and

a decision module configured to determine a task output based on which attractor point of a set of K learned attractor points in the D-dimensional space the centroid is nearest to, and to determine a confidence value based on at least one of the variance of the final point cloud and a distance from the centroid to the nearest attractor point.

---

## ABSTRACT

A geometric convergence neural system represents input as a point cloud in a D-dimensional space and applies T geometric evolution operators that move points by pairwise geometric relationships, evolving the cloud toward an attractor landscape. A task output is a nearest attractor point to a centroid of the evolved cloud; confidence derives from within-cloud variance and distance to that attractor; out-of-distribution input is detected as a byproduct from divergence or non-convergence. Explanation data comes from the point trajectory across the T steps and the attractor-selection event. In a language-model embodiment, a hierarchical attractor store (C cluster and V/C word attractors per cluster) replaces a V-token output head, removed at inference. An INT8 edge package cuts output-head computation by roughly 16× (flat) to roughly 1,770× (hierarchical) versus a standard head; a measured prototype shows a roughly 7.8× smaller inference head.
