# Shared Center Updates Create Routing Aliases in Activation Dictionaries

**Working manuscript · revised 7 September 2026**

## Abstract

High cross-seed agreement in activation dictionaries can hide substantial overlap within a single dictionary. We identify a mechanism that can produce this ambiguity. When selected centers—prototype points in activation space—move toward a common target, their separation contracts. In a learned dictionary, this can produce overlapping routing supports that appear to recur across random seeds.

We study this effect in Top-M local-linear activation dictionaries. We find that replacing shared center updates with nearest-winner updates sharply reduces within-run routing overlap. The difference persists when we match per-center occurrence counts, update weights, nominal effective sample size and the schedule of center updates. These controls distinguish the effect from differences in those update budgets, while leaving the geometry and dependence of the target populations coupled.

We replicate the effect using WikiText-103 activations from GPT-2 and Qwen2.5-0.5B, at two transformer depths each. Across five seeds and two matched-budget designs, shared updates produce greater sibling overlap in every model/layer setting. We also calibrate the overlap against an occupancy-conditioned null that repeats the search for the best sibling. The observed overlap exceeds every randomized realization at each tested checkpoint, showing that firing counts and candidate search do not reproduce it under this reference.

Together, we establish shared-target center learning as a reproducible source of routing aliases in the dictionaries we study. We show why cross-seed support agreement should be interpreted alongside overlap within the same dictionary, and provide a practical diagnostic for doing so. Our findings concern routing identity: they do not establish that overlapping entries perform the same computation.

## 1. Introduction

We use activation dictionaries to describe a language model in terms of smaller, potentially interpretable units. To understand whether these units recur reliably, we often compare dictionaries trained with different random seeds. A strong match can seem to suggest that we have recovered the same underlying feature.

That interpretation becomes difficult when several entries in one dictionary already respond to nearly the same inputs. A route in another run may match any of them. High agreement across runs then tells us that an input region recurs, but does not by itself identify a distinct computational unit.

We encountered this ambiguity in a Top-M local-linear dictionary. In our repaired evaluation, the nearest-support intersection over union (IoU) across runs was 0.848. The corresponding overlap with another entry in the same run was almost as high, at 0.843. We call these within-dictionary overlaps **routing aliases**: distinct entries cover nearly the same inputs, whether or not their local reconstruction maps agree.

We investigate how the center-update rule creates these aliases. Under shared updates, several selected centers learn from the same activation. Under nearest-winner updates, only the closest center learns from that activation, although routing can still select multiple entries. We compare these rules directly, then match their per-center update budgets to test whether the routing difference persists.

We make three main contributions:

1. **We connect center learning to routing ambiguity.** We show a large shared-versus-winner difference in within-run support overlap, and connect it to the contraction of centers toward a common target. The difference persists under two matched-budget controls in GPT-2 and Qwen2.5-0.5B, at two depths each and across five seeds.
2. **We show why support recurrence needs a within-run comparison.** In our original dictionaries, high cross-seed overlap coexists with almost equally high sibling overlap. We distinguish this support-based ambiguity from partition agreement and from agreement between local computations.
3. **We calibrate the diagnostic against occupancy and candidate search.** We randomize support matrices while preserving token and feature counts, then repeat the complete sibling discovery and scoring procedure. We also average exact discovery ties, so the held-out data never choose the matching sibling.

We report the boundaries of these findings alongside the positive results. Our synthetic controls show that reducing aliases need not increase partition agreement. Our reduced-width decoder runs do not establish a reconstruction advantage. These observations help separate a reproducible routing effect from broader claims about useful or unique features.

We build on classical competitive learning rather than introduce winner updates as a new primitive. Our contribution is the empirical connection between center adaptation, within-dictionary aliases and the interpretation of cross-seed correspondence.

## 2. Related work and scope

We place our work alongside research on the reliability of learned activation features. Paulo and Belrose [1] show that sparse autoencoders (SAEs) trained on the same activations can recover different feature sets. Leask et al. [2] challenge the completeness and atomicity of SAE dictionaries. Gerasimov et al. [3] study individually unstable features that occupy reproducible decoder subspaces. We focus on a related question: when support overlap is high, how much of that apparent recurrence is already available from another entry in the same dictionary?

We also draw on competitive and neighborhood learning. Neural gas [10], for example, updates multiple prototypes according to their distance ranks. Winner and multi-center adaptation therefore have substantial precedent. We study their consequences for support correspondence in our activation router; we do not introduce a new competitive-learning algorithm or provide a comprehensive benchmark of that literature.

Local geometric decompositions provide another point of comparison. Shafran et al. [4] use mixtures of factor analyzers to model activation regions and local variation. In classical factor analysis mixtures [5], the local low-rank structure and diagonal covariance belong to a likelihood model. We instead use a fixed-variance router with separately trained reconstruction maps. Our results therefore do not constitute a test of fitted Gaussian mixtures or their superiority to SAEs. Codebook features [6] offer a further related approach, using quantization bottlenecks during network finetuning.

We use a fixed-margin reference to calibrate support overlap. Preliminary work on null-calibrated SAE reproducibility [7] also considers matching choices and geometric, activation and functional controls. We make no priority claim for null calibration or assignment-based matching. Our contribution here is to apply an occupancy-conditioned reference to the full within-run sibling search and connect the resulting diagnostic to a tested center-learning mechanism.

## 3. Activation dictionaries and data

### 3.1 Representation and provenance

For our main cross-model experiments, we use the `wikitext-103-raw-v1` configuration of the Salesforce WikiText dataset [8]. We extract residual-stream activations from GPT-2 base and Qwen2.5-0.5B base. We use the official training split to learn the dictionaries, the validation split to discover correspondences and the test split to score them. Each extraction window stays within a single article. We describe the model versions, document selection and preprocessing in Section 4.8 and Appendix B.

For our initial experiments, we use an existing cache of 768-dimensional GPT-2 block-6 residual activations, containing 10 million training rows and 300000 validation rows. We refer to it as the **original GPT-2 cache**. We did not retain its original extraction command or source-document mapping, so we cannot establish its exact dataset revision or document-level split. We use this cache for the initial observation and follow-up controls; our cross-model result uses the separately documented WikiText extraction above.

We retain all activation dimensions and apply no PCA. For experiments on the original cache, we multiply activations by 0.13160744819701173. For the main extraction, we compute each layer's scale from training activations only.

### 3.2 Globally whitened Top-M local-linear dictionary

We represent each activation with a dictionary of K entries. In our original full-decoder experiments, K=3072. Each entry has a center \(\mu_k\), rank-r encoder and decoder matrices \(U_k,V_k\), with r=4, and a positive amplitude \(a_k\). In the main pre-resampling runs, all entries share the same diagonal variance vector \(v\). Routing selects the M=8 smallest scores

\[
q_k(x)=\sum_j (x_j-\mu_{kj})^2/v_j.
\]

The shared log-determinant in the historical Gaussian-inspired score does not affect ranking. Selected weights are unnormalized falloffs

\[
w_k(x)=\exp[-q_k(x)/(2d\tau)],\qquad \tau=0.1,
\]

and reconstruction is

\[
\widehat{x}=\sum_{k\in S_M(x)} a_k w_k(x)
\left[\mu_k+V_kU_k^\top(x-\mu_k)\right].
\]

We train U, V and the amplitudes to minimize squared reconstruction error, while updating centers through a minibatch exponential moving average (EMA). We detach routing and weights from the reconstruction gradients. We keep one fixed diagonal variance vector shared by all entries; we do not fit per-component covariances in the experiments reported here. We evaluate the original checkpoints before any later center resampling or variance reset.

For the all-selected update, define a weighted minibatch target

\[
m_k=\frac{\sum_b\mathbf{1}\{k\in S_M(x_b)\}w_k(x_b)x_b}
{\sum_b\mathbf{1}\{k\in S_M(x_b)\}w_k(x_b)}.
\]

A touched center updates as \(\mu_k\leftarrow(1-\alpha)\mu_k+\alpha m_k\), with \(\alpha=0.1\). Winner-only updates use the same formula restricted to each token's nearest route; the historical reconstruction still uses all eight routes.

### 3.3 Historical comparison and implementation limits

In our original comparison, we use three all-selected and three winner-only checkpoints at historical logged step 2000, before resampling. Because logging is zero-indexed after each update, this corresponds to 2001 completed optimizer updates. Initialization seeds differ, while data order and scale are held fixed. Initialization also changes the sampled initialization pool and its variance estimate; the historical treatment is broader than center selection alone.

In the original decoder training, we orthonormalize U by QR decomposition and discard R without compensating V. This can alter reconstruction after U drifts during optimization. We evaluate those checkpoints with the same decoder rule used during training. Section 5.7 measures this function change in new decoder runs; its contribution to overall optimization instability remains unresolved. It does not enter the pre-resampling router update equations, although reconstruction can affect checkpoint selection.

## 4. Evaluation and experimental design

### 4.1 Repaired historical evaluation

During the original training, we intended to select checkpoints using validation rows [0,100000), but a batching error extended that prefix to [0,114688). Earlier correspondence discovery began at row 100000 and therefore overlapped selection. We reevaluate the checkpoints on CPU and quantify the effect of numerical ties in Section 5.10. We retain the saved checkpoint choices and discover new mappings on [120000,200000), then score them on [200000,300000). We verify that these row ranges are disjoint. We had already used the scoring slice in exploratory audits, so we treat this as a repaired reanalysis rather than a fresh confirmatory holdout.

We report normalized squared reconstruction error, \(\mathrm{NMSE}=\sum\|\widehat{x}-x\|^2/\sum\|x\|^2\), and centered FVU with denominator \(\sum\|x-\bar{x}\|^2\). We distinguish these two normalizations throughout: NMSE measures error relative to activation energy, while centered FVU measures it relative to variation around the mean.

### 4.2 Correspondence and redundancy

We define a route's support as the set of activation rows on which its selected weight is nonzero. For two supports A and B, IoU is |A ∩ B| / |A ∪ B|: it is one for identical nonempty supports and zero for disjoint supports.

We require at least 20 discovery firings for eligibility. Nearest matching maximizes discovery support IoU; one-to-one matching maximizes the unweighted sum of discovery IoUs. Zero-overlap assignments have no evidential match. We freeze these mappings before scoring.

Our primary support aggregate divides the sum of source-support-weighted matched IoUs by **all source firing mass**. Unmatched units and discovery-ineligible units contribute zero. We report eligibility coverage alongside this score: it is the fraction of scoring firing mass belonging to discovery-eligible entries. This prevents rectangular assignments or missing candidates from disappearing silently from headline averages. The conservative all-source score can fall when coverage changes; it should always be read alongside coverage.

Within-run sibling matching uses the same discovery/scoring procedure with self-matches excluded. It quantifies ambiguity in support-based identity; it is not a calibrated statistical null or proof that local functions are identical. We also compare the partitions formed by assigning each activation to its nearest center. Adjusted Rand index (ARI) and adjusted mutual information (AMI) measure agreement between these partitions after adjustment for chance. We measure nearest-match reciprocity as the fraction of selected correspondences that also match back in the reverse direction. These scores are not interchangeable, and a larger ARI need not imply a larger support IoU.

We call an eligible entry a severe-overlap participant if it has at least one eligible sibling with discovery IoU of 0.95 or more. We report the fraction of eligible entries that meet this criterion. Graph components are connected groups, not necessarily cliques of pairwise equivalent supports. Exactly identical nonempty supports can have at most M members because only M routes are selected per token; near-overlap graph components can be larger through chains. M=1 sibling support overlap is zero by construction.

### 4.3 Center-update controls

We compare four rules at fixed update counts:

| Rule | Center targets | EMA coefficient |
|---|---|---|
| All selected | All Top-M routes | 0.1 |
| Winner only | Nearest route per token | 0.1 |
| Random one | One uniformly sampled Top-M route per token | 0.1 |
| All, alpha/M | All Top-M routes | 0.1/M |

Random-one retains the sampled route's falloff weight. A dedicated RNG separates update selection from minibatch sampling. The alpha/M condition is a nominal slower-update control, not an exact match of center exposures or responsibility mass. Winner-only and random-one select one route per token but may touch different numbers of centers per minibatch. We measure both how often each center is updated and how much weight it receives; the natural rules do not match these quantities exactly.

Routing and center learning can be isolated from U/V optimization before resampling. For our router-only experiments, we implement the same fixed-variance equations and check numerical agreement with the original updates. We hold reconstruction learning and center resampling out of these experiments. We use these experiments to study the routing mechanism; we evaluate reconstruction separately in the full-decoder controls.

### 4.4 Pilot, width and synthetic controls

In our pilot, we use K=256, M=8, batch 512, 1000 updates, and a fixed uniformly sampled 65536-row training pool. All 768 dimensions are retained. The pool and global diagonal variance are fixed across seeds; only initial center selection changes. Data sampling is with replacement from that pool. Three pilot seeds are followed, after inspection, by five unchanged-configuration seeds, 3–7. We report the sequential stages separately.

For the width check, we use K=3072 and three seeds with the same pool, batch size and update count. It matches historical width but not historical training budget, initialization or decoder optimization. Pilot discovery/scoring each use 8192 rows beginning at 120000/200000; the width check uses 16384 rows per split. These are subsets of an already explored validation cache, not new source corpora.

For the synthetic controls, we draw activations from 16 isotropic Gaussian clusters in 16 dimensions, with K=64, M=1/2/4/8, three seeds, batch 256 and 1000 updates. Discovery and scoring samples are drawn independently from the same generating distribution. This probes learning behavior under controlled geometry; we do not use its cluster structure as evidence of LLM semantics.

### 4.5 Earlier shuffled-row extraction and decoder controls

For our earlier two-layer replication, we use the same WikiText-103-raw-v1 source files as in the main study. We extract 65536 training activations, 8192 discovery activations from the validation split and 8192 scoring activations from the test split.

In this extraction, we shuffle nonempty source rows, prepend a BOS token to each row, concatenate their tokens and divide the result into 128-token windows. We capture GPT-2 block outputs at indices 6 and 8, before the final layer normalization. We use three seeds and the four natural update rules at K=256. We give the row-selection seeds in Appendix B.

We designed this replication after inspecting the original results. It tests another extraction and another layer within GPT-2, but its handling of context differs from our main document-contained study.

When we audited article boundaries, we found that 70.90% of training windows, 71.88% of discovery windows and 73.44% of scoring windows cross inferred article boundaries. No selected normalized article titles or selected normalized rows of at least 100 characters overlap across splits, but this does not establish comprehensive deduplication. We retain these results as exploratory evidence. We address the context issue in our main cross-model study by keeping every window within one article.

Separately, we train twelve full-decoder runs on the original fixed pool at K=256, r=4, M=8, batch 512 and 1000 updates, with matched initialization and minibatches across four rules for each of three seeds. We train U, V and the amplitudes with Adam, using an initial learning rate of 0.001, a 100-step warmup and cosine decay. We keep the variance fixed, disable resampling and update centers with the assigned rule.

 We evaluate the fixed final snapshot, not a reconstruction-selected checkpoint. We apply the original QR rule every 100 completed updates. On 32 current-minibatch rows we measure the immediate reconstruction change, and a temporary counterfactual compensates V when replacing U=QR by Q: V becomes VRᵀ. We retain the original QR rule during actual training. We use the compensated calculation only to measure its immediate effect.

### 4.6 Per-center matched-update controls

For our first matched-budget experiment, we use five seeds and the original pilot pool, K=256, M=8, batch 512 and 1000 updates. For each seed, we pair initialization and minibatches across six trajectories: two natural falloff-weighted references and two matched shared/winner pairs. At each update, each matched pair computes its own current shared Top-M and winner Top-1 candidate populations. For center k, the common quota is the smaller candidate count, capped at eight. Both arms sample that many occurrences without replacement within the center, or both skip if the quota is zero.

One pair uses uniform weights. The other uses the selected winner occurrences' falloff-weight multiset in both arms; the shared arm receives those weights attached to independently sampled shared candidates. Consequently, per-center occurrence counts, weight sums, squared-weight sums and nominal effective sample sizes, (sum w)²/sum(w²), match, as do the EMA coefficient and touched-update schedule.

The shared arm may reuse an occurrence across centers; the winner arm cannot.

Training minibatches themselves sample pool rows with replacement, so these budgets count occurrences rather than globally unique tokens.

The schedule depends jointly on the two trajectories, and transplanted shared weights no longer follow that arm's own distances. These are modified-mechanism controls. They test whether the population-assignment contrast persists beyond the matched budgets, not whether quota matching improves the natural algorithm. Actual displacement, target geometry and long-run token identities are not matched; they are potential mediators or remaining distinctions. In particular, overlap is not isolated from the locality of the target populations.

### 4.7 Occupancy-conditioned sibling reference

For each of the six historical checkpoints, we randomize the full repaired discovery and score incidence matrices independently, preserving every feature's support count and every token's eight nonzero routes. Curveball trades retain common neighbors of paired rows and uniformly repartition their non-shared neighbors [9]. Each sweep pairs rows in a random order. Four independently seeded mixing trajectories examine 0/1/5/10/20/40 sweeps. Ninety-nine further independently seeded replicas per checkpoint start from the observed matrices and run for 40 sweeps.

Every replica repeats eligibility filtering and best-sibling discovery among all eligible nonself candidates, then scores the frozen mapping on the randomized score matrix. Thus candidate-selection multiplicity is part of the reference, rather than approximated by comparison with a random sibling. We also retain discovery-selected and random-sibling scores. Observed full-slice statistics reproduce the saved repaired evaluation within 10⁻⁷.

This is a fixed-margin Monte Carlo reference. Mixing diagnostics assess numerical stability but cannot prove finite-time stationarity. Randomizing token incidence does not preserve geometry, document dependence or the realizability of supports by the router. Reference quantiles and exceedance counts therefore are not confidence intervals or exact document-level significance tests.

### 4.8 Prospectively specified document-contained cross-model study

For the main replication, we use GPT-2 base and Qwen2.5-0.5B base [11]. We select Qwen because it provides a second model family that we can evaluate on CPU; we choose it before observing its routing results. Zero-indexed block outputs 6/8 in GPT-2 and 13/17 in Qwen correspond to depth fractions 7/12 versus 14/24 and 9/12 versus 18/24. We pair these blocks by their fractional depth, without assuming that they represent the same computations. We run inference in float32 on CPU. We use each base model's tokenizer without a chat template or an added beginning-of-sequence token, and we do not quantize the weights.

The pinned model revisions are `607a30d783dfa663caf39e06633721c8d4cfcd7e` and `060db6499f32faf8b98477b0a26969ef7d8b9987`, respectively. This comparison does not isolate architecture from size, tokenization or pretraining.

We reconstruct WikiText articles from official split headers, preserve within-article order, and exclude articles represented in the earlier documented shuffled-row extraction. Each article supplies at most its first four complete 128-token windows; incomplete tails are discarded. There is no document splicing, padding or recycling.

Training/discovery/scoring contain 65536/8192/8192 activation rows from 129/16/17 articles. Both tokenizers select exactly the same article sets, although token identities and window contents differ. All windows stay within documents.

Selected splits have no overlapping normalized titles, exact normalized article text or exact normalized source rows of at least 128 characters. A sampled, nonoverlapping 64-word-shingle diagnostic finds no cross-split overlaps in the eligible pool; this is a limited diagnostic, not exhaustive near-duplicate detection. We give the local dataset identity in Appendix B. We do not know whether these articles also occur in the original activation cache or in the models' pretraining data.

We compute the scale and shared diagonal variance from training activations only. For each model/layer setting, we use K=256, M=8, batch 512, 1000 updates, seeds 100–104 and two CPU threads. All eight arms are retained: four natural controls from Section 4.3 and both matched pairs from Section 4.6. Data order and initialization are paired across conditions; there are 160 runs in total. Fixed final snapshots avoid reconstruction-based selection. These are router-only experiments, with no decoder optimization or resampling. We fix the models, layers, seeds, controls and primary endpoint before running this continuation. We do not externally register the protocol.

The primary sibling estimator explicitly averages exact discovery ties. For eligible source k, let T_k be all eligible nonself candidates maximizing discovery IoU. If n_k is its scoring support size, the reported statistic is

\[
A=\frac{\sum_{k\;\mathrm{eligible}} n_k\,|T_k|^{-1}
\sum_{j\in T_k}\mathrm{IoU}_{\mathrm{score}}(k,j)}{\sum_k n_k}.
\]

Sources with no valid candidate contribute zero.

Exact ties are identified by integer cross-multiplication of intersection/union counts; held-out values never choose the sibling. For the original studies, we retain the first-maximizer estimate and report its tie-sensitivity bounds in Section 5.10. For the cross-model study, we use the tie average throughout.

At each of the 40 natural shared/winner checkpoints, 99 independently seeded 40-sweep Curveball references repeat this tie-averaged procedure. The variable-degree kernel preserves every observed row and column degree, including any difference between selected routes and nonzero supports. Four independently seeded chains provide 20/40-sweep diagnostics, with one also checked at 0/1/5/10 sweeps. Nulls are checkpoint-specific; different widths, occupancy and support structure imply different reference levels.

### 4.9 Evidence units and study sequence

| Evidence stage | Population | Width; seeds | Decoder trained? | Interpretation |
|---|---|---|---|---|
| Historical reanalysis | Original GPT-2 cache | 3072; 3 per rule | Yes, saved checkpoints | Repaired exploratory comparison; original selection retained |
| Router pilot / follow-up / width check | Fixed pool from original cache | 256; 3 then 5 / 3072; 3 | No | Sequential mechanism controls |
| Synthetic mixture | Independent draws from 16 clusters | 64; 3 | No | Controlled boundary, not language-model evidence |
| Earlier two-layer extraction | Shuffled WikiText rows, GPT-2 | 256; 3 | No | Separate source files, often cross-article contexts |
| Reduced-width decoder | Original fixed pool | 256; 3 per rule | Yes | Fixed final endpoint and QR audit |
| Initial matched-budget study | Original fixed pool | 256; 5 per arm | No | Constructed causal controls; six arms |
| Clean cross-model continuation | Document-contained WikiText, two models × two depths | 256; 5 per arm | No | Prospective local protocol; eight arms |

Seed ranges are descriptive initialization variation on fixed document samples. Cross-seed ARI averages dependent seed pairs; repeated depths and models share text. Neither token counts nor the 40 positive matched contrasts constitute independent population replications. We do not report token-level confidence intervals or combine checkpoint null exceedances into a pooled significance test.

## 5. Results

### 5.1 The matched-budget contrast replicates across models and depths

<!-- BEGIN CROSS_MODEL_TABLE -->
| Model / block | Natural shared / winner IoU | Matched uniform shared / winner | Matched falloff shared / winner | Positive matched differences |
|---|---:|---:|---:|---:|
| GPT2 / 6 | 0.896 / 0.454 | 0.692 / 0.433 | 0.670 / 0.448 | 10 / 10 |
| GPT2 / 8 | 0.882 / 0.410 | 0.671 / 0.394 | 0.655 / 0.406 | 10 / 10 |
| QWEN / 13 | 0.772 / 0.367 | 0.591 / 0.343 | 0.579 / 0.375 | 10 / 10 |
| QWEN / 17 | 0.809 / 0.415 | 0.628 / 0.415 | 0.609 / 0.405 | 10 / 10 |
<!-- END CROSS_MODEL_TABLE -->

**Table 1.** Five-seed means of tie-averaged, all-source-mass held-out sibling IoU. The last column counts positive within-seed shared-minus-winner contrasts in the two matched designs, not independent statistical successes. Appendix A reports all eight arms, paired difference ranges, coverage and checkpoint-specific null summaries.

![Cross-model paired differences](figures/cross_model.svg)

**Figure 1.** Shared-minus-winner differences at each model/layer setting. Points show each initialization seed; bars show means. These are descriptive distributions, not confidence intervals. An [interactive companion](figures/cross_model.html) provides the mean contrasts.

We find a positive shared-minus-winner difference under both budget matches at every studied depth and seed. Across the four model/layer settings, the mean difference ranges from 0.214 to 0.278 for uniform weights, and from 0.203 to 0.250 for transplanted falloff weights. Even the smallest individual matched difference is positive, at 0.174. We give the complete paired ranges in Appendix A.

We verify identical paired occurrence counts and update schedules. The weight-multiset construction also matches nominal mass and effective sample size up to floating-point arithmetic. We therefore retain the routing contrast beyond these update budgets. We leave target geometry, token identities and dependence unmatched, so we do not attribute the difference to overlap alone.

We also find lower sibling IoU under natural winner updates than under random-one or slower shared updates at all four settings. Severe-overlap participation falls from 55.7–80.1% under natural shared updates to 1.2–5.8% under natural winner updates. Winner top-1 ARI exceeds all three natural controls at each setting. These jointly consistent diagnostics strengthen the real-activation result, while the synthetic reversal below prevents a universal ARI claim.

Eligibility coverage is 99.28–99.87% in the first three settings but 96.14–98.34% in Qwen block 17. The all-source denominator penalizes ineligible firing mass; it does not eliminate coverage as a contributor to differences. Absolute cross-model IoUs are not a performance ranking.

For natural shared updates, observed means are 0.7724–0.8963 versus checkpoint-averaged null means 0.04961–0.07044. For natural winner updates, they are 0.3666–0.4541 versus null means 0.07761–0.16115.

We observe zero exceedances among the 99 reference draws at each of 40 checkpoints, for 3960 draws in total. The per-checkpoint plus-one tail resolution is 0.01; we do not interpret it as an exact population p-value. In our mixing checks, the largest difference between the four-chain means at 20 and 40 sweeps is below 0.000759. This is an empirical stability check, not a proof of stationarity.

We find structured overlap under both learning rules relative to this reference. Because the randomization removes activation geometry and document dependence, we use it to assess occupancy and candidate search, not to establish redundant computation.

### 5.2 The historical ambiguity survives repaired evaluation

<!-- BEGIN HISTORICAL_TABLE -->
| Metric | All selected | Winner only |
|---|---:|---:|
| Reconstruction NMSE | 0.0994 | 0.0943 |
| Centered FVU | 0.1104 | 0.1047 |
| Nearest support IoU | 0.8483 | 0.6840 |
| Hungarian support IoU | 0.7731 | 0.6437 |
| Within-run sibling IoU | 0.8433 | 0.4065 |
| Top-1 ARI | 0.4539 | 0.6497 |
| Top-1 AMI | 0.7427 | 0.8340 |
| Nearest reciprocity | 0.4152 | 0.7566 |
<!-- END HISTORICAL_TABLE -->

**Table 2.** Means over three runs or three dependent seed pairs, on the repaired historical protocol. Support scores count all source firing mass. We average support scores symmetrically over the two matching directions; ARI, AMI and reciprocity use the three seed pairs within each condition.

![Repaired historical evaluation](figures/repaired_stability.svg)

**Figure 2.** We compare cross-run support overlap, within-run sibling overlap, partition agreement and reciprocity in the original checkpoints.

All-selected cross-run support agreement scarcely exceeds its same-run sibling agreement. Winner-only learning reduces aliases and raises top-1 agreement and reciprocity. However, both nearest and Hungarian support IoU decrease. We therefore do not claim that the intervention improves every measure of identity or that lower raw overlap is intrinsically desirable.

We measure lower mean reconstruction error in the original winner checkpoints on this slice. In these six checkpoints, the large alias reduction therefore does not come with higher mean error. We keep that observation specific to the saved runs, rather than infer a general fidelity advantage.

### 5.3 Nearest-winner updates differ from random-one and slower shared updates

<!-- BEGIN REAL_TABLE -->
| Study | Update | Sibling IoU | Severe participation | Top-1 ARI | Eligible score mass |
|---|---|---:|---:|---:|---:|
| K=256, pilot (3 seeds) | All selected | 0.897 | 82.6% | 0.464 | 100.0% |
| K=256, pilot (3 seeds) | Winner only | 0.458 | 7.2% | 0.648 | 99.4% |
| K=256, pilot (3 seeds) | Random one | 0.755 | 54.7% | 0.273 | 99.9% |
| K=256, pilot (3 seeds) | All, alpha/M | 0.757 | 56.9% | 0.417 | 100.0% |
| K=256, follow-up (5 seeds) | All selected | 0.896 | 80.7% | 0.401 | 100.0% |
| K=256, follow-up (5 seeds) | Winner only | 0.443 | 5.7% | 0.603 | 99.4% |
| K=256, follow-up (5 seeds) | Random one | 0.767 | 54.8% | 0.267 | 99.9% |
| K=256, follow-up (5 seeds) | All, alpha/M | 0.758 | 54.1% | 0.412 | 99.9% |
| K=3072 (3 seeds) | All selected | 0.678 | 47.1% | 0.405 | 85.9% |
| K=3072 (3 seeds) | Winner only | 0.360 | 2.8% | 0.548 | 88.7% |
| K=3072 (3 seeds) | Random one | 0.525 | 15.4% | 0.317 | 90.2% |
| K=3072 (3 seeds) | All, alpha/M | 0.635 | 30.5% | 0.428 | 88.4% |
<!-- END REAL_TABLE -->

**Table 3.** Router-only endpoints at 1000 updates. Sibling IoU uses held-out all-source mass; severe participation is defined on discovery supports. ARI is averaged over dependent seed pairs. K=256 pilot and follow-up stages are reported separately; K=3072 is the reduced-budget width check. None of these rows is a new full-decoder experiment.

![Control trajectories](figures/control_trajectories.svg)

**Figure 3.** Mean held-out sibling IoU through center learning. Initial centers and minibatches are paired across rules at a given seed. These are descriptive trajectories, without independence-based confidence bands.

Eligibility retains less mass at K=3072 than at K=256; absolute IoUs across widths therefore should not be compared as a stability ranking. We also check the ordering after conditioning on eligible mass and find the same ordering. The observed ordering distinguishes nearest-winner learning from simply selecting one route at random or reducing the shared EMA coefficient. It supports a role for winner-based assignment specialization under these configurations. It does not isolate all differences in effective update frequency, nor prove that any shared update must collapse.

### 5.4 Shared-target contraction supplies a sufficient mechanism

If two centers receive exactly the same weighted minibatch target m, then

\[
\mu_i'-\mu_j'=(1-\alpha)(\mu_i-\mu_j).
\]

We therefore obtain geometric contraction under repeated identical targets. We verify the identity numerically over 100 updates in float64.

This calculation is conditional on equal targets; actual nearby centers generally have different weights and target distributions.

The role of the experiments is to assess whether analogous co-routing behavior emerges under the real update rules.

Exact support duplication alone is not evidence that every component is computationally unnecessary. A co-routed cohort can sum several different low-rank maps. We retain the term routing alias, reserving claims of functional redundancy for direct operator and downstream intervention tests.

### 5.5 Synthetic geometry limits the claim

<!-- BEGIN SYNTHETIC_TABLE -->
| Update | Sibling IoU | Severe participation | Top-1 ARI |
|---|---:|---:|---:|
| All selected | 0.932 | 78.1% | 0.562 |
| Winner only | 0.839 | 43.8% | 0.527 |
| Random one | 0.889 | 67.7% | 0.628 |
| All, alpha/M | 0.921 | 78.6% | 0.579 |
<!-- END SYNTHETIC_TABLE -->

**Table 4.** Synthetic M=8 endpoint, three seeds. This is an important unfavorable result for a universal improvement claim.

![Synthetic boundary](figures/synthetic_boundary.svg)

Winner-only updates reduce sibling aliasing relative to all-selected updates in the synthetic study, but retain substantial overlap at M=8 and do not universally improve top-1 ARI. In this distribution, random-one can produce greater cross-seed top-1 agreement while retaining greater sibling overlap. Thus redundancy and partition reproducibility are separate properties, and the apparent repair is geometry-dependent.

At M=1, all four update rules coincide and distinct route supports are disjoint. This provides a structural control, not evidence that exclusive routing universally recovers the true features. The observed Top-M trends should not be interpreted without that constraint.

### 5.6 Earlier shuffled-row extraction supports the routing pattern

<!-- BEGIN FRESH_TABLE -->
| Layer | Update | Sibling IoU | Severe participation | Top-1 ARI | Eligible score mass |
|---|---|---:|---:|---:|---:|
| 6 | All selected | 0.895 | 80.9% | 0.494 | 100.0% |
| 6 | Winner only | 0.450 | 6.5% | 0.628 | 99.6% |
| 6 | Random one | 0.754 | 55.7% | 0.304 | 99.9% |
| 6 | All, alpha/M | 0.751 | 52.8% | 0.375 | 99.9% |
| 8 | All selected | 0.885 | 73.6% | 0.415 | 100.0% |
| 8 | Winner only | 0.411 | 4.5% | 0.623 | 99.6% |
| 8 | Random one | 0.725 | 41.3% | 0.232 | 99.9% |
| 8 | All, alpha/M | 0.755 | 50.5% | 0.429 | 99.9% |
<!-- END FRESH_TABLE -->

**Table 5.** Earlier shuffled-row source-split router replication, three seeds per layer, fixed 1000-update endpoints. Sibling IoU uses all source firing mass; eligibility is reported to expose coverage changes. Discovery is from the dataset validation split and scoring from its test split. ARI averages three dependent seed pairs.

![Earlier shuffled-row extraction](figures/fresh_replication.svg)

At both layers, winner-only learning yields substantially lower sibling overlap and severe participation than all-selected, random-one or slower-all learning. It also gives higher top-1 ARI in these settings. This strengthens the empirical routing mechanism beyond the original cache and layer, while this earlier study alone leaves model-level generalization and semantic relevance untested.

### 5.7 Full-decoder controls preserve the routing finding, not a fidelity advantage

<!-- BEGIN DECODER_TABLE -->
| Update | Initial NMSE mean | Final NMSE mean | Final NMSE seed range | Worse than initialization | Centered FVU | Sibling IoU | Top-1 ARI |
|---|---:|---:|---:|---:|---:|---:|---:|
| All selected | 0.535 | 0.572 | 0.243–0.966 | 2/3 | 0.636 | 0.889 | 0.493 |
| Winner only | 0.535 | 0.565 | 0.278–0.950 | 2/3 | 0.628 | 0.458 | 0.648 |
| Random one | 0.535 | 0.597 | 0.243–0.994 | 3/3 | 0.664 | 0.768 | 0.254 |
| All, alpha/M | 0.535 | 0.536 | 0.216–0.951 | 2/3 | 0.596 | 0.757 | 0.417 |
<!-- END DECODER_TABLE -->

We find that nine of twelve final NMSE values exceed their own initialization values: all four rules worsen in seeds 0 and 1, and random-one also worsens in seed 2. The zero-local-map initialization already reconstructs through routed centers, so comparison only against a zero-output baseline would miss this failure. This directly limits interpreting these runs as successful decoder learning. We do not identify QR as the sole cause.

**Table 6.** Reduced-width full-decoder endpoints on the historical cache, three seeds per rule. NMSE ranges are across individual seeds, not confidence intervals. All-source sibling IoU and cross-seed ARI use the fixed final snapshot; reconstruction was recomputed from saved checkpoints and agreed with recorded values within 10⁻⁶.

The routing ordering persists while local reconstruction maps are trained. However, final NMSE is high and varies strongly with seed. Winner-only is worse than all-selected on seed 0, and slower-all has the lowest mean NMSE. These runs do not support a general reconstruction-preservation or fidelity-superiority claim. Their short budget and reduced width also preclude direct comparison with the historical K=3072 fits.

Legacy QR measurably changes the represented function: the largest probed squared output change, normalized by input energy, is 0.0291. The largest immediate NMSE increase on a probe is 0.0703. Compensating V reduces the largest normalized squared output change across all probes to 2.51×10⁻¹⁴. This verifies a local implementation defect. It does not establish that QR explains the overall poor fits, and it does not test whether training with compensation would improve them.

### 5.8 The assignment-population effect persists with matched update budgets

<!-- BEGIN MATCHED_TABLE -->
| Budget protocol | Shared sibling IoU | Winner sibling IoU | Paired difference range | Shared / winner eligible mass |
|---|---:|---:|---:|---:|
| Natural falloff-weighted | 0.895 | 0.447 | 0.426–0.467 | 100.0% / 99.4% |
| Matched uniform weights | 0.697 | 0.421 | 0.238–0.308 | 99.8% / 99.5% |
| Matched falloff-weight multiset | 0.677 | 0.443 | 0.216–0.254 | 99.9% / 99.4% |
<!-- END MATCHED_TABLE -->

**Table 7.** Five-seed means at 1000 updates. Difference ranges are the smallest and largest within-seed shared-minus-winner differences, not confidence intervals. The natural references are newly run at the same CPU thread setting as the matched arms. All-source IoU is accompanied by eligibility coverage.

We retain higher sibling overlap under shared targets in every seed of both matched contrasts. Per-center occurrence-count differences and touched-schedule mismatches are exactly zero. Uniform-weight mass differences are zero; the largest floating-point discrepancy in either mass or squared mass for transplanted weights is 4.77×10⁻⁷. Approximately 38% of used minibatch occurrences serve multiple centers in each matched shared arm, versus zero in the paired winner arm; this is the time-and-seed mean of the per-batch reuse fraction, not a unique-token population estimate.

Matching attenuates the natural shared/winner contrast but does not remove it. This supports an assignment-population effect beyond update count, mass and nominal ESS under these constructed controls. The attenuation is not a mediation percentage: the matched rules also alter target sampling and, in the uniform case, weighting.

### 5.9 Occupancy and best-candidate selection do not explain the historical overlap

<!-- BEGIN NULL_TABLE -->
| Update | Seed | Observed sibling IoU | Null mean | Null 2.5–97.5% reference range | Exceedances / replicas |
|---|---:|---:|---:|---:|---:|
| all | 0 | 0.8418 | 0.00225 | 0.00213–0.00234 | 0 / 99 |
| all | 1 | 0.8381 | 0.00237 | 0.00224–0.00249 | 0 / 99 |
| all | 2 | 0.8500 | 0.00223 | 0.00211–0.00236 | 0 / 99 |
| winner | 0 | 0.4060 | 0.00397 | 0.00382–0.00410 | 0 / 99 |
| winner | 1 | 0.4061 | 0.00406 | 0.00392–0.00420 | 0 / 99 |
| winner | 2 | 0.4072 | 0.00414 | 0.00400–0.00425 | 0 / 99 |
<!-- END NULL_TABLE -->

**Table 8.** Per-checkpoint occupancy-conditioned null, with 99 replicas each. The central reference ranges describe randomized statistics conditional on each checkpoint's observed margins. They are not uncertainty intervals for model- or corpus-level effects.

![Matched budgets and occupancy reference](figures/matched_null.svg)

The observed sibling statistic is far above all 99 reference realizations for every historical checkpoint. For all-selected learning, mean observed IoU is 0.8433 versus mean null IoU approximately 0.0023. Winner-only overlap also remains well above its own null. Winner learning therefore reduces structured support overlap without eliminating it. This calibration rejects an occupancy-and-search-only explanation relative to the specified randomization; it does not rule out an explanation based on activation geometry.

Across independent diagnostics, the large decline occurs in the early randomization sweeps; the aggregate held-out statistic is stable at the checked 20–40-sweep scale. This is a practical diagnostic, not proof that every property of the chain has mixed. Zero exceedances among 99 replicas yield a plus-one Monte Carlo tail reference of 0.01 per checkpoint; we do not present it as an exact population p-value or multiply six dependent results into stronger evidence.

### 5.10 Pipeline and numerical sensitivity checks

We verify the recorded activation and source-file checksums, the intended number of runs and null replicas, article containment, and the equality of paired occurrence counts and update schedules. We also reload decoder checkpoints to check reconstruction values and compare evaluation precision below. These checks establish internal consistency; we do not present them as an independent reproduction.

On all 100000 historical scoring rows, float32-to-float64 endpoint reevaluation changes top-1 assignments for 4.36–5.93% of rows under shared updates, where exact float32 top-1 ties affect 5.33–7.06%. Shared Top-M support sets change on only 0.019–0.026% of rows. Mean shared ARI changes from 0.4539 to 0.4598; winner ARI remains 0.6497. Thus precise top-1 labels are sensitive near contracted centers, while the reported support-alias pattern is much less sensitive. This is an evaluation-precision check, not float64 retraining.

For the historical sibling estimator, averaging exact discovery ties gives 0.843295 for shared and 0.406482 for winner updates. Allowing any tied discovery maximizer yields aggregate held-out bounds 0.842611–0.843925 and 0.406424–0.406539, respectively. These bounds use held-out extrema only as a sensitivity diagnostic, never as an operational match-selection rule. They show that the headline historical contrast is not explained by that tie policy. The new cross-model primary estimator removes arbitrary tie ordering explicitly.

## 6. Discussion

### 6.1 What we learn about center updates

We find a consistent relationship between the center-update rule and routing overlap. Shared updates produce more aliases than nearest-winner updates in both model families and at both depths. We retain this difference when we match occurrence counts, weight multisets, EMA coefficients and the schedule of center updates. The result therefore extends beyond a simple difference in those update budgets.

We can explain one route to this behavior directly. If two centers receive the same target, their separation contracts by a factor of 1−alpha at each update. In the learned router, targets need not be identical, but the experiments show that shared assignment produces the predicted pattern of overlapping supports. We interpret contraction as a sufficient mechanism consistent with the evidence. Our controls do not separate target sharing from the locality and dependence of the chosen activations.

### 6.2 What we learn about apparent stability

We show that a high support match across runs can be ambiguous even when it is reproducible. In our original shared-update dictionaries, the cross-run IoU of 0.848 is only slightly above the within-run sibling IoU of 0.843. A match at that level therefore provides limited evidence that we have identified one distinct entry rather than a group of entries covering the same region.

We use the sibling diagnostic to make this ambiguity visible. We then ask whether occupancy and the search over many candidates could produce the same overlap. Our fixed-margin references preserve those ingredients and repeat the complete matching procedure. They do not reproduce the observed overlap, in either the original checkpoints or the cross-model study.

We therefore recommend interpreting support recurrence jointly with within-dictionary overlap and a clearly specified reference. We should also report partition agreement separately: in our original comparison, winner updates raise ARI while lowering both nearest and one-to-one support IoU. These metrics answer different questions about a dictionary.

### 6.3 What remains separate from routing identity

We do not equate co-routing with duplicate computation. Several entries can respond to the same inputs while contributing different local maps. To establish interchangeability, we would need to compare those maps and test substitutions in the language model.

We likewise do not infer a general reconstruction benefit from reduced overlap. Our reduced-width decoder runs often worsen relative to initialization, and our synthetic controls show that lower overlap can accompany lower ARI. We retain these outcomes because they define the scope of our contribution: we identify a reproducible source of routing ambiguity and a way to diagnose it, rather than a universally better decomposition.

## 7. Limitations and remaining validation

**Models and data.** We study two model families at two depths each, using one WikiText corpus and a fixed document sample. We use only the first few 128-token windows of each selected article. This gives us a controlled comparison, but does not establish the same effect at arbitrary layers, model scales, context lengths or corpora. We screen exact cross-split duplicates and a limited set of text shingles; we do not claim exhaustive near-duplicate detection or independence from pretraining data.

**Matched controls.** We match nominal per-center budgets through jointly determined quotas. These constructed controls change the natural learning rules, and we leave target geometry and token dependence unmatched. We therefore cannot attribute the remaining difference exclusively to shared targets rather than their locality or dependence.

**Reference distribution and uncertainty.** We randomize away activation geometry and document dependence in the occupancy null. We assess finite-time mixing empirically rather than prove stationarity. We report seed ranges and checkpoint-specific reference distributions as descriptive results. We do not treat dependent token observations, reused seed pairs or shared documents across models as independent replications.

**Decoder and functional scope.** We isolate routing in the main cross-model study. Our separate decoder controls use reduced width and only three seeds, with poor and variable reconstruction. We measure the immediate effect of the original QR rule but do not train a compensated-QR comparison. We consequently make no claim of robust fidelity improvement, interchangeable local computations or recovered semantic primitives.

**Study sequence and reproducibility.** We develop the initial diagnostics and controls after inspecting earlier results. We specify the cross-model continuation before its outcomes, but do not externally register it or conduct a blinded independent replication. We also lack the original cache's extraction record. We provide the main experiment's methods, parameter settings and data-selection details in the paper and its data supplement; those details support methodological reproduction, while exact replay of the older cache-based runs remains limited.

**Comparison with established methods.** We use familiar competitive-learning updates to study a specific failure of support correspondence. We do not establish a new algorithmic primitive or benchmark the method comprehensively against established competitive-learning and region-based decompositions.

## 8. Conclusion

We show that shared center learning can create routing aliases: different dictionary entries respond to nearly the same activations. In the dictionaries we study, replacing shared updates with nearest-winner updates substantially reduces that overlap. We reproduce the difference in GPT-2 and Qwen2.5-0.5B, at two depths each and across five seeds, including controls that match per-center update budgets.

Our main contribution is to connect this learning effect to the interpretation of feature stability. We find that a dictionary can have high support agreement across seeds while containing almost equally strong matches within a single run. We show how a within-run sibling comparison exposes that ambiguity, and how an occupancy-conditioned reference accounts for firing counts and the search for a matching sibling.

We therefore argue that recurring input supports are evidence of recurring regions, but are not sufficient evidence of distinct recurring computations. Evaluating both cross-run correspondence and within-run overlap gives us a more informative account of what a learned dictionary has recovered. Our synthetic and decoder results keep this conclusion specific: reducing routing aliases is a measurable learning effect, not by itself a guarantee of better reconstruction, partition agreement or interpretability.

## Reproducibility

We describe the routing equations, update controls and evaluation procedure in Sections 3–4. We report every model/layer setting and all eight update conditions in Appendix A. Appendix B gives the main experiment's data identity, preprocessing, normalization, randomization and software settings. We provide a separate data-selection supplement with the ordered article selections and source-file checksums, so the sampling context does not require access to our working repository.

We distinguish reproducing the method from reproducing every numerical value. The settings in this paper specify the former. Exact replay also depends on the identified source files, article selections, model revisions and numerical environment. We do not provide the research repository as a reproducibility package, and we cannot reconstruct the original cache extraction from the records we retained. We therefore ground our main replication claim in the documented cross-model experiment.

## Appendix A. Complete cross-model endpoints

<!-- BEGIN CROSS_MODEL_DETAIL -->
### A.1 GPT-2, block 6

| Arm | Sibling IoU | Eligible mass | Top-1 ARI | Severe participation |
|---|---:|---:|---:|---:|
| Shared | 0.8963 | 99.72% | 0.4090 | 80.1% |
| Slower shared | 0.7745 | 99.56% | 0.3954 | 54.0% |
| Random one | 0.7587 | 99.87% | 0.2567 | 51.8% |
| Winner | 0.4541 | 99.43% | 0.5859 | 5.8% |
| Matched falloff: shared | 0.6695 | 99.57% | 0.2709 | 35.3% |
| Matched falloff: winner | 0.4478 | 99.35% | 0.5970 | 5.9% |
| Matched uniform: shared | 0.6915 | 99.51% | 0.2751 | 34.5% |
| Matched uniform: winner | 0.4335 | 99.30% | 0.6395 | 6.6% |

| Contrast | Mean difference | Seed range | Positive seeds |
|---|---:|---:|---:|
| Natural | 0.4422 | 0.4269–0.4561 | 5/5 |
| Matched uniform | 0.2581 | 0.2380–0.2988 | 5/5 |
| Matched falloff | 0.2217 | 0.2117–0.2284 | 5/5 |

| Natural arm | Observed mean | Null mean | Exceedances per checkpoint |
|---|---:|---:|---|
| Shared | 0.8963 | 0.07044 | [0, 0, 0, 0, 0], each out of 99 |
| Winner | 0.4541 | 0.11063 | [0, 0, 0, 0, 0], each out of 99 |

### A.2 GPT-2, block 8

| Arm | Sibling IoU | Eligible mass | Top-1 ARI | Severe participation |
|---|---:|---:|---:|---:|
| Shared | 0.8818 | 99.66% | 0.4624 | 71.6% |
| Slower shared | 0.7355 | 99.52% | 0.3801 | 45.9% |
| Random one | 0.7153 | 99.79% | 0.2575 | 38.0% |
| Winner | 0.4095 | 99.34% | 0.6027 | 4.0% |
| Matched falloff: shared | 0.6554 | 99.55% | 0.2493 | 22.0% |
| Matched falloff: winner | 0.4057 | 99.31% | 0.6120 | 4.1% |
| Matched uniform: shared | 0.6714 | 99.53% | 0.2534 | 23.3% |
| Matched uniform: winner | 0.3937 | 99.28% | 0.6402 | 3.6% |

| Contrast | Mean difference | Seed range | Positive seeds |
|---|---:|---:|---:|
| Natural | 0.4723 | 0.4545–0.4843 | 5/5 |
| Matched uniform | 0.2777 | 0.2611–0.3115 | 5/5 |
| Matched falloff | 0.2497 | 0.2399–0.2592 | 5/5 |

| Natural arm | Observed mean | Null mean | Exceedances per checkpoint |
|---|---:|---:|---|
| Shared | 0.8818 | 0.05449 | [0, 0, 0, 0, 0], each out of 99 |
| Winner | 0.4095 | 0.07761 | [0, 0, 0, 0, 0], each out of 99 |

### A.3 Qwen2.5-0.5B, block 13

| Arm | Sibling IoU | Eligible mass | Top-1 ARI | Severe participation |
|---|---:|---:|---:|---:|
| Shared | 0.7724 | 99.86% | 0.4325 | 56.4% |
| Slower shared | 0.6826 | 99.58% | 0.3645 | 34.9% |
| Random one | 0.6734 | 99.71% | 0.1832 | 18.3% |
| Winner | 0.3666 | 99.55% | 0.6054 | 1.2% |
| Matched falloff: shared | 0.5791 | 99.79% | 0.1975 | 14.7% |
| Matched falloff: winner | 0.3755 | 99.48% | 0.5919 | 1.2% |
| Matched uniform: shared | 0.5913 | 99.56% | 0.2177 | 15.7% |
| Matched uniform: winner | 0.3427 | 99.53% | 0.6080 | 1.2% |

| Contrast | Mean difference | Seed range | Positive seeds |
|---|---:|---:|---:|
| Natural | 0.4058 | 0.3696–0.4373 | 5/5 |
| Matched uniform | 0.2486 | 0.2405–0.2557 | 5/5 |
| Matched falloff | 0.2036 | 0.1769–0.2231 | 5/5 |

| Natural arm | Observed mean | Null mean | Exceedances per checkpoint |
|---|---:|---:|---|
| Shared | 0.7724 | 0.04961 | [0, 0, 0, 0, 0], each out of 99 |
| Winner | 0.3666 | 0.14081 | [0, 0, 0, 0, 0], each out of 99 |

### A.4 Qwen2.5-0.5B, block 17

| Arm | Sibling IoU | Eligible mass | Top-1 ARI | Severe participation |
|---|---:|---:|---:|---:|
| Shared | 0.8086 | 97.11% | 0.3909 | 55.7% |
| Slower shared | 0.7114 | 97.43% | 0.4634 | 35.4% |
| Random one | 0.6515 | 97.06% | 0.2715 | 18.6% |
| Winner | 0.4150 | 98.33% | 0.5826 | 2.8% |
| Matched falloff: shared | 0.6087 | 96.16% | 0.2414 | 18.0% |
| Matched falloff: winner | 0.4053 | 98.34% | 0.5888 | 2.8% |
| Matched uniform: shared | 0.6281 | 96.14% | 0.2481 | 17.1% |
| Matched uniform: winner | 0.4145 | 97.78% | 0.6184 | 2.2% |

| Contrast | Mean difference | Seed range | Positive seeds |
|---|---:|---:|---:|
| Natural | 0.3936 | 0.3625–0.4171 | 5/5 |
| Matched uniform | 0.2136 | 0.2001–0.2225 | 5/5 |
| Matched falloff | 0.2034 | 0.1740–0.2484 | 5/5 |

| Natural arm | Observed mean | Null mean | Exceedances per checkpoint |
|---|---:|---:|---|
| Shared | 0.8086 | 0.06485 | [0, 0, 0, 0, 0], each out of 99 |
| Winner | 0.4150 | 0.16115 | [0, 0, 0, 0, 0], each out of 99 |

<!-- END CROSS_MODEL_DETAIL -->

“Shared” and “Winner” denote the ordinary update rules. “Random one” samples one of the selected routes, while “Slower shared” uses alpha/M. “Matched uniform” and “Matched falloff” denote the two paired budget controls.

We average ARI over ten dependent seed pairs, while sibling means and paired ranges use five seeds. Each null row averages checkpoint-specific means and lists exceedance counts for seeds 100–104, with 99 randomizations per seed. We do not pool these draws into a significance test.

## Appendix B. Reproduction details for the main experiment

### B.1 Dataset and article selection

We use Salesforce WikiText, configuration `wikitext-103-raw-v1`, from the local Hugging Face dataset cache with builder version `0.0.0` and cache identifier `b08601e04326c79dfdd32d625aee71d232d685c3`. This identifier describes the cached dataset build; we do not treat it as a recovered upstream Git revision. The checksums below identify the exact Arrow files we read.

| Split | Source file | SHA-256 |
|---|---|---|
| train | `wikitext-train-00000-of-00002.arrow` | `0c22278eac8186f5dd6060fcf84e4bcb4aa2266c51c77a279169764814f9a99e` |
| train | `wikitext-train-00001-of-00002.arrow` | `c42d51e7604e5a9aa11b078a7115a80a6967b6f0c05b2ecf8cef2d596f375561` |
| validation | `wikitext-validation.arrow` | `8e136ab7130c5fca602eb406ce2557967a974d901b53c4f2992f87b873e0fe5b` |
| test | `wikitext-test.arrow` | `2b8a3efac7b468cbe6432edba5f55c21e435d93873acc6727431f08d5ed328ea` |


We reconstruct articles at top-level WikiText headings of the form `= Title =`, keeping the heading and subsequent source rows in order until the next top-level heading. We concatenate the original row strings without adding separators. We normalize titles for comparison by case-folding and collapsing whitespace; we preserve the original text for tokenization.

We exclude articles containing any row used in our earlier shuffled-row extraction. To specify that exclusion without relying on our code, the earlier extraction permutes all source rows with NumPy `default_rng` seeds 20260907, 20260908 and 20260909 for training, validation and test, respectively. It skips empty rows, prepends the GPT-2 BOS token to each remaining row, and concatenates tokens until reaching 65536/8192/8192 tokens. We exclude articles intersecting the source rows represented in those retained token prefixes.

We then discard articles with fewer than 512 characters after stripping leading and trailing whitespace. We permute the remaining articles with NumPy `default_rng` seeds 20260908, 20260909 and 20260910 for training, discovery and scoring. For each tokenizer, we visit that same ordered list and retain up to the first four complete 128-token windows per article until we reach the split's token budget. Each window is an independent model input, with positions restarting at zero. We do not carry context between windows.

We provide the exact ordered source-row ranges and number of windows for all 162 selected articles in the [data-selection supplement](DATA_SELECTION.md). Both models select the same articles. The supplement identifies article selections without requiring raw activation files or the research code.

### B.2 Normalization and center learning

For a layer with dimension d and N training activations x, we compute the scalar scale

\[
s=\sqrt{\frac{d}{N^{-1}\sum_{i=1}^{N}\|x_i\|^2}}.
\]

We multiply training, discovery and scoring activations by the same s. We compute the coordinate-wise sample variance of the scaled training activations using denominator N−1, and clamp each variance to at least 10⁻⁶. We do not subtract the activation mean before routing or fit component-specific variances.

| Model | Block | Dimension | Training scale |
|---|---:|---:|---:|
| GPT-2 | 6 | 768 | 0.097617963408025 |
| GPT-2 | 8 | 768 | 0.092380141572583 |
| Qwen2.5-0.5B | 13 | 896 | 0.194446296382815 |
| Qwen2.5-0.5B | 17 | 896 | 0.191283536460450 |

We initialize K=256 centers by sampling training rows without replacement, using NumPy `default_rng` seeds 100–104. Within each seed, all eight conditions start from the same centers. We sample each minibatch of 512 rows with replacement from the fixed 65536-row training pool, using a separate NumPy generator with seed 0. We reset that generator for each initialization seed, preserving the same minibatch sequence.

We run 1000 updates with M=8, tau=0.1 and alpha=0.1, except that the slower-shared control uses alpha=0.0125. For each matched pair, we use a separate NumPy generator with seed 100000 to sample per-center occurrences without replacement. The random-one condition uses a separate PyTorch generator with seed 100000. The matched quota is the minimum of the two current candidate counts and eight, as described in Section 4.6. We process centers in index order and sample shared occurrences before winner occurrences.

We update a center only when its assigned weight mass exceeds 10⁻⁶, using its normalized weighted activation mean as the target. We retain the implementation's coordinate clamp to [−200,200] after each update. We record snapshots at updates 0, 250, 500 and 1000, and use the final snapshot for the reported endpoint. We neither optimize reconstruction maps nor resample centers in these runs.

### B.3 Evaluation and numerical environment

We require at least 20 discovery firings for eligibility and exclude self-matches. We compute the primary sibling score by averaging all exact discovery-maximizing siblings, then weighting their scoring IoUs by source support mass as defined in Section 4.8. Ineligible entries remain in the denominator. We form top-1 partitions from the nearest center and average ARI over the ten seed pairs within each condition. We define severe overlap using discovery IoU at least 0.95.

We construct each fixed-margin null separately for a checkpoint. We randomize discovery and scoring incidence matrices independently, preserving every row and column degree, and repeat the full eligibility, tie-averaged sibling search and scoring procedure. We use 99 independently seeded replicas, with 40 Curveball sweeps each. In one sweep, we randomly pair rows, retain their common neighbors and uniformly repartition their non-shared neighbors subject to the original row degrees. We report the reference mean and the number of replicas at least as large as the observation. These are conditional randomization summaries, not independent corpus-level tests.

We use PyTorch 2.13.0+cu130, Transformers 5.15.0 and NumPy 2.4.6. We run both extraction and router learning on CPU in float32; extraction uses four CPU threads and batches of eight windows, while router learning uses two threads. We load the model and tokenizer from the pinned revisions in Section 4.8, with the models in evaluation mode. Small numerical changes can affect exact nearest-center ties, as we quantify in Section 5.10.

## References

[1] G. Paulo and N. Belrose. *Sparse Autoencoders Trained on the Same Data Learn Different Features*. 2025. [Primary source](https://arxiv.org/abs/2501.16615).

[2] P. Leask et al. *Sparse Autoencoders Do Not Find Canonical Units of Analysis*. ICLR 2025. [Primary source](https://arxiv.org/abs/2502.04878).

[3] G. Gerasimov et al. *Unstable Features, Reproducible Subspaces: Understanding Seed Dependence in Sparse Autoencoders*. 2026. [Primary source](https://arxiv.org/abs/2606.12138).

[4] O. Shafran et al. *From Directions to Regions: Decomposing Activations in Language Models via Local Geometry*. 2026. [Primary source](https://arxiv.org/abs/2602.02464).

[5] Z. Ghahramani and G. E. Hinton. *The EM Algorithm for Mixtures of Factor Analyzers*. Technical report, 1996/1997. [Primary source](https://www.cs.toronto.edu/~hinton/absps/tr-96-1.pdf).

[6] A. Tamkin, M. Taufeeque and N. Goodman. *Codebook Features: Sparse and Discrete Interpretability for Neural Networks*. ICML 2024. [Primary source](https://proceedings.mlr.press/v235/tamkin24a.html).

[7] Anonymous authors. *Null-Calibrated Evaluation of Sparse Autoencoder Decoder Reproducibility*. Preliminary manuscript; publication status not independently confirmed. [Primary manuscript link](https://openreview.net/attachment?id=glN1qCfwdz&name=pdf). We cite this preliminary work for its related evaluation scope, without claiming a settled priority comparison.

[8] Salesforce. *WikiText dataset card*. [Source split and configuration documentation](https://huggingface.co/datasets/Salesforce/wikitext). We identify the exact local source files in Appendix B.

[9] G. Strona et al. *A fast and unbiased procedure to randomize ecological binary matrices with fixed row and column totals*. Nature Communications 5, 4114 (2014). [Primary source](https://www.nature.com/articles/ncomms5114). Finite-time mixing is not guaranteed by the stationary-distribution argument.

[10] T. Martinetz and K. Schulten. *A “neural-gas” network learns topologies*. Artificial Neural Networks, pp. 397–402, 1991. [Primary source](https://www-s.ks.uiuc.edu/Publications/Papers/paper.cgi?tbcode=MART91B).

[11] Qwen Team. *Qwen2.5-0.5B model card*. [Primary source](https://huggingface.co/Qwen/Qwen2.5-0.5B). The experiment uses the pinned base-model revision specified in Section 4.8.
