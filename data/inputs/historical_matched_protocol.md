# Matched-update and occupancy-null continuation

Protocol fixed before running the new outcomes, 7 September 2026. This is an exploratory continuation using previously inspected data, not a preregistered confirmation.

## Matched-update question

Does allowing shared target populations retain greater support aliasing when paired shared/winner trajectories receive identical per-center sample counts, raw weight multisets, effective sample sizes, EMA coefficients, touched-update schedules and completed steps?

Use the old pilot pool (65536 rows), K=256, M=8, 768 dimensions, batch 512, 1000 updates, seeds 0–4, no decoder/resampling. All conditions share center initialization and input minibatches. Two natural falloff-weighted rules provide references. Two coupled matched pairs use (a) uniform weights and (b) the selected winner tokens' falloff-weight multiset transplanted to the shared arm. For each center and batch, quota is min(shared candidate count, winner candidate count, 8). Both arms skip zero-quota centers. Independently sample candidate occurrences without replacement within each center. Shared candidates are current Top-M assignments; winner candidates are current top-1 assignments. Each pair uses its own adaptive routes. The paired quota schedule is jointly determined by both arms, not the natural algorithm's schedule.

Uniform weights remove distance weighting in both arms. Transplanted weights retain winner weights but decouple the shared arm's weights from its own distances. These are modified-mechanism controls, not drop-in improvements. Unique occurrences, mass, squared mass and hence ESS match per center per update; identical pool rows can recur in the with-replacement minibatch stream. Overlap between different centers' target populations is allowed only in the shared arm. Actual movement is measured, not matched: movement and target specialization are outcomes of interest. Direction, spatial exposure, and long-run occurrence identities are not matched.

Primary endpoint: held-out all-source-mass sibling IoU at update 1000, with eligibility/coverage. Report all seed-paired differences, severe discovery participation, top-1 ARI, update budget equality checks, target reuse, and cumulative whitened movement. Snapshots at 0/250/500/1000. Interpret attenuation, disappearance, and reversal as informative. No inference of a universally isolated biological/semantic cause.

## Occupancy-conditioned sibling null

Evaluate all six original K=3072 checkpoints on the same repaired full discovery [120000,200000) and score [200000,300000) slices as the 0.843 historical mean. Extract supports using the original router arithmetic; assert observed scores agree with saved repaired evaluation. Each null preserves every feature's support count and every token's number of nonzero routes separately on each split. It destroys token identity/geometry and cross-feature co-routing beyond these margins.

Use a Curveball Markov chain: choose random disjoint row pairs each sweep; uniformly repartition their non-shared neighbors while retaining common neighbors. Independently randomize discovery and scoring matrices. Every replicate repeats discovery eligibility, best-sibling search among all eligible nonself candidates, and evaluation of the frozen mapping on randomized scoring rows. Also retain discovery-selected IoU and uniformly chosen eligible-sibling baselines to expose candidate-selection effects. The headline statistic is a firing-mass-weighted aggregate, not a single maximum.

For each checkpoint: four independently seeded mixing diagnostics at sweeps 0/1/5/10/20/40; then 99 independently seeded replicas initialized from observed matrices and run for 40 sweeps. If diagnostics show unresolved drift at 20–40, extend the schedule and document it before claiming calibration. Finite mixing checks cannot prove stationarity. Report Monte Carlo reference distributions and exceedance counts, not exact population p-values. Uniform randomization of tokens ignores document dependence and geometry; this is an occupancy-conditioned reference, not a geometry-preserving or document-exchangeable inferential null.

Validate margin preservation, absence of duplicate routes within a row, repeatability, exact small-matrix stationary behavior, matching/scoring equivalence to the existing evaluator, and paired budget equality. Retain all outcomes. Curveball reference: Strona et al., https://www.nature.com/articles/ncomms5114; stationarity does not imply any finite sweep count is exact.
