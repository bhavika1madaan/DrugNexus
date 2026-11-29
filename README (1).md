# FedNS-DDI: Steps 0–8 Reproducible Run

This repository is a fixed-order, seed-pinned implementation of the FedNS-DDI pipeline. The canonical run is:

`Step 0 KG → Step 1 baselines → Step 2 rules → Step 3 confidence → Step 4 RotatE+fusion → Step 5 federated+KL → Step 6 statistical experiment → Step 7 clinical annotation → Step 8 figures → Step 9 next-line recommendation extension`

Run the pipeline with:

```bash
./run_all.sh
```

The script uses seeds **17, 29, 41** and **5 folds** for the paired experiment. Step 6 checkpoints every completed `(arm, fold, seed, K)` immediately to `mA_06_out/raw_results.csv`; rerunning the command skips completed cells. `BUDGET` controls the Step-6 wall-clock budget and defaults to 900 seconds:

```bash
BUDGET=1800 ./run_all.sh
```

Frozen data and versions
------------------------

The knowledge-graph build is seeded with **17**. The frozen interaction artifact is named `drugbank_53_interactions_FIXED.csv`; this project treats that file as the **DrugBank 5.3** interaction release. The repository does not contain the proprietary upstream DrugBank database or its license metadata, so the exact original download timestamp cannot be reconstructed from the supplied files. The pipeline must not silently substitute a newer DrugBank release. DrugBank maintains versioned historical releases; current releases are versioned separately on its official release pages. [DrugBank release notes](https://go.drugbank.com/release_notes)

Reference Python environment used for validation:

| Library | Version |
|---|---:|
| Python | 3.13.x |
| NumPy | 2.3.5 |
| pandas | 2.2.3 |
| SciPy | 1.17.0 |
| PyTorch | 2.10.0+cpu |
| Matplotlib | 3.10.8 |

Exact installed patch versions are recorded here so that regenerated figures can be compared against the validated environment.

Runtime
-------

**Reference integration runtime measured in this environment: recorded by `run_all.sh` in `total_runtime_seconds.txt`.** The runtime is hardware- and checkpoint-state-dependent because Step 6 is intentionally restartable and may resume from an existing `raw_results.csv`. Step 4 uses the requested single-core budget (`dim=32`, `n_neg=8`, batch 2048, 120 epochs, learning rate `8e-3`, `gamma=6`). Step 6 defaults to a 900-second experiment budget so the statistical design can finish rather than silently stopping after one short smoke run.

What the artifacts contain
--------------------------

Step 0 freezes one graph with 6,290 triples, 1,132 entities, 51 drug nodes, and 637 treatment decision points. The target DDI relation vocabulary retained in the frozen graph contains four supported interaction types; the `ddi_absorption` class has zero rows in the supplied artifact.

Step 1 evaluates structural baselines using shared seeded folds and includes a random-reference arm.

Step 2 mines typed rule closures and produces `rule_quality.csv`, `closure_reference.csv`, and the rule-feature artifacts.

Step 3 learns per-inferred-edge confidence and retains the hand-crafted confidence in parallel for the mandatory mechanism controls.

Step 4 trains plain-PyTorch RotatE and the Adamic-Adar fusion. The fused-vs-AA-alone ablation is printed every run.

Step 5 builds patient-disjoint federated clients, performs masked entity aggregation and relation FedAvg, and runs the required KL histogram-alignment sweep over `lambda ∈ {0, 0.1, 0.5, 1.0, 2.0}`. Only aggregate histogram numbers cross the wire for alignment.

Step 6 runs centralised C0–C6 and federated F0–F3 for K=2,3,5 under the paired **3 seeds × 5 folds** protocol. It writes `raw_results.csv`, `summary.csv`, `comparisons.csv`, and `alpha_stats.csv`.

Step 7 annotates the 637 clinical decision points. It never edits or reorders calibrated probabilities. It also reports the required permutation-edge coverage null and the registry co-prescription audit.


Step 9 is an explicit extension rather than a claim that the clinical task is solved. It performs: (1) hard symbolic candidate eligibility, (2) federated patient/regimen efficacy scoring with no DDI features, and (3) neurosymbolic safety re-ranking using predicted DDI risk against prior-line drugs. Validation is `StratifiedGroupKFold` grouped on patient_id with all preprocessing and rare-regimen collapsing fit inside the training fold. The current implementation reports top-k recall against a random ranking reference computed on the exact same generated candidate sets and prints the mandatory EGFR-TKI face-validity check every run. It treats AUROC ~0.577 (95% CI 0.509-0.644) and MDE 0.018 as the prior-run decision-support constraints rather than evidence of a solved task.

Step 8 creates five figures in `figures/`:

1. `figure_a_arm_comparison.png` — arm comparison with bootstrap CI error bars and a dashed random reference.
2. `figure_b_alpha_distributions.png` — hand-crafted versus learned alpha distributions; this is the mechanism figure.
3. `figure_c_federated_k_sweep.png` — federated gain across K=2,3,5.
4. `figure_d_lambda_sweep.png` — KL alignment sweep.
5. `figure_e_closure_vs_recovery.png` — closure fraction versus recovery with random-closure reference.

Honest interpretation
---------------------

These results support a **methods-level claim**, not a clinical efficacy claim. The pipeline can show whether rule-derived confidence weighting, RotatE/fusion, masked federated aggregation, and histogram alignment change held-out DDI link-prediction metrics under paired folds, patient-level bootstrap inference, and explicit random/null controls. The confidence figure can show that the learned head is capable of spreading scores differently from the hand-crafted formula, while the ablations establish whether that mechanism actually improves the chosen ranking metric. The clinical layer is an annotation layer only: an observed DrugBank interaction is not a patient-specific adverse event, and a model-predicted unobserved pair is not evidence of clinical harm. The supplied frozen graph also has only 47 drugs with DrugBank IDs and a relatively dense DDI graph, so observed-hit coverage by itself is not evidence of clinical relevance; that is why the permutation null and registry co-prescription reference are mandatory. Any arm that fails to beat its matched baseline, any non-significant comparison, or any result with very few fold wins should be interpreted as a null or inconclusive result rather than as evidence of benefit.

Reproducibility notes
---------------------

Do not update the DrugBank input, seeds, fold construction, or lambda grid when reproducing the reported run. Do not use future rows from `raw_results.csv` as training data merely because they already exist. The Step-6 checkpoint is an execution aid, not a data split. For a fresh run, archive the complete output directory together with `run_all.log`, `total_runtime_seconds.txt`, and the exact input CSVs used to build the frozen KG.

Next-line recommendation: what it does and does not support
-----------------------------------------------------------

The recommendation extension is intentionally conservative. It can evaluate whether a federated efficacy score can rank the observed successful regimen above the observed failed regimen within the same symbolically generated candidate set, and whether safety re-ranking changes those rankings. It cannot estimate treatment effects, counterfactual responses, or individualized clinical benefit because the registry does not contain valid counterfactual outcomes and positivity is violated. The prior best separation of about AUROC 0.577 (95% CI 0.509-0.644) is weak decision support, not a solved prediction problem. In particular, do not interpret a higher rank, top-k recall, or DDI penalty as evidence that a regimen is clinically safer or more effective. The EGFR/ALK filters are deliberately hard symbolic constraints because a prior face-validity check showed that a learned preference could rank EGFR-TKIs in the wrong direction; the check is printed even when it fails.
