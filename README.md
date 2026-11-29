# FedNS-DDI: Steps 0–8 Reproducible Run

This repository is a fixed-order, seed-pinned implementation of the FedNS-DDI pipeline. The canonical run is:

`Step 0 KG → Step 1 baselines → Step 2 rules → Step 3 confidence → Step 4 RotatE+fusion → Step 5 federated+KL → Step 6 statistical experiment → Step 7 clinical annotation → Step 8 figures`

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

Step 8 creates five figures in `figures/`:

1. `figure_a_arm_comparison.png` — arm comparison with bootstrap CI error bars and a dashed random reference.
2. `figure_b_alpha_distributions.png` — hand-crafted versus learned alpha distributions; this is the mechanism figure.
3. `figure_c_federated_k_sweep.png` — federated gain across K=2,3,5.
4. `figure_d_lambda_sweep.png` — KL alignment sweep.
5. `figure_e_closure_vs_recovery.png` — closure fraction versus recovery with random-closure reference.

Explainable AI (Step 9 and the demo app)
----------------------------------------

`xai.py` is a dependency-free explanation library shared by the pipeline and the app. Both Stage-2 efficacy models are linear-logistic, so it computes **exact SHAP values** (`phi_j = w_j * (x_j - mean_j)` in log-odds, background = training rows). It uses no sampling and needs neither `shap` nor `lime`. One-hot and scaled columns are summed back into the original clinical features.

`mA_09_explain.py` re-trains the v3 federated efficacy model with v3's own functions for every (seed, fold) and writes the following to `mA_09_out/`:

| File | Contents |
|---|---|
| `xai_global_importance.csv` | mean \|SHAP\| per feature, mean ± SD across seed×fold models |
| `xai_local_explanations.csv` | per candidate: base and final probability, top positive and negative drivers, a plain-text explanation, and the Stage-3 DDI evidence (given regimen + top 5 per decision point; `--all-candidates` for all) |
| `xai_eligibility_trace.csv` | every regimen removed by the Stage-1 rules, with the rule (E1 marker / E2 resistance) and its reason |
| `xai_checks.csv` | additivity, **fidelity** against v3's saved `efficacy_prob`, rule-trace agreement with `hard_eligible()`, and explanation stability (pairwise Spearman) |

It also writes `figures/figure_f_xai_global_importance.png`.

In `app.py`, each recommendation has a **"Why this recommendation?"** panel covering the rule trace, the safety penalty, and a SHAP chart with a plain-English summary. The app also includes:
- a contrastive **"why #1 beats #2"** view;
- a **what-if** sensitivity table;
- a global **"what has the model learned"** view;
- a table of all rule-excluded regimens.

These explanations describe *model behaviour*, not causal or clinical effects.

Recommendation layer v4 and Stage-3 fixes
-----------------------------------------

`mA_08_recommendation_v4.py` reuses v3 and fixes problems that Step-9 explanations exposed.

**Stage 2 (ranking):**
- The candidate library only includes regimens given at least 5 times in the training fold. In v3, rare regimens took rank #1 for every patient.
- FedAvg is trained properly: 60 rounds × 5 local epochs, with L2 chosen by inner cross-validation on the training fold only.
- Patient × regimen-class interaction features are added.
- `--ablation` reports each fix separately. With all fixes off, v4 reproduces v3 exactly.

**Stage 3 (safety):** v3's RotatE pair scores had no signal (pair AUROC about 0.5), and its threshold rule took the *highest* score that met the precision target, so Stage 3 never flagged anything. v4 instead does the following:
- It scores pairs with Adamic-Adar on the training DDI graph, using mA_05's fold-0 pair split. Held-out pair AUROC is 0.944.
- It sets the threshold at the *lowest* score reaching 90% held-out precision with at least 20 pairs flagged. That gives threshold 4.94, held-out precision 0.903 and recall 0.283.
- It always flags interactions that DrugBank already records, and reports these separately from predicted interactions.

**DrugNexus app:** `streamlit run app.py` (from the CAPSTONE folder) runs the v4 pipeline code. It refits the v4 deployment model on all labelled decision points (`v4.fit_full`, about 8 s, cached) and uses the v4 Stage-3 check against prior-line drugs and any current medications entered. Model evaluation metrics are not shown in the app. The previous logistic-regression app is kept as `app_v1_logreg.py`.

For clinicians, the app shows the top 5 recommendations by default:
- **Clinical summary table:** predicted response, flagged interactions, how often each regimen was used in the registry and its raw response rate, and the main reason.
- **Rationale on each card** (`explain_chat.clinician_rationale`):
  - points for and against, using only factors that differ between regimens;
  - why a regimen outranks higher-efficacy options;
  - safety, evidence base and eligibility.
- **Chatbot ("Ask about these recommendations"):** if a Groq API key is set, it answers with a Groq-hosted LLM (streaming). The LLM is grounded in a de-identified case brief: the inputs, the top-N, SHAP values, interaction flags, exclusions and other eligible regimens. Otherwise a built-in assistant answers from the same data. Both tolerate misspelled drug names and can answer about any eligible or excluded regimen, not only the top 5. Questions it handles include "why #1", "why Pemetrexed", "compare #1 and #3", interactions, "why not X", reliability and the overall model drivers.
- **Groq API key:** paste it into `.streamlit/secrets.toml` as `GROQ_API_KEY = "gsk_..."` (the file has a commented placeholder), or set the `GROQ_API_KEY` environment variable, then restart the app. `GROQ_MODEL` optionally picks the model. Keep `secrets.toml` private.

Known face-validity issue: for EGFR-positive patients the model ranks EGFR-TKIs low, because the EGFR+ × TKI effect is negative (−0.86 log-odds). In the registry, later-line TKIs in EGFR+ patients respond 27.6% of the time, versus 43.0% for other regimens, since most follow an earlier TKI. This is confounding by indication, not evidence against TKIs.

**mA_05 bug fix:** relation FedAvg divided by the total triple count across all relations instead of each relation's own count. Relation phases shrank every round (norm 5.2 → 0.12). After the fix, the corrected λ sweep (`--tag _fixed`) gives control MRR 0.257, versus 0.322 under the bug. Treat earlier Step-5 numbers and `mA_05_global.pt`, which mA_07 also uses, as affected. mA_06 aggregates correctly and is unaffected.

Honest interpretation
---------------------

These results support a **methods-level claim**, not a clinical efficacy claim. The pipeline can show whether rule-derived confidence weighting, RotatE/fusion, masked federated aggregation, and histogram alignment change held-out DDI link-prediction metrics under paired folds, patient-level bootstrap inference, and explicit random/null controls. The confidence figure can show that the learned head is capable of spreading scores differently from the hand-crafted formula, while the ablations establish whether that mechanism actually improves the chosen ranking metric. The clinical layer is an annotation layer only: an observed DrugBank interaction is not a patient-specific adverse event, and a model-predicted unobserved pair is not evidence of clinical harm. The supplied frozen graph also has only 47 drugs with DrugBank IDs and a relatively dense DDI graph, so observed-hit coverage by itself is not evidence of clinical relevance; that is why the permutation null and registry co-prescription reference are mandatory. Any arm that fails to beat its matched baseline, any non-significant comparison, or any result with very few fold wins should be interpreted as a null or inconclusive result rather than as evidence of benefit.

Reproducibility notes
---------------------

Do not update the DrugBank input, seeds, fold construction, or lambda grid when reproducing the reported run. Do not use future rows from `raw_results.csv` as training data merely because they already exist. The Step-6 checkpoint is an execution aid, not a data split. For a fresh run, archive the complete output directory together with `run_all.log`, `total_runtime_seconds.txt`, and the exact input CSVs used to build the frozen KG.
