#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
SEED="17"
SPLIT_SEED="0"
SEEDS="17,29,41"
FOLDS="5"
RUN_LOG="${ROOT}/run_all.log"
RUNTIME_FILE="${ROOT}/total_runtime_seconds.txt"
START_NS=$(date +%s%N)
exec > >(tee -a "${RUN_LOG}") 2>&1

echo "FedNS-DDI fixed pipeline"
echo "root=${ROOT}"
echo "python=${PYTHON}"
echo "seeds=${SEEDS} folds=${FOLDS} split_seed=${SPLIT_SEED}"

a() { command -v "$1" >/dev/null 2>&1 || { echo "ERROR: missing executable $1" >&2; exit 2; }; }
a "$PYTHON"

# The frozen DrugBank input is intentionally not downloaded by this script.
# Supply it under data/ with the exact frozen filename expected by Step 0.
if [[ -f "${ROOT}/data/decision_points_nsclc.csv" && -f "${ROOT}/data/drugbank_53_interactions_FIXED.csv" ]]; then
  echo "[data] raw inputs found"
else
  echo "[data] raw inputs absent; using already-frozen CAPSTONE artifacts if present"
fi

# Step 0: frozen KG construction.
if [[ -f "${ROOT}/data/decision_points_nsclc.csv" && -f "${ROOT}/data/drugbank_53_interactions_FIXED.csv" ]]; then
  echo "=== STEP 0: BUILD KG ==="
  "$PYTHON" "${ROOT}/mA_00_build_kg.py" --decision-points "${ROOT}/data/decision_points_nsclc.csv" --ddi "${ROOT}/data/drugbank_53_interactions_FIXED.csv" --outdir "${ROOT}" --seed "$SEED"
else
  test -f "${ROOT}/kg_triples.csv" || { echo "ERROR: no frozen KG and no raw inputs" >&2; exit 3; }
  echo "=== STEP 0: USING EXISTING FROZEN KG ==="
fi

# Step 1: baseline link prediction.
echo "=== STEP 1: BASELINES ==="
"$PYTHON" "${ROOT}/mA_01_eval_baselines.py" --kg "${ROOT}/kg_triples.csv" --entity-types "${ROOT}/entity_types.csv" --outdir "${ROOT}/baseline_eval" --n-folds "$FOLDS" --seeds 17 29 41
cp "${ROOT}/baseline_eval/baselines.csv" "${ROOT}/baselines.csv"

# Step 2: rules. Fixed seed/fold for the rule artefact.
echo "=== STEP 2: RULES ==="
"$PYTHON" "${ROOT}/mA_02_rules.py" --kg "${ROOT}/kg_triples.csv" --ddi-edges "${ROOT}/ddi_edges.csv" --entity-types "${ROOT}/entity_types.csv" --outdir "${ROOT}/rules_engine" --seed "$SEED" --split-seed "$SPLIT_SEED" --fold 0 --n-folds "$FOLDS"
cp "${ROOT}/rules_engine/"*.csv "${ROOT}/" 2>/dev/null || true
cp "${ROOT}/rules_engine/FEATURE_NAMES.json" "${ROOT}/FEATURE_NAMES.json" 2>/dev/null || true

# Step 3: learned confidence.
echo "=== STEP 3: CONFIDENCE ==="
"$PYTHON" "${ROOT}/mA_03_confidence.py" --kg "${ROOT}/kg_triples.csv" --ddi-edges "${ROOT}/ddi_edges.csv" --entity-types "${ROOT}/entity_types.csv" --features "${ROOT}/rules_engine/rule_features.npy" --feature-keys "${ROOT}/rules_engine/rule_feature_keys.csv" --feature-names "${ROOT}/rules_engine/FEATURE_NAMES.json" --outdir "${ROOT}/conf_out" --seed "$SEED" --split-seed "$SPLIT_SEED" --fold 0 --n-folds "$FOLDS"
cp "${ROOT}/conf_out/alpha.csv" "${ROOT}/alpha.csv"
cp "${ROOT}/conf_out/falsification.csv" "${ROOT}/falsification.csv"

# Step 4: central KGE/fusion core.
echo "=== STEP 4: ROTATE + FUSION ==="
"$PYTHON" "${ROOT}/mA_04_kge.py" --kg-dir "${ROOT}" --seed "$SEED" --split-seed "$SPLIT_SEED" --fold 0 --n-folds "$FOLDS" --alpha-mode learned --epochs 120 --dim 32 --n-neg 8 --batch 2048 --lr 8e-3 --gamma 6.0 --out "${ROOT}/mA_04_result.csv"

# Step 5: federated model + mandatory lambda sweep.
echo "=== STEP 5: FEDERATED + KL ALIGNMENT ==="
"$PYTHON" "${ROOT}/mA_05_federated.py" --root "${ROOT}" --seed "$SEED" --k 5 --rounds 5 --epochs 2 --dim 32 --n-neg 8 --batch 2048 --lr 8e-3 --gamma 6.0 --lambdas 0,0.1,0.5,1.0,2.0 --out "mA_05_global.pt"

# Step 6: full statistical experiment; it is checkpointed and can be resumed.
echo "=== STEP 6: EXPERIMENT DRIVER ==="
BUDGET="${BUDGET:-900}"
"$PYTHON" "${ROOT}/mA_06_experiment.py" --root "${ROOT}" --outdir "${ROOT}/mA_06_out" --seeds "$SEEDS" --folds "$FOLDS" --split-seed "$SPLIT_SEED" --budget "$BUDGET" --epochs 12 --local-epochs 3 --rounds 5 --dim 32 --n-neg 8 --batch 2048 --lr 8e-3 --gamma 6.0 --fed-kl 0.5 --bootstrap-reps 500

# Step 7: clinical annotation layer.
echo "=== STEP 7: CLINICAL LAYER ==="
"$PYTHON" "${ROOT}/mA_07_clinical_layer.py" --root "${ROOT}" --global-model "${ROOT}/mA_05_global.pt"

# Step 8: manuscript figures.
echo "=== STEP 8: FIGURES ==="
"$PYTHON" "${ROOT}/make_figures.py" --base "${ROOT}" --outdir "${ROOT}/figures"

# Step 9: explainable AI for the recommendation layer (needs mA_08_v3_out from
# mA_08_recommendation_v3.py for the fidelity check against its saved rankings).
echo "=== STEP 9: EXPLAINABLE AI ==="
"$PYTHON" "${ROOT}/mA_09_explain.py" --root "${ROOT}" --v3-out "${ROOT}/mA_08_v3_out" --outdir "${ROOT}/mA_09_out" --seeds "$SEEDS" --folds "$FOLDS"

END_NS=$(date +%s%N)
"$PYTHON" - <<PY
start=${START_NS}; end=${END_NS}
sec=(end-start)/1e9
open('${RUNTIME_FILE}','w').write(f'{sec:.3f}\n')
print(f'TOTAL RUNTIME: {sec:.3f} s')
PY

echo "DONE. Runtime saved to ${RUNTIME_FILE}"