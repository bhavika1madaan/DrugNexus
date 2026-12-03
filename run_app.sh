#!/usr/bin/env bash
# Launch the DrugNexus app (v5 federated-XGBoost recommender).
# On macOS, xgboost needs the OpenMP runtime (libomp). If Homebrew's libomp is not
# installed, point the loader at the copy that ships inside PyTorch.
cd "$(dirname "$0")"
PY="${PYTHON:-.venv/bin/python}"
TORCH_LIB=$("$PY" -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))" 2>/dev/null)
if [ -n "$TORCH_LIB" ] && [ ! -e /opt/homebrew/opt/libomp/lib/libomp.dylib ]; then
  export DYLD_LIBRARY_PATH="$TORCH_LIB${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi
exec "$PY" -m streamlit run app.py "$@"
