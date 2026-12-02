#!/usr/bin/env bash
# Reruns the analysis in the order of README.md.
# Docker: see Dockerfile. Locally: JUPYTER="uv run jupyter" bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

echo "== R: squad ages -> data/team_ages.csv (needs internet; keeps the cached file otherwise)"
Rscript data-engineering/export_team_ages.R || echo "   download failed, using cached data/team_ages.csv"

run() {
  echo "== $1"
  ${JUPYTER:-jupyter} nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=7200 --ExecutePreprocessor.kernel_name=python3 "$1"
}
run data-exploration/data_exploration.ipynb
run data-engineering/new_variables_test.ipynb
run models/models.ipynb
run tuning-models/tuning_models.ipynb
run tuning-models/catboost_rescue.ipynb      # ~10 min, not used in the report
run winner-model/winner_model.ipynb
echo "== done: see figures/ and tables/"
