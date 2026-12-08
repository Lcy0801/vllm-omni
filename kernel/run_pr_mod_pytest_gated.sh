#!/bin/bash
# Run the committed NPU test module of the SoC-gated head with the CI command of the A3 layer-tests step.
W=/home/linchaoying6/omni-npu
cd $W/pr_mod/pytest_tree_gated || exit 1
source $W/env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD:$PYTHONPATH
$W/venv/bin/python -m pytest -s -v tests/diffusion/layers/test_indexed_modulation_npu.py -m "core_model and npu and A3" --run-level "core_model" > $W/logs/pr_mod_pytest_gated.log 2>&1
echo "pytest exit $?" >> $W/logs/pr_mod_pytest_gated.log
