#!/bin/bash
# Run the CPU part-gate test module with the marker expression of the CPU Simple Test lane.
W=/home/linchaoying6/omni-npu
cd $W/pr_mod/pytest_tree_gated || exit 1
source $W/env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD:$PYTHONPATH
$W/venv/bin/python -m pytest -s -v tests/diffusion/layers/test_indexed_modulation_part_gate.py -m "core_model and cpu" --run-level "core_model" > $W/logs/pr_mod_pytest_cpu.log 2>&1
echo "pytest exit $?" >> $W/logs/pr_mod_pytest_cpu.log
