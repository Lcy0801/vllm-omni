#!/bin/bash
# Narrowed-gate head validation: operator A/B and the CI-command pytest, then the end-to-end A/B.
W=/home/linchaoying6/omni-npu
D=$W/pr_kernel_ab
cd "$W" || exit 1
source ./env.sh >/dev/null 2>&1
mkdir -p $D/pr_final
cp $W/pr_mod/gated/indexed_modulation.py $D/pr_final/indexed_modulation.py
python $D/bench_kernel_ab_safe2.py $D/results_session20.json "${DIE:-0}" upstream=$D/upstream/indexed_modulation.py pr=$D/pr_final/indexed_modulation.py > $D/bench_session20.log 2>&1
echo "bench exit $?" >> $D/bench_session20.log
bash $W/pr_mod/run_pr_mod_pytest_gated.sh
bash $W/pr_mod_gated_e2e/run_pr_mod_e2e_gated.sh > $W/logs/pr_mod_e2e_gated_driver.log 2>&1
echo "e2e driver exit $?" >> $W/logs/pr_mod_e2e_gated_driver.log
