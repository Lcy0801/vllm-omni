#!/bin/bash
# Device check of the SoC-gated head: operator A/B against main, then the committed test module
# under the CI command of the A3 layer-tests step.
W=/home/linchaoying6/omni-npu
D=$W/pr_kernel_ab
cd "$W" || exit 1
source ./env.sh >/dev/null 2>&1
mkdir -p $D/pr_gated
cp $W/pr_mod/gated/indexed_modulation.py $D/pr_gated/indexed_modulation.py
python $D/bench_kernel_ab_safe2.py $D/results_session18.json "${DIE:-0}" upstream=$D/upstream/indexed_modulation.py pr=$D/pr_gated/indexed_modulation.py > $D/bench_session18.log 2>&1
echo "bench exit $?" >> $D/bench_session18.log
bash $W/pr_mod/run_pr_mod_pytest_gated.sh
