#!/bin/bash
# Device check of the revised PR file: same-process A/B against main and the current #11783 head,
# a default-num_stages variant of the same file, then the mirror of the revised NPU test.
W=/home/linchaoying6/omni-npu
D=$W/pr_kernel_ab
cd "$W" || exit 1
source ./env.sh >/dev/null 2>&1
python $D/bench_kernel_ab_safe2.py $D/results_session17.json "${DIE:-0}" upstream=$D/upstream/indexed_modulation.py pr11783new=$D/pr11783new/indexed_modulation.py pr=$D/pr/indexed_modulation.py pr-default-stages=$D/pr/pr_default_stages.py > $D/bench_session17.log 2>&1
echo "bench exit $?" >> $D/bench_session17.log
python $D/npu_pr_test_mirror.py $D/pr/indexed_modulation.py > $D/mirror_session17.log 2>&1
echo "mirror exit $?" >> $D/mirror_session17.log
