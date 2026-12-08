#!/bin/bash
# Record the interpreter and library versions and paths of the end-to-end environment.
W=/home/linchaoying6/omni-npu
cd $W || exit 1
source $W/env.sh >/dev/null 2>&1
python - > $W/logs/pr_mod_env_probe.txt 2>&1 <<'PY'
import sys
import torch
import torch_npu
import triton
import vllm
print("python", sys.version.split()[0], sys.executable)
print("torch", torch.__version__, torch.__file__)
print("torch_npu", torch_npu.__version__, torch_npu.__file__)
print("triton", triton.__version__, triton.__file__)
print("vllm", vllm.__version__, vllm.__file__)
PY
echo "probe exit $?" >> $W/logs/pr_mod_env_probe.txt
