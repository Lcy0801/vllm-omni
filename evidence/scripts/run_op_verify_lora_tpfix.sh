#!/bin/bash
# 真机验证（LoRA + TP 切分补丁）：与 run_op_verify_lora.sh 相同，但 vllm_omni 换成打过补丁的独立树副本，
# 并加载带 TP 切片核对的插桩。
W=/home/linchaoying6/omni-npu
V=$W/op_verify
cd "$V" || exit 1
source $W/env.sh
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,4,5}
export PYTHONPATH=$W/op_verify/vllm_omni_tp_lora:$V/stubs:$V/instrument_tp:$V/LyncraRayOperatorLibrary${PYTHONPATH:+:$PYTHONPATH}
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
echo "[verify] start $(date '+%F %T') visible=$ASCEND_RT_VISIBLE_DEVICES driver=run_op_verify_lora.py tree=vllm_omni_tp_lora"
exec $W/venv/bin/python run_op_verify_lora.py
