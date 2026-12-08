source /home/linchaoying6/omni-npu/env.sh
export MODEL=/home/ea-techdata-yyjs-arvr-offline-1/aialgo/models_hub/MiniMax/MiniMax-H3-Image

# ---- NPU end-to-end check of the tiled modulation kernel pull request ----
# PR_TREE selects the vllm_omni package under pr_mod: "before" is the pull request base
# (main e94eab7ab), "after" is the same tree with the pull request's indexed_modulation.py.
# No stage instrumentation: the sitecustomize of pr_1207 hooks pipeline methods that only
# exist in that pull request's tree.
export PYTHONPATH=/home/linchaoying6/omni-npu/pr_mod/${PR_TREE:?set PR_TREE}${PYTHONPATH:+:$PYTHONPATH}
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

exec vllm serve "${MODEL}" --omni \
  --host 127.0.0.1 --port 18089 \
  --served-model-name MiniMaxAI/MiniMax-H3-Image \
  --init-timeout 2400 \
  --num-gpus 4 --tensor-parallel-size 4 --usp 1 --text-encoder-tp-size 4 \
  --cache-config '{"minimax_h3_adaln_offload": false}' \
  --diffusion-offload-config '{"mode":"layer","components":["text_encoder"],"pin_memory":false,"layer_options":{"text_encoder":{"weight_transfer":"rank-local"}}}'
