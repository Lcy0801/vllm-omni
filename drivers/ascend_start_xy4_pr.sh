source /home/linchaoying6/omni-npu/env.sh
export MODEL=/home/ea-techdata-yyjs-arvr-offline-1/aialgo/models_hub/MiniMax/MiniMax-H3-Image

# ---- NPU end-to-end check of the encoder pull request (2026-12-07) ----
# Without --enforce-eager, so the NPU defaults apply (VAE graphs on when supported).
# PR_TREE selects the vllm_omni package: "before" is the clean 304a7cc01 tree, "after" the
# same tree with the two files of the pull request. The instrumentation directory holds a
# sitecustomize.py that times the pipeline stages; it is not part of the pull request.
# Prepend to the PYTHONPATH of env.sh: its CANN entries (tbe, the CANN site-packages) stay.
export PYTHONPATH=/home/linchaoying6/omni-npu/pr_1207/${PR_TREE:?set PR_TREE}:/home/linchaoying6/omni-npu/pr_1207/instrument${PYTHONPATH:+:$PYTHONPATH}
export PRSTAGE_LOG="${PRSTAGE_LOG:-/home/linchaoying6/omni-npu/results/pr_e2e/stages.log}"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# DiT + VAE resident with TP4, the text encoder stream-offloaded from host memory with
# pin_memory=false (starts reliably; the setting does not touch the encoder stage), AdaLN
# projection weights resident.
exec vllm serve "${MODEL}" --omni \
  --host 127.0.0.1 --port 18089 \
  --served-model-name MiniMaxAI/MiniMax-H3-Image \
  --init-timeout 2400 \
  --num-gpus 4 --tensor-parallel-size 4 --usp 1 --text-encoder-tp-size 4 \
  --cache-config '{"minimax_h3_adaln_offload": false}' \
  --diffusion-offload-config '{"mode":"layer","components":["text_encoder"],"pin_memory":false,"layer_options":{"text_encoder":{"weight_transfer":"rank-local"}}}'
