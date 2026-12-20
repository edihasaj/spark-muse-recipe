#!/usr/bin/env bash
# Create (not start) the Muse Glimmer 1.5 worker on one DGX Spark.
#   KEY_FILE=~/.config/muse/api_key ./scripts/run.sh [fa2|triton]   then: docker start muse-glimmer
#
# fa2 (default): FlashAttention with PR #75863's split-KV kernel, BF16 KV cache, 7 draft tokens.
#                Fastest for agent-style turns. The kernel needs an unquantized KV cache.
# triton:        tonyd2wild's settings: TRITON_ATTN, FP8 KV cache (twice the context), 15 draft tokens.
set -euo pipefail
mode="${1:-fa2}"; [[ "$mode" =~ ^(fa2|triton)$ ]] || { echo "usage: $0 [fa2|triton]" >&2; exit 2; }
image="${IMAGE:-spark-muse:20261219}"; name="${NAME:-muse-glimmer}"
bind="${BIND:-127.0.0.1}"; port="${PORT:-8000}"; restart="${RESTART:-unless-stopped}"
read -r -a served <<< "${SERVED_NAMES:-muse-glimmer-1.5}"
max_seqs="${MAX_SEQS:-8}"; max_len="${MAX_LEN:-524288}"   # 8 full sessions fit the KV cache, so none is evicted
# Without a cap, one long new prompt takes every step for itself and all other requests wait until it has been read.
# vLLM applies the cap only while other requests are present.
long_prefill="${LONG_PREFILL:-1024}"
key_file="${KEY_FILE:?set KEY_FILE to a file holding the API key}"
[[ -s "$key_file" ]] || { echo "missing $key_file" >&2; exit 1; }
cache="${CACHE_DIR:-$HOME/.cache}"; hf="${HF_HOME:-$HOME/.cache/huggingface}"
model=meta-models/Muse-Glimmer-1.5-30B-NVFP4;           model_rev=10be8b0abc62ea899ac715f7d9ad29517b203604
draft=meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant; draft_rev=29586efd3008f8df8f0c6fd573ec283e3cd85e43
if docker container inspect "$name" >/dev/null 2>&1; then echo "container $name exists; rename or remove it first" >&2; exit 1; fi
spec="\"method\":\"dflash\",\"model\":\"$draft\",\"revision\":\"$draft_rev\""
if [[ "$mode" == triton ]]; then
  spec+=",\"num_speculative_tokens\":${SPEC_TOKENS:-15},\"enable_adaptive_verification\":true"
  attention=(--attention-backend TRITON_ATTN --kv-cache-dtype fp8)
else
  spec+=",\"num_speculative_tokens\":${SPEC_TOKENS:-7}"
  attention=(--attention-backend FLASH_ATTN --kv-cache-dtype auto)
fi
ports=(); for b in $bind; do ports+=(-p "$b:$port:8000"); done
# vLLM's compile-cache key omits the draft length and the kernel backend: keep one cache per configuration.
mkdir -p "$cache/vllm-$name-$mode" "$cache/flashinfer" "$cache/triton"
docker create --name "$name" --restart "$restart" --init --stop-timeout 120 \
  --gpus all --ipc host --shm-size 16g --ulimit memlock=-1 --ulimit stack=67108864 "${ports[@]}" \
  -v "$hf:/root/.cache/huggingface" -v "$cache/vllm-$name-$mode:/root/.cache/vllm" \
  -v "$cache/flashinfer:/root/.cache/flashinfer" -v "$cache/triton:/root/.triton" \
  --env-file <(printf 'VLLM_API_KEY=%s\n' "$(tr -d '\r\n' < "$key_file")") -e HF_HUB_OFFLINE=1 "$image" \
  vllm serve "$model" --revision "$model_rev" --served-model-name "${served[@]}" --host 0.0.0.0 --port 8000 \
    --gpu-memory-utilization "${GPU_UTIL:-0.8}" --max-model-len "$max_len" --max-num-seqs "$max_seqs" --max-num-batched-tokens 8192 \
    --long-prefill-token-threshold "$long_prefill" \
    --limit-mm-per-prompt '{"image":4,"video":0}' --enable-prefix-caching --enable-prompt-tokens-details \
    --chat-template /opt/muse/chat_template.jinja --generation-config auto \
    --reasoning-parser muse_glimmer --tool-call-parser muse_glimmer --enable-auto-tool-choice \
    --kernel-config '{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"humming"}}' \
    --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,32,48,64,96,128,192,256],"pass_config":{"fuse_norm_quant":true}}' \
    --speculative-config "{$spec}" "${attention[@]}" >/dev/null
echo "created $name ($mode): docker start $name"
