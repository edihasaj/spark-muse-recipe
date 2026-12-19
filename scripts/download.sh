#!/usr/bin/env bash
# Download the pinned weights (17.4 GB + 1.9 GB drafter) and copy the chat template for the image build.
# Runs `hf` from the vLLM image, with capped memory so it is safe beside a running model.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"; hf="${HF_HOME:-$HOME/.cache/huggingface}"; mkdir -p "$hf"
base=vllm/vllm-openai:nightly-9192bb291ca9f67c264152a46458a9dbf97daf48
docker image inspect "$base" >/dev/null 2>&1 || docker pull "$base"
model_rev=10be8b0abc62ea899ac715f7d9ad29517b203604
fetch() { docker run --rm --memory 3g --cpus 4 -e HF_HUB_DISABLE_XET=1 -v "$hf:/root/.cache/huggingface" --entrypoint hf "$base" download "$1" --revision "$2" --max-workers 4; }
fetch meta-models/Muse-Glimmer-1.5-30B-NVFP4 "$model_rev" & a=$!
fetch meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant 29586efd3008f8df8f0c6fd573ec283e3cd85e43 & b=$!
wait "$a"; wait "$b"
cp -L "$hf/hub/models--meta-models--Muse-Glimmer-1.5-30B-NVFP4/snapshots/$model_rev/chat_template.jinja" "$root/image/chat_template.jinja"
echo "weights and chat template ready"
