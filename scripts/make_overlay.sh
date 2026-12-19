#!/usr/bin/env bash
# Rebuild image/vllm-overlay/ from public vLLM sources: the Python files that turn nightly 9192bb29 into
# vLLM main at 3af0e73c + PR #75863 (split-KV attention for Spark's GPU family) + PR #75696 (Muse Glimmer 1.5).
# No vLLM build is needed. Every file must match image/overlay.blobs, the git blobs that were benchmarked.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"; out="$root/image/vllm-overlay"; list="$root/image/overlay.blobs"
splitkv=e95e1ea2061b20e464a0638ac5fa96fcbeedbddc    # PR #75863, based on main at 3af0e73c
muse=9a768a06047ee64ea7c9b8598d4f3c67e3174162       # PR #75696
base=0baddc70506291acb8871dd02b444fe83e13fa4f       # common ancestor of the two
raw=https://raw.githubusercontent.com/vllm-project/vllm
merged=vllm/model_executor/models/muse_glimmer.py   # the one file both pull requests change
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
rm -rf "$out"; mkdir -p "$out"
awk -v raw="$raw/$splitkv" -v out="$out" '{printf "url = \"%s/%s\"\noutput = \"%s/%s\"\n", raw, $2, out, $2}' "$list" > "$work/files"
curl -fsSL --retry 3 --parallel --parallel-max 12 --create-dirs --config "$work/files"
curl -fsSL --retry 3 -o "$work/base" "$raw/$base/$merged"
curl -fsSL --retry 3 -o "$work/muse" "$raw/$muse/$merged"
git merge-file -q "$out/$merged" "$work/base" "$work/muse"
while read -r blob path; do
  [[ "$(git hash-object "$out/$path")" == "$blob" ]] || { echo "unexpected content: $path" >&2; exit 1; }
done < "$list"
echo "overlay ready: $(wc -l < "$list" | tr -d ' ') files match"
