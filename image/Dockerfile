# Official vLLM arm64 nightly 9192bb29 plus the Python-only overlay from scripts/make_overlay.sh,
# tonyd2wild's one-hunk change for 1-2 requests in triton mode, and a patched chat template.
FROM vllm/vllm-openai:nightly-9192bb291ca9f67c264152a46458a9dbf97daf48
COPY vllm-overlay/ /tmp/build/overlay/
COPY adaptive_c1.diff chat_template.jinja patch_image.py /tmp/build/
RUN python3 /tmp/build/patch_image.py && rm -rf /tmp/build
ENTRYPOINT []
