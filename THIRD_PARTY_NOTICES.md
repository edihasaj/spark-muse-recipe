# Third-party notices

This repository is MIT licensed. It builds on the following work, which keeps its own licence.

- **vLLM** (Apache-2.0), <https://github.com/vllm-project/vllm>. `scripts/make_overlay.sh` downloads files from commit
  `e95e1ea2` (pull request #75863) and merges `muse_glimmer.py` from `9a768a06` (pull request #75696). They are not
  stored here.
- **tonyd2wild/Muse-Glimmer-1.5-30B-NVFP4-DGX-Spark** (Apache-2.0),
  <https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-NVFP4-DGX-Spark>. `image/adaptive_c1.diff` is copied from that
  repository and modifies a vLLM file. The kernel and compilation settings in `scripts/run.sh` follow its recipe.
- **Muse Glimmer 1.5** by Meta (Apache-2.0, with Meta's usage policy),
  <https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4>. `scripts/download.sh` fetches the weights and the chat
  template. The image build changes two lines of the template.
