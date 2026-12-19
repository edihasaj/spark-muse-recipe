"""Build step: install the overlay, the small scheduling patch and the chat template. Fails if upstream moved."""
import compileall
import importlib.util
import shutil
from pathlib import Path

BUILD = Path('/tmp/build')
VLLM = Path(importlib.util.find_spec('vllm').submodule_search_locations[0])


def replace_once(text: str, old: str, new: str, what: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f'{what} changed upstream; re-check the patch')
    return text.replace(old, new)


shutil.copytree(BUILD / 'overlay/vllm', VLLM, dirs_exist_ok=True)
# Deleted between the nightly and the overlay's base.
(VLLM / 'v1/attention/ops/turboquant_soa/triton_turboquant_decode_v2.py').unlink(missing_ok=True)

# tonyd2wild: keep full draft verification at 1-2 requests. Used only with adaptive verification (triton mode).
hunk = (BUILD / 'adaptive_c1.diff').read_text().splitlines()[3:]
target = VLLM / 'v1/worker/gpu/spec_decode/adaptive_verification.py'
old = '\n'.join(line[1:] for line in hunk if line[:1] in (' ', '-')) + '\n'
new = '\n'.join(line[1:] for line in hunk if line[:1] in (' ', '+')) + '\n'
target.write_text(replace_once(target.read_text(), old, new, 'adaptive_verification.py'))

# Meta's template raises on an effort outside low|medium|high|xhigh and defaults to xhigh, which is slow.
# Coding clients send none or minimal, or nothing at all: map those and default to medium.
old = "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}\n"
new = ("{%- set reasoning_effort = reasoning_effort | default('medium', true) -%}\n"
       "{%- set reasoning_effort = {'none': 'low', 'minimal': 'low', 'max': 'xhigh'}.get(reasoning_effort, reasoning_effort) -%}\n")
template = Path('/opt/muse/chat_template.jinja')
template.parent.mkdir(parents=True)
template.write_text(replace_once((BUILD / 'chat_template.jinja').read_text(), old, new, 'chat template'))

for part in ('model_executor/models', 'v1/attention', 'v1/worker/gpu/spec_decode'):
    if not compileall.compile_dir(VLLM / part, quiet=1):
        raise SystemExit(f'{part} does not compile')
