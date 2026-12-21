#!/bin/bash
# Build the caption pipeline's own environment at scripts/vpt_caption_gen/.venv.
#
#   ./install.sh                                   # plugins from <repo>/ext/cosmos-framework
#   COSMOS_FRAMEWORK=/path/to/cosmos-framework TORCH_BACKEND=cu128 ./install.sh
#
# Imperative rather than `uv sync`: the two NVIDIA plugins are path installs out of the
# cosmos-framework checkout, transformers-cosmos3 first (vllm-cosmos3 path-depends on it), and
# vllm-cosmos3 with --no-deps (a full resolution fights vLLM's own pins).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../.." && pwd)
COSMOS_FRAMEWORK=${COSMOS_FRAMEWORK:-$REPO_ROOT/ext/cosmos-framework}
TORCH_BACKEND=${TORCH_BACKEND:-cu130}   # the CUDA build of torch; pick the one the driver supports
VENV=${VENV:-$HERE/.venv}

[[ -d $COSMOS_FRAMEWORK/packages/transformers-cosmos3 && -d $COSMOS_FRAMEWORK/packages/vllm-cosmos3 ]] || {
    echo "ERROR: no cosmos-framework checkout at $COSMOS_FRAMEWORK (see README.md, Environment)" >&2
    exit 1
}

echo "--- creating $VENV (python 3.12) ---"
uv venv --python 3.12 "$VENV"
export VIRTUAL_ENV=$VENV

echo "--- vllm and the scripts' direct imports ($TORCH_BACKEND) ---"
uv pip install --torch-backend="$TORCH_BACKEND" -r "$HERE/pyproject.toml"

echo "--- NVIDIA plugins (transformers-cosmos3 first: vllm-cosmos3 path-depends on it) ---"
uv pip install "$COSMOS_FRAMEWORK/packages/transformers-cosmos3"
uv pip install --no-deps "$COSMOS_FRAMEWORK/packages/vllm-cosmos3"

echo "--- verify ---"
"$VENV/bin/python" -c "import vllm, transformers_cosmos3, vllm_cosmos3, av, cv2, numpy, jsonschema; print('vllm', vllm.__version__)"
echo "=== INSTALL OK: $VENV ==="
