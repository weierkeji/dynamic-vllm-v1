#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from the checkout on a private disposable eight-GPU node.
set -euo pipefail
umask 077
: "${MODEL:?absolute path to local model}" "${WORK:?private scratch directory}"
export NODE="$WORK/node"
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
driver="$root/benchmarks/agentx_step/scripts"
test -f "$root/vllm/v1/dynamic_cp/worker.py"
test -f "$WORK/agentx-tokens.json"
test -z "${PYTHONOPTIMIZE:-}"
test "$(stat -c %u:%a "$WORK")" = "$(id -u):700"
mkdir -m 700 "$NODE"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_DEEP_GEMM=1 VLLM_USE_DEEP_GEMM_E8M0=1
export VLLM_SSM_CONV_STATE_LAYOUT=DS NVSHMEM_QP_DEPTH=1026
export UCX_TLS=rc,cuda_copy,cuda_ipc,self,sm,tcp
export NCCL_DEBUG=WARN NVSHMEM_DEBUG=WARN GLM_FLASH_TRANSFER=1 GLM_WEIGHTS_MODE=real
export VLLM_HOST_IP=127.0.0.1 VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export PYTHONPATH="$driver:$root"
export CACHE_CUT_TOKENS=27648 CAP=8 AX_GROUPS=mixed
unset HANDOFF CANCEL_STEP PREPARE_REQUESTS AUDIT_STEPS ONE_WAY
py="$PWD/.venv/bin/python"
test -x "$py"
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total \
    --format=csv,noheader,nounits > "$NODE/gpus.csv"
awk -F', ' '$1 != NR-1 || $4 !~ /^[0-9]+$/ || $4 >= 500 { bad=1 }
    END {exit bad || NR!=8}' "$NODE/gpus.csv"
compile_kernel() {
    nvcc -std=c++17 -O3 -arch=sm_90 -shared -Xcompiler -fPIC \
        "benchmarks/agentx_step/kernels/$1.cu" --cudart=shared -lcuda -o "$WORK/$2.so"
}
compile_kernel native native
compile_kernel move move
compile_kernel split_read read
"$py" "$driver/start.py" p4
"$py" "$driver/ctrl.py" 4 wait
"$py" "$driver/ctrl.py" 4 online_permute
"$py" "$driver/client_online.py" 4 smoke4
"$py" "$driver/client_online.py" 4 ref4
"$py" "$driver/ctrl.py" 4 snapshot shadow metadata park
"$py" "$driver/start.py" p8
"$py" "$driver/ctrl.py" 8 wait snapshot shadow home
"$py" "$driver/client_online.py" 8 smoke8
"$py" "$driver/client_online.py" 8 ref8
"$py" "$driver/ctrl.py" 4 online_free
"$py" "$driver/ctrl.py" 8 online_free
"$py" - <<'PY'
import ctrl

sizes = [r["size"] for r in ctrl.rpc(8, "online_ws")]
assert sizes.count(min(sizes)) >= 7
ctrl.rpc(8, "online_ws", size=min(sizes))
assert all(r["ready"] for r in ctrl.rpc(8, "online_pool"))
PY
"$py" "$driver/ctrl.py" 8 online_open online_initialize
"$py" "$driver/ctrl.py" 4 online_open
"$py" "$driver/ctrl.py" 8 online_plan
AUDIT_STEPS=1 CANCEL_STEP=1 HANDOFF=async_lease "$py" "$driver/resident.py" skip1
