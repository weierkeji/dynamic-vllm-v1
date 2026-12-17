# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import os
import subprocess
import sys
import time
from pathlib import Path

node = Path(os.environ["NODE"])
gpus = [r.split(", ")[1] for r in (node / "gpus.csv").read_text().splitlines()]
model = os.environ["MODEL"]
assert Path(model).is_absolute() and Path(model).is_dir()
assert len(gpus) == len(set(gpus)) == 8
if not __debug__ or any(
    Path(os.environ[x]).stat().st_mode & 0o077 for x in ("NODE", "WORK")
):
    raise RuntimeError("Use private run directories with assertions enabled")
(node / "cache").write_text(model)


def start(cp, port, rep=0):
    assert cp in (4, 8)
    from vllm.v1.dynamic_cp.layout import MIXED

    physical = list(range(8)) if cp != 4 else list(MIXED[rep])
    dev = ",".join(gpus[i] for i in physical)
    cc = [
        dict(
            kv_connector="NixlConnector",
            kv_role="kv_producer",
            kv_connector_extra_config=dict(
                enforce_handshake_compat=False,
                num_threads=1,
                glm5next_pcp_transfer=True,
            ),
        ),
        dict(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config=dict(
                spec_name="TieringOffloadingSpec", cpu_bytes_to_use=(cp * 8) << 30
            ),
        ),
    ]
    cc[0]["kv_connector_module_path"] = "vllm.v1.dynamic_cp.cache_ipc"
    extra = {"glm5next_kda_tp_on_pcp": True}
    if cp == 4:
        extra["glm5next_kda_head_order"] = [device // 2 for device in physical]
    args = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        model,
        "--served-model-name",
        "glm-flash",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--reasoning-parser",
        "glm45",
        "--tool-call-parser",
        "glm47",
        "--enable-auto-tool-choice",
        "--language-model-only",
        "--enable-expert-parallel",
        "--kv-cache-dtype",
        "fp8_ds_mla",
        "--max-model-len",
        "142000",
        "--moe-backend",
        "deep_gemm",
        "--kernel-config",
        '{"enable_flashinfer_autotune":false,"linear_backend":"deep_gemm"}',
        "--speculative-config",
        '{"method":"mtp","num_speculative_tokens":3}',
        "--kv-transfer-config",
        json.dumps(
            dict(
                kv_connector="MultiConnector",
                kv_role="kv_both",
                kv_connector_extra_config=dict(connectors=cc),
            )
        ),
    ]
    args += [
        "--additional-config",
        json.dumps(extra),
        "-pcp",
        str(cp),
        "-dcp",
        str(cp),
        "--dcp-comm-backend",
        "ag_rs",
        "--cp-kv-cache-interleave-size",
        "64",
        "--all2all-backend",
        "deepep_high_throughput",
        "--gpu-memory-utilization",
        "0.83" if cp == 4 else "0.65",
        "--max-num-batched-tokens",
        "16384",
        "--max-num-seqs",
        "32",
        "-cc",
        '{"cudagraph_mode":"NONE"}',
        "-ac",
        '{"sparse_mla_force_mqa":true,"backend":"FLASHMLA_SPARSE"}',
        "--enable-sleep-mode",
        "--worker-extension-cls",
        "vllm.v1.dynamic_cp.worker.SwitchProbe",
        "--kv-cache-memory-bytes",
        str(int(os.getenv("CAP", 8)) << 30),
    ]
    env = os.environ | dict(
        CUDA_VISIBLE_DEVICES=dev,
        LAYOUT=str(cp),
        PORT=str(port),
        SLOT=str(rep),
        VLLM_NIXL_SIDE_CHANNEL_PORT=str(port + 1000),
        VLLM_SERVER_DEV_MODE="1",
    )
    args += [
        "--scheduler-cls",
        "vllm.v1.dynamic_cp.scheduler.OnlineScheduler",
        "--long-prefill-token-threshold",
        "512",
    ]
    args += ["--middleware", "vllm.v1.dynamic_cp.prompt_store.LocalPrompts"]
    log = node / f"serve-{port}-{time.time_ns()}.log"
    with log.open("w") as fd:
        p = subprocess.Popen(
            args,
            stdout=fd,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )
    (node / f"e{port}.json").write_text(
        json.dumps(
            dict(
                path=str(log), devices=physical, pid=p.pid, args=args, start=time.time()
            ),
            indent=2,
        )
    )
    print(p.pid, log)


tag = sys.argv[1]
assert tag in ("p4", "p8")
if tag == "p4":
    for i in range(2):
        start(4, 18140 + i, i)
if tag == "p8":
    start(8, 18180)
