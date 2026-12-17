# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check both server command lines without starting a model or importing Torch."""

import ast
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from dynamic_cp import layout

ROOT = Path(__file__).resolve().parents[3]
START = Path(__file__).resolve().parents[1] / "scripts" / "start.py"


def check_class(path):
    module, _, cls = path.rpartition(".")
    source = ROOT.joinpath(*module.split(".")).with_suffix(".py")
    tree = ast.parse(source.read_bytes())
    assert any(isinstance(t, ast.ClassDef) and t.name == cls for t in tree.body), path


def check_launch(cp):
    args0 = [str(START), f"p{cp}"]
    with (
        patch.dict(sys.modules, {"vllm.v1.dynamic_cp.layout": layout}),
        patch.object(sys, "argv", args0),
        patch("subprocess.Popen") as spawn,
    ):
        spawn.return_value.pid = 1
        runpy.run_path(str(START), run_name="__main__")
    assert len(spawn.call_args_list) == 8 // cp
    devices = []
    for call in spawn.call_args_list:
        args = call.args[0]
        physical = call.kwargs["env"]["CUDA_VISIBLE_DEVICES"].split(",")
        devices.extend(physical)
        assert len(physical) == cp

        def opt(key, args=args):
            return args[args.index(key) + 1]

        assert opt("-pcp") == opt("-dcp") == str(cp)
        assert opt("--host") == "127.0.0.1"
        for flag in ("--worker-extension-cls", "--scheduler-cls", "--middleware"):
            if flag in args:
                check_class(opt(flag))
        config = json.loads(opt("--kv-transfer-config"))
        transfer = config["kv_connector_extra_config"]["connectors"][0]
        if "kv_connector_module_path" in transfer:
            check_class(
                transfer["kv_connector_module_path"] + "." + transfer["kv_connector"]
            )
        order = json.loads(opt("--additional-config")).get("glm5next_kda_head_order")
        if order is not None:
            assert order == [int(device) // 2 for device in physical]
    assert sorted(devices) == list("01234567")


with TemporaryDirectory() as tmp:
    (Path(tmp) / "gpus.csv").write_text("".join(f"{i}, {i}, GPU\n" for i in range(8)))
    with (
        patch.dict(os.environ, dict(NODE=tmp, WORK=tmp, MODEL=tmp)),
        patch("builtins.print"),
    ):
        for cp in (4, 8):
            check_launch(cp)
print("PASS P8 and paired P4 launch arguments and extension paths")
