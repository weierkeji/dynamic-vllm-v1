# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Run inside each source worker using its original PCP group."""

import json

import torch

from . import vm


def read(name):
    return json.loads((vm.work / name).read_text())


def mapped(layout):
    rank, cp, size = layout["rank"], layout["cp"], layout["size"]
    (handle,) = vm.imported(rank, f"pages{cp}", 1)
    address = vm.get("reserve", size)
    vm.call("assign", address, size, handle, torch.accelerator.current_device_index())
    vm.call("giveup", handle)
    return address
