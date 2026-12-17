# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib


class SwitchProbe:
    def switch_op(self, op, **kwargs):
        from . import worker_ops

        return importlib.reload(worker_ops).action(self, op, **kwargs)
