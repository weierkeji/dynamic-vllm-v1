# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Source boundary, target weights, cache transport, background bind.
STAGES = {
    0: ("request", "cpu", None, False),
    1: ("step", "cpu", None, False),
    2: ("step", "cpu", "nccl", False),
    10: ("step", "serial", "nccl", False),
    3: ("step", "copy", "nccl", False),
    4: ("step", "alias", "nccl", False),
    5: ("step", "alias", "nccl", True),
    6: ("step", "alias", "direct", True),
    7: ("step", "alias", "direct", True),
    8: ("step", "alias", "view", True),
    9: ("step", "alias", "recycle", True),
}
