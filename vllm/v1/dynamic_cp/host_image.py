# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact-sized anonymous host buffers for prepared weight images."""

import ctypes
import mmap

from vllm.device_allocator import cumem


class Region:
    chunk = 512 * 2**20

    def __init__(self, capacity):
        assert capacity > 0
        self.capacity = (capacity + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
        self.area = mmap.mmap(
            -1,
            self.capacity,
            flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )
        self.ptr = ctypes.addressof(ctypes.c_ubyte.from_buffer(self.area))
        self.registered = []
        try:
            for offset in range(0, self.capacity, self.chunk):
                size = min(self.chunk, self.capacity - offset)
                addr = self.ptr + offset
                code = cumem.libcudart.cudaHostRegister(addr, size, 0)
                if code:
                    cumem.libcudart.cudaGetLastError()
                    raise RuntimeError(
                        f"cudaHostRegister returned {code} at {offset}/{self.capacity}"
                    )
                self.registered.append(addr)
        except BaseException:
            self.close()
            raise

    def copy(self, offset, device, size, to_host):
        assert offset >= 0 and offset + size <= self.capacity
        pos = 0
        while pos < size:
            n = min(size - pos, self.chunk - (offset + pos) % self.chunk)
            host = self.ptr + offset + pos
            gpu = device + pos
            if to_host:
                cumem.libcudart.cudaMemcpy(host, gpu, n)
            else:
                cumem.libcudart.cudaMemcpy(gpu, host, n)
            pos += n

    def close(self):
        for addr in reversed(self.registered):
            code = cumem.libcudart.cudaHostUnregister(addr)
            if code:
                raise RuntimeError(f"cudaHostUnregister returned {code}")
        self.registered.clear()
        self.area.close()


def region(owner, name, size):
    current = getattr(owner, name, None)
    if current is not None and current.capacity < size:
        current.close()
        current = None
    if current is None:
        current = Region(size)
        setattr(owner, name, current)
    return current
