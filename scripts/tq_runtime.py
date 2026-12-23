"""Packed TQK6/7 inference in the dense Qwen adapter."""

import ctypes as C

import numpy as np
import torch
from convert_tq import BASE, h128


class Trellis:
    def __init__(self):
        dll = C.CDLL(str(BASE / "work/tq_runtime.dll"))
        self.project = dll.project
        self.project.argtypes = [C.c_void_p] * 4 + [C.c_int] * 3 + [C.c_void_p]
        self.project.restype = C.c_int
        table = C.CDLL(str(BASE / "work/trellis.dll")).tqe_table
        table.restype = C.POINTER(C.c_int16)
        table.argtypes = [C.c_int]
        self.lut = torch.from_numpy(
            np.ctypeslib.as_array(table(145), shape=(32768, 4)).copy()
        ).cuda()
        self.h = h128().cuda()

    def apply(self, q, z=None):
        n, blocks, sz = q.shape
        assert (
            q.is_cuda
            and q.dtype == torch.uint8
            and q.is_contiguous()
            and sz in (26, 30)
        )
        if z is not None:
            assert (
                z.is_contiguous()
                and z.is_cuda
                and z.dtype == torch.float32
                and z.shape == (1, blocks * 128)
            )
        out = torch.empty(
            (1, n) if z is not None else (n, blocks * 128),
            device=q.device,
            dtype=torch.float32,
        )
        rc = self.project(
            q.data_ptr(),
            self.lut.data_ptr(),
            z.data_ptr() if z is not None else None,
            out.data_ptr(),
            n,
            blocks,
            (sz - 2) // 4,
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(f"TQ CUDA {rc}")
        return out

    def rotate(self, x, sign):
        return ((x * sign).reshape(-1, 128) @ self.h).view_as(x)

    def linear(self, z, weight):
        q, _ = weight
        if z.shape[0] == 1:
            return self.apply(q, z)
        return torch.nn.functional.linear(z.half(), self.apply(q).half()).float()
