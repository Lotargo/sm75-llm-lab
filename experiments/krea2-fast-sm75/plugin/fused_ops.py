from pathlib import Path
import ctypes
import torch

_lib=ctypes.CDLL(str(Path(__file__).with_name("fused.dll")))
_ptr=ctypes.c_void_p
_lib.fused_silu_mul.argtypes=[_ptr,_ptr,_ptr,ctypes.c_int64,_ptr]
_lib.fused_silu_mul.restype=ctypes.c_int
_lib.fused_rotate_quant.argtypes=[_ptr,_ptr,_ptr,_ptr,ctypes.c_int,ctypes.c_int,_ptr]
_lib.fused_rotate_quant.restype=ctypes.c_int

def eligible(x):
    return type(x) is torch.Tensor and x.is_cuda and x.dtype==torch.float16 and x.is_contiguous() and not x.requires_grad and torch.cuda.get_device_capability(x.device)==(7,5)

def _ptr_of(x):
    return x.data_ptr()

def _stream(x):
    return torch.cuda.current_stream(x.device).cuda_stream

def _check(code):
    if code:
        raise RuntimeError(f"experimental CUDA launch returned {code}")

def silu_mul(gate,up):
    if not (eligible(gate) and eligible(up) and gate.shape==up.shape and gate.device==up.device):
        return torch.nn.functional.silu(gate).mul_(up)
    with torch.cuda.device(gate.device):
        out=torch.empty_like(gate)
        _check(_lib.fused_silu_mul(_ptr_of(gate),_ptr_of(up),_ptr_of(out),gate.numel(),_stream(gate)))
    return out

def rotate_quant(x,up=None):
    assert eligible(x) and x.ndim==2 and x.shape[-1]==16384
    assert up is None or (eligible(up) and x.shape==up.shape and x.device==up.device)
    m,k=x.shape
    with torch.cuda.device(x.device):
        q=torch.empty((m,k//2),dtype=torch.int8,device=x.device)
        scales=torch.empty((m,1),dtype=torch.float32,device=x.device)
        _check(_lib.fused_rotate_quant(_ptr_of(x),_ptr_of(up) if up is not None else None,_ptr_of(q),_ptr_of(scales),m,k,_stream(x)))
    return q,scales

