import ctypes as c
import json, os, statistics, sys, time
from pathlib import Path

import numpy as np
import torch
import comfy_kitchen as ck
from safetensors import safe_open

root = Path(__file__).resolve().parents[2]
model_dir = Path(os.environ['LOCALAPPDATA']) / 'Comfy-Desktop/ComfyUI-Shared/models'
lab_runs = Path(r'F:\projects\comfyui-performance-lab\runs')
dll_dir = root / 'work/llama/bin'
handles = [os.add_dll_directory(str(dll_dir)), os.add_dll_directory(r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin')]
base = c.CDLL(str(dll_dir / 'ggml-base.dll'))
cuda = c.CDLL(str(dll_dir / 'ggml-cuda.dll'))
P, I, L, S = c.c_void_p, c.c_int, c.c_int64, c.c_size_t
class Init(c.Structure):
    _fields_ = [('mem_size', S), ('mem_buffer', P), ('no_alloc', c.c_bool)]
def bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.restype = result
    fn.argtypes = args
    return fn
init = bind(base, 'ggml_init', P, Init)
free = bind(base, 'ggml_free', None, P)
new_tensor = bind(base, 'ggml_new_tensor_2d', P, P, I, L, L)
matmul = bind(base, 'ggml_mul_mat', P, P, P, P)
new_graph = bind(base, 'ggml_new_graph', P, P)
expand = bind(base, 'ggml_build_forward_expand', None, P, P)
alloc = bind(base, 'ggml_backend_alloc_ctx_tensors', P, P, P)
buffer_free = bind(base, 'ggml_backend_buffer_free', None, P)
set_data = bind(base, 'ggml_backend_tensor_set', None, P, P, S, S)
get_data = bind(base, 'ggml_backend_tensor_get', None, P, P, S, S)
compute = bind(base, 'ggml_backend_graph_compute', I, P, P)
synchronize = bind(base, 'ggml_backend_synchronize', None, P)
backend_init = bind(cuda, 'ggml_backend_cuda_init', P, I)
backend_free = bind(base, 'ggml_backend_free', None, P)
quantize = bind(base, 'ggml_quantize_chunk', S, I, P, P, L, L, L, P)
supports = bind(base, 'ggml_backend_supports_op', c.c_bool, P, P)

def read(path, key):
    with safe_open(str(path), framework='pt') as f:
        return f.get_tensor(key)

def quant(w, kind):
    n, k = w.shape
    buf = np.empty(n * (k // 256 * 176 if kind == 13 else k // 32 * 34), dtype=np.uint8)
    t = time.perf_counter()
    count = quantize(kind, w.ctypes.data, buf.ctypes.data, 0, n, k, None)
    assert count == buf.nbytes
    print('quantized', n, k, kind, 'seconds', round(time.perf_counter()-t, 2), flush=True)
    return buf

def ggml_bench(backend, q, kind, x, n):
    m, k = x.shape
    ctx = init(Init(8*1024**2, None, True))
    assert ctx
    buffer = None
    try:
        w = new_tensor(ctx, kind, k, n)
        a = new_tensor(ctx, 0, k, m)
        y = matmul(ctx, w, a)
        g = new_graph(ctx)
        expand(g, y)
        assert supports(backend, y)
        buffer = alloc(ctx, backend)
        assert buffer
        set_data(w, q.ctypes.data, 0, q.nbytes)
        set_data(a, x.ctypes.data, 0, x.nbytes)
        def run():
            assert compute(backend, g) == 0
            synchronize(backend)
        timing = bench(run)
        out = np.empty((m,n), dtype=np.float32)
        get_data(y, out.ctypes.data, 0, out.nbytes)
        return timing, out
    finally:
        if buffer: buffer_free(buffer)
        free(ctx)

def bench(run):
    for _ in range(3): run()
    results = []
    for _ in range(7):
        start = time.perf_counter()
        run()
        results.append((time.perf_counter()-start)*1000)
    return statistics.median(results)

def error(out, ref):
    o = torch.from_numpy(out).cuda() if isinstance(out,np.ndarray) else out.float()
    return float((torch.linalg.vector_norm(o-ref)/torch.linalg.vector_norm(ref)).item())

def main():
    torch.set_num_threads(4)
    torch.manual_seed(127)
    backend = backend_init(0)
    assert backend
    rows = []
    try:
        key = 'blocks.0.mlp.gate.weight'
        w = read(lab_runs/'krea2-v40-bf16-20261220/moodyKrea2Mix_v40-BF16.safetensors', 'model.diffusion_model.'+key).float().numpy()
        orig = read(lab_runs/'tensorrt-wan-krea-20261220-172822/captures/mlp-00.safetensors', 'x').reshape(-1,w.shape[1]).float()
        packed_path = model_dir/'diffusion_models/moodyKrea2Mix_v40-W4A4-ConvRot-from-BF16.safetensors'
        packed = read(packed_path,key).cuda(), read(packed_path,key+'_scale').cuda()
        q = quant(w,13)
        w_gpu = torch.from_numpy(w).cuda()
        wh = w_gpu.half()
        for m in (128,512,orig.shape[0]):
            x = orig[:m].half(); x_cpu = x.float().numpy(); xg = x.cuda()
            ref = xg.float() @ w_gpu.T
            def fp16():
                out = xg @ wh.T
                torch.cuda.synchronize()
                return out
            def w4():
                out = ck.convrot_w4a4_linear(xg,*packed)
                torch.cuda.synchronize()
                return out
            fp_ms = bench(fp16); w4_ms = bench(w4)
            q_ms,y = ggml_bench(backend,q,13,x_cpu,w.shape[0])
            row = {'model':'Moody-v4 captured MLP gate','m':m,'n':w.shape[0],'k':w.shape[1],'fp16_ms':fp_ms,'w4a4_ms':w4_ms,'q5_k_ms':q_ms,'w4a4_rel_l2':error(w4(),ref),'q5_k_rel_l2':error(y,ref)}
            rows.append(row); print(json.dumps(row),flush=True)
        del w,orig,packed,q,w_gpu,wh,xg,ref,y
        torch.cuda.empty_cache()
        key='model.layers.0.mlp.gate_proj.weight'
        source=model_dir/'text_encoders/qwen3vl_4b_fp8_scaled.safetensors'
        w=read(source,key).float().mul_(read(source,key+'_scale').float()).numpy()
        q=quant(w,13); w_gpu=torch.from_numpy(w).cuda(); wh=w_gpu.half()
        for m in (64,128,512,2048):
            x=torch.randn(m,w.shape[1]).half(); x_cpu=x.float().numpy(); xg=x.cuda(); ref=xg.float()@w_gpu.T
            def fp16():
                out=xg@wh.T
                torch.cuda.synchronize()
                return out
            fp_ms=bench(fp16); q_ms,y=ggml_bench(backend,q,13,x_cpu,w.shape[0])
            row={'model':'Qwen3-VL FP8-derived MLP gate, synthetic activation','m':m,'n':w.shape[0],'k':w.shape[1],'fp16_ms':fp_ms,'q5_k_ms':q_ms,'q5_k_rel_l2':error(y,ref)}
            rows.append(row); print(json.dumps(row),flush=True)
        (Path(__file__).parent/'probe.json').write_text(json.dumps(rows,indent=2))
    finally:
        backend_free(backend)

if __name__ == '__main__':
    with torch.inference_mode(): main()
