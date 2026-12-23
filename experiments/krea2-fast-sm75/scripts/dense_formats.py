"""Resident SM75 kernel comparison on matched source weights and inputs."""
import json
import statistics
import sys
import time
from pathlib import Path
import numpy as np
import torch
import comfy_kitchen as ck
import probe as p

row_size = p.bind(p.base,'ggml_row_size',p.S,p.I,p.L)
formats = {'ggml_q4_0':2,'ggml_q4_k':12,'ggml_q8_0':8}

def quant(w,kind):
    n,k=w.shape
    buf=np.empty(n*row_size(kind,k),np.uint8)
    t=time.perf_counter()
    count=p.quantize(kind,w.ctypes.data,buf.ctypes.data,0,n,k,None)
    assert count==buf.nbytes
    print('quantized',kind,n,k,round(time.perf_counter()-t,2),'s',flush=True)
    return buf

def compare(backend,w,x,packed8,packed4,label):
    n,k=w.shape
    q={name:quant(w,kind) for name,kind in formats.items()}
    wg=torch.from_numpy(w).cuda(); wh=wg.half()
    rows=[]
    for m in sorted(set(min(x.shape[0],v) for v in (64,128,512,x.shape[0]))):
        xg=x[:m].cuda().half().contiguous(); xcpu=xg.float().cpu().numpy(); ref=xg.float()@wg.T
        def fp16():
            out=xg@wh.T; torch.cuda.synchronize(); return out
        def cr8():
            out=ck.int8_linear(xg,*packed8,out_dtype=torch.float16,convrot=True,convrot_groupsize=256); torch.cuda.synchronize(); return out
        def cr4():
            out=ck.convrot_w4a4_linear(xg,*packed4); torch.cuda.synchronize(); return out
        methods={'fp16':fp16,'int8_cr':cr8,'w4a4_cr':cr4}
        order=list(methods)+list(formats)
        measurements=[]; errors={}
        for names in (order,order[::-1]):
            run={}
            for name in names:
                if name in formats:
                    run[name],out=p.ggml_bench(backend,q[name],formats[name],xcpu,n)
                else:
                    run[name]=p.bench(methods[name]); out=methods[name]()
                errors[name]=p.error(out,ref)
                del out
            measurements.append(run)
        result={'layer':label,'m':m,'n':n,'k':k,'ms':{name:statistics.median(r[name] for r in measurements) for name in order},'relative_l2':errors}
        print(json.dumps(result),flush=True); rows.append(result)
    return rows

def main():
    torch.set_num_threads(4)
    backend=p.backend_init(0)
    source=p.lab_runs/'krea2-v40-bf16-20261220/moodyKrea2Mix_v40-BF16.safetensors'
    current8=p.model_dir/'diffusion_models/moodyKrea2Mix_v40-INT8-ConvRot-from-BF16.safetensors'
    current4=p.model_dir/'diffusion_models/moodyKrea2Mix_v40-W4A4-ConvRot-from-BF16.safetensors'
    key='blocks.0.mlp.gate.weight'
    x=p.read(p.lab_runs/'tensorrt-wan-krea-20261220-172822/captures/mlp-00.safetensors','x').reshape(-1,6144).half()
    rows=[]
    try:
        w=p.read(source,'model.diffusion_model.'+key).float().numpy()
        packed8=p.read(current8,key).cuda(),p.read(current8,key+'_scale').cuda()
        packed4=p.read(current4,key).cuda(),p.read(current4,key+'_scale').cuda()
        rows+=compare(backend,w,x,packed8,packed4,'Moody BF16 MLP gate')
        # Derive the down-projection input from the two actual source projections.
        xg=x.cuda(); gate=torch.nn.functional.linear(xg,torch.from_numpy(w).cuda().half())
        up=torch.nn.functional.linear(xg,p.read(source,'model.diffusion_model.blocks.0.mlp.up.weight').cuda().half())
        x=(torch.nn.functional.silu(gate)*up).cpu(); del gate,up,xg,w,packed8,packed4
        torch.cuda.empty_cache()
        key='blocks.0.mlp.down.weight'
        w=p.read(source,'model.diffusion_model.'+key).float().numpy()
        packed8=p.read(current8,key).cuda(),p.read(current8,key+'_scale').cuda()
        packed4=p.read(current4,key).cuda(),p.read(current4,key+'_scale').cuda()
        rows+=compare(backend,w,x,packed8,packed4,'Moody BF16 MLP down')
        (Path(__file__).parent/'moody-q4-q8.json').write_text(json.dumps(rows,indent=2))
    finally:
        p.backend_free(backend)

if __name__=='__main__':
    with torch.inference_mode(): main()
