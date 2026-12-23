import json, statistics
from pathlib import Path
import torch
import comfy_kitchen as ck
import probe as p

def main():
    torch.set_num_threads(4)
    torch.manual_seed(127)
    backend = p.backend_init(0)
    source=p.model_dir/'text_encoders/qwen3vl_4b_fp8_scaled.safetensors'
    current=p.model_dir/'text_encoders/qwen3vl_4b-INT8-ConvRot.safetensors'
    rows=[]
    try:
        for role,kind in [('gate_proj',13),('down_proj',8)]:
            key=f'model.layers.0.mlp.{role}.weight'
            w=p.read(source,key).float().mul_(p.read(source,key+'_scale').float()).numpy()
            q=p.quant(w,kind); wg=torch.from_numpy(w).cuda(); wh=wg.half()
            packed = p.read(current,key).cuda(), p.read(current,key+'_scale').cuda()
            for m in (64,128,512,2048):
                x=torch.randn(m,w.shape[1]).half(); x_cpu=x.float().numpy(); xg=x.cuda(); ref=xg.float() @ wg.T
                def fp16():
                    out=xg @ wh.T
                    torch.cuda.synchronize()
                    return out
                def int8():
                    out=ck.int8_linear(xg,*packed,out_dtype=torch.float16,convrot=True,convrot_groupsize=256)
                    torch.cuda.synchronize()
                    return out
                results=[]
                for order in (('fp16','int8','mixed'),('mixed','int8','fp16')):
                    run={}
                    for mode in order:
                        if mode=='mixed':
                            run[mode],y=p.ggml_bench(backend,q,kind,x_cpu,w.shape[0])
                        else:
                            run[mode]=p.bench(fp16 if mode=='fp16' else int8)
                    results.append(run)
                report={'role':role,'type':'Q5_K' if kind==13 else 'Q8_0','m':m,'n':w.shape[0],'k':w.shape[1],**{f'{k}_ms':statistics.median(r[k] for r in results) for k in results[0]},'int8_rel_l2':p.error(int8(),ref),'mixed_rel_l2':p.error(y,ref)}
                rows.append(report); print(json.dumps(report),flush=True)
            del w,q,wg,wh,packed,xg,ref,y
            torch.cuda.empty_cache()
        (Path(__file__).parent/'encoder.json').write_text(json.dumps(rows,indent=2))
    finally:
        p.backend_free(backend)

if __name__=='__main__':
    with torch.inference_mode(): main()
