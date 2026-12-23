import json, statistics
from pathlib import Path
import torch
import comfy_kitchen as ck
import probe as p

def main():
    torch.set_num_threads(4)
    backend = p.backend_init(0)
    key='blocks.0.mlp.gate.weight'
    source=p.lab_runs/'krea2-v40-bf16-20261220/moodyKrea2Mix_v40-BF16.safetensors'
    current=p.model_dir/'diffusion_models/moodyKrea2Mix_v40-W4A4-ConvRot-from-BF16.safetensors'
    w=p.read(source,'model.diffusion_model.'+key).float().numpy()
    cap=p.read(p.lab_runs/'tensorrt-wan-krea-20261220-172822/captures/mlp-00.safetensors','x').reshape(-1,w.shape[1]).half()
    packed=p.read(current,key).cuda(),p.read(current,key+'_scale').cuda()
    q=p.quant(w,13); wg=torch.from_numpy(w).cuda(); wh=wg.half()
    rows=[]
    try:
        for m in (128,512,cap.shape[0]):
            x=cap[:m]; xcpu=x.float().numpy(); xg=x.cuda(); ref=xg.float()@wg.T
            def fp16():
                out=xg@wh.T
                torch.cuda.synchronize()
                return out
            def w4():
                out=ck.convrot_w4a4_linear(xg,*packed)
                torch.cuda.synchronize()
                return out
            results=[]
            for order in (('fp16','w4a4','q5_k'),('q5_k','w4a4','fp16')):
                run={}
                for mode in order:
                    if mode=='q5_k':
                        run[mode],y=p.ggml_bench(backend,q,13,xcpu,w.shape[0])
                    else:
                        run[mode]=p.bench(fp16 if mode=='fp16' else w4)
                results.append(run)
            row={'m':m,'n':w.shape[0],'k':w.shape[1],**{f'{k}_ms':statistics.median(r[k] for r in results) for k in results[0]},'w4a4_rel_l2':p.error(w4(),ref),'q5_k_rel_l2':p.error(y,ref)}
            rows.append(row); print(json.dumps(row),flush=True)
        (Path(__file__).parent/'moody.json').write_text(json.dumps(rows,indent=2))
    finally:
        p.backend_free(backend)

if __name__=='__main__':
    with torch.inference_mode(): main()
