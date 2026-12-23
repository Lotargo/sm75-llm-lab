"""Run the actual Krea2 Comfy text encoder and save all 12 conditioning taps."""
import argparse
import hashlib
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('model',type=Path)
parser.add_argument('label')
args=parser.parse_args()
sys.argv=[sys.argv[0]]
comfy=Path(os.environ['LOCALAPPDATA'])/'Comfy-Desktop/ComfyUI-Installs/ComfyUI/ComfyUI'
sys.path.insert(0,str(comfy))
import torch
import comfy.sd
import comfy.model_management as mm
try:
    import pynvml
except ImportError:
    pynvml=None

HERE=Path(__file__).parent
prompts=json.loads((HERE/'prompts.json').read_text(encoding='utf8'))
logging.basicConfig(level=logging.INFO,format='%(message)s')

def sample_gpu(stop, values):
    if pynvml is None: return
    pynvml.nvmlInit()
    handle=pynvml.nvmlDeviceGetHandleByIndex(0)
    try:
        while not stop.is_set():
            values.append(pynvml.nvmlDeviceGetMemoryInfo(handle).used/(1024**2))
            stop.wait(0.05)
    finally: pynvml.nvmlShutdown()

def main():
    assert not (HERE/f'conditioning-{args.label}.pt').exists()
    torch.set_num_threads(4)
    values=[]; stop=threading.Event()
    thread=threading.Thread(target=sample_gpu,args=(stop,values),daemon=True); thread.start()
    begin=time.perf_counter()
    with torch.inference_mode():
        clip=comfy.sd.load_clip([str(args.model.resolve())],clip_type=comfy.sd.CLIPType.KREA2)
        load_s=time.perf_counter()-begin
        print('loaded',args.label,round(load_s,2),'s',flush=True)
        captured={}; enabled={'value':False}
        hooks=[]
        if args.label=='bf16':
            def capture(name):
                def hook(module, inputs):
                    if enabled['value'] and name not in captured and inputs and isinstance(inputs[0],torch.Tensor):
                        captured[name]=inputs[0].detach().cpu().half().reshape(-1,inputs[0].shape[-1]).contiguous()
                return hook
            for name,module in clip.cond_stage_model.named_modules():
                if any(name.endswith(f'layers.{i}.mlp.{role}') for i in (0,17) for role in ('gate_proj','down_proj')):
                    hooks.append(module.register_forward_pre_hook(capture(name)))
                    print('capture',name,flush=True)
        results={}; conditions={}
        for name,prompt in prompts.items():
            tokens=clip.tokenize(prompt)
            ids=[p[0] for p in tokens['qwen3vl_4b'][0]]
            token_hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            times=[]; peaks=[]; nvml_peaks=[]; cond=None
            for i in range(3):
                enabled['value']=args.label=='bf16' and name=='seven_blocks' and i==0
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start_idx=len(values); t=time.perf_counter()
                encoded=clip.encode_from_tokens(tokens,return_dict=True)
                torch.cuda.synchronize(); times.append(time.perf_counter()-t)
                peaks.append(torch.cuda.max_memory_allocated()/(1024**2)); nvml_peaks.append(max(values[start_idx:],default=0))
                candidate=encoded['cond'].detach().cpu().contiguous()
                if cond is None: cond=candidate
                else: assert torch.equal(cond,candidate), f'changed conditioning: {name}'
                del encoded,candidate
            assert cond.shape[-1]==12*2560 and torch.isfinite(cond).all().item()
            conditions[name]=cond
            result={'tokens':len(ids),'token_hash':token_hash,'shape':list(cond.shape),'dtype':str(cond.dtype),'seconds':times,'torch_peak_mib':peaks,'device_peak_mib':nvml_peaks}
            results[name]=result; print(name,json.dumps(result),flush=True)
        for hook in hooks: hook.remove()
        stop.set(); thread.join()
        record={'label':args.label,'model':args.model.name,'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'load_seconds':load_s,'device_peak_mib':max(values,default=0),'prompts':results}
        torch.save(conditions,HERE/f'conditioning-{args.label}.pt')
        if captured: torch.save(captured,HERE/'bf16-mlp-activations.pt')
        (HERE/f'conditioning-{args.label}.json').write_text(json.dumps(record,indent=2))
        mm.unload_all_models()

if __name__=='__main__': main()
