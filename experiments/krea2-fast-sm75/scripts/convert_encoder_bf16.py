"""Convert the verified full Qwen3-VL encoder directly to two native ConvRot formats."""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import torch
import comfy_kitchen as ck
from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_weight
from safetensors import safe_open

sys.path.insert(0, r'F:\projects\sm75-quant-lab\tools')
from quantize import int8_quantize, layer_config

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / 'models'
SOURCE = MODELS / 'qwen3vl_4b_bf16.safetensors'
SOURCE_HASH = '36f3ff447ef59201722e8f9ce6020c9819fdcfba6aa2608c4e09b1c0ce114e34'
CURRENT = Path(os.environ['LOCALAPPDATA']) / 'Comfy-Desktop/ComfyUI-Shared/models/text_encoders'
FP8 = CURRENT / 'qwen3vl_4b_fp8_scaled.safetensors'
OLD_INT8 = CURRENT / 'qwen3vl_4b-INT8-ConvRot.safetensors'
OUTPUTS = {
    'int8': MODELS / 'qwen3vl_4b-INT8-ConvRot-from-BF16.safetensors',
    'w4a4': MODELS / 'qwen3vl_4b-W4A4-ConvRot-from-BF16.safetensors',
}


def read_header(path):
    with path.open('rb') as f:
        length = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(length))
    header.pop('__metadata__', None)
    return header, 8 + length


def normalized(name):
    return name.replace('model.language_model.', 'model.')


def read_bytes(file, offset, info):
    begin, end = info['data_offsets']
    file.seek(offset + begin)
    data = file.read(end - begin)
    assert len(data) == end - begin
    return data


def create_plan(names, source_header, selected, mode):
    header = {'__metadata__': {'format': 'pt', 'source': SOURCE.name, 'source_sha256': SOURCE_HASH, 'quantizer': mode}}
    offset = 0
    def add(key, dtype, shape, size):
        nonlocal offset
        header[key] = {'dtype': dtype, 'shape': list(shape), 'data_offsets': [offset, offset + size]}
        offset += size
    for name, old_name in names.items():
        info = source_header[old_name]
        shape = info['shape']
        if name in selected:
            n,k = shape
            cfg = json.dumps(layer_config(mode, k), separators=(',', ':')).encode()
            add(name, 'I8', [n, k if mode=='int8' else k//2], n*k if mode=='int8' else n*k//2)
            add(name+'_scale', 'F32', [n, 1] if mode=='int8' else [n], 4*n)
            add(name.removesuffix('weight')+'comfy_quant', 'U8', [len(cfg)], len(cfg))
        else:
            add(name, info['dtype'], shape, info['data_offsets'][1]-info['data_offsets'][0])
    raw = json.dumps(header, separators=(',', ':')).encode()
    raw += b' '*((-(8+len(raw)))%64)
    return header, struct.pack('<Q',len(raw))+raw, offset


def as_bytes(t):
    return t.detach().contiguous().cpu().numpy().tobytes()


def main():
    torch.set_num_threads(4)
    source_header, source_offset = read_header(SOURCE)
    old_header, old_offset = read_header(FP8)
    names = {normalized(key): key for key in source_header}
    selected = {key for key, info in old_header.items() if info['dtype']=='F8_E4M3'}
    expected = set(old_header) - {key for key in old_header if key.endswith(('.weight_scale','.comfy_quant'))}
    assert len(names)==713 and set(names)==expected and len(selected)==252
    assert all(source_header[old]['shape']==old_header[key]['shape'] and source_header[old]['dtype']=='BF16' for key,old in names.items())
    assert all(key.startswith('model.layers.') and len(source_header[names[key]]['shape'])==2 and source_header[names[key]]['shape'][1]%256==0 for key in selected)
    stages = {mode: path.with_suffix('.safetensors.partial') for mode,path in OUTPUTS.items()}
    for path in [*OUTPUTS.values(),*stages.values()]:
        if path.exists(): raise FileExistsError(path)
    plans = {mode: create_plan(names,source_header,selected,mode) for mode in OUTPUTS}
    digests = {mode:hashlib.sha256() for mode in OUTPUTS}
    counts = {'untouched':0,'untouched_equal_fp8':0,'vision':0,'vision_equal_fp8':0}
    errors=[]; total_ref=0.0; sums={mode:0.0 for mode in ('fp8','int8_from_fp8','int8_from_bf16','w4a4_from_bf16')}
    started=time.perf_counter()
    with ExitStack() as stack, torch.inference_mode():
        src = stack.enter_context(safe_open(str(SOURCE),framework='pt',device='cpu'))
        fp8 = stack.enter_context(safe_open(str(FP8),framework='pt',device='cpu'))
        old = stack.enter_context(safe_open(str(OLD_INT8),framework='pt',device='cpu'))
        src_file=stack.enter_context(SOURCE.open('rb'))
        fp8_file=stack.enter_context(FP8.open('rb'))
        files={mode:stack.enter_context(path.open('xb')) for mode,path in stages.items()}
        for mode,handle in files.items():
            h=plans[mode][1]; handle.write(h); digests[mode].update(h)
        def write(mode,key,data):
            header,prefix,_=plans[mode]
            a,b=header[key]['data_offsets']
            assert files[mode].tell()==len(prefix)+a and len(data)==b-a,(mode,key)
            files[mode].write(data); digests[mode].update(data)
        for key,old_key in names.items():
            if key not in selected:
                raw=read_bytes(src_file,source_offset,source_header[old_key])
                other=read_bytes(fp8_file,old_offset,old_header[key])
                equal=raw==other
                counts['untouched']+=1; counts['untouched_equal_fp8']+=equal
                if 'visual.' in key:
                    counts['vision']+=1; counts['vision_equal_fp8']+=equal
                for mode in OUTPUTS: write(mode,key,raw)
                continue
            w=src.get_tensor(old_key).to(device='cuda',dtype=torch.float32)
            n,k=w.shape
            q8,s8=int8_quantize(w)
            q4,s4=ck.quantize_convrot_w4a4_weight(w,convrot_groupsize=256,stochastic_rounding=0)
            s4=s4.reshape(-1)
            for mode,q,s in [('int8',q8,s8),('w4a4',q4,s4)]:
                assert torch.isfinite(s).all().item() and (s>0).all().item()
                write(mode,key,as_bytes(q)); write(mode,key+'_scale',as_bytes(s)); write(mode,key.removesuffix('weight')+'comfy_quant',json.dumps(layer_config(mode,k),separators=(',',':')).encode())
            ix=torch.tensor([0,n//2,n-1],device='cuda')
            ref=w[ix]
            # Compare identical source rows, including the preceding author FP8 and old INT8 model.
            ref_rotate=_rotate_weight(ref,_build_hadamard(256,ref.device,torch.float32),256)
            fp8_ref=torch.cat([fp8.get_slice(key)[i:i+1].float() for i in (0,n//2,n-1)]).cuda()*fp8.get_tensor(key+'_scale').float().cuda()
            old_q=old.get_tensor(key)[[0,n//2,n-1]].float().cuda()
            old_s=old.get_tensor(key+'_scale')[[0,n//2,n-1]].cuda()
            recovered4=ck.dequantize_convrot_w4a4_weight(q4[ix],s4[ix],convrot_groupsize=256,output_dtype=torch.float32)
            delta={'fp8':fp8_ref-ref,'int8_from_fp8':old_q*old_s-ref_rotate,'int8_from_bf16':q8[ix].float()*s8[ix]-ref_rotate,'w4a4_from_bf16':recovered4-ref}
            norm=float(ref.square().sum()); total_ref+=norm
            row={'tensor':key,'sampled_rows':3}
            for mode,diff in delta.items():
                err=float(diff.square().sum()); sums[mode]+=err; row[mode]=math.sqrt(err/norm)
            errors.append(row)
            if len(errors)%25==0 or len(errors)==len(selected): print(len(errors),'/',len(selected),'elapsed',round(time.perf_counter()-started,1),flush=True)
            del w,q8,s8,q4,s4,ref,ref_rotate,fp8_ref,old_q,old_s,recovered4,delta,diff
        for handle in files.values(): handle.flush(); os.fsync(handle.fileno())
    assert counts['untouched']==461 and counts['vision']==315
    output_info={}
    for mode,stage in stages.items():
        header,prefix,size=plans[mode]
        assert stage.stat().st_size==len(prefix)+size
        with stage.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==digests[mode].hexdigest()
        with safe_open(str(stage),framework='pt',device='cpu') as out:
            assert set(out.keys())==set(header)-{'__metadata__'}
            assert all(out.get_slice(k).get_dtype()==header[k]['dtype'] and out.get_slice(k).get_shape()==header[k]['shape'] for k in out.keys())
        output_info[mode]={'file':OUTPUTS[mode].name,'bytes':stage.stat().st_size,'sha256':digests[mode].hexdigest()}
    for mode,stage in stages.items(): stage.rename(OUTPUTS[mode])
    report={'source':SOURCE.name,'source_sha256':SOURCE_HASH,'outputs':output_info,'counts':counts,'sample_relative_l2':{key:math.sqrt(value/total_ref) for key,value in sums.items()},'matrices':errors,'elapsed_seconds':time.perf_counter()-started}
    (Path(__file__).parent/'direct-conversion.json').write_text(json.dumps(report,indent=2))
    print({k:v for k,v in report.items() if k!='matrices'},flush=True)

if __name__=='__main__': main()

