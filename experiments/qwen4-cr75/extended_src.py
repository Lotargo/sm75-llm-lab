from pathlib import Path
import json,sys,os,struct,hashlib,time
from concurrent.futures import ThreadPoolExecutor
w=Path(__file__).resolve().parent
lab=w.parents[1]
sys.path.insert(0,str(lab.parent/"sm75-quant-studio"))

folder=lab/"models/Qwen4-35B-A3B"
root=Path(os.environ["Q4PACK"])
out=root/'pilot-src'
idx=json.loads((folder/"model.safetensors.index.json").read_bytes())['weight_map']
def entries():
 for i in range(40):
  for a,b in [('ffn_down_shexp','mlp.shared_expert.down_proj'),('attn_qkv','linear_attn.in_proj_qkv'),('attn_gate','linear_attn.in_proj_z'),('ssm_out','linear_attn.out_proj')]:
   key=f'model.language_model.layers.{i}.{b}.weight'
   if key in idx:yield f"blk.{i}.{a}.weight",key,idx[key]
def read_one(key,fn):
 p=folder/fn
 if p.exists():
  with p.open('rb') as f:
   n=struct.unpack('<Q',f.read(8))[0]
   entry=json.loads(f.read(n))[key]
   a,b=entry['data_offsets']
   f.seek(n+8+a)
   data=f.read(b-a)
 else:raise FileNotFoundError(p)
 assert entry["dtype"]=="BF16" and len(data)==entry['shape'][0]*entry['shape'][1]*2
 return data,entry['shape']
