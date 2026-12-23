from extended_src import *
import numpy as np, torch, ctypes as ct
from gguf.quants import dequantize
from gguf.constants import GGMLQuantizationType as T
from engines.qwen4_dense import header_size
from engines.dense import read_gguf
torch.set_num_threads(2)
torch.manual_seed(75)
def rotation(a):
 b=a.reshape(-1,256)
 for d in (1,4,16,64):
  t=b.reshape(-1,4,d)
  b=(((t[:,0]+t[:,1])+(t[:,2]+t[:,3]))[:,None]*.5-t.flip(1)).reshape(-1,256)
 return b.reshape(a.shape)
def encode(a,bits):
 b=rotation(a).reshape(-1,16,256)
 scale=b.abs().amax(-1).clamp(min=1e-9)/((1<<(bits-1))-1)
 q=(b/scale[...,None]).round().to(torch.int8)
 return (q*scale[...,None]).reshape(a.shape),q,scale
def write(f,l,bits,q,s):
 if bits==4:q=(q[...,::2]&15)|((q[...,1::2]&15)<<4)
 f.write(struct.pack("<ii",l,bits))
 f.write(q.cpu().numpy().tobytes())
 f.write(s.cpu().numpy().tobytes())
def head(n):return struct.pack("<4i",7501,4096,2048,n)
def err(y,r):
 return ((y-r).norm()/r.norm()).item()
def test():
 path=w/'unit.cr75'
 weights={}
 with path.open('wb') as f:
  f.write(head(2))
  for l,b in enumerate((4,8)):
   a=torch.randn(2048,4096,device='cuda').bfloat16().float()
   weights[b],q,s=encode(a,b)
   write(f,l,b,q,s)
 os.environ['CR75_PLAN']=str(path)
 lib=ct.CDLL(str(w/'test75.dll'))
 fn=lib.test75
 fn.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p]
 fn.restype=None
 results=[]
 for l,b in enumerate((4,8)):
  for m in (1,3,8,9,32,71,1024):
   for fmt,dtype in enumerate((torch.float32,torch.float16,torch.bfloat16)):
    x=torch.randn(m,4160,device='cuda').to(dtype)
    y=torch.empty(m,2048,device='cuda')
    fn(l,x.data_ptr(),y.data_ptr(),m,x.shape[1],fmt,torch.cuda.current_stream().cuda_stream)
    ref=encode(x[:,:4096].float(),b)[0]@weights[b].T
    e=err(y,ref)
    results.append(dict(bits=b,m=m,fmt=fmt,rel=e))
    print(b,m,fmt,e,flush=True)
 (w/'unit75.json').write_text(json.dumps(results,indent=2))
 assert max(t['rel'] for t in results)<0.001
 path.unlink()

def calibrate():
 model=root/'extended251.gguf'
 meta,ts=read_gguf(model,inspect_only=True)
 base=header_size(meta,ts)
 offsets={k:base+off for k,d,t,off in ts if t==13}
 metrics=[]; data={}
 for name,key,fn in entries():
  if 'ssm_out' not in name:continue
  l=int(name.split('.')[1])
  [p]=(w/'cal75').glob(f'{l}.*.raw')
  fmt=int(p.name.split('.')[1])
  x=torch.from_numpy(np.fromfile(p,dtype=np.uint16)).view({1:torch.float16,2:torch.bfloat16}[fmt]).reshape(-1,4096).cuda().float()
  assert (folder/fn).is_file()
  raw,dims=read_one(key,fn)
  assert dims==[2048,4096]
  a=torch.from_numpy(np.frombuffer(raw,dtype=np.uint16).copy()).view(torch.bfloat16).reshape(2048,16,2,128).transpose(1,2).reshape(2048,4096).cuda().float()
  with model.open('rb') as f:
   f.seek(offsets[name])
   buf=np.frombuffer(f.read(2048*16*176),dtype=np.uint8).reshape(2048,-1)
   old=torch.from_numpy(dequantize(buf,T(13))).cuda().float()
  assert err(old,a)<.12
  ref=x@a.T
  row={'layer':l,'rows':x.shape[0]}
  def measure(tag,y):
   h=len(y)//2
   for sub,v in [('fit',slice(0,h)),('holdout',slice(h,None))]:
    e=err(y[v],ref[v])
    assert np.isfinite(e)
    row[tag+'_'+sub]=e
  measure("q5",x@old.T)
  measure("fp16",x.half().float()@a.half().float().T)
  for b in (4,8):
   weight,q,s=encode(a,b)
   measure(f'cr{b}',encode(x,b)[0]@weight.T)
   data[l,b]=(q.cpu(),s.cpu())
  # Select solely on the first half, leave the rest for a local sanity check.
  row['pick']=4 if row['cr4_fit']<=row['q5_fit'] else 8 if row['cr8_fit']<=row['q5_fit'] else 0
  print(l,*(round(row[k+'_fit'],4) for k in ('q5','cr4','cr8')),row['pick'])
  metrics.append(row)
 assert len(metrics)==30
 if 'all4' not in sys.argv:(w/'cal75.json').write_text(json.dumps(metrics,indent=2))
 least=sorted(metrics,key=lambda r:r['cr4_fit']/r['q5_fit'])[:5]
 choices=[('all4',lambda r:4)] if 'all4' in sys.argv else [('safe',lambda r:r['pick']),('stress',lambda r:4 if r in least else r['pick'])]
 for name,choose in choices:
  plan=[(r['layer'],choose(r)) for r in metrics if choose(r)]
  with (w/(name+'.cr75')).open('wb') as f:
   f.write(head(len(plan)))
   for l,b in plan:write(f,l,b,*data[l,b])
  print(name,plan)
 for k in ('q5','fp16','cr4','cr8'):print(k,np.mean([r[k+'_holdout'] for r in metrics]))
if __name__=='__main__':
 if 'test' in sys.argv:test()
 else:calibrate()
