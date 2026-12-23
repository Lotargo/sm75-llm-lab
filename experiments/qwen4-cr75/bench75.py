from cal75 import *
from statistics import median
def bench():
 lib=ct.CDLL(str(w/'test75.dll'))
 fn=lib.bench75
 fn.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p]
 fn.restype=None
 results=[]
 stream=torch.cuda.current_stream()
 for m in [1,2,3,4,5,6,8,12,16,24,32,64,128,1024]:
  for l in [0,1]:
   x=torch.randn(m,4096,device='cuda')
   outputs=[];graphs=[];times=[[],[]]
   for mode in [0,1]:
    y=torch.empty(m,2048,device='cuda')
    g=torch.cuda.CUDAGraph()
    def call():fn(l,x.data_ptr(),y.data_ptr(),m,mode,stream.cuda_stream)
    call()
    with torch.cuda.graph(g,stream=stream):call()
    outputs.append(y);graphs.append(g)
   e=err(outputs[0],outputs[1])
   assert e<1e-5,e
   for r in range(7):
    for mode in [r%2,1-r%2]:
     a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
     reps=32 if m<=32 else 4
     graphs[mode].replay();a.record()
     for _ in range(reps):graphs[mode].replay()
     b.record();b.synchronize()
     times[mode].append(a.elapsed_time(b)*1000/reps)
   row=dict(m=m,bits=4+4*l,dp=round(median(times[0]),2),tc=round(median(times[1]),2))
   results.append(row);print(row,flush=True)
 (w/'bench75.json').write_text(json.dumps(results,indent=2))
with torch.cuda.stream(torch.cuda.Stream()):
 test()
 bench()
