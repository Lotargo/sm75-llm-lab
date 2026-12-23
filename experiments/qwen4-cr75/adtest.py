from test import *
import threading,re
data=Path(__file__).resolve().parent
directory=Path(os.environ['Q4PACK'])
def runstr(name,ids,ctx=131072,reserve=640,ram=7,spec=3,pre=4096,kv=16384,tc=1,simt=1,extra='',cpu=0,mode='direct',perf=1,envplus={},profile='neutral.bin',save=False,mtp='mtp',engine='adaptive-engine',maxws=0):
 tr=directory/'trunk40.gguf'
 mixed=name.startswith('q4mix')
 side=directory/('extended251.gguf' if 'Wide' in name else 'pilot-q40.gguf' if 'Pilot' in name else 'dense-mixed-v1.gguf') if mixed else tr
 a=[w/engine/'strata.exe','--serve','--pack',directory/'pack','--native',tr,'--native-dense-gguf',side,'--ple-gguf',parts[1],'--expert-profile',directory/profile]
 a+=f'--expert-cache 1152 --resident-budget-gib 14.5 --prefill {pre} --kv int8 --max-context {ctx} --vram-reserve-mib {reserve} --ram-keep-gib {ram} --ple-io {mode} --prompt-cache 0 --conversation-cache-mib 0'.split()
 if spec:a+=['--mtp',directory/mtp,'--spec',spec,'--spec-min-p','0.5']
 else:a+=['--spec','2']
 if kv:a+=['--kv-resident',kv]
 if cpu:a+=['--pool-workers',cpu]
 if save:a+=['--expert-profile-save',directory/(name+'.bin')]
 if mixed:a+=['--embd-gguf',side]
 a+=extra.split()
 e=dict(STRATA_SM75_PERF=str(perf),STRATA_SELECT_SIMT=str(simt),STRATA_BF16_TC=str(tc),**envplus)
 a=list(map(str,a))
 (w/(name+'.cmd.json')).write_text(json.dumps([e,a]))
 start=time.monotonic()
 stop=w/(name+'.stop')
 stop.unlink(missing_ok=True)
 with (w/(name+'.log')).open('wb') as log,(w/(name+'.csv')).open('w',buffering=1) as stats,(w/(name+'.out')).open('w',encoding='utf-8',buffering=1) as raw:
  print('seconds,rss,private,ram_free,commit_free,vram_used,gpu_util,watts,temp,clock,memclock',file=stats)
  proc=sp.Popen(a,stdout=sp.PIPE,stdin=sp.PIPE,stderr=log,creationflags=sp.CREATE_NO_WINDOW,cwd=w,env=dict(os.environ,**e))
  p=psutil.Process(proc.pid)
  if maxws:
   k=ctypes.WinDLL('kernel32',use_last_error=True)
   k.SetProcessWorkingSetSizeEx.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_uint]
   if not k.SetProcessWorkingSetSizeEx(int(proc._handle),32*2**20,maxws*2**20,4):print(ctypes.WinError(ctypes.get_last_error()),flush=True)
  def monitor():
   while proc.poll() is None:
    try:
     x=sp.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu,clocks.sm,clocks.mem','--format=csv,noheader,nounits'],creationflags=sp.CREATE_NO_WINDOW).decode().strip()
     m=p.memory_info();r,c=free()
     t=time.monotonic()-start
     print(round(t,2),m.rss>>20,m.private>>20,r,c,x,sep=',',file=stats)
     if r<700 or c<850 or t>450 or stop.exists():
      print('guard',r,c,t,flush=True);proc.terminate();break
     time.sleep(.8)
    except psutil.NoSuchProcess:break
  guard=threading.Thread(target=monitor,daemon=True);guard.start()
  def lines():
   for line in proc.stdout:
    s=line.decode(errors='replace').strip()
    print(s,file=raw)
    yield s
  try:
   for s in lines():
    if s.startswith('READY'):break
   else:return
   print(name,'READY',round(time.monotonic()-start,2),free(),flush=True)
   for i in ids:
    tokens=(w/f'in{i}.txt').read_text()
    n=len(tokens.split(','));g=128 if i>=10 else 16 if i in (0,6,8) else 128 if i==5 else 256 if i==9 else 64
    ts=[];seq=[]
    print('start',i,n,g,round(time.monotonic()-start,2),free(),flush=True)
    t0=time.monotonic()
    proc.stdin.write(f'GEN {g} {tokens}\n'.encode());proc.stdin.flush()
    for s in lines():
     if s.startswith('T '):ts.append(time.monotonic());seq.append(int(s.split()[1]))
     elif s.startswith('DONE'):break
     elif s.startswith('ERR'):raise RuntimeError(s[:250])
    else:return
    t1=time.monotonic()
    if not ts:raise RuntimeError('missing tokens '+s)
    rec=dict(id=i,n=n,g=g,ttft=ts[0]-t0,wall=t1-t0,pp=n/(ts[0]-t0),tg=(len(ts)-1)/max(1e-8,t1-ts[0]),tokens=seq,done=s,input_hash=hashlib.sha256(json.dumps(list(map(int,tokens.split(',')))).encode()).hexdigest())
    print('done',i,len(ts),round(rec['pp'],2),round(rec['tg'],2),round(t1-t0,2),s[:142],free(),flush=True)
    with (w/(name+'.jsonl')).open('a') as f:f.write(json.dumps(rec)+'\n')
   proc.stdin.write(b'QUIT\n');proc.stdin.flush()
   proc.stdin.close()
   try:proc.wait(timeout=40)
   except sp.TimeoutExpired:pass
  finally:
   if proc.poll() is None:proc.terminate()
   proc.wait(timeout=15);guard.join(3)
   print('exit',proc.returncode,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
 name=sys.argv[1]
 if (w/(name+'.jsonl')).exists():raise FileExistsError(name)
 ids=[1] if 'capture' in sys.argv else [0,6,1,2,3,4,5]
 if 'quality' in sys.argv:ids+=list(range(10,22))
 runstr(name,ids,envplus={'STRATA_QFUSE':'0','STRATA_RESIDENT_PIN':'0','STRATA_ARENA_RAM_WAIT_S':'0','STRATA_RESIDENT_HEADROOM_GIB':'2.5'})



