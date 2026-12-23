from pathlib import Path
import json,csv,statistics as stats,re,sys
D=Path(__file__).resolve().parent
def read(name):
 f=D/(name+'.jsonl')
 data={}
 for line in f.read_text(encoding="utf-8").splitlines():
  r=json.loads(line)
  ds=r['done'].split()
  p,g=int(ds[2]),int(ds[1])
  assert g==len(r['tokens']) and r['n']==p
  data[r['id']]={**r,'p':1000*p/float(ds[3]),'d':1000*g/float(ds[4]),'gp':float(ds[4])/1000,'pc':float(ds[3])/1000,'match':float(ds[9])/int(ds[10]),'accept':int(ds[6]),'draft':int(ds[7])}
 return data
def stats_for(name):
 d=read(name)
 samples=[d[i] for i in range(1,5)]
 mem=list(csv.DictReader((D/(name+'.csv')).open()))
 log=(D/(name+'.log')).read_text(encoding='utf-8',errors='replace')
 j=(D/(name+'-test.log')).read_text(encoding='utf-8',errors='replace')
 def med(k):return stats.median(x[k] for x in samples)
 def total(k):return sum(x[k] for x in samples)
 return dict(p=med('p'),d=med('d'),tg=med('tg'),pp=med('pp'),wall=total('wall'),ttft=med('ttft'),speed=256/total('gp'),aggp=4096/total('pc'),rpm=sum(x['accept'] for x in samples)/sum(x['draft'] for x in samples),ram0=int(mem[0]['ram_free'])/1024,ram_min=min(int(x['ram_free']) for x in mem)/1024,vram=max(int(x['vram_used']) for x in mem),slots=int(re.search(r'expert cache (\d+) slots',log)[1]),boot=float(re.search(r'READY ([0-9.]+)',j)[1]),py=d[5]['d'],pywall=d[5]['wall'])
if __name__=='__main__':
 orig=read('str0')
 for name in sys.argv[1:]:
  d=read(name)
  assert all(d[i]['input_hash']==orig[i]['input_hash'] for i in orig)
  print(name,{k:round(x,3) for k,x in stats_for(name).items()})
  print('id p d hit%  same tokens',[(i,round(d[i]['p'],1),round(d[i]['d'],2),round(d[i]['match']*100),d[i]['tokens']==orig[i]['tokens']) for i in (1,2,3,4,5,6)])
