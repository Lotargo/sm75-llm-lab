from check_runs import *
import hashlib,shutil
out=Path(sys.argv[1])
names=sys.argv[2:]
dst=D/'evidence75'
dst.mkdir(exist_ok=True)
final={}
H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
raw=json.loads((D/'results75.json').read_bytes())
exe=D/'adaptive-engine/strata.exe'
assert H(exe)
labels=['Dense Mixed 251','INT8 CR','25 INT8 + 5 INT4','UD-IQ4_XS','W4A4 CR']
for i,n in enumerate(names):
 r=raw[n]
 assert 'exit 0' in (D/(n+'-test.log')).read_text()
 env,args=json.loads((D/(n+'.cmd.json')).read_bytes())
 assert Path(args[0])==exe and r['slots']==1152
 log=(D/(n+'.log')).read_text(encoding="utf-8",errors="replace")
 assert 'RAM budget 14.50 GiB' in log
 r['free_loaded_MiB']=int(re.search(r'(\d+) MiB of VRAM free with everything loaded',log)[1])
 mem=list(csv.DictReader((D/(n+'.csv')).open()))
 r['rss_peak_MiB']=max(int(row['rss']) for row in mem)
 r['gpu_start_MiB']=int(mem[0]['vram_used'])
 r['gpu_speed_median_MiB']=stats.median(int(row['vram_used']) for row in mem if read(n)[1]['wall']*0+r['boot']+3<float(row['seconds'])<r['boot']+3+r['wall'])
 r['label']=labels[i]
 r['json_fences']=[]
 for x in r['qa']:
  m=re.fullmatch(r'\s*```json\s*(.*?)\s*```\s*',x['answer'],re.S)
  if m and x['expected']['kind']=='json':
   try:
    if json.loads(m[1])==x['expected']['value']:r['json_fences'].append(x['case'])
   except ValueError:pass
  for k in ['tokens','done']:x.pop(k,None)
 plan=['','safe','stress','','all4'][i]
 r['plan']=plan
 if plan:
  r['plan_bytes']=(D/(plan+'.cr75')).stat().st_size
  r['plan_sha256']=H(D/(plan+'.cr75'))
  for stage in ('decode-DP4A','decode-MMA','prefill-MMA'):
   assert len(set(r['hits'].get(stage+'-4',[])+r['hits'].get(stage+'-8',[])))==30
 else:assert not r['hits']
 r['env']=env
 r['args']=[Path(v).name if ':' in v else v for v in args]
 r.pop('ram_mode',None)
 print(r['label'],r['free_loaded_MiB'],r['gpu_speed_median_MiB'],r['rss_peak_MiB'],r['json_fences'])
 final[n]=r
 for ext in ('.csv','.jsonl'):
  shutil.copyfile(D/(n+ext),dst/(n+ext))
 (dst/(n+'-dispatch.txt')).write_text('\n'.join(x for x in log.splitlines() if x.startswith('CR75 ') or 'VRAM free with everything' in x or 'FileExpertSource: RAM budget' in x)+'\n',encoding='utf8')
for name in ['cal75.json','unit75.json','bench75.json']:
 shutil.copyfile(D/name,dst/name)
record={'strata':'715c2c3b1d19d4b87b1a930e20a3286d25765d11','exe_sha256':H(exe),'gpu':'RTX 2070 Super 8 GiB','runs':final}
(dst/'results.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf8')
