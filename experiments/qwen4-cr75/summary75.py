from check_runs import *
def results(n):
 d=read(n)
 assert len(d)==19
 r=stats_for(n)
 log=(D/(n+'.log')).read_text(encoding="utf-8",errors="replace")
 hits=re.findall(r'CR75 layer (\d+) bits (\d+) m (\d+) fmt (\d+) (MMA|DP4A)',log)
 methods={}
 for l,b,m,fmt,method in hits:
  methods.setdefault(('decode' if fmt=='0' else 'prefill')+'-'+method+'-'+b,set()).add(int(l))
 r['hits']={key:sorted(v) for key,v in methods.items()}
 r['ram_mode']=[line for line in log.splitlines() if 'RAM mode:' in line or 'RAM budget' in line][:2]
 r['qa']=json.loads((D/(n+'.audit.json')).read_bytes())
 r['passed']=[x['case'] for x in r['qa'] if x['pass_native']]
 r['raw']=[x['case'] for x in r['qa'] if x['raw_pass']]
 r['failed']=[x['case'] for x in r['qa'] if not x['pass_native']]
 r['same']=[x['case'] for x in r['qa'] if x['tokens']==base[x['id']]['tokens']]
 r['speed_samples']=[{key:d[i][key] for key in ['p','d','match','wall','ttft','accept','draft']} for i in range(1,5)]
 for i in base:assert d[i]['input_hash']==base[i]['input_hash']
 print(n,[(k,round(r[k],3)) for k in ('speed','aggp','wall','py','vram','ram_min','slots','rpm')],{k:len(v) for k,v in r['hits'].items()},len(r['passed']),len(r['raw']),r['failed'],len(r['same']))
 return r
base=read(sys.argv[1])
data={n:results(n) for n in sys.argv[1:]}
(D/'results75.json').write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')
