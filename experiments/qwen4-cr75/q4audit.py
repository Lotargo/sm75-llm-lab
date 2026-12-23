from decode import *
import ast,hashlib,re
sys.path.insert(0,str(lab/'vendor/Strata/terminal/serve'))
from frontend import parse_tool_call
src=ast.parse((lab/'scripts/tq_sanity.py').read_text(encoding="utf-8-sig"))
src.body=[node for node in src.body if isinstance(node,ast.FunctionDef) and node.name in ('score','strict')]
exec(compile(src,"tq_sanity","exec"))
fixtures=json.loads((w/'fixtures-q4.json').read_bytes())
def audit(n):
 data=[json.loads(line) for line in (w/(n+'.jsonl')).read_text().splitlines()]
 assert [r["id"] for r in data]==[0,6,1,2,3,4,5]+list(range(10,22))
 output=[]
 for x,r in zip(fixtures,data[7:],strict=True):
  ids=list(map(int,(w/f"in{r['id']}.txt").read_text().split(',')))
  assert r['input_hash']==hashlib.sha256(json.dumps(ids).encode()).hexdigest()
  text=tok.decode(r['tokens']).removesuffix('<|im_end|>').removesuffix('<|endoftext|>')
  finish=r['done'].split()[5]
  exp=x['expected']
  raw=score(text,exp,finish)
  parsed=None
  ok=raw
  if exp["kind"]=="tool_call" and not raw:
   m=re.fullmatch(r'\s*<tool_call>\s*(<function=[^>]+>.*?</function>)\s*</tool_call>\s*',text,re.S)
   if m and text.count('<tool_call>')==text.count('<function=')==1:
    try:
     call=parse_tool_call(m[1],x['tools'][0]['function'],recover=False)
     parsed=dict(name=call.name,arguments=call.arguments)
     ok=score('<tool_call>'+json.dumps(parsed)+'</tool_call>',exp,finish) and text.count('<parameter=')==len(call.arguments)==text.count('</parameter>')
    except ValueError:pass
  output.append(dict(case=x['key'],fixture_sha256=x['fixture_sha256'],expected=exp,answer=text,parsed=parsed,raw_pass=raw,pass_native=ok,**r))
  print(n,x['key'],raw,ok,repr(text[:95]))
 (w/(n+'.audit.json')).write_text(json.dumps(output,indent=2,ensure_ascii=False),encoding='utf-8')
 return output
if __name__=='__main__':
 runs=[audit(n) for n in sys.argv[1:]]
 if len(runs)>1:
  print('same tokens',[(a['case'],a['tokens']==b['tokens']) for a,b in zip(*runs)])
