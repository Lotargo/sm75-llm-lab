from start import *
sys.path.insert(0,str(lab/'vendor/Strata/terminal/tools'))
from strata_tokenizer import Tokenizer
tok=Tokenizer.from_gguf(os.environ['Q4PACK']+'/trunk40.gguf')
if __name__=='__main__':
 for name in sys.argv[1:]:
  d=[json.loads(line) for line in (w/(name+'.jsonl')).read_text(encoding='utf8').splitlines()]
  for r in d:r['text']=tok.decode(r['tokens'])
  (w/(name+'.texts.json')).write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
  print(name,[(r['id'],r['text'][:16]) for r in d])
  print(d[-1]['text'][:240])
