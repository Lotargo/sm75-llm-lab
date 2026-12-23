import json,sys,subprocess as sp,psutil,time,os,socket,requests
from pathlib import Path
w=Path(__file__).resolve().parent
lab=w.parents[1]
src=Path.home()/'Downloads'
parts=sorted(src.glob('Qwen4-35B-A3B-UD-IQ4_XS-0000[12]-of-00002.gguf'))
assert [f.stat().st_size for f in parts]==[20516282464,11520258240]
