import argparse,asyncio,os,sys,subprocess,socket,time,signal,json,math,random,statistics,ctypes as c
from pathlib import Path
from benchmarks.traces import specs,tokens
if sys.argv[1:]==['--pci']:
 lib=c.CDLL('libgalaxyhip.so.5')
 n=c.c_int()
 b=c.create_string_buffer(32)
 assert lib.hipGetDeviceCount(c.byref(n))==0 and n.value==1
 assert lib.hipDeviceGetPCIBusId(b,32,0)==0
 print(b.value.decode());sys.exit()
parser=argparse.ArgumentParser()
parser.add_argument('--p',type=int,choices=[0,2,3,4,5,6],default=4,help='0=8 colocated replicas')
parser.add_argument('--dataset',choices='azure_conv azure_code conversation toolagent synthetic shift prefill balanced decode pilot'.split(),default='pilot')
parser.add_argument('--count',type=int,default=32)
parser.add_argument('--rate',type=float,default=4,help='requests/s, 0 preserves trace timing')
parser.add_argument('--context',type=int,default=2048)
parser.add_argument('--ttft-ms',type=float,default=1000)
parser.add_argument('--tpot-ms',type=float,default=100)
parser.add_argument('--dry-run',action='store_true')
parser.add_argument('--rep',type=int,choices=[1,2,3],required=True)
a=parser.parse_args()
p=a.p

assert p==3 and a.context==16384
def route(i):
 return i%3,3+(i%5)
from routing.rla import Model,CUT
a.model=Model(specs('toolagent'))
assert len(a.model.all)==12633
tool=sorted((r for r in specs("toolagent") if r[0]>=CUT and min(r[1:3])>0 and r[1]+r[2]<=a.context),key=lambda r:r[0])[450:1050]
fixed=list(specs("prefill"))[120:300]
assert len(tool)==600 and len(fixed)==180 and all(r[1:3]==(8192,256) for r in fixed)
def series():
 k=a.rep-1
 rates=[8,10]
 for rate in rates[k%2:]+rates[:k%2]:
  name=f'tool{rate}' if rate else 'fixed4'
  rows=tool if rate else fixed
  speed=rate or 4
  scale=(len(rows)-1)/(speed*(rows[-1][0]-rows[0][0]))
  order=['load','rla','v2']
  shift=(k+speed//2)%3
  for policy in order[shift:]+order[:shift]:
   yield f'{name}-{a.rep}-{policy}', [((r[0]-rows[0][0])*scale,None,(*r[:4],r[4]+(a.rep<<40))) for r in rows]
if a.dry_run:
 for tag,plan in series():
  print(tag,len(plan),plan[-1][0],len(set(r[1] for r in plan)))
  assert all(len(tokens(r))==r[1] for _,_,r in plan)
 sys.exit()
from benchmarks.replay_stress import main
clock=time.monotonic
procs=[];urls=[];ports=set()
def port():
 while True:
  with socket.socket() as s:
   s.bind(('127.0.0.1',0));x=s.getsockname()[1]
  if x not in ports:ports.add(x);return x
boots=[port() for _ in range(8)]
def start():
 ids=os.environ['PD_LOGICAL'].split(',')
 assert len(ids)==len(set(ids))==8
 pci=[]
 for i,idx in enumerate(ids):
  home=f'/scratch/card{i}';Path(home).mkdir(exist_ok=True)
  env=dict(os.environ,HOME=home,HIP_VISIBLE_DEVICES=idx,MC_FORCE_HIP='1',MC_USE_HIP_IPC='1',SGLANG_MOONCAKE_SEND_AUX_TCP='1',TORCHINDUCTOR_CACHE_DIR=home+'/inductor',TRITON_CACHE_DIR=home+'/triton',XDG_CACHE_HOME=home+'/.cache',HF_HOME=home+'/hf',SGLANG_DISAGGREGATION_WAITING_TIMEOUT='90',SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT='90')
  for k in ('CUDA_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES_IDX'):env.pop(k,None)
  bus=subprocess.check_output([sys.executable,__file__,'--pci'],env=env,text=True,timeout=25).strip().splitlines()[-1]
  assert bus not in pci;pci.append(bus)
  http=port();urls.append(f'http://127.0.0.1:{http}')
  role='mixed' if not p else 'prefill' if i<p else 'decode'
  print('start',i,role,bus,http)
  cmd=[sys.executable,'-u','-m','sglang.launch_server','--model-path','/model','--host','127.0.0.1','--port',str(http),'--context-length',str(a.context),'--page-size','64','--mem-fraction-static','0.78','--decode-log-interval','10','--max-total-tokens','139264','--max-running-requests','8','--disable-cuda-graph','--dtype','float16','--skip-server-warmup']
  if p:cmd+=['--disaggregation-mode',role,'--disaggregation-transfer-backend','mooncake','--disaggregation-bootstrap-port',str(boots[i])]
  with open(f'card{i}.log','w') as out:procs.append(subprocess.Popen(cmd,env=env,start_new_session=True,stdout=out,stderr=subprocess.STDOUT))
 Path('config.json').write_text(json.dumps(dict(rep=a.rep,tool_ids=[r[4] for r in tool],model='Qwen3-8B',cut=CUT,train=len(a.model.all),p=3,d=5,context=a.context,ttft_ms=a.ttft_ms,tpot_ms=a.tpot_ms,pci=pci,stages=[(name,len(x),x[-1][0]) for name,x in series()]),indent=2))
try:start();asyncio.run(main(a,series,route,procs,urls,boots))
finally:
 for proc in procs:
  if proc.poll() is None:proc.terminate()
 end=clock()+25
 for proc in procs:
  try:proc.wait(timeout=max(0,end-clock()))
  except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()

from benchmarks.compare_stress import analyze
analyze(Path.cwd())
