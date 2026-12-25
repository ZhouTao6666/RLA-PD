import os,sys,json,subprocess
os.environ['HOME']='/scratch'
for key in ('ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'):os.environ.pop(key,None)
cfg=json.load(open('/model/config.json'))
assert (cfg['num_hidden_layers'],cfg['hidden_size'],cfg['num_key_value_heads'])==(36,4096,8)
subprocess.run([sys.executable,'-u','/src/profile/hw.py'],check=True)
from sglang.benchmark import one_batch as ob
import torch,random,numpy
random.seed(42);numpy.random.seed(42);torch.manual_seed(42)
original=ob.latency_test_run_once
def record(*args,**kwargs):
 if args[4]*(args[5]+64)>139264:return None
 result=original(*args,**kwargs)
 if result and args[6]==33:
  with open('samples.jsonl','a') as f:f.write(json.dumps(result)+'\n')
 return result
ob.latency_test_run_once=record
sys.argv=['one_batch','--model-path','/model','--page-size','64','--disable-cuda-graph','--dtype','float16','--context-length','16384','--max-total-tokens','139264','--max-running-requests','80','--mem-fraction-static','0.78','--batch-size','1','4','8','16','32','64','--input-len','128','512','1024','2048','4096','8192','12288','15872','--output-len','33','33','33','33','--result-filename','batch.jsonl']
ob.cli_main()
print('PROFILE PASS')
