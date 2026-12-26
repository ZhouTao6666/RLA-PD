import json,hashlib,subprocess,concurrent.futures,pathlib,time
P=pathlib.Path
root=P('../../../models/Qwen3-8B')
root.mkdir(parents=True, exist_ok=True)
def fetch(f):
 name=f['Path']
 assert P(name).name==name
 out=root/name
 tmp=root/(name+'.part')
 if not out.exists():
  for base in ['https://www.modelscope.cn/models/Qwen/Qwen3-8B/resolve/master/','https://modelscope.cn/models/Qwen/Qwen3-8B/resolve/master/']:
   if tmp.exists() and tmp.stat().st_size==f['Size']:break
   if subprocess.call(['curl','--noproxy','*','-fsSL','--connect-timeout','12','--max-time','1500','--retry','3','-C','-',base+name,'-o',str(tmp)])==0:break
 p=out if out.exists() else tmp
 assert p.stat().st_size==f['Size'],name
 with p.open('rb') as fp:
  assert hashlib.file_digest(fp,'sha256').hexdigest()==f['Sha256'].lower(),name
 if p==tmp:tmp.rename(out)
 print('VERIFIED',name,flush=True)
files=json.load(open('profile/files.json'))['Data']['Files']
with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(fetch,sorted(files,key=lambda x:-x['Size'])))
print('MODEL READY')
