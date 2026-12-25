import os,torch,json,statistics
assert torch.cuda.device_count()==1
print(torch.cuda.get_device_properties(0))
results={'torch':torch.__version__,'device':str(torch.cuda.get_device_properties(0))}
def measure(fn,work):
 for _ in range(8):fn()
 torch.cuda.synchronize()
 stamps=[torch.cuda.Event(enable_timing=True) for _ in range(31)]
 stamps[0].record()
 for ev in stamps[1:]:fn();ev.record()
 torch.cuda.synchronize()
 ts=[a.elapsed_time(b) for a,b in zip(stamps,stamps[1:])]
 return dict(median_ms=statistics.median(ts),median=work/statistics.median(ts),best=work/min(ts),times_ms=ts)
for n in (4096,8192):
 x=torch.randn(n,n,dtype=torch.float16,device='cuda')
 y=torch.randn_like(x)
 z=torch.empty_like(x)
 key=f'gemm_{n}_TFLOPS'
 results[key]=measure(lambda:torch.mm(x,y,out=z),2*n**3/1e9)
 assert torch.isfinite(z).all()
 print(key,results[key]['median'])
 del x,y,z
for mib in (256,1024):
 x=torch.ones(mib*1024**2//2,device='cuda',dtype=torch.float16)
 y=torch.empty_like(x)
 key=f'copy_{mib}_GBps'
 results[key]=measure(lambda:y.copy_(x),2*mib*1024**2/1e6)
 assert torch.equal(x,y)
 print(key,results[key]['median'])
 del x,y
json.dump(results,open('hardware.json','w'),indent=2)
print('HARDWARE PASS')
