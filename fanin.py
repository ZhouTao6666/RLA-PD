import ctypes as c,os,multiprocessing as mp,time,statistics,json,csv
from pathlib import Path
class Handle(c.Structure):
 _fields_=[('raw',c.c_char*64)]
N=32*1024**2
def worker(i,idx,conn):
 os.environ['HIP_VISIBLE_DEVICES']=idx
 for k in ('CUDA_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES_IDX'):os.environ.pop(k,None)
 lib=c.CDLL('libgalaxyhip.so.5')
 def hip(fn,*args):
  rc=getattr(lib,'hip'+fn)(*args)
  if rc:raise RuntimeError((i,fn,rc))
 count=c.c_int()
 hip('GetDeviceCount',c.byref(count))
 assert count.value==1
 hip('SetDevice',0)
 bus=c.create_string_buffer(32)
 hip('DeviceGetPCIBusId',bus,32,0)
 src,dst=c.c_void_p(),c.c_void_p()
 hip('Malloc',c.byref(src),c.c_size_t(N))
 hip('Malloc',c.byref(dst),c.c_size_t(N*8))
 hip('Memset',src,41+i,c.c_size_t(N));hip('DeviceSynchronize')
 h=Handle()
 hip('IpcGetMemHandle',c.byref(h),dst)
 conn.send((bus.value.decode(),bytes(h)))
 host=c.create_string_buffer(N)
 while True:
  cmd=conn.recv()
  if cmd is None:break
  if cmd[0]=='clear':
   hip('Memset',c.c_void_p(dst.value+cmd[1]*N),0,c.c_size_t(N));hip('DeviceSynchronize');conn.send(True)
  elif cmd[0]=='check':
   hip('Memcpy',host,c.c_void_p(dst.value+cmd[1]*N),c.c_size_t(N),2)
   conn.send(host.raw==bytes([41+cmd[1]])*N)
  else:
   d=c.c_void_p()
   hip('IpcOpenMemHandle',c.byref(d),Handle.from_buffer_copy(cmd[1]),1)
   def copy():
    hip('Memcpy',c.c_void_p(d.value+i*N),src,c.c_size_t(N),3);hip('DeviceSynchronize')
   for _ in range(3):copy()
   conn.send(True);conn.recv()
   stamps=[time.perf_counter_ns()]
   for _ in range(40):copy();stamps.append(time.perf_counter_ns())
   hip('IpcCloseMemHandle',d)
   conn.send(stamps)
 for ptr in (src,dst):hip('Free',ptr)
def get(conn):
 if not conn.poll(50):raise TimeoutError()
 return conn.recv()
if __name__=='__main__':
 ids=os.environ['PD_LOGICAL'].split(',')
 assert len(set(ids))==len(ids)==8
 pipes=[mp.Pipe() for i in ids]
 ps=[mp.Process(target=worker,args=(i,idx,pipes[i][1])) for i,idx in enumerate(ids)]
 cs=[x[0] for x in pipes]
 for p in ps:p.start()
 try:
  buses,handles=zip(*(get(k) for k in cs))
  print('PCI',buses);assert len(set(buses))==8
  Path('pci.json').write_text(json.dumps(buses))
  with open('fanin.csv','w',buffering=1) as f:
   w=csv.writer(f);w.writerow(['mode','round','src','dst','GBps','aggregate_GBps','ok'])
   def measure(pairs,r):
    for i,j in pairs:cs[j].send(('clear',i))
    for i,j in pairs:assert get(cs[j])
    for i,j in pairs:cs[i].send(('copy',handles[j]))
    for i,j in pairs:assert get(cs[i])
    for i,j in pairs:cs[i].send(True)
    ts=[get(cs[i]) for i,j in pairs]
    agg=N*40*len(pairs)/(max(t[-1] for t in ts)-min(t[0] for t in ts))
    for i,j in pairs:cs[j].send(('check',i))
    for (i,j),t in zip(pairs,ts):
     bw=N/statistics.median(b-a for a,b in zip(t,t[1:]))
     ok=get(cs[j]);w.writerow([len(pairs),r,i,j,round(bw,3),round(agg,3),int(ok)])
     assert ok,(i,j)
   for j in range(8):
    senders=[(j+k)%8 for k in range(1,7)]
    for i in senders:measure([(i,j)],0)
    for n in (2,3,4,5,6):
     for r in range(3):
      measure([(senders[(r+k)%6],j) for k in range(n)],r)
    print('verified destination',j)
  print('FANIN PASS')
 finally:
  for k in cs:k.send(None)
  for p in ps:
   p.join(3)
   if p.is_alive():p.terminate()
