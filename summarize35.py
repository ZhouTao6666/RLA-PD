from pathlib import Path
import csv,statistics,json,sys,re,math,collections
root=Path(sys.argv[1])
cfg=json.loads((root/'config.json').read_text())
assert len(set(cfg['pci']))==8 and cfg['p']==3 and cfg['d']==5
for i in range(8):
 log=(root/f'card{i}.log').read_text(errors='replace')
 assert 'HipTransport: Using IPC for transfers' in log, i
 assert ("disaggregation_mode='"+('prefill' if i<3 else 'decode')+"'") in log,i
def quant(v,q):
 return sorted(v)[math.ceil(len(v)*q)-1] if v else None
with (root/'stage_metrics.csv').open('w',newline='') as f,(root/'requests.csv').open('w',newline='') as out:
 w=csv.writer(f);raw=csv.writer(out)
 w.writerow('stage n ok pairs seconds rps output_tps goodput_rps ttft50_ms ttft95_ms ttft99_ms tpot50_ms tpot95_ms p_response95_ms delay95_ms avg_p_new_seq avg_d_sample max_d_sample d_samples d_queue_max transfer_samples_ge2 passed_slo'.split())
 cols='i p d input output sent first last delay_ms p_response_ms ttft_ms tpot_ms e2e_ms'.split()
 raw.writerow(['stage']+cols)
 for tag,n,span in cfg['stages']:
  folder=root/tag
  s=json.loads((folder/'summary.json').read_text())
  data=[json.loads(r) for r in (folder/'requests.jsonl').read_text().splitlines()]
  assert len(data)==n and len({r['i'] for r in data})==n
  items=[r for r in data if 'error' not in r]
  for r in sorted(items,key=lambda r:r['i']):
   raw.writerow([tag]+[round(r[k],6) if isinstance(r[k],float) else r[k] for k in cols])
  assert len(items)==s['n']
  pairs={(r['p'],r['d']) for r in items}
  assert len(pairs)==15 and all(0<=p<3<=d<8 for p,d in pairs)
  good=sum(r['ttft_ms']<=cfg['ttft_ms'] and (r['tpot_ms'] is None or r['tpot_ms']<=cfg['tpot_ms']) for r in items)
  assert abs(good/s['seconds']-s['goodput_rps'])<1e-6
  batches=[];pre=[];queues=[];trans=[]
  for i in range(8):
   log=(folder/f'card{i}.txt').read_text(errors='replace')
   def vals(label):return [int(x) for x in re.findall('#'+label+r': (\d+)',log)]
   if i<3:pre+=vals('new-seq')
   else:
    batches+=vals('running-req');queues+=vals('queue-req');trans+=vals('transfer-req')
  line=[tag,n,len(items),len(pairs),s['seconds'],len(items)/s['seconds'],s['output_tps'],s['goodput_rps']]
  for k,qs in [('ttft_ms',[.5,.95,.99]),('tpot_ms',[.5,.95]),('p_response_ms',[.95]),('delay_ms',[.95])]:
   for q in qs:line.append(quant([r[k] for r in items if r[k] is not None],q))
  line.extend([statistics.mean(pre) if pre else None,statistics.mean(batches) if batches else None,max(batches,default=None),len(batches),max(queues,default=None),sum(t>=2 for t in trans),good])
  line=[round(x,4) if isinstance(x,float) else x for x in line]
  print(*line);w.writerow(line)
