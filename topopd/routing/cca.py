"""Online proxy for pending KV, from dispatch until the first D token."""
from .load_router import Router as Base

GBPS = (0,143.46,74.416,50.9265)
def payload(n):
    return ((n+63)//64)*64*147456

def cost(backlog,p,size):
    # Same-source bytes serialize. Approximate other sources as concurrent.
    k = sum(v>0 for v in backlog) + int(backlog[p]==0)
    return k,(backlog[p]+payload(size))/(1e6*GBPS[k])

def decide(p,dload,cursor,queues,size):
    estimates=[cost(q,p,size) for q in queues]
    choices=[d for d,n in enumerate(dload) if n==min(dload)]
    rr=lambda d:(d-cursor)%5
    baseline=min(choices,key=rr)
    best=min(choices,key=lambda d:(estimates[d][1],rr(d)))
    return baseline,best,estimates

class Router(Base):
    def __init__(self,policy):
        super().__init__('load' if policy=='cca' else policy)
        self.policy=policy
        self.pending=[[0]*3 for _ in range(5)]
        self.live={}

    def reserve(self,i,size):
        assert i not in self.live
        p=i%3 if self.policy=='rr' else self.pick(self.p,self.pc)
        base,best,est=decide(p,self.d,self.dc,self.pending,size)
        d=i%5 if self.policy=='rr' else best if self.policy=='cca' else base
        record=dict(p_before=self.p.copy(),d_before=self.d.copy(),
                    pending=[a.copy() for a in self.pending],cursor=self.dc,
                    base_d=base+3,cca_d=best+3,senders=est[d][0],
                    kv_proxy_ms=est[d][1],opportunity_ms=est[base][1]-est[best][1])
        self.pc,self.dc=(p+1)%3,(d+1)%5
        self.p[p]+=size
        self.d[d]+=1
        self.pending[d][p]+=payload(size)
        self.live[i]=(p,d,payload(size))
        return p,d+3,record

    def release_kv(self,i):
        if i in self.live:
            p,d,b=self.live.pop(i)
            self.pending[d][p]-=b
            assert self.pending[d][p]>=0
