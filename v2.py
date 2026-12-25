"""Conditional median residual length. Only observed stream progress enters the router."""
from bisect import bisect_right
from collections import defaultdict
from load_router import Router as Base

CUT=2214.0

class Model:
    def __init__(self,rows):
        self.bins=defaultdict(list)
        self.all=[]
        for t,n,out,*_ in rows:
            if t<CUT and min(n,out)>0 and n+out<=16384:
                self.all.append(out)
                self.bins[n.bit_length()].append(out)
        self.all.sort()
        for a in self.bins.values(): a.sort()
        assert self.all

    def remaining(self,n,k):
        a=self.bins.get(n.bit_length(),())
        j=bisect_right(a,k)
        if len(a)-j<50:
            a=self.all
            j=bisect_right(a,k)
        if j==len(a):return 1
        return (a[(j+len(a)-1)//2]+a[(j+len(a))//2])/2-k

def choose(counts,work,cursor):
    # Permit one additional active request only below the engine's concurrency cap.
    limit=min(min(counts)+1,7) if min(counts)<8 else min(counts)
    return min((j for j,v in enumerate(counts) if v<=limit),
               key=lambda j:(work[j],counts[j],(j-cursor)%5))

def strict(counts,work,cursor):
    return min(range(5),key=lambda j:(counts[j],work[j],(j-cursor)%5))

class Router(Base):
    def __init__(self,policy,model):
        super().__init__('load' if policy in ('rla','v2') else policy)
        self.policy=policy
        self.model=model
        self.work=[0.]*5
        self.live={}
        self.updates=0

    def reserve(self,i,size):
        assert i not in self.live
        p=self.pick(self.p,self.pc)
        base=self.pick(self.d,self.dc)
        best=choose(self.d,self.work,self.dc)
        v2=strict(self.d,self.work,self.dc)
        d={'load':base,'rla':best,'v2':v2}[self.policy]
        estimate=self.model.remaining(size,0)
        record=dict(p_before=self.p.copy(),d_before=self.d.copy(),work=self.work.copy(),
                    v2_d=v2+3,base_d=base+3,rla_d=best+3,cursor=self.dc,estimate=estimate)
        self.pc,self.dc=(p+1)%3,(d+1)%5
        self.p[p]+=size
        self.d[d]+=1
        self.work[d]+=estimate
        self.live[i]=(d,size,0,estimate)
        return p,d+3,record

    def progress(self,i,k):
        d,size,old,value=self.live[i]
        assert k>old
        new=self.model.remaining(size,k)
        self.work[d]+=new-value
        self.live[i]=(d,size,k,new)
        self.updates+=1

    async def decode(self,i,op):
        try:
            return await op
        finally:
            d,_,_,value=self.live.pop(i)
            self.work[d]-=value
            self.d[d]-=1
            assert self.work[d]>=0 and self.d[d]>=0
