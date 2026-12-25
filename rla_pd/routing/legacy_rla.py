"""早期 RR 对照实验，和正式实验共用 rla.py 中的预测模型与 v1 选卡规则。"""
from .load_router import Router as Base
from .rla import CUT, Model, choose

class Router(Base):
    def __init__(self,policy,model):
        super().__init__('load' if policy=='rla' else policy)
        self.policy=policy
        self.model=model
        self.work=[0.]*5
        self.live={}
        self.updates=0

    def reserve(self,i,size):
        assert i not in self.live
        p=i%3 if self.policy=='rr' else self.pick(self.p,self.pc)
        base=self.pick(self.d,self.dc)
        best=choose(self.d,self.work,self.dc)
        d={'rr':i%5,'load':base,'rla':best}[self.policy]
        estimate=self.model.remaining(size,0)
        record=dict(p_before=self.p.copy(),d_before=self.d.copy(),work=self.work.copy(),
                    base_d=base+3,rla_d=best+3,cursor=self.dc,estimate=estimate)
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
