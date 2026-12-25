"""RLA 请求路由核心。先读 Router.reserve，再看 strict 和 Router.progress。

模型只使用输入长度和已观察到的生成进度。外部卡号为 P 0–2、D 3–7，
内部 Decode 数组下标为 0–4。所有状态更新都在单个异步事件循环中完成。
"""
from bisect import bisect_right
from collections import defaultdict
from .load_router import Router as Base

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
        """输入长度为 n，已生成 k 个 token，估算仍未结束的流的剩余长度中位数。"""
        a=self.bins.get(n.bit_length(),())
        j=bisect_right(a,k)
        if len(a)-j<50:
            a=self.all
            j=bisect_right(a,k)
        if j==len(a):return 1
        return (a[(j+len(a)-1)//2]+a[(j+len(a))//2])/2-k

def choose(counts,work,cursor):
    """RLA-v1 允许一条请求的偏差，在候选中优先选择预计剩余量最少的卡。"""
    limit=min(min(counts)+1,7) if min(counts)<8 else min(counts)
    return min((j for j,v in enumerate(counts) if v<=limit),
               key=lambda j:(work[j],counts[j],(j-cursor)%5))

def strict(counts, work, cursor):
    """RLA-v2 先比较在途数，并列时看剩余量，再并列时按游标轮转。"""
    return min(
        range(5),
        key=lambda j: (counts[j], work[j], (j - cursor) % 5),
    )

class Router(Base):
    def __init__(self,policy,model):
        super().__init__('load' if policy in ('rla','v2') else policy)
        self.policy=policy
        self.model=model
        self.work=[0.]*5
        self.live={}
        self.updates=0

    def reserve(self,i,size):
        """在派发前选择 P/D，记录三种策略的候选卡，只更新实际选中的卡。"""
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
        """收到新进度时以新估计替换旧估计，避免重复累计。"""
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
