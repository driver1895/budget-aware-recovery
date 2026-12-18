"""Tick-wise Pareto planner extracted from v3/recovery_gap.py."""
from collections import defaultdict
from functools import lru_cache


M = 42824


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def prune(rows):
    keep=[]
    high=-1
    for r in sorted(rows,key=lambda r:r[:4],reverse=True):
        if r[1]>high:
            keep.append(r)
            high=r[1]
    return keep


def planner(p,prune=prune):
    # A non-idempotent service permits retry only after a conclusive failure.
    c=p.contract
    check(not c.idempotent and sum(n for _,n in p.prior)==M,'domain')
    end=c.deadline
    @lru_cache(None)
    def solve(t,b,ids):
        mass=sum(p.prior[i][1] for i in ids)
        committed=sum(p.prior[i][1] for i in ids if p.prior[i][0].commit is not None and p.prior[i][0].commit<=end)
        out={'unresolved':[(committed,0,0,0,'unresolved',{})]}
        for a in ['wait','weak','strong']:
            d=c.ticks(a)
            price=c.cost(a)
            if price>b or t+d>end:continue
            parts=defaultdict(list)
            for i in ids:
                w,n=p.prior[i]
                if a=='wait':obs='WAITED'
                elif a=='weak':
                    obs='FOUND' if w.commit is not None and w.commit+w.lag<=t+d else ('RECEIPT' if w.receipt else 'EMPTY')
                elif w.commit is None:obs='NOT_EXECUTED' if w.failure_at<=t+d else 'PENDING'
                else:obs='COMMITTED' if w.commit<=t+d else 'PENDING'
                parts[obs].append(i)
            frontier=[(0,0,-mass*price,-mass*d,a,{})]
            for obs,group in parts.items():
                weight=sum(p.prior[i][1] for i in group)
                if obs in ('FOUND','COMMITTED'):
                    options=[(weight,weight,0,0,'confirm',{})]
                elif obs=='NOT_EXECUTED':
                    left=end-t-d
                    good=sum(p.prior[i][1] for i in group if p.prior[i][0].retry_duration<=left)
                    elapsed=sum(p.prior[i][1]*min(left,p.prior[i][0].retry_duration) for i in group)
                    options=[(good,good,0,-elapsed,'retry',{})] if good else [(0,0,0,0,'unresolved',{})]
                else:
                    options=solve(t+d,b-price,tuple(group))[0]
                frontier=prune([(*(l[k]+r[k] for k in range(4)),a,{**l[5],obs:r}) for l in frontier for r in options])
            out[a]=frontier
        return prune([v for sub in out.values() for v in sub]),out
    return solve
