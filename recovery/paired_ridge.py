"""Public features and the three archived ridge objectives from v3/d30_local_pair.py and v3/budget_cv.py."""
from collections import defaultdict

import numpy as np


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def features(x,v,p):
    c=v.contract
    ids=p.compatible(v)
    mass=sum(p.prior[i][1] for i in ids)
    t=v.now+c.strong_ticks
    def prob(cond):
        return sum(p.prior[i][1] for i in ids if cond(p.prior[i][0]))/mass
    f=[1.,v.remaining/6,c.strong_ticks/2,c.retry_ticks/2,c.strong_cost/3,
       float(v.saw('RECEIPT')),float(v.saw('EMPTY')),float(v.saw('FOUND'))]
    for d in (t,t+1,c.deadline):
        f.extend((prob(lambda w:w.commit is not None and w.commit<=d),
                  prob(lambda w:w.commit is None and w.failure_at<=d),
                  prob(lambda w:w.commit is not None and w.commit+w.lag<=d),
                  prob(lambda w:w.retry_duration+d<=c.deadline)))
    return np.kron([1.,v.budget/c.strong_cost,float(v.budget>=2*c.strong_cost),float(v.budget>c.strong_cost)],f)


def expand(x):
    # Public observable timing features. A failed job must be known in time for retry.
    u=x[...,:20]
    at=u[...,8]+u[...,9]*u[...,11]
    later=u[...,12]+u[...,13]*u[...,15]
    more=(6*u[...,1]-2*u[...,2]>=2*u[...,2]).astype(float)
    derived=np.stack([at,later,at-later,at-u[...,16],more,
        (u[...,13]-u[...,9])*u[...,15],u[...,9]*(u[...,11]-u[...,15]),
        u[...,16]-u[...,8],u[...,18]-u[...,10],more*(u[...,16]-u[...,8])],axis=-1)
    return np.concatenate([x]+[derived*x[...,i:i+1] for i in (0,20,40,60)],axis=-1)


def fit(rows,target,extra=False,shift=1):
    X=np.array([r['X'] for r in rows])
    Y=np.array([[r['low'],r['high']] if target=='expected' else r['sample'] for r in rows])
    if extra:X=expand(X)
    groups=defaultdict(list)
    for j,r in enumerate(rows):groups[r['bands'],r['history']].append(j)
    perm=np.arange(len(rows))
    for g in groups.values():perm[g]=np.roll(g,shift)
    check(all(rows[i]['fid']!=rows[j]['fid'] for i,j in enumerate(perm)),'self')
    ans={}
    for name,idx in [('item',None),('swap',perm),('pair',np.arange(len(rows)))]:
        A=X.reshape(-1,X.shape[-1])
        T=Y.reshape(-1,2)
        if idx is not None:
            A=np.vstack((A,X[idx,1]-X[:,0]))
            T=np.vstack((T,Y[idx,1]-Y[:,0]))
        ans[name]=np.linalg.solve(A.T@A+np.eye(A.shape[1]),A.T@T)
    return ans
