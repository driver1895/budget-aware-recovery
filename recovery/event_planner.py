"""Finite public prior, non-idempotent TIMEOUT. Integer Pareto DP."""
from functools import lru_cache
from recovery.environment import Contract, View


def decide(plan, v):
    if v.supported:
        return 'confirm'
    if v.retried:
        return 'unresolved'
    if v.saw('NOT_EXECUTED'):
        return 'retry' if 'retry' in v.actions() else 'unresolved'
    for e in v.history[1:]:
        if e.action != 'wait':
            plan = plan[2][e.observation]
    if not plan:
        return 'unresolved'
    u, a, _ = plan
    return a if v.now + v.contract.ticks(a) == u else 'wait'


def solve(x, *, tick=False, stats=None, omit_later=False, saturate=True):
    """tick expands waits explicitly. omit_later is a deliberately lossy control."""
    c = Contract(**x['contract'])
    D, s, k = c.deadline, c.strong_ticks, c.strong_cost
    B = View(c, x['remaining_budget']).budget
    if (c.idempotent or x['remaining_ticks'] != D or
        x['history'] != [dict(at=0, action='create_job', observation='TIMEOUT')]):
        raise ValueError('requires fresh non-idempotent TIMEOUT')
    retry = x['retry_history']
    if (not retry or any(type(j) != int or j < 1 for r in retry for j in r)
            or min(d for d, n in retry) != c.retry_ticks):
        raise ValueError('retry law and legal minimum must agree')
    R = sum(n for d, n in retry)
    weights = {}
    receipt = goal = paired_low = 0
    changes = {'strong': {}, 'weak': {}}
    cuts = set()
    for kind, t, lag, lo, hi in x['original_history']:
        if kind not in ('applied','no_effect') or any(
                type(j) != int or j < 0 for j in (t,lag,lo,hi)):
            raise ValueError('invalid public support')
        ok = kind == 'applied'
        for flag, w in enumerate((lo, hi)):
            if not w:
                continue
            bit = 1 << len(weights)
            weights[bit] = w
            if flag:
                receipt |= bit
                if lo:
                    paired_low |= bit >> 1
            if t > D:
                continue
            if ok:
                goal |= bit
                if t+lag <= D:
                    changes['weak'][t+lag] = changes['weak'].get(t+lag, 0) | bit
            changes['strong'][t] = changes['strong'].get(t, 0) | bit
            if t and ok:
                cuts.add(t)
    if not weights:
        raise ValueError('zero mass')
    events = {a:sorted(table.items()) for a,table in changes.items()}
    if omit_later and cuts:
        cuts.remove(min(cuts))
    else:
        cuts.clear()

    reachable = sum(changes['strong'].values())
    visible_mask = sum(changes['weak'].values())

    def visit(t,b,g):
        # Each useful non-split query removes at least one reachable row.
        if saturate:
            h = g & reachable
            n = h.bit_count() - (h & paired_low & (h >> 1)).bit_count()
            b = min(b,k*n + int(bool(g & receipt and g & ~receipt)),k*(D-t))
        return node(t,b,g)

    @lru_cache(None)
    def mass(g):
        n = 0
        while g:
            j = g & -g
            n += weights[j]
            g ^= j
        return n

    @lru_cache(None)
    def retry_law(u):
        left = D-u
        if left < c.retry_ticks:
            return 0, 0
        return (sum(n for d,n in retry if d <= left),
                sum(min(d,left)*n for d,n in retry))

    def times(a, first, g):
        seen = 0
        at = first
        for u, bits in events[a]:
            new = bits & g
            if not new:
                continue
            if u > first:
                if tick:
                    break
                if a != 'strong' or u not in cuts or new & ~goal:
                    yield at, seen
                    at = u
                else:
                    # Skip this boundary, but retain correct observations at later cuts.
                    if at is not None:
                        yield at, seen
                    at = None
            seen |= new
        yield at, seen

    @lru_cache(None)
    def node(t, b, g):
        real = mass(g & goal)*R
        stop = (real,0,0,0,None)
        if not b or t == D:
            return [stop]
        total = mass(g)*R
        if b < k or t+s > D:
            for u, bits in reversed(events['weak']):
                if bits & g:
                    end = max(t+1,u)
                    visible = mass(visible_mask & g)
                    return [(real,visible*R,-total,-total*(end-t),
                             (end,'weak',{'EMPTY':None,'RECEIPT':None}))]
            return [stop]
        pool = [stop]
        if tick:
            pool.extend((T,S,F,L-total,p) for T,S,F,L,p in visit(t+1,b,g))
        for a, dt, fee in (('strong',s,k),('weak',1,1)):
            for u, seen in times(a,t+dt,g):
                if u is None:
                    continue
                rest = g ^ seen
                if a == 'strong':
                    parts = (('PENDING', rest),)
                else:
                    parts = (('EMPTY', rest & ~receipt), ('RECEIPT', rest & receipt))
                if not seen and any(part == g for _,part in parts):
                    continue
                f = mass(seen & ~goal)
                hit, delay = retry_law(u) if f else (0,0)
                done = mass(seen & goal)*R + f*hit
                row = [(done,done,-total*fee,-total*(u-t)-f*delay,{})]
                for obs, part in parts:
                    if part:
                        children = visit(u,b-fee,part)
                        row = [(T+y,S+z,F+w,L+h,{**m,obs:p})
                               for T,S,F,L,m in row for y,z,w,h,p in children]
                pool.extend((T,S,F,L,(u,a,m)) for T,S,F,L,m in row)
        keep = []
        for z in sorted(pool, key=lambda z:z[:4], reverse=True):
            if not keep or z[1] > keep[-1][1]:
                keep.append(z)
        return keep

    result = visit(0,B,sum(weights))
    if stats is not None:
        stats['nodes'] = node.cache_info().misses
    node.cache_clear()
    mass.cache_clear()
    retry_law.cache_clear()
    return result
