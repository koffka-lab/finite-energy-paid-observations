"""Experiment 7. Exact adaptive and non-adaptive frontiers with integer tree verification."""
from fractions import Fraction as F
from functools import lru_cache
import csv
import json

CAP = 12
BUDGET = F(4)
D = F(1, 2)
GAMMAS = (F(1,4), F(3,4), F(1))


def hull(points):
    """Upper concave boundary in increasing expected sweeps, omit dominated points."""
    best = {}
    for cost, gain in points:
        if cost not in best or gain > best[cost]:
            best[cost] = gain
    vertices = []
    for c, g in sorted(best.items()):
        if vertices and g <= vertices[-1][1]:
            continue
        while len(vertices) >= 2:
            a, b = vertices[-2]
            u, v = vertices[-1]
            if (v-b)*(c-u) > (g-v)*(u-a):
                break
            vertices.pop()
        vertices.append((c, g))
    return tuple(vertices)


def curves(gamma):
    # Fold by sign symmetry, z = (last observed sign) times E[X | history].
    def transitions(z):
        b = gamma*D/2
        a = 1 - gamma/2
        stay = a+b*z
        flip = 1-stay
        assert stay>0 and flip>0
        return stay, (a*z+b)/stay, flip, (D-z)/(1-D*z)

    @lru_cache(None)
    def adaptive(z, left):
        stop = (F(0), abs(z))
        if not left:
            return (stop,)
        p,u,q,v = transitions(z)
        stay, flip = adaptive(u,left-1), adaptive(v,left-1)
        # Combine both posterior branches; then add the immediate stop.
        points = [(1+p*c+q*e, p*g+q*f) for c,g in stay for e,f in flip]
        return hull(points+[stop])

    @lru_cache(None)
    def fixed(z,left):
        if not left:
            return abs(z)
        p,u,q,v = transitions(z)
        return p*fixed(u,left-1)+q*fixed(v,left-1)

    raw = tuple((F(n), fixed(F(0),n)) for n in range(CAP+1))
    return adaptive(F(0),CAP), hull(raw), raw


def slope(a,b):
    return (b[1]-a[1])/(b[0]-a[0])


def support(vertices):
    """Optimal endpoints at the binding budget and their supporting dual price."""
    for j, (a,b) in enumerate(zip(vertices,vertices[1:])):
        if a[0] < BUDGET < b[0]:
            price = slope(a,b)
            break
        if b[0] == BUDGET:
            r = slope(b,vertices[j+2]) if j+2 < len(vertices) else F(0)
            price = (slope(a,b)+r)/2
            a = b
            break
    else:
        raise ValueError("Choose a budget strictly inside the positive part of the frontier")
    prob = (BUDGET-a[0])/(b[0]-a[0]) if a!=b else F(0)
    gain = (1-prob)*a[1]+prob*b[1]
    assert price>0 and 0<=prob<=1
    assert (1-prob)*a[0]+prob*b[0] == BUDGET
    assert all(g-price*c <= gain-price*BUDGET for c,g in vertices)
    return dict(price=price, lo=a, hi=b, mix_hi=prob, gain=gain,
                dual_intercept=gain-price*BUDGET)


def independent_check(gamma, cert, raw):
    """Validate by a *separate* full path tree with integer likelihoods for
    both hidden signs and both public initial signs, no Bayesian state folding.
    At a fixed shadow price retain the shortest and longest optimal policies.
    """
    den = 4*gamma.denominator  # D = 1/2
    assert D==F(1,2)
    wt = {}
    for x in (-1,1):
        for s in (-1,1):
            for y in (-1,1):
                p = (1-gamma)*int(y==s) + gamma*(1+D*x*y)/2
                assert (p*den).denominator == 1
                wt[x,s,y] = int(p*den)
            assert wt[x,s,-1]+wt[x,s,1] == den
    levels = [0]*(CAP+1)
    mass = [0]*(CAP+1)
    ln, ld = cert['price'].numerator, cert['price'].denominator

    def visit(depth, s, plus, minus):
        # All returned costs and gains use a common factor den**CAP
        # before normalising by the four equiprobable initial (X,Y0) pairs.
        levels[depth] += abs(plus-minus)
        mass[depth] += plus+minus
        factor = den**(CAP-depth)
        stop = (0,abs(plus-minus)*factor)
        if depth==CAP:
            return stop, stop
        l = visit(depth+1,-1,plus*wt[1,s,-1],minus*wt[-1,s,-1])
        r = visit(depth+1,1,plus*wt[1,s,1],minus*wt[-1,s,1])
        actions = [stop]
        for a,b in zip(l,r):
            actions.append((a[0]+b[0]+(plus+minus)*factor,a[1]+b[1]))
        scores = [ld*g-ln*c for c,g in actions]
        opt = [v for v,u in zip(actions,scores) if u==max(scores)]
        return min(opt),max(opt)

    first, second = (visit(0,s,1,1) for s in (-1,1))
    assert all(m==4*den**n for n,m in enumerate(mass))
    direct = tuple((F(n),F(g,mass[n])) for n,g in enumerate(levels))
    assert direct==raw
    for name,a,b in zip(('lo','hi'),first,second):
        endpoint = tuple(F(x+y,4*den**CAP) for x,y in zip(a,b))
        assert endpoint == cert[name]
        c,g = endpoint
        assert g-cert['price']*c == cert['dual_intercept']
    # Independently enumerate every two-length lottery for fixed batches.
    best = max(((b-BUDGET)*u+(BUDGET-a)*v)/(b-a)
               for a,u in direct for b,v in direct if a<=BUDGET<=b and a<b)
    return best


def run(out):
    if not __debug__:
        raise RuntimeError('Run without -O to enable exact certificate checks.')
    out = out / 'experiment7'
    out.mkdir()
    rows,checks = [],[]
    for gamma in GAMMAS:
        adaptive, batch, raw = curves(gamma)
        a, f = support(adaptive),support(batch)
        assert independent_check(gamma,a,raw)==f['gain']
        assert a['gain'] >= f['gain']
        diff=a['gain']-f['gain']
        rows.append([str(gamma), *(format(float(x),'.12f') for x in
                   (a['gain'],f['gain'],diff,100*diff/f['gain']))])
        checks.append(dict(gamma=gamma, adaptive=a, batch=f, difference=diff,
                           fixed_hull=batch, fixed_by_length=raw,
                           adaptive_hull_size=len(adaptive)))
    data=dict(cap=CAP,d=D,budget=BUDGET,points='[expected sweeps, expected signed gain]',
              validation='independent full-tree integer checks passed',results=checks)
    (out/'certificates.json').write_text(json.dumps(data,default=str,indent=2)+'\n',encoding='utf8')
    with (out/'results.csv').open('w',newline='',encoding='utf8') as h:
        w=csv.writer(h,lineterminator='\n')
        w.writerow(['gamma','adaptive_gain','batch_gain','gain_difference','relative_percent'])
        w.writerows(rows)
