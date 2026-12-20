"""Experiments 1–6. Simulations, likelihood enumeration and analytical sums."""

import csv
from collections import defaultdict
from math import atanh, comb, expm1, log1p, sqrt, tanh

import numpy as np


def table(out, name, fields, rows):
    with (out / (name + '.csv')).open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(fields.split())
        writer.writerows(rows)


def rng(*keys):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(list(keys))))


def direct(J, K):
    t = tanh(K)
    d = t * tanh(J)
    return d, (1 - t*t) / (1 - d*d)


def weights(d, g):
    t = sqrt(1 - g*(1 - d*d))
    return atanh(d/t), atanh(t)


def exact(d, g, n):
    """Return MAP and last-sign accuracy by grouping histories with equal odds."""
    # Fix Y0 = +1 by symmetry. The two masses correspond to X = +1 and -1.
    # The key stores the last sign, the signed sum of stays and the flip count.
    masses = {(1, 0, 0): np.array([.5, .5])}
    for _ in range(n):
        new = defaultdict(lambda: np.zeros(2))
        for (y, s, f), p in masses.items():
            flip = g*(1 - np.array([d*y, -d*y])) / 2
            new[(-y, s, f+1)] += p*flip
            new[(y, s+y, f)] += p*(1-flip)
        masses = new
    assert abs(sum(q.sum() for q in masses.values()) - 1) < 1e-12
    terminal = sum(p[0 if y == 1 else 1] for (y, s, f), p in masses.items())
    assert abs(terminal - (1 + d*(1 - (1-g)**n))/2) < 1e-11
    return sum(max(q) for q in masses.values()), terminal


def run(out):
    R = 200000
    d = .5

    # 1. Independent majorities.
    rows = []
    for n in (1, 3, 9, 31):
        q = rng(1, n)
        counts = q.binomial(n, .75, size=R)
        exactp = sum(comb(n, j)*3**j for j in range(n//2+1, n+1)) / 4**n
        mc = (counts > n//2).mean()
        rows.append((n, exactp, mc, np.sqrt(mc*(1-mc)/R), 2*exactp-1))
        assert abs(exactp-exact(.5, 1, n)[0]) < 1e-12
    table(out, 'ex1', 'n exact sim se signed', rows)

    # 2. Simulate both Gibbs updates. All five checkpoints reuse each path.
    rows = []
    for den in (2, 8, 32):
        q = rng(2, den)
        g = 1/den
        J, K = weights(d, g)
        x = np.repeat([1., 1., -1., -1.], R//4)
        y = np.repeat([1., -1., 1., -1.], R//4)
        ll = np.zeros(R)
        for j in range(1, 33):
            h = np.where(q.random(R) < .5*(1 + np.tanh(J*x + K*y)), 1., -1.)
            z = np.where(q.random(R) < .5*(1 + tanh(K)*h), 1., -1.)
            ll += z*np.where(y == z, atanh(g*d/(2-g)), atanh(d))
            y = z
            if j in (1, 4, 8, 16, 32):
                p, t = exact(d, g, j)
                score = .5*(1 + np.sign(np.round(ll, 11))*x)
                # Strata have fixed allocation R/4 in the order ++, +-, -+, --.
                # The estimator is the equally weighted average of four means.
                strata = score.reshape(4, R//4)
                strat_se = sqrt(sum(s.var(ddof=1)/s.size for s in strata))/4
                rows.append([den, j, J, K, p, score.mean(), t, (y == x).mean(),
                             score.std(ddof=1)/sqrt(R), strat_se])
                assert abs(score.mean()-p) < .006
    table(out, 'ex2', 'den n J K MAP MC last MC_last se stratified_se', rows)

    # 3. Draw signed outcomes directly from the one-sweep distribution.
    rows = []
    for k in range(2):
        q = rng(3, k)
        paths = 8192
        S = np.zeros(paths, dtype=int)
        m = v = cost = 0.
        for i in range(2, 4097):
            g = .5 if k == 0 else 1/i**2
            S += 2*(q.random(paths) < (1 + d*g)/2)-1
            m += d*g
            v += 1-(d*g)**2
            cost += 1/i**2
            if i in (16, 64, 256, 1024, 4096):
                rows.append((k, i, cost, m, sqrt(v), S.mean(), S.std(ddof=1), np.mean(S > 0)))
                assert abs(m-S.mean()) < 5*sqrt(v/paths)
    table(out, 'ex3', 'slow i cost mean sd sim_mean sim_sd positive', rows)

    # 4–5. Analytical expectations and variances, with stable evaluation at 2**64.
    charges, sharing = [], []
    total = separate = var = var0 = 0.
    costs = np.zeros(4)
    for j in range(1, 65):
        i = 2**j
        val = -.5*expm1(i*log1p(-1/i))
        total += val
        separate += .5/i
        var += 1-val**2
        var0 += (1-(.5/i)**2)/i
        costs += np.array([i**(1-p) for p in (.75, 1, 1.25, 1.5)])
        if j in (4, 8, 16, 32, 64):
            charges.append((j, total, *costs[:3]))
            sharing.append((j, costs[3], total, sqrt(var), separate, sqrt(var0)))
    table(out, 'ex4', 'j gain subcritical critical supercritical', charges)
    table(out, 'ex5', 'j cost shared shared_sd separate separate_sd', sharing)

    # 6. Vary dimensionless couplings and enumerate the full eight-sweep record.
    rows = []
    for beta in (.125, .25, .5, .75, 1, 1.25, 1.5, 2, 3, 4, 6, 8):
        J, K = .55*beta, beta
        d, g = direct(J, K)
        p, t = exact(d, g, 8)
        for s in (-1, 1):
            for x in (-1, 1):
                assert abs(tanh(K)*tanh(J*x + K*s) - (1-g)*s - g*d*x) < 1e-11
        rows.append((beta, d, g, (1+d)/2, p, t, 1/(g*d*d)))
    table(out, 'ex6', 'beta d g stationary MAP terminal price', rows)
