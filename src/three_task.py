"""Reproduce the finite three-task frontiers and verify both four-joule schedules."""
import csv
import math
from fractions import Fraction as F

import numpy as np

# Name, stake, signal, activation charge and per-probe charge.
TASKS = [('A', 1, F(3, 5), F(1, 4), F(1, 4)),
         ('B', 2, F(2, 5), F(3, 10), F(1, 5)),
         ('C', 4, F(1, 5), F(2, 5), F(1, 10))]
MIN_PRICE = F(1, 20)


def threshold(task, k):
    _, w, d, a, c = task
    odds = ((1+d)/(1-d))**k
    r = (odds-1)/(odds+1)
    return (a+c*k*r/d if k else F(0)), w*r


def majority(task, n):
    _, w, d, a, c = task
    if not n:
        return F(0), F(0)
    assert n % 2 == 1
    p = (1+d)/2
    # Use a common denominator for the upper half of the binomial law.
    x, y = p.numerator, p.denominator-p.numerator
    tail = sum(math.comb(n, j)*x**j*y**(n-j) for j in range(n//2+1, n+1))
    return a+c*n, w*(2*F(tail, p.denominator**n)-1)


def hull(points):
    result = []
    for pt in sorted(points, key=lambda p: (p[0], -p[1])):
        if result and result[-1][1] >= pt[1]:
            continue
        while len(result) >= 2:
            (x, y, _), (u, v, _) = result[-2:]
            if (v-y)*(pt[0]-u) > (pt[1]-v)*(u-x):
                break
            result.pop()
        result.append(pt)
    return result


def frontier(mode):
    points = [(F(0), F(0), ())]
    for task in TASKS:
        _, w, d, a, c = task
        if mode == 'fixed':
            upper = math.ceil(w/(MIN_PRICE*c))
            local = [(F(0), F(0), 0)] + [(*majority(task, n), n) for n in range(1, upper+1, 2)]
        else:
            upper = 1 if mode == 'single' else math.ceil(w*d/(MIN_PRICE*c))
            local = [(*threshold(task, k), k) for k in range(upper+1)]
        # Longer options beyond the rightmost optimum at the lowest displayed
        # price can never be optimal at a higher price.
        end = max(local, key=lambda p: (p[1]-MIN_PRICE*p[0], p[0]))
        local = [p for p in local if p[0] <= end[0]]
        points = hull([(x+u, y+v, seq+(k,)) for x, y, seq in points for u, v, k in local])
    return points


def verify_walk():
    """Independently solve both absorbing random-walk boundary problems."""
    checks = 0
    for task in TASKS:
        _, w, d, a, c = task
        p = (1+float(d))/2
        for k in range(1, math.ceil(w*d/(MIN_PRICE*c))+1):
            n = 2*k-1
            matrix = np.eye(n)-np.diag(np.full(n-1, p), 1)-np.diag(np.full(n-1, 1-p), -1)
            rhs = np.stack([np.ones(n), p*np.eye(n)[-1]], axis=1)
            duration, success = np.linalg.solve(matrix, rhs)[k-1]
            cost, gain = threshold(task, k)
            assert abs(float(cost) - (float(a)+float(c)*duration)) < 1e-9
            assert abs(float(gain) - w*(2*success-1)) < 1e-10
            checks += 1
    assert checks == 288


def run(root):
    out = root / 'three_task'
    out.mkdir()
    verify_walk()
    curves = {mode: frontier(mode) for mode in ('sequential', 'fixed', 'single')}
    with (out/'frontiers.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['policy', 'charge', 'gain', 'A', 'B', 'C'])
        for name, curve in curves.items():
            for cost, gain, schedule in curve:
                writer.writerow([name, float(cost), float(gain), *schedule])
    with (out/'certificates.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['policy', 'budget', 'lower_schedule', 'upper_schedule',
                         'lower_cost', 'upper_cost', 'prob_upper', 'slope', 'gain_exact', 'gain'])
        for name, target in [('sequential', F(452679, 87725)), ('fixed', F(33627059598041, 7629394531250))]:
            curve = curves[name]
            assert curve[-1][0] > 10
            lo, hi = next((a, b) for a, b in zip(curve, curve[1:]) if a[0] <= 4 <= b[0])
            prob = (4-lo[0])/(hi[0]-lo[0])
            gain = (1-prob)*lo[1]+prob*hi[1]
            slope = (hi[1]-lo[1])/(hi[0]-lo[0])
            assert slope >= MIN_PRICE and gain == target
            assert all(g-slope*c <= gain-4*slope for c, g, _ in curve)
            writer.writerow([name, 4, lo[2], hi[2], lo[0], hi[0], prob, slope, gain, float(gain)])
    return curves
