"""Experiment 8. Simulate the samplers and calculate local output-reset bounds."""
import csv, math, statistics, time
import numpy as np

D, TEMP, KB, EXTRA = .5, 300., 1.380649e-23, 1e-15
N, B, REPS, SEED = 32, 131072, 5, 81232
GAMMAS = (.5, 1/32)
METHODS = ('alternating', 'visible')
def entropy(p):
    return -p*math.log(p) - (1-p)*math.log1p(-p)

def theoretical(g):
    t = math.sqrt(1-g*(1-D**2))
    j,k = math.atanh(D/t),math.atanh(t)
    a,b = g*(1-D)/2,g*(1+D)/2
    w = N*(1+D)/2 - (D/2)*(1-(1-g)**N)/g
    hn = w*entropy(a)+(N-w)*entropy(b)
    ideal = KB*TEMP*hn
    q = .5
    hh = 0.
    # Independently propagate the conditional probabilities.
    for _ in range(N):
        hh += q*entropy(a)+(1-q)*entropy(b)
        q = q*(1-a)+(1-q)*b
    assert abs(hn-hh) < 1e-12
    return dict(gamma=g,J=j,K=k,flip_aligned=a,flip_opposed=b,aligned_previous_count=w,
        endpoint_accuracy=q,entropy_nats=hn,entropy_bits=hn/math.log(2),ideal_reset_joule=ideal,
        illustrative_extra_per_sweep_joule=EXTRA,illustrative_total_joule=ideal+N*EXTRA,
        extra_divided_by_ideal=N*EXTRA/ideal)

def tables(th):
    j,k,g = th['J'],th['K'],th['gamma']
    # Binary encodings 0 and 1 represent -1 and +1, respectively.
    ph = np.array([.5*(1+math.tanh(j*x+k*y)) for x in (-1,1) for y in (-1,1)])
    py = np.array([.5*(1+math.tanh(k*h)) for h in (-1,1)])
    pv = np.array([.5*(1+((1-g)*y+g*D*x)) for x in (-1,1) for y in (-1,1)])
    diff = np.max(np.abs((1-ph)*py[0]+ph*py[1]-pv))
    assert diff <= 1e-14
    return ph,py,pv,float(diff)

def trial(th,gi,mi,rep,m):
    ph,py,pv,diff = tables(th)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED,gi,mi,rep])))
    # Exact stratification over (X,Y0). Each stratum has m/4 independent probe streams.
    x = np.repeat(np.array([0,0,1,1],dtype=np.uint8),m//4)
    stream = np.empty((N+1,m),dtype=np.uint8)
    stream[0] = np.repeat(np.array([0,1,0,1],dtype=np.uint8),m//4)
    high = x*2
    hidden_draws = visible_draws = 0
    start_wall,start_cpu = time.perf_counter_ns(),time.process_time_ns()
    for step in range(1,N+1):
        state = high + stream[step-1]
        if mi==0:
            u = rng.random(m)
            hidden_draws += u.size
            hidden = (u < ph[state]).astype(np.uint8)
            p = py[hidden]
        else:
            p = pv[state]
        u = rng.random(m)
        visible_draws += u.size
        stream[step] = u < p
    cpu = (time.process_time_ns()-start_cpu)/1e9
    wall = (time.perf_counter_ns()-start_wall)/1e9
    assert visible_draws==m*N and hidden_draws==(1-mi)*m*N
    # All diagnostics use only the X ground truth and the delivered visible transcript.
    correct = stream == x
    flips = stream[1:] != stream[:-1]
    prev = correct[:-1]
    aligned = prev.sum(axis=0)
    h = aligned*entropy(th['flip_aligned'])+(N-aligned)*entropy(th['flip_opposed'])
    final = float(correct[-1].mean())
    ma,mb = int(aligned.sum()),int(m*N-aligned.sum())
    fa,fb = int((prev & flips).sum()),int((~prev & flips).sum())
    # Conservative diagnostics (nominal standard errors, no tuning or repetition).
    z_flip = max(abs(v-n*p)/math.sqrt(n*p*(1-p)) for v,n,p in (
       (fa,ma,th['flip_aligned']),(fb,mb,th['flip_opposed'])))
    z_accuracy = abs(final - th['endpoint_accuracy'])*2*math.sqrt(m)
    z_entropy = abs(h.mean()-th['entropy_nats'])*math.sqrt(m)/h.std(ddof=1)
    if m == B:
        assert max(z_flip,z_accuracy,z_entropy)<7
    return dict(gamma=th['gamma'],method=METHODS[mi],replicate=rep,trajectories=m,
        visible_draws=visible_draws,hidden_draws=hidden_draws,uniform_draws=visible_draws+hidden_draws,
        cpu_s=cpu,wall_s=wall,accuracy=final,previous_aligned=ma,previous_opposed=mb,
        flips_aligned=fa,flips_opposed=fb,estimated_entropy_nats=float(h.mean()),
        estimated_ideal_joule=float(KB*TEMP*h.mean()),max_kernel_error=diff,
        diagnostic_max_z=float(max(z_flip,z_accuracy,z_entropy)))

def save(out, name, rows):
    with (out/name).open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def run(root):
    out = root / "experiment8"
    out.mkdir()
    numeric,raw,summary = [],[],[]
    for gi,g in enumerate(GAMMAS):
        th = theoretical(g)
        numeric.append(th)
        for mi in [0,1]:
            trial(th,gi,mi,REPS,4096)
        for rep in range(REPS):
            for mi in ((0,1) if rep%2==0 else (1,0)):
                raw.append(trial(th,gi,mi,rep,B))
        for mi,method in enumerate(METHODS):
            rows = [r for r in raw if r['gamma']==g and r['method']==method]
            def vals(col):
                return [r[col] for r in rows]
            summary.append(dict(gamma=g,method=method,repetitions=len(rows),
                trajectories_per_rep=B,sweeps=N,visible_draws_per_rep=rows[0]['visible_draws'],
                hidden_draws_per_rep=rows[0]['hidden_draws'],uniform_draws_per_rep=rows[0]['uniform_draws'],
                cpu_s_median=statistics.median(vals('cpu_s')),wall_s_median=statistics.median(vals('wall_s')),
                cpu_s_min=min(vals('cpu_s')),cpu_s_max=max(vals('cpu_s')),
                avg_endpoint_accuracy=statistics.mean(vals('accuracy')),
                avg_flip_aligned=sum(vals('flips_aligned'))/sum(vals('previous_aligned')),
                avg_flip_opposed=sum(vals('flips_opposed'))/sum(vals('previous_opposed')),
                avg_estimated_ideal_joule=statistics.mean(vals('estimated_ideal_joule')),
                max_diagnostic_z=max(vals('diagnostic_max_z'))))
    save(out, 'theory.csv',numeric)
    save(out, 'runs.csv',raw)
    save(out, 'summary.csv',summary)
