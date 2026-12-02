"""A second model size: the language-model comparison at d384 (2026-11-30, after external review, concern 7).

Every language-model claim rests on one size (d704: 47.2M non-embedding parameters, 400M tokens). This repeats the
comparison at d384 (14.2M non-embedding parameters, 0.30x) with the same recipe, data, evaluation set and standard, so
that the CTM Transformer's gap to Dans, and Dans's to the Transformer, can be read across two sizes.

Size S (d384): d_model 384, 6 heads of 64, SwiGLU 1,024, init_std sqrt(2 / (5 d)) = 0.032275, the same layer counts
(Dans and the CTM Transformer: prelude 2, core 4, coda 2; T8: 8 layers). Tokens per non-embedding parameter as at d704
(8.48): 917 updates of 131,072 tokens (micro-batch 16 x 1,024, accumulation 8; 120M tokens), warmup 60, cosine to
10%. Everything else as d704 (AdamW 0.9/0.95, weight decay 0.1, clip 1, bf16, the tick sampler, evaluation on the
1,024 held-out windows at 16 ticks; Transformers one pass).

Arms: Dans, CTsq, CTsqS (the CTM Transformer arms of scripts/lm_revision.py), T8 (the 1-tick twin, Dans's parameters),
T8x (T8 trained on more tokens, matching Dans's training compute at d384: updates = round(917 (2 + 4 m + 2) / 8), m
Dans's mean training depth over the 917-update tick sequence of seed 1234).

Rules, fixed before any run:
- Phase A, learning rate (seed 1234): every arm at 1.4e-3, 2e-3, 2.8e-3 and 4e-3. An arm's selected rate is the one
  with the lowest loss (no default: the d704 default to 2e-3 was set knowing d704 results). If it is the lowest or
  highest rate tried, the next half-step out (factor sqrt 2) is run and the rule re-applied. T8x uses T8's rate.
- Phase B, seeds: each arm at its selected rate on seeds 1234, 2, 3, 4, 5; T8x on 1234, 2, 3.
- Comparisons: scripts/lm_revision.py's rules, unchanged (TOST with margin 0.02 nats; "worse" and "beats by 0.02" by
  one-sided Welch tests; Holm over CTsq and CTsqS; Dans beats T8 and T8x if at least 0.02 lower with p < 0.05).
- Reported, across sizes: each CTM arm's difference from Dans at d384 and at d704, and the change between sizes with
  its 95% interval (Welch); likewise Dans minus T8.

Usage: python -m scripts.lm_size --queue --gpu N | --summarize
"""
import argparse,fcntl,json,math,os,subprocess,sys,time
from pathlib import Path

RUNS=Path('research/runs/size_d384');OUT=Path('research/results/lm_size')
D,FFN=384,1024;STEPS,WARMUP,ACCUM=917,60,8
ARMS=('Dans','CTsq','CTsqS','T8');SEEDS=(1234,2,3,4,5);T8X_SEEDS=(1234,2,3);GRID=(1.4e-3,2e-3,2.8e-3,4e-3);LADDER=(7e-4,1e-3,1.4e-3,2e-3,2.8e-3,4e-3,5.6e-3,8e-3)  # half-steps (factor sqrt 2)
NEED_GIB={'Dans':11.5,'CTsq':12.5,'CTsqS':12.5,'T8':4.5,'T8x':4.5}  # peak at d384 (measured 2026-11-30: 9.1, 10.2, 2.5 GiB) plus 2 GB headroom


def name(arm,lr,seed):return f'{arm}_lr{lr:g}_s{seed}'


def loss(d):
    d=Path(d);return _revision_loss(d) if d.exists() else None


from scripts.lm_revision import loss as _revision_loss  # bound at import: summarize() points lm_revision.loss at loss()


def mean_depth():
    from ctm_transformer.depth_sampling import lognormal_poisson
    from ctm_transformer.pretrain import step_depth
    s=lognormal_poisson(15,0.5,48);return sum(step_depth(s,1234,k) for k in range(STEPS))/STEPS


def t8x_steps():return round(STEPS*(2+4*mean_depth()+2)/8)


def selected(arm):
    """(lr, True) once the phase-A rule has selected, else (None, False); also used by lm_revision's summary."""
    lr,_=choose(arm);return lr,lr is not None


def choose(arm):
    """(selected lr or None, next lr to run or None): the lowest-loss rate, extended along LADDER while it is at an edge."""
    rates=[lr for lr in LADDER if lr in GRID or (RUNS/name(arm,lr,1234)).exists()]
    tried={lr:loss(RUNS/name(arm,lr,1234)) for lr in rates}
    if any(v is None for v in tried.values()):return None,None
    best=min(tried,key=tried.get);k=LADDER.index(best)
    if best==rates[0] and k>0:return None,LADDER[k-1]
    if best==rates[-1] and k<len(LADDER)-1:return None,LADDER[k+1]
    return best,None


def plan():
    jobs=[(a,lr,1234) for lr in GRID for a in ARMS]
    for a in ARMS:
        lr,nxt=choose(a)
        if nxt:jobs.append((a,nxt,1234))
        if lr:jobs+=[(a,lr,s) for s in SEEDS[1:]]
    lr,_=choose('T8')
    if lr:jobs+=[('T8x',lr,s) for s in T8X_SEEDS]
    return jobs


def config(arm,lr,seed):
    from scripts.lm_revision import BASE
    run=json.loads((Path(BASE[arm.removesuffix('x')])/'config.json').read_text());t=run['train'];d=RUNS/name(arm,lr,seed)
    run['model'].update(d_model=D,ffn_hidden_dim=FFN,init_std=round(math.sqrt(2/(5*D)),6))
    run.update(name=name(arm,lr,seed),run_directory=str(d),seed=seed,size='d384')
    t.update(lr=lr,accumulation=ACCUM,total_steps=t8x_steps() if arm=='T8x' else STEPS,warmup_steps=WARMUP,eval_interval=229,snapshot_interval=10**12,checkpoint_interval=50)
    if arm=='T8x':run['compute_matched_to']='Dans at d384 (mean training depth)'
    if run.get('ctm_transformer') is not None:t['compile_ctm']=True;t.pop('micro_batch_by_depth',None)
    return run


def worker(gpu,arms=None):
    """One run at a time; start only when this GPU has the arm's peak memory free (checked under a lock, which is held
    until the new run has allocated, so concurrent workers on a GPU do not overcommit it)."""
    RUNS.mkdir(parents=True,exist_ok=True)
    while True:
        with open(RUNS/f'.gpu{gpu}.lock','w') as glock:
            fcntl.flock(glock,fcntl.LOCK_EX)
            with open(RUNS/'.queue.lock','w') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX);mine=[r for r in plan() if arms is None or r[0] in arms];ready=[r for r in mine if not (RUNS/name(*r)/'claimed').exists()]
                if not ready:
                    busy=[r for r in mine if not (RUNS/name(*r)/'complete.json').exists()]
                    if not busy:return print('queue empty',time.ctime(),flush=True)
                    r=None
                else:r=ready[0];d=RUNS/name(*r);d.mkdir(parents=True,exist_ok=True);(d/'claimed').write_text(f'gpu {gpu} {time.ctime()}\n')
            if r is None:time.sleep(300);continue  # later jobs depend on runs still training
            while True:
                free=int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','-i',str(gpu)],capture_output=True,text=True).stdout.strip() or 0)/1024
                if free>=NEED_GIB[r[0]]:break
                time.sleep(60)
            (d/'config.json').write_text(json.dumps(config(*r),indent=2)+'\n');print('run',name(*r),'gpu',gpu,time.ctime(),flush=True)
            env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','OMP_NUM_THREADS':'8'}
            f=open(d/'train.log','a');proc=subprocess.Popen([sys.executable,'-u','-m','scripts.pretrain','--config',str(d/'config.json')],stdout=f,stderr=subprocess.STDOUT,env=env)
            time.sleep(180)  # let it reach its peak before releasing the GPU lock
        code=proc.wait();f.close();print('run',name(*r),'exit',code,loss(d),time.ctime(),flush=True)
        if code:(d/'failed').write_text(f'exit {code}\n');return


def summarize():
    """lm_revision's summary and rules, pointed at the d384 runs, then the comparison across sizes."""
    from scipy import stats
    import scripts.lm_revision as R
    d704={a:[R.loss(R.directory(a,2e-3,s)) for s in R.SEEDS] for a in ('Dans','CTsq','CTsqS','T8')}
    R.RUNS,R.OUT,R.ARMS,R.SEEDS,R.T8X_SEEDS,R.GRID,R.OLD=RUNS,OUT,ARMS,SEEDS,T8X_SEEDS,LADDER,{}
    R.selected,R.directory,R.loss=selected,(lambda a,lr,s:RUNS/name(a,lr,s)),loss
    OUT.mkdir(parents=True,exist_ok=True);R.summarize();text=(OUT/'LM_REVISION.md').read_text().replace('# Language-model revision','# Language models at d384',1)
    (OUT/'LM_REVISION.md').unlink();mean=lambda v:sum(v)/len(v)
    sel={a:selected(a)[0] for a in ARMS};d384={a:[x for s in SEEDS if (x:=loss(RUNS/name(a,sel[a],s))) is not None] if sel[a] else [] for a in ARMS}
    L=['','## Across sizes (difference from Dans, nats; change d384 minus d704 with Welch 95% interval)','','| Arm | d704 | d384 | Change |','|---|---:|---:|---|']
    for a in ('CTsq','CTsqS','T8'):
        if len(d384[a])==5 and len(d384['Dans'])==5:
            g704=mean(d704[a])-mean(d704['Dans']);g384=mean(d384[a])-mean(d384['Dans'])
            se=sum(stats.tvar(v)/len(v) for v in (d704[a],d704['Dans'],d384[a],d384['Dans']))**.5;h=1.96*se
            L.append(f'| {a} | {g704:+.4f} | {g384:+.4f} | {g384-g704:+.4f} ({g384-g704-h:+.4f} to {g384-g704+h:+.4f}) |')
    (OUT/'LM_SIZE.md').write_text(text+'\n'.join(L)+'\n');print(text+'\n'.join(L))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gpu',type=int,default=0);p.add_argument('--arms',help='comma-separated: only these arms (e.g. T8,T8x)')
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--queue',action='store_true');g.add_argument('--summarize',action='store_true');a=p.parse_args()
    summarize() if a.summarize else worker(a.gpu,a.arms.split(',') if a.arms else None)


if __name__=='__main__':main()
