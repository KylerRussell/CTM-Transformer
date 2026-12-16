"""Third-review language-model runs (2026-12-16). Rules fixed before any run.

A third external review asks for four language-model studies. Each is at d704 (Dans: 47.2M non-embedding parameters),
evaluated on the 1,024 held-out windows at 16 ticks (Transformers one pass). Dans's reference values are lm_revision's
five seeds at 2e-3 (3.5747). Learning rates: the sqrt-2 ladder 5e-4 ... 4e-3; a grid's lowest-loss rate on seed 1234 is
selected, and if it is a grid edge the next rate out is run first (lm_review2's rule).

Study G, a FLOP-matched Transformer on fixed data (concern 3; replaces T67 as the iso-data control).
- Arm T8e: T8 trained for T8x's 12,812 updates (Dans's training FLOPs at its mean training depth), but on exactly
  Dans's 400M tokens: the first 390,656 windows of the seed's permutation (Dans's windows, in Dans's order, for the
  first epoch), reshuffled each later epoch (8.4 epochs; train option data_windows).
- Grid 1.4e-3, 2e-3, 2.8e-3 on seed 1234; then seeds 1234, 2, 3 at the selected rate.
- Rules (Welch tests on per-seed losses, margin 0.02): Dans beats T8e if at least 0.02 lower with one-sided p < 0.05;
  T8e beats Dans likewise; equivalent if the 90% interval of the difference lies inside (-0.02, +0.02); otherwise
  inconclusive. Reported: paired by seed; T8e against T8x (same compute, fresh against repeated data) and T67.

Study H, the CTM loss trained to the end (concern 2). The truncated-backpropagation pilots (lm_review2) all failed the
pre-registered pilot rule, so no full run was planned. At the authors' direction after the third review, the stable
pilot (mixed loss: the mean of the CTM loss and the final-tick loss, gradients through the last 8 ticks; gradient norm
at most 1.5) is trained to 400M tokens. This is a deviation from lm_review2's plan, stated as such.
- Arm CTsqLF8: the CTsqLFT8 pilot's configuration at 1,526 updates. Grid 1.4e-3, 2e-3, 2.8e-3 on seed 1234; then
  seeds 1234 and 2 at the selected rate.
- Rules (the CTM loss's own claims; scripts/lm_real_exit.py's measures, real exits with frozen states):
  - certainty is a usable stopping signal if real certainty exit at a mean of 4 ticks is within 0.02 nats of the
    model's fixed 4-tick loss, in the seed mean (the rule applied to every arm before);
  - reported: held-out loss against CTsq and Dans (Welch, two seeds, no verdict); ticks to within 0.01 of its 16-tick
    loss under each exit criterion; calibration (ECE) and selective-prediction AUROC (scripts/lm_selective.py).

Study I, the full CTM Transformer, tuned (concern 1).
- Arm CTfullS: neuron-level models, synchronization queries, synchronization outputs and the attention sink (CTfull,
  until now an untuned two-seed screen without the sink). CTfull's configuration (micro-batch 8 from 28 ticks).
- Grid 1.4e-3, 2e-3, 2.8e-3 on seed 1234; then seeds 1234, 2, 3, 4, 5 at the selected rate.
- Rules (lm_revision's, as for CTnlm): CTfullS is worse than Dans if higher with one-sided p < 0.05; beats Dans if at
  least 0.02 lower with one-sided p < 0.05; equivalent if the 90% interval lies inside (-0.02, +0.02).
  Reported: paired by seed; the 90% interval against a 0.005 margin; CTfullS against CTnlm.

Study J, compute-optimal training length (concern 3).
- Arms DansCO, CTnlmCO, CTsqSCO, T8CO: Dans, CTnlm, CTsqS and T8 at about 20 tokens per non-embedding parameter of
  Dans (47.2M x 20 = 944M tokens: 3,601 updates of 262,144 tokens), cosine schedule to the new length, warmup
  unchanged. Rate 2e-3 for all four (each arm's selected rate at 400M tokens; not re-tuned at 944M, a stated
  limitation). Seeds 1234, 2, 3.
- Rules (Welch tests on per-seed losses; Holm over the two CTM arms): a CTM arm is worse than Dans if higher with
  one-sided p < 0.05; beats Dans if at least 0.02 lower with one-sided p < 0.05; equivalent if the 90% interval lies
  inside (-0.02, +0.02). Dans beats T8 if at least 0.02 lower with one-sided p < 0.05.
  Reported: paired by seed; the 0.005 margin; each gap at 944M against the same gap at 400M (seeds 1234, 2, 3).

Every run is scored afterwards on LAMBADA and BLiMP (scripts/lm_benchmarks.py's rules, reported).

Scheduling: one queue, one worker per GPU, each waiting for free memory >= the arm's peak + 2 GiB. GPU 0 joins after
recall phase 9 (scripts/recall_memory.py) has written its 280 results. Priority: G and H grids, G and H seeds,
I grid, I seeds, then J.

Usage: python -m scripts.lm_review3 --queue --gpu N | --plan | --summarize
"""
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path

RUNS=Path('research/runs/review3');OUT=Path('research/results/lm_review3')
LADDER=(5e-4,7e-4,1e-3,1.4e-3,2e-3,2.8e-3,4e-3);GRID3=(1.4e-3,2e-3,2.8e-3)
GRID={'T8e':GRID3,'CTsqLF8':GRID3,'CTfullS':GRID3}
SEEDS={'T8e':(1234,2,3),'CTsqLF8':(1234,2),'CTfullS':(1234,2,3,4,5)}
CO_ARMS=('DansCO','CTnlmCO','CTsqSCO','T8CO');CO_SEEDS=(1234,2,3);CO_STEPS=3601
DANS_STEPS=1526;T8X_STEPS=12812
NEED_GIB={'T8e':6.0,'CTsqLF8':15.0,'CTfullS':22.0,'DansCO':18.0,'CTnlmCO':21.5,'CTsqSCO':20.0,'T8CO':6.0}  # peak + 2 GiB (memory tests 2026-12-16: CTsqLF8 12.2 at 27 ticks, CTfullS 19.9 alloc / 20.8 reserved at 27)
COST={'T8e':18.3,'CTsqLF8':16,'CTfullS':33,'DansCO':24,'CTnlmCO':68,'CTsqSCO':33,'T8CO':5.2}  # hours, for ordering only
PRIORITY={'gridGH':0,'edgeGH':1,'seedGH':2,'gridI':3,'edgeI':4,'seedI':5,'co':6}
RECALL_DONE=280  # phase-9 results before GPU 0 joins


def name(arm,lr,seed):return f'{arm}_lr{lr:g}_s{seed}'
def run_dir(arm,lr,seed):return RUNS/name(arm,lr,seed)


def loss(d):
    from scripts.lm_revision import loss as revision_loss
    d=Path(d);return revision_loss(d) if d.exists() else None


def choose(arm):
    """(selected lr or None, next lr to run or None)."""
    rates=[lr for lr in LADDER if lr in GRID[arm] or run_dir(arm,lr,1234).exists()]
    tried={lr:loss(run_dir(arm,lr,1234)) for lr in rates}
    if any(v is None for v in tried.values()):return None,None
    best=min(tried,key=tried.get);k=LADDER.index(best)
    if best==rates[0] and k>0:return None,LADDER[k-1]
    if best==rates[-1] and k<len(LADDER)-1:return None,LADDER[k+1]
    return best,None


def plan():
    """Runs not yet complete, as (priority, arm, lr, seed)."""
    jobs=[]
    for arm,(g,e,s) in (('T8e',('gridGH','edgeGH','seedGH')),('CTsqLF8',('gridGH','edgeGH','seedGH')),('CTfullS',('gridI','edgeI','seedI'))):
        jobs+=[(PRIORITY[g],arm,lr,1234) for lr in GRID[arm]]
        lr,nxt=choose(arm)
        if nxt:jobs.append((PRIORITY[e],arm,nxt,1234))
        if lr:jobs+=[(PRIORITY[s],arm,lr,sd) for sd in SEEDS[arm]]
    jobs+=[(PRIORITY['co'],a,2e-3,s) for s in CO_SEEDS for a in CO_ARMS]
    return sorted({j for j in jobs if loss(run_dir(*j[1:])) is None},key=lambda j:(j[0],-COST[j[1]],j[3],j[2]))


def config(arm,lr,seed):
    from scripts.lm_revision import BASE
    from scripts.lm_review2 import OLD as OLD2
    base=lambda p:json.loads((Path(p)/'config.json').read_text())
    if arm=='T8e':
        run=base(BASE['T8']);t=run['train'];dans=base(BASE['Dans'])['train']
        assert t['micro_batch']*t['accumulation']==dans['micro_batch']*dans['accumulation']
        t['total_steps']=T8X_STEPS;t['data_windows']=DANS_STEPS*t['micro_batch']*t['accumulation'];t['data_epochs']=9
        run['compute_matched_to']="Dans (training FLOPs at its mean training depth) on Dans's 400M tokens, 8.4 epochs"
    elif arm=='CTsqLF8':
        from scripts.ctm_transformer_study import config as study_config
        run=study_config('CTsqLF_lr0.002_pilot');t=run['train'];t['backprop_steps']=8;t['diagnostics']=False
        assert t['total_steps']==DANS_STEPS
    elif arm=='CTfullS':
        run=base('research/runs/ctm_transformer/CTfull_lr0.002');t=run['train']
        run['ctm_transformer']=sorted(set(run['ctm_transformer'])|{'attention_sink'})
    else:  # compute-optimal
        src={'DansCO':BASE['Dans'],'CTnlmCO':OLD2[('CTnlm',2e-3,1234)],'CTsqSCO':'research/runs/revision/CTsqS_lr0.002_s3','T8CO':BASE['T8']}[arm]
        run=base(src);t=run['train'];t['total_steps']=CO_STEPS;run['tokens_per_parameter']='about 20 (Dans, 47.2M non-embedding)'
    d=run_dir(arm,lr,seed);run.update(name=d.name,run_directory=str(d),seed=seed);t['lr']=lr;t['snapshot_interval']=10**12
    return run


def worker(gpu):
    RUNS.mkdir(parents=True,exist_ok=True)
    if gpu==0:
        while len(list(Path('research/results/recall_memory').glob('control3_*.json')))<RECALL_DONE:time.sleep(600)
        print('recall phase 9 complete; GPU 0 joins',time.ctime(),flush=True)
    while True:
        with open(RUNS/'.queue.lock','w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);todo=plan();ready=[j for j in todo if not (run_dir(*j[1:])/'claimed').exists()]
            if not ready:
                if not todo:return print('queue empty',time.ctime(),flush=True)
                job=None
            else:job=ready[0];d=run_dir(*job[1:]);d.mkdir(parents=True,exist_ok=True);(d/'claimed').write_text(f'gpu {gpu} {time.ctime()}\n')
        if job is None:time.sleep(300);continue
        arm=job[1]
        while True:
            free=int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','-i',str(gpu)],capture_output=True,text=True).stdout.strip() or 0)/1024
            if free>=NEED_GIB[arm]:break
            time.sleep(120)
        (d/'config.json').write_text(json.dumps(config(*job[1:]),indent=2)+'\n');print('run',d.name,'gpu',gpu,time.ctime(),flush=True)
        env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','OMP_NUM_THREADS':'8',
             'TORCHINDUCTOR_CACHE_DIR':str(Path.home()/f'.cache/torchinductor_review3_gpu{gpu}')}
        with open(d/'train.log','a') as f:
            code=subprocess.run([sys.executable,'-u','-m','scripts.pretrain','--config',str(d/'config.json')],stdout=f,stderr=subprocess.STDOUT,env=env).returncode
        print('run',d.name,'exit',code,loss(d),time.ctime(),flush=True)
        if code!=0:(d/'failed').write_text(f'exit {code}\n');return


def summarize():
    from scipy import stats
    import scripts.lm_revision as LR
    import scripts.lm_review2 as R2
    mean=lambda v:sum(v)/len(v)
    dans5={s:LR.loss(LR.directory('Dans',2e-3,s)) for s in (1234,2,3,4,5)}
    def welch(a,b,level=0.90):
        d=mean(a)-mean(b);va,vb=stats.tvar(a)/len(a),stats.tvar(b)/len(b);se=(va+vb)**0.5
        df=(va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1));h=se*stats.t.ppf(0.5+level/2,df);return d,d-h,d+h,se,df
    def verdict(a,b):
        """lm_revision's rule for arm a against reference b (margin 0.02): (word, d, lo90, hi90, p_worse)."""
        d,lo,hi,se,df=welch(a,b);p_worse=stats.t.sf(d/se,df);p_beat=stats.t.cdf((d+0.02)/se,df);p_lost=stats.t.sf((d-0.02)/se,df)
        w='beats' if p_beat<0.05 else 'is beaten by' if p_lost<0.05 else 'equivalent to' if -0.02<lo and hi<0.02 else 'inconclusive against'
        return w,d,lo,hi,p_worse
    def paired(a,b):
        dd=[x-y for x,y in zip(a,b)];m=mean(dd);se=stats.tstd(dd)/len(dd)**0.5 if len(dd)>1 else float('nan');return m,dd,se
    L=['# Third-review language-model runs','','Protocol and rules: `scripts/lm_review3.py`. Held-out loss, 1,024 windows, 16 ticks (Transformers one pass).','']
    for arm in ('T8e','CTsqLF8','CTfullS'):
        rates=[lr for lr in LADDER if run_dir(arm,lr,1234).exists()]
        L+=[f'## {arm}','','| lr | '+' | '.join(f'{r:g}' for r in rates)+' | Selected |','|---|'+'---:|'*len(rates)+'---|']
        sel,_=choose(arm);L.append('| seed 1234 | '+' | '.join(f'{v:.4f}' if (v:=loss(run_dir(arm,r,1234))) is not None else '-' for r in rates)+f" | {sel if sel else 'pending'} |")
        if not sel:L.append('');continue
        vals={s:loss(run_dir(arm,sel,s)) for s in SEEDS[arm]};L.append('- Seeds: '+', '.join(f'{v:.4f}' if v is not None else '-' for v in vals.values()))
        if None in vals.values():L.append('');continue
        v=list(vals.values());dd=[dans5[s] for s in SEEDS[arm]]
        if arm=='T8e':
            w,d,lo,hi,_=verdict(v,list(dans5.values()));m,diffs,_=paired(v,dd)
            L.append(f'- **T8e {w} Dans** (T8e {mean(v):.4f} vs Dans {mean(dans5.values()):.4f}; difference {d:+.4f}, 90% CI {lo:+.4f} to {hi:+.4f}); paired on seeds 1234, 2, 3: {m:+.4f} ({", ".join(f"{x:+.4f}" for x in diffs)})')
            t8x=[loss(Path(f'research/runs/revision/T8x_lr0.002_s{s}')) for s in (1234,2,3)]
            t67=[loss(R2.directory('T67',1.4e-3,s)) for s in (1234,2,3,4,5)]
            if None not in t8x:L.append(f'- Reported: T8e minus T8x {mean(v)-mean(t8x):+.4f} (repeated against fresh data, same compute)')
            if None not in t67:L.append(f'- Reported: T8e minus T67 {mean(v)-mean(t67):+.4f}')
        elif arm=='CTsqLF8':
            d,lo,hi,_,_=welch(v,list(dans5.values()));L.append(f'- Reported: CTsqLF8 minus Dans {d:+.4f} (90% CI {lo:+.4f} to {hi:+.4f}); certainty rule: scripts/lm_real_exit.py --summarize')
        else:
            w,d,lo,hi,pw=verdict(v,list(dans5.values()));m,diffs,_=paired(v,list(dans5.values()))
            L.append(f'- **CTfullS {w} Dans** (mean {mean(v):.4f} vs {mean(dans5.values()):.4f}; difference {d:+.4f}, 90% CI {lo:+.4f} to {hi:+.4f}; one-sided p worse {pw:.3f})')
            L.append(f'- Reported: paired {m:+.4f} ({", ".join(f"{x:+.4f}" for x in diffs)}); inside a 0.005 margin: {"yes" if -0.005<lo and hi<0.005 else "no"}')
            c=[loss(R2.directory('CTnlm',2e-3,s)) for s in (1234,2,3,4,5)];L.append(f'- Reported: CTfullS minus CTnlm {mean(v)-mean(c):+.4f}')
        L.append('')
    co={a:[loss(run_dir(a,2e-3,s)) for s in CO_SEEDS] for a in CO_ARMS}
    L+=['## Compute-optimal length (944M tokens, 3,601 updates)','','| Arm | Seeds (1234, 2, 3) | Mean |','|---|---|---:|']
    for a,v in co.items():L.append(f"| {a} | {', '.join(f'{x:.4f}' if x is not None else '-' for x in v)} | {mean(v):.4f} |" if None not in v else f"| {a} | {', '.join(f'{x:.4f}' if x is not None else '-' for x in v)} | - |")
    if all(None not in v for v in co.values()):
        ps=[];rows=[]
        for a in ('CTnlmCO','CTsqSCO'):
            w,d,lo,hi,pw=verdict(co[a],co['DansCO']);ps.append(pw);rows.append((a,w,d,lo,hi))
        order=sorted(range(2),key=lambda i:ps[i]);adj=[0,0];run=0
        for j,i in enumerate(order):run=max(run,min(1,(2-j)*ps[i]));adj[i]=run
        L+=['','## Rule outcomes (944M tokens)','']
        for (a,w,d,lo,hi),pa in zip(rows,adj):
            m,diffs,_=paired(co[a],co['DansCO'])
            if w=='inconclusive against' and pa<0.05:w='worse than'
            L.append(f'- **{a} {w} DansCO** (difference {d:+.4f}, 90% CI {lo:+.4f} to {hi:+.4f}; Holm p worse {pa:.3f}); paired {m:+.4f}; inside 0.005: {"yes" if -0.005<lo and hi<0.005 else "no"}')
        d,lo,hi,se,df=welch(co['DansCO'],co['T8CO']);p=stats.t.cdf((d+0.02)/se,df)
        L.append(f"- **Dans {'beats' if p<0.05 else 'does not beat'} T8 at 944M** (Dans minus T8 {d:+.4f}, 90% CI {lo:+.4f} to {hi:+.4f})")
        at400={'DansCO':[dans5[s] for s in CO_SEEDS],'CTnlmCO':[loss(R2.directory('CTnlm',2e-3,s)) for s in CO_SEEDS],
               'CTsqSCO':[LR.loss(LR.directory('CTsqS',2e-3,s)) for s in CO_SEEDS],'T8CO':[LR.loss(LR.directory('T8',2e-3,s)) for s in CO_SEEDS]}
        for a in ('CTnlmCO','CTsqSCO','T8CO'):
            L.append(f"- Reported: {a.removesuffix('CO')} minus Dans, 400M {mean(at400[a])-mean(at400['DansCO']):+.4f} against 944M {mean(co[a])-mean(co['DansCO']):+.4f} (seeds 1234, 2, 3)")
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'LM_REVIEW3.md').write_text('\n'.join(L)+'\n');print('\n'.join(L))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gpu',type=int,default=1)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--queue',action='store_true');g.add_argument('--plan',action='store_true');g.add_argument('--summarize',action='store_true')
    a=p.parse_args()
    if a.plan:
        for j in plan():print(*j)
        return
    if a.summarize:return summarize()
    worker(a.gpu)


if __name__=='__main__':main()
