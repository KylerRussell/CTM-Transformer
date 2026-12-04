"""Language-model runs for the second external review (2026-12-04): CTnlm as a first-class arm, the CTM loss with
truncated backpropagation, and a Transformer matched to Dans's training FLOPs on the same 400M tokens.

Everything is at d704 and 400M tokens with the recipe, data and evaluation of scripts/lm_revision.py (held-out loss on
the 1,024 final-evaluation windows, at 16 ticks; Transformers one pass). Comparisons use Dans's five lm_revision seeds
(lr 2e-3; 1234 and 2-5), whose results were known when these rules were written.

Study N, neuron-level models (concern 2: "the best CTM variant was never tuned or given five seeds").
- Arm CTnlm (neuron-level models added to the activation, history M = 4), with CTnlm's original training settings
  (micro-batch 8 above 28 ticks; thinking layer uncompiled), so that the two existing runs at lr 2e-3 (seeds 1234 and
  2, from 2026-10-15/16, results known) are reused.
- Phase A, learning rate (seed 1234): 1.4e-3 and 2.8e-3 are added to the existing 2e-3. The selected rate is the one
  with the lowest loss, with no default (unlike lm_revision). If it is the lowest or highest tried, the next half-step
  out (factor sqrt 2) is run and the rule re-applied.
- Phase B: seeds 1234, 2, 3, 4, 5 at the selected rate.
- Rules (lm_revision's, unchanged: Welch tests on per-seed losses, margin 0.02): CTnlm is equivalent to Dans if the 90%
  interval of the difference lies inside (-0.02, +0.02); worse if higher with one-sided p < 0.05; beats Dans if at
  least 0.02 lower with one-sided p < 0.05. One test, so no Holm adjustment.
- Arm CTnlm16 (history M = 16), at CTnlm's selected rate, seeds 1234 and 2, reported against Dans and CTnlm. If its
  two-seed mean is at least 0.005 below CTnlm's on the same seeds, it is extended to seeds 3-5 and tested against Dans
  under the same rules. (Amended before any run, 2026-12-04: three seeds became two. Its memory test at 48 ticks needs
  micro-batches of 8 at every depth, peak 18.65 GiB, which makes a run about 78 GPU-hours.)
- Reported: the cost of removing the neuron-level models at evaluation, for every CTnlm and CTnlm16 run.

Study L, the CTM loss with truncated backpropagation (concern 2: "standard recurrent stabilizers were never tried").
- Pilots (seed 1234, lr 2e-3, 200 updates of the full 1,526-update schedule, per-step diagnostics), each CTsq trained
  with the CTM loss and backpropagation through the last k ticks only (Huginn uses k = 8):
  CTsqLT8 (the CTM loss, k = 8), CTsqLT4 (k = 4), CTsqLFT8 (the mean of the CTM loss and the final-tick loss, k = 8).
- Pilot rule (scripts/ctm_transformer_study.py's, unchanged): a pilot passes if its mean training loss over updates
  191-200 is within 0.1 of CTsq's over the same updates (same seed, so the same tick counts), and no gradient norm
  after update 100 exceeds 10.
- If any pilot passes, the passing pilot with the lowest mean training loss over updates 191-200 runs at 400M tokens
  on seeds 1234 and 2. If none passes, truncation does not stabilize the CTM loss as merged here, and that is reported.
- Rules for the full runs (two seeds; the CTM loss's own claims):
  - certainty is a usable stopping signal if threshold exit at a mean of 4 ticks is within 0.02 nats of the model's
    fixed 4-tick loss (scripts/adaptive_compute.py; the rule applied to CTsqL and CTsqLD before);
  - reported: held-out loss at 16 ticks against CTsq and Dans (no test, two seeds); the selective-prediction AUROC of
    certainty and of the maximum probability (scripts/lm_selective.py's measure).

Study F, a Transformer matched to Dans's training FLOPs on the same data (concern 3).
- Arm T67: a 67-layer Transformer at d704 (Dans applies 2 + 4 x 15.8 + 2 = 67.2 layers per token at its mean training
  depth), trained on the same 400M tokens with the same schedule; T20's other settings (init_std 0.023837).
- Phase A (seed 1234): lr 1e-3, 1.4e-3 and 2e-3; the lowest loss is selected, with edge extension along the sqrt-2
  ladder (5e-4 to 4e-3).
- Phase B: seeds 1234, 2, 3, 4, 5 at the selected rate.
- Rules (Welch tests on per-seed losses): Dans beats T67 if at least 0.02 lower with one-sided p < 0.05; T67 beats
  Dans if at least 0.02 lower with one-sided p < 0.05; otherwise they are equivalent if the 90% interval of the
  difference lies inside (-0.02, +0.02), and inconclusive if not.
- Reported: T67 against T20 and T8x; parameters (T67 has about 8.4 times Dans's).

Reported for every comparison above, not as a rule: the paired-by-seed difference (seeds fix the data order) and the
comparison on seeds 3-5 alone (runs started after these rules).

Scheduling: one run at a time per GPU, started only when the GPU has the arm's peak memory free (NEED_GIB, measured
at 48 ticks before any run); priority: pilots, phase A, then the rest.

Usage: python -m scripts.lm_review2 --queue --gpu N | --plan | --summarize
"""
import argparse,fcntl,json,math,os,subprocess,sys,time
from pathlib import Path

RUNS=Path('research/runs/review2');OUT=Path('research/results/lm_review2')
SEEDS=(1234,2,3,4,5);LADDER=(5e-4,7e-4,1e-3,1.4e-3,2e-3,2.8e-3,4e-3)
GRID={'CTnlm':(1.4e-3,2e-3,2.8e-3),'T67':(1e-3,1.4e-3,2e-3)}
OLD={('CTnlm',2e-3,1234):'research/runs/ctm_transformer/CTnlm_lr0.002',('CTnlm',2e-3,2):'research/runs/ctm_transformer/CTnlm_lr0.002_s2'}
PILOTS={'CTsqLT8':(['sync_query','ctm_loss'],8),'CTsqLT4':(['sync_query','ctm_loss'],4),'CTsqLFT8':(['sync_query','ctm_loss','final_tick_loss'],8)}
PILOT_STEPS=200
NEED_GIB={'CTnlm':21.5,'CTnlm16':21.0,'T67':14.0,'CTsqL':20.0}  # peak plus 2 GiB (memory tests 2026-12-04: CTnlm 18.98 at 28 ticks, CTnlm16 18.65 at 48, T67 11.3)
FLOOR_GIB=21.0  # and never beside more than ~2 GiB of other work: recall workers grow as their curriculum lengthens
MICRO_16=[[0,8]]  # CTnlm16: micro-batch 8 at every depth (16 up to 24 ticks ran out of memory)
PRIORITY={'pilot':0,'gridA':1,'full':2,'edge':3,'seed':4}


def name(arm,lr,seed):return f'{arm}_lr{lr:g}_s{seed}'


def directory(arm,lr,seed):
    return Path(OLD[(arm,lr,seed)]) if (arm,lr,seed) in OLD else RUNS/name(arm,lr,seed)


def loss(d):
    from scripts.lm_revision import loss as revision_loss
    d=Path(d);return revision_loss(d) if d.exists() else None


def choose(arm,first=None):
    """(selected lr or None, next lr to run or None): the lowest-loss rate on seed 1234, extended along LADDER at an edge."""
    rates=[lr for lr in LADDER if lr in GRID[arm] or directory(arm,lr,1234).exists()]
    tried={lr:loss(directory(arm,lr,1234)) for lr in rates}
    if any(v is None for v in tried.values()):return None,None
    best=min(tried,key=tried.get);k=LADDER.index(best)
    if best==rates[0] and k>0:return None,LADDER[k-1]
    if best==rates[-1] and k<len(LADDER)-1:return None,LADDER[k+1]
    return best,None


def pilot_name(arm):return f'{arm}_lr0.002_s1234_pilot'


def pilot_rows(run):
    f=RUNS/run/'metrics.jsonl'
    return [json.loads(r) for r in f.read_text().splitlines() if r.strip()] if f.exists() else []


def pilot_outcome(arm):
    """None while running; else (passes, mean training loss over updates 191-200, max grad norm after 100)."""
    rows=[r for r in pilot_rows(pilot_name(arm)) if 'loss' in r and 'step' in r]
    if not rows or max(r['step'] for r in rows)<PILOT_STEPS:return None
    ref=[json.loads(r) for r in Path('research/runs/ctm_transformer/CTsq_lr0.002/metrics.jsonl').read_text().splitlines() if r.strip()]
    window=lambda rs:[r['loss'] for r in rs if 'loss' in r and 'step' in r and 191<=r['step']<=200]
    mine,base=window(rows),window(ref);m,b=sum(mine)/len(mine),sum(base)/len(base)
    g=max((r.get('grad_norm',0) for r in rows if r['step']>100),default=0)
    return (m-b<=0.1 and g<=10),m,g


def ctm_loss_arm():
    """The pilot that runs at 400M tokens, or None (pending or none passed)."""
    out={a:pilot_outcome(a) for a in PILOTS}
    if any(v is None for v in out.values()):return None
    ok=[a for a,v in out.items() if v[0]]
    return min(ok,key=lambda a:out[a][1]) if ok else None


def plan():
    """Runs not yet complete, as (priority, arm, lr, seed, pilot)."""
    jobs=[(PRIORITY['pilot'],a,2e-3,1234,True) for a in PILOTS]
    for arm in ('CTnlm','T67'):
        jobs+=[(PRIORITY['gridA'],arm,lr,1234,False) for lr in GRID[arm]]
        lr,nxt=choose(arm)
        if nxt:jobs.append((PRIORITY['edge'],arm,nxt,1234,False))
        if lr:jobs+=[(PRIORITY['seed'],arm,lr,s,False) for s in SEEDS]
    lr,_=choose('CTnlm')
    if lr:
        jobs+=[(PRIORITY['seed'],'CTnlm16',lr,s,False) for s in SEEDS[:2]]
        v=[loss(directory('CTnlm16',lr,s)) for s in SEEDS[:2]];c=[loss(directory('CTnlm',lr,s)) for s in SEEDS[:2]]
        if None not in v and None not in c and sum(v)/2<=sum(c)/2-0.005:jobs+=[(PRIORITY['seed'],'CTnlm16',lr,s,False) for s in SEEDS[2:]]
    a=ctm_loss_arm()
    if a:jobs+=[(PRIORITY['full'],a,2e-3,s,False) for s in (1234,2)]
    done=lambda j:(pilot_outcome(j[1]) is not None) if j[4] else (j[1:4] in OLD or loss(directory(*j[1:4])) is not None)
    return sorted({j for j in jobs if not done(j)})


def run_dir(job):return RUNS/(pilot_name(job[1]) if job[4] else name(*job[1:4]))


def config(arm,lr,seed,pilot=False):
    from scripts.lm_revision import BASE
    if arm in PILOTS:  # the earlier CTM-loss pilots' configuration (scripts/ctm_transformer_study.py), plus truncation
        from scripts.ctm_transformer_study import config as study_config
        mech,k=PILOTS[arm];run=study_config(('CTsqLF' if 'final_tick_loss' in mech else 'CTsqL')+'_lr0.002_pilot');t=run['train']
        t['backprop_steps']=k;t['diagnostics']=True
    elif arm.startswith('CTnlm'):
        run=json.loads(Path(OLD[('CTnlm',2e-3,1234)],'config.json').read_text());t=run['train']
        if arm=='CTnlm16':run['ctm_options']={'nlm_history':16};t['micro_batch_by_depth']=MICRO_16
    else:  # T67
        run=json.loads((Path(BASE['T20'])/'config.json').read_text());t=run['train'];run['model']['n_layers']=67
        run['compute_matched_to']='Dans (training FLOPs per token at its mean training depth, same tokens)'
    d=run_dir((0,arm,lr,seed,pilot));run.update(name=d.name,run_directory=str(d),seed=seed);t['lr']=lr
    t['snapshot_interval']=t.get('snapshot_interval',400) if arm!='T67' else 10**12
    return run


def worker(gpu):
    RUNS.mkdir(parents=True,exist_ok=True)
    while True:
        with open(RUNS/'.queue.lock','w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);todo=plan();ready=[j for j in todo if not (run_dir(j)/'claimed').exists()]
            if not ready:
                if not todo:return print('queue empty',time.ctime(),flush=True)
                job=None
            else:job=ready[0];d=run_dir(job);d.mkdir(parents=True,exist_ok=True);(d/'claimed').write_text(f'gpu {gpu} {time.ctime()}\n')
        if job is None:time.sleep(300);continue  # later runs depend on runs still training
        arm=job[1];need=max(FLOOR_GIB,NEED_GIB['CTsqL' if arm in PILOTS else arm])
        while True:
            free=int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','-i',str(gpu)],capture_output=True,text=True).stdout.strip() or 0)/1024
            if free>=need:break
            time.sleep(120)
        (d/'config.json').write_text(json.dumps(config(*job[1:]),indent=2)+'\n');print('run',d.name,'gpu',gpu,time.ctime(),flush=True)
        env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','OMP_NUM_THREADS':'8',
             'TORCHINDUCTOR_CACHE_DIR':str(Path.home()/f'.cache/torchinductor_review2_gpu{gpu}')}
        extra=['--max-steps',str(PILOT_STEPS)] if job[4] else []
        with open(d/'train.log','a') as f:
            code=subprocess.run([sys.executable,'-u','-m','scripts.pretrain','--config',str(d/'config.json'),*extra],stdout=f,stderr=subprocess.STDOUT,env=env).returncode
        print('run',d.name,'exit',code,pilot_outcome(arm) if job[4] else loss(d),time.ctime(),flush=True)
        if code!=0:(d/'failed').write_text(f'exit {code}\n');return


def summarize():
    """The rules in the docstring. Dans: lm_revision's five seeds at 2e-3."""
    from scipy import stats
    import scripts.lm_revision as LR
    mean=lambda v:sum(v)/len(v)
    dans=[LR.loss(LR.directory('Dans',2e-3,s)) for s in SEEDS]
    def welch(a,b,level=0.90):
        d=mean(a)-mean(b);va,vb=stats.tvar(a)/len(a),stats.tvar(b)/len(b);se=(va+vb)**0.5
        df=(va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1));h=se*stats.t.ppf(0.5+level/2,df);return d,d-h,d+h,se,df
    def paired(a,b,idx):
        d=[a[i]-b[i] for i in idx];m=mean(d);se=stats.tstd(d)/len(d)**0.5;return m,stats.t.sf(m/se,len(d)-1) if se>0 else float('nan')
    L=['# Second-review language-model runs','','Protocol and rules: `scripts/lm_review2.py`. Held-out loss, 1,024 windows, 16 ticks (Transformers one pass).','']
    L+=['## CTM loss with truncated backpropagation: pilots','','| Pilot | Train loss, updates 191-200 | Max gradient norm after 100 | Passes |','|---|---:|---:|---|']
    for a in PILOTS:
        o=pilot_outcome(a);L.append(f'| {a} | '+(f'{o[1]:.3f} | {o[2]:.2f} | {"yes" if o[0] else "no"} |' if o else 'running | | |'))
    full=ctm_loss_arm()
    if full:
        v=[loss(directory(full,2e-3,s)) for s in (1234,2)]
        L.append(f"- Selected for 400M tokens: {full}; held-out loss {', '.join(f'{x:.4f}' if x else 'running' for x in v)}")
    elif all(pilot_outcome(a) for a in PILOTS):L.append('- No pilot passes: truncation does not stabilize the CTM loss as merged here.')
    for arm,label in (('CTnlm','neuron-level models'),('T67','67-layer Transformer, Dans\'s training FLOPs')):
        rates=[lr for lr in LADDER if lr in GRID[arm] or directory(arm,lr,1234).exists()];sel,_=choose(arm)
        L+=['',f'## {arm} ({label})','','| lr | '+' | '.join(f'{lr:g}' for lr in rates)+' | Selected |','|---|'+'---:|'*len(rates)+'---|']
        L.append('| seed 1234 | '+' | '.join(f'{v:.4f}' if (v:=loss(directory(arm,lr,1234))) else '-' for lr in rates)+f" | {f'{sel:g}' if sel else 'pending'} |")
        if not sel:continue
        v=[loss(directory(arm,sel,s)) for s in SEEDS]
        L.append(f"- Seeds: {', '.join(f'{x:.4f}' if x else '-' for x in v)}")
        if None in v:continue
        d,lo,hi,se,df=welch(v,dans);lo95,hi95=welch(v,dans,0.95)[1:3]
        worse=stats.t.sf(d/se,df);beats=stats.t.cdf((d+0.02)/se,df);other=stats.t.sf((d-0.02)/se,df)
        if arm=='CTnlm':
            verdict='beats Dans' if beats<0.05 else 'worse than Dans' if worse<0.05 else 'equivalent to Dans' if -0.02<lo and hi<0.02 else 'inconclusive at this power'
        else:
            verdict='Dans beats T67' if other<0.05 else 'T67 beats Dans' if beats<0.05 else 'equivalent' if -0.02<lo and hi<0.02 else 'inconclusive'
        pm,pp=paired(v,dans,range(5));fm,fpv=paired(v,dans,range(2,5))
        L+=[f'- **{arm} against Dans:** {verdict} (mean {mean(v):.4f} vs {mean(dans):.4f}; difference {d:+.4f}, 90% CI {lo:+.4f} to {hi:+.4f}, 95% CI {lo95:+.4f} to {hi95:+.4f})',
            f'- Reported: paired difference {pm:+.4f} (one-sided p higher {pp:.3f}); seeds 3-5 alone {fm:+.4f} (p {fpv:.3f})']
        if arm=='CTnlm':
            v16=[loss(directory('CTnlm16',sel,s)) for s in SEEDS[:2]]
            L.append(f"- Reported, CTnlm16: {', '.join(f'{x:.4f}' if x else 'running' for x in v16)} (CTnlm on the same seeds: {v[0]:.4f}, {v[1]:.4f})")
        else:
            t20=[LR.loss(LR.directory('T20',2e-3,s)) for s in SEEDS];d2=welch(v,t20,0.95);L.append(f'- Reported, T67 minus T20: {d2[0]:+.4f} (95% CI {d2[1]:+.4f} to {d2[2]:+.4f})')
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'LM_REVIEW2.md').write_text('\n'.join(L)+'\n');print('\n'.join(L))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gpu',type=int,default=0)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--queue',action='store_true');g.add_argument('--plan',action='store_true');g.add_argument('--summarize',action='store_true')
    a=p.parse_args()
    if a.plan:print('\n'.join(f'{j[0]} {run_dir(j).name}' for j in plan()))
    elif a.queue:worker(a.gpu)
    else:summarize()


if __name__=='__main__':main()
