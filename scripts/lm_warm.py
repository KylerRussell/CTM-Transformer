"""Warm-started CTM Transformer: does zero initialization keep optimization in Dans's basin? (2026-11-30, after external
review, concern 2b.)

Every CTM addition is zero-initialized, so the untrained CTM Transformer is Dans and its training starts in Dans's basin.
The review asks whether that start, rather than the mechanisms, is why no variant improves on Dans; the neuron-level
models were unused at step 500 and came into use late. Here the additions are instead initialized as ordinary
parameters (ctm_transformer `warm_start`: projections and sink keys normal(0, init_std), sink gates 0.5, neuron-level
models' scale 1); every other parameter, the data order and the tick sequence are those of the zero-initialized run of
the same seed.

Arms (400M tokens, the existing recipe and data, lr 2e-3):
- CTsqSW: CTsqS (the CTM Transformer's best) warm-started; seeds 1234, 2, 3.
- CTnlmW: CTnlm (neuron-level models) warm-started; seeds 1234, 2.
Loss: the training runs' final evaluation, the 1,024 held-out windows of scripts/lm_unified_eval.py at 16 ticks.

Correction (2026-12-01, before any CTnlmW run completed): the first CTnlmW config also dropped CTnlm's depth-dependent
micro-batch and switched its compilation path, so CTnlmW_lr0.002_s2 ran out of memory at update 3. CTnlmW now keeps
CTnlm's training settings exactly; only the initialization differs. The run was restarted from update 0. Rules unchanged.

Rules, fixed before any run (one-sided Welch tests on per-seed losses):
- W1, primary: warm start helps CTsqS if CTsqSW's mean is lower than CTsqS's five-seed mean (scripts/lm_revision.py)
  with p < 0.05; it hurts if higher with p < 0.05; otherwise no difference is shown (difference and 95% interval
  reported).
- If W1 helps: stage 2 runs CTsqSW at lr 1.4e-3 and 2.8e-3 (seed 1234, lm_revision's selection rule) and seeds 4 and
  5 at the selected rate, and lm_revision's comparison rules are applied to CTsqSW against Dans. CTsqSW then replaces
  CTsqS as the CTM Transformer's best wherever it is the lower of the two.
- Reported: CTsqSW against Dans; CTnlmW against CTnlm (two seeds each, no test); for each final model, the loss cost of
  removing each mechanism at evaluation (CTsqSW and CTsqS seeds 1234 and 2: the synchronization query, the sink;
  CTnlmW and CTnlm: the neuron-level models), on the same 1,024 windows at 16 ticks, to show whether the warm-started
  models rely on the mechanisms more than the zero-initialized ones.

Usage: python -m scripts.lm_warm --queue --gpu N | --ablate --gpu N | --summarize
"""
import argparse,fcntl,json,subprocess,sys,time,os
from pathlib import Path

RUNS=Path('research/runs/warm');OUT=Path('research/results/lm_warm');NEED_GIB=21
BASE={'CTsqSW':'research/runs/ctm_transformer/CTsqS_lr0.002','CTnlmW':'research/runs/ctm_transformer/CTnlm_lr0.002'}
SEEDS={'CTsqSW':(1234,2,3),'CTnlmW':(1234,2)};STAGE2_LRS=(1.4e-3,2.8e-3);STAGE2_SEEDS=(4,5)
ZERO={'CTsqS':['research/runs/ctm_transformer/CTsqS_lr0.002','research/runs/ctm_transformer/CTsqS_lr0.002_s2'],
      'CTnlm':['research/runs/ctm_transformer/CTnlm_lr0.002','research/runs/ctm_transformer/CTnlm_lr0.002_s2']}
ABLATE={'CTsqSW':('sync_query','attention_sink'),'CTsqS':('sync_query','attention_sink'),'CTnlmW':('neuron_models',),'CTnlm':('neuron_models',)}


def name(arm,lr,seed):return f'{arm}_lr{lr:g}_s{seed}'


def final_loss(d):
    """scripts/lm_revision.loss: the final held-out loss (1,024 windows, 16 ticks), or None if incomplete."""
    from scripts.lm_revision import loss
    return loss(Path(d))


def plan():
    jobs=[(a,2e-3,s) for a in ('CTsqSW','CTnlmW') for s in SEEDS[a]]
    jobs.sort(key=lambda j:(j[0]!='CTsqSW',SEEDS[j[0]].index(j[2])))  # CTsqSW (rule W1) before CTnlmW (reported)
    if (OUT/'STAGE2.json').exists():
        st=json.loads((OUT/'STAGE2.json').read_text())
        jobs+=[('CTsqSW',lr,1234) for lr in STAGE2_LRS]+([('CTsqSW',st['lr'],s) for s in STAGE2_SEEDS] if st.get('lr') else [])
    return jobs


def config(arm,lr,seed):
    run=json.loads((Path(BASE[arm])/'config.json').read_text());t=run['train'];d=RUNS/name(arm,lr,seed)
    run.update(name=name(arm,lr,seed),run_directory=str(d),seed=seed,ctm_options={'warm_start':True});t['lr']=lr
    if arm=='CTsqSW':t['compile_ctm']=True;t.pop('micro_batch_by_depth',None)  # as CTsqS's seeds 3-5 (scripts/lm_revision.py)
    t['snapshot_interval']=400  # CTnlmW keeps CTnlm's training settings (compile, micro_batch_by_depth): only the initialization differs
    return run


def worker(gpu):
    RUNS.mkdir(parents=True,exist_ok=True)
    while True:
        with open(RUNS/'.queue.lock','w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);ready=[r for r in plan() if not (RUNS/name(*r)/'claimed').exists()]
            if not ready:return print('queue empty',time.ctime(),flush=True)
            r=ready[0];d=RUNS/name(*r);d.mkdir(parents=True,exist_ok=True);(d/'claimed').write_text(f'gpu {gpu} {time.ctime()}\n')
        while True:
            free=int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','-i',str(gpu)],capture_output=True,text=True).stdout.strip() or 0)/1024
            if free>=NEED_GIB:break
            time.sleep(120)
        (d/'config.json').write_text(json.dumps(config(*r),indent=2)+'\n');print('run',name(*r),'gpu',gpu,time.ctime(),flush=True)
        env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','OMP_NUM_THREADS':'8'}
        with open(d/'train.log','a') as f:code=subprocess.run([sys.executable,'-u','-m','scripts.pretrain','--config',str(d/'config.json')],stdout=f,stderr=subprocess.STDOUT,env=env).returncode
        print('run',name(*r),'exit',code,final_loss(d),time.ctime(),flush=True)
        if code:(d/'failed').write_text(f'exit {code}\n');return


def ablate(gpu):
    """The loss with each mechanism removed at evaluation, final weights, 1,024 windows, 16 ticks."""
    import torch
    import torch.nn.functional as F
    from ctm_transformer.pretrain import TokenWindows
    from scripts.lm_unified_eval import load
    device=torch.device('cuda');(OUT/'ablate').mkdir(parents=True,exist_ok=True)
    dirs=[(a,RUNS/name(a,2e-3,s)) for a in ('CTsqSW','CTnlmW') for s in SEEDS[a][:2]]+[(a,Path(d)) for a,ds in ZERO.items() for d in ds]
    for arm,d in dirs:
        out=OUT/'ablate'/f'{d.name}.json'
        if out.exists() or not (d/'complete.json').exists():continue
        model,run,data=load(d,device);t=run['train'];valid=TokenWindows([Path(run['data']).parent/s for s in data['validation']],t['seq_len'],0);res={'arm':arm,'run':d.name}
        for off in (None,*ABLATE[arm]):
            if off:model.mechanisms[off]=False
            total=n=0.0
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                for i in range(40000,41024,4):
                    x,y=valid.batch(list(range(i,i+4)));logits=model(x.to(device),max_thought_steps=16)['logits']
                    total+=float(F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),y.to(device).reshape(-1),reduction='sum'));n+=y.numel()
            res[off or 'intact']=total/n
            if off:model.mechanisms[off]=True
        out.write_text(json.dumps(res,indent=1)+'\n');print(d.name,{k:round(v,4) for k,v in res.items() if isinstance(v,float)},flush=True)


def summarize():
    from scipy import stats
    import scripts.lm_revision as R
    mean=lambda v:sum(v)/len(v)
    zero=[final_loss(R.directory('CTsqS',2e-3,s)) for s in R.SEEDS];dans=[final_loss(R.directory('Dans',2e-3,s)) for s in R.SEEDS]
    warm=[x for x in (final_loss(RUNS/name('CTsqSW',2e-3,s)) for s in SEEDS['CTsqSW']) if x is not None]
    L=['# Warm-started CTM Transformer','','Protocol and rules: `scripts/lm_warm.py`. Held-out loss, 1,024 windows, 16 ticks.','',
       '| Arm | Seeds | Per seed | Mean |','|---|---:|---|---:|',f'| CTsqS (zero init) | {len(zero)} | '+', '.join(f'{x:.4f}' for x in zero)+f' | {mean(zero):.4f} |']
    if warm:L.append(f'| CTsqSW (warm) | {len(warm)} | '+', '.join(f'{x:.4f}' for x in warm)+f' | {mean(warm):.4f} |')
    L.append(f'| Dans | {len(dans)} | '+', '.join(f'{x:.4f}' for x in dans)+f' | {mean(dans):.4f} |')
    nw=[x for x in (final_loss(RUNS/name('CTnlmW',2e-3,s)) for s in SEEDS['CTnlmW']) if x is not None];nz=[final_loss(d) for d in ZERO['CTnlm']]
    if nw:L.append(f'| CTnlmW (warm) | {len(nw)} | '+', '.join(f'{x:.4f}' for x in nw)+f' | {mean(nw):.4f} |')
    L.append(f'| CTnlm (zero init) | {len(nz)} | '+', '.join(f'{x:.4f}' for x in nz)+f' | {mean(nz):.4f} |')
    if len(warm)==len(SEEDS['CTsqSW']):
        t=stats.ttest_ind(warm,zero,equal_var=False);d=mean(warm)-mean(zero)
        va,vb=stats.tvar(warm)/len(warm),stats.tvar(zero)/len(zero);df=(va+vb)**2/(va**2/(len(warm)-1)+vb**2/(len(zero)-1));h=stats.t.ppf(0.975,df)*(va+vb)**.5
        lower=t.pvalue/2 if t.statistic<0 else 1-t.pvalue/2;higher=1-lower
        v='warm start helps CTsqS' if lower<0.05 else 'warm start hurts CTsqS' if higher<0.05 else 'no difference shown'
        L+=['','## Rule outcomes','',f'- **W1:** {v} (CTsqSW minus CTsqS {d:+.4f}, 95% CI {d-h:+.4f} to {d+h:+.4f}; one-sided p lower {lower:.3f}, higher {higher:.3f})',
            f'- Reported: CTsqSW minus Dans {mean(warm)-mean(dans):+.4f}'+(f'; CTnlmW minus CTnlm {mean(nw)-mean(nz):+.4f} (two seeds, no test)' if len(nw)==2 else '')]
        if v=='warm start helps CTsqS' and not (OUT/'STAGE2.json').exists():(OUT/'STAGE2.json').write_text(json.dumps({'lr':None})+'\n');L.append('- Stage 2 queued (learning-rate neighbours, then seeds 4 and 5).')
    ab=[json.loads(p.read_text()) for p in sorted((OUT/'ablate').glob('*.json'))] if (OUT/'ablate').exists() else []
    if ab:
        L+=['','## Cost of removing a mechanism at evaluation (nats)','','| Run | Arm | Intact | Mechanism removed: cost |','|---|---|---:|---|']
        for r in ab:L.append(f"| {r['run']} | {r['arm']} | {r['intact']:.4f} | "+', '.join(f"{m} {r[m]-r['intact']:+.4f}" for m in ABLATE[r['arm']])+' |')
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'LM_WARM.md').write_text('\n'.join(L)+'\n');print('\n'.join(L))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gpu',type=int,default=0)
    g=p.add_mutually_exclusive_group(required=True);[g.add_argument(f'--{k}',action='store_true') for k in ('queue','ablate','summarize')];a=p.parse_args()
    if a.summarize:summarize();return
    if a.queue:worker(a.gpu);return
    os.environ.setdefault('CUDA_VISIBLE_DEVICES',str(a.gpu));ablate(a.gpu)


if __name__=='__main__':main()
