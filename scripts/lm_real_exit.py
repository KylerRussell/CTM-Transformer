"""Early exit with real state freezing (2026-12-04, second external review, concern 6).

The draft's adaptive-compute results (scripts/exit_calibration.py) were simulated: every tick ran for every position,
and an exit tick only chose which readout scored a token, so later positions attended to an exited position's later
ticks, compute the exit had not paid for. Here an exit is real. One tick-synchronous pass runs to T_MAX ticks; after
each tick, every position still thinking is tested, and one that meets the exit criterion is frozen (its tick budget is
set to the current tick, so its state, and with it every key and value later positions read from it, stops changing).
A position's prediction is the readout of the final, fully frozen states. Every position's computation depends only on
earlier and equal positions, so this is causal, and each position's compute is its exit tick (positions that never exit
run T_MAX ticks).

Criteria (as in exit_calibration): certainty, 1 - H(p_t) / log V >= tau; convergence, KL(p_t || p_{t-1}) < eps,
from tick 2. Sweeps: tau in 0.30, 0.40, ..., 0.90; eps in 10^-3.5, 10^-3, ..., 10^-0.5. T_MAX 32. Data: the 1,024
held-out windows of scripts/lm_unified_eval.py. Models: Dans, CTsq, CTsqS on five seeds (scripts/lm_selective.py's
runs), and the CTM-loss runs of scripts/lm_review2.py if they exist.

Rules, fixed before any model is scored (Welch tests on per-seed values; Holm over CTsq and CTsqS):
- Primary, ticks-to-loss: the smallest mean exit tick at which a criterion's real-exit loss is within 0.01 of the
  model's own fixed 16-tick loss (linear interpolation along the sweep; the better criterion per seed). A CTM arm uses
  ticks more efficiently than Dans if it needs at least 0.5 fewer mean ticks with one-sided p < 0.05.
- Certainty as a stopping signal (the CTM's claim): usable for a model if real certainty exit at a mean of 4 ticks is
  within 0.02 nats of its fixed 4-tick loss (the rule applied before to CTsqL and CTsqLD), in the seed mean.
- Reported: the real and simulated curves; ticks-to-loss for fixed ticks; each arm's real-exit loss at a mean of 3
  and 4 ticks.

Usage: python -m scripts.lm_real_exit --gpu N --runs RUN_DIR... | --summarize
"""
import argparse,json,math
from pathlib import Path

OUT=Path('research/results/lm_real_exit');T_MAX=32;WINDOWS=1024;OFFSET=40000;MICRO=4
TAUS=[0.3,0.4,0.5,0.6,0.7,0.8,0.9];EPSILONS=[10**(-3.5+0.5*i) for i in range(7)]


class Exit(list):
    """Stands in for the per-tick readout list: tests each still-thinking position after every tick and freezes the
    ones that meet the criterion by writing their budget in place (read by the next tick's update)."""
    def __init__(self,budgets,kind,threshold):
        super().__init__();self.budgets,self.kind,self.threshold,self.tick,self.prev=budgets,kind,threshold,0,None;self.last=None
    def append(self,logits):
        import torch
        self.tick+=1;logp=logits.float().log_softmax(-1);thinking=self.budgets>=self.tick  # active through this tick
        if self.kind=='certainty':stop=1+(logp.exp()*logp).sum(-1)/math.log(logp.shape[-1])>=self.threshold
        else:stop=(logp.exp()*(logp-self.prev)).sum(-1)<self.threshold if self.prev is not None else torch.zeros_like(thinking)
        self.budgets[thinking&stop]=self.tick;self.prev=logp;self.last=logits


def evaluate(run_dir,device):
    import torch
    import torch.nn.functional as F
    from ctm_transformer.pretrain import TokenWindows
    from scripts.lm_unified_eval import load
    out=OUT/f'{run_dir.name}.json'
    if out.exists():return
    model,run,data=load(run_dir,device);t=run['train']
    valid=TokenWindows([Path(run['data']).parent/s for s in data['validation']],t['seq_len'],0)
    settings=[('certainty',tau) for tau in TAUS]+[('convergence',eps) for eps in EPSILONS]
    sums={f'{k}:{v:g}':[0.0,0.0] for k,v in settings};tokens=0
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(OFFSET,OFFSET+WINDOWS,MICRO):
            x,y=valid.batch(list(range(i,i+MICRO)));x,y=x.to(device),y.to(device);tokens+=y.numel();emb=model.token_embedding(x)
            for kind,v in settings:
                budgets=torch.full(x.shape,T_MAX,dtype=torch.long,device=device);ex=Exit(budgets,kind,v)
                model._recur(emb,T_MAX,ex,budgets)
                s=sums[f'{kind}:{v:g}'];s[0]+=float(F.cross_entropy(ex.last.float().reshape(-1,ex.last.shape[-1]),y.reshape(-1),reduction='sum'));s[1]+=float(budgets.sum())
    r={'run':run_dir.name,'tokens':tokens,'t_max':T_MAX,'exits':{k:{'mean_ticks':b/tokens,'loss':l/tokens} for k,(l,b) in sums.items()}}
    OUT.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(r,indent=1)+'\n')
    print(run_dir.name,{k:(round(v['mean_ticks'],2),round(v['loss'],4)) for k,v in r['exits'].items()},flush=True)


def summarize():
    from scipy import stats
    from scripts.exit_calibration import ticks_to,envelope_at
    from scripts.lm_selective import arm
    U=Path('research/results/lm_unified');per={}
    for f in sorted(OUT.glob('*.json')):
        r=json.loads(f.read_text());u=json.loads((U/f"{r['run']}.json").read_text())['loss'];fixed16,fixed4=u['16'],u['4']
        cert=[(v['mean_ticks'],v['loss']) for k,v in r['exits'].items() if k.startswith('certainty')]
        conv=[(v['mean_ticks'],v['loss']) for k,v in r['exits'].items() if k.startswith('convergence')]
        m={'ticks_to_loss':min(ticks_to(cert,fixed16+0.01),ticks_to(conv,fixed16+0.01)),'certainty_at_4':envelope_at(cert,4)-fixed4,
           'loss_at_3':min(envelope_at(cert,3),envelope_at(conv,3)),'loss_at_4':min(envelope_at(cert,4),envelope_at(conv,4)),
           'ticks_fixed':next((int(k) for k in sorted(u,key=int) if u[k]<=fixed16+0.01),math.inf)}
        per.setdefault(arm(r['run']),[]).append(m)
    mean=lambda v:sum(v)/len(v)
    L=['# Early exit with real freezing','','Protocol and rules: `scripts/lm_real_exit.py`. 1,024 windows; T_MAX 32.','',
       '| Arm | Seeds | Ticks to within 0.01 of 16-tick loss (exit) | Same, fixed ticks | Certainty exit at 4 ticks minus fixed 4-tick loss |','|---|---:|---:|---:|---:|']
    for a,v in per.items():L.append(f"| {a} | {len(v)} | {mean([m['ticks_to_loss'] for m in v]):.2f} | {mean([m['ticks_fixed'] for m in v]):.1f} | {mean([m['certainty_at_4'] for m in v]):+.3f} |")
    if 'Dans' in per:
        tests=[a for a in ('CTsq','CTsqS') if a in per];ps=[]
        for a in tests:
            x=[m['ticks_to_loss'] for m in per[a]];y=[m['ticks_to_loss'] for m in per['Dans']]
            ps.append(stats.ttest_ind([v+0.5 for v in x],y,equal_var=False,alternative='less').pvalue)
        order=sorted(range(len(ps)),key=lambda i:ps[i]);adj=[0]*len(ps);run=0
        for j,i in enumerate(order):run=max(run,min(1,(len(ps)-j)*ps[i]));adj[i]=run
        L+=['','## Rule outcomes','']
        for a,p in zip(tests,adj):L.append(f"- **{a}:** {'more efficient than Dans' if p<0.05 else 'not more efficient than Dans'} (Holm p {p:.3f})")
        for a,v in per.items():
            d=mean([m['certainty_at_4'] for m in v]);L.append(f"- Certainty as a stopping signal, {a}: {'usable' if d<=0.02 else 'not usable'} ({d:+.3f} nats at a mean of 4 ticks)")
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'LM_REAL_EXIT.md').write_text('\n'.join(L)+'\n');print('\n'.join(L))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gpu',type=int,default=0);p.add_argument('--runs',nargs='*')
    p.add_argument('--summarize',action='store_true');a=p.parse_args()
    if a.summarize:return summarize()
    import torch
    for r in a.runs:evaluate(Path(r),torch.device(f'cuda:{a.gpu}'))


if __name__=='__main__':main()
