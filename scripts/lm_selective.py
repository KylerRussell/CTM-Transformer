"""Selective prediction on the language-model evaluation set (2026-11-29, after external review, concern 8).

The draft's calibration result (token-level ECE 0.004-0.007 for every model, scripts/exit_calibration.py) cannot
distinguish the models: ECE is near zero for all of them. The review asks for a measure that can: how well a model's
confidence ranks its own right and wrong predictions. This script measures it on the 1,024 held-out windows of
scripts/lm_unified_eval.py (validation 40,000-41,023; 1,048,576 tokens).

For each token, at 16 ticks (Transformers: their one pass), with p the predicted distribution:
- correct: the top-1 prediction is the target;
- confidence: max p (the maximum softmax probability), and the CTM's certainty, 1 - H(p) / log V;
- AUROC: the probability that a correct token has higher confidence than a wrong one (ranks, ties averaged);
- AURC: the area under the risk-coverage curve (mean, over coverage k/n, of the error rate among the k most
  confident tokens; lower is better).
Models: Dans, CTsq, CTsqS, T8 and T20 on seeds 1234 and 2-5 (T20 2-5 from the revision; its seed-1234 run is the
learning-rate grid's), T8x on 1234, 2, 3.

Rules, fixed before any model is scored (one-sided Welch tests on per-seed values; Holm over CTsq and CTsqS):
- Primary, max-probability AUROC at 16 ticks: a CTM arm ranks its predictions better than Dans if its mean AUROC is at
  least 0.005 higher with p < 0.05; worse if lower with p < 0.05; otherwise no difference is shown.
- Secondary: the same with the CTM's certainty as the confidence.
- Reported: AURC, top-1 accuracy, AUROC at 4 ticks for the recurrent models, and T8, T20, T8x against Dans (Welch,
  two-sided, 95% interval). A model with lower loss has more correct tokens, so AURC tracks accuracy; AUROC is the
  ranking measure and is the one the rules use.

Usage: python -m scripts.lm_selective --gpu N --runs RUN_DIR... | --summarize
"""
import argparse,json,os
from pathlib import Path

OUT=Path('research/results/lm_selective');TICKS=(4,16)
RUNS=[f'research/runs/rdt_recipe/{n}' for n in ('Dans_rand_lr0.002','Dans_rand_lr0.002_s2','T8_lr0.002','T8_lr0.002_s2','T20_lr0.002')]+\
     [f'research/runs/ctm_transformer/{a}_lr0.002{s}' for a in ('CTsq','CTsqS') for s in ('','_s2')]+\
     [f'research/runs/revision/{a}_lr0.002_s{s}' for a in ('Dans','CTsq','CTsqS','T8') for s in (3,4,5)]+\
     [f'research/runs/revision/T20_lr0.002_s{s}' for s in (2,3,4,5)]+[f'research/runs/revision/T8x_lr0.002_s{s}' for s in (1234,2,3)]


def arm(name):
    import re
    return re.sub(r'(_rand)?_lr[0-9.]+(_s\d+)?$','',name)


class Readouts(list):
    """Keeps, at each tick in TICKS, every token's confidence measures and correctness."""
    def __init__(self,y):super().__init__();self.y=y.reshape(-1);self.tick=0;self.out={}
    def append(self,logits):
        self.tick+=1
        if self.tick in TICKS:self.out[self.tick]=measures(logits,self.y)


def measures(logits,y):
    import math,torch
    lp=logits.float().reshape(-1,logits.shape[-1]).log_softmax(-1);p=lp.exp()
    mx,top=p.max(-1);ent=-(p*lp).sum(-1)
    return {'msp':mx.cpu(),'certainty':(1-ent/math.log(p.shape[-1])).cpu(),'correct':(top==y).cpu()}


def auroc(conf,correct):
    from scipy.stats import rankdata
    r=rankdata(conf.numpy());n1=int(correct.sum());n0=len(r)-n1
    return float((r[correct.numpy()].sum()-n1*(n1+1)/2)/(n1*n0))


def aurc(conf,correct):
    import torch
    order=conf.argsort(descending=True);err=(~correct[order]).double().cumsum(0)/torch.arange(1,len(order)+1,dtype=torch.double)
    return float(err.mean())


def evaluate(run_dir,device,windows=1024,micro=4):
    import torch
    import torch.nn.functional as F
    from ctm_transformer.pretrain import TokenWindows
    from scripts.lm_unified_eval import load
    out=OUT/f'{run_dir.name}.json'
    if out.exists():return
    model,run,data=load(run_dir,device);t=run['train'];recurrent=run['family']=='rdt'
    valid=TokenWindows([Path(run['data']).parent/s for s in data['validation']],t['seq_len'],0);offset=40000
    acc={k:{'msp':[],'certainty':[],'correct':[]} for k in (TICKS if recurrent else (1,))};nll=0.0
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(offset,offset+windows,micro):
            x,y=valid.batch(list(range(i,i+micro)));x,y=x.to(device),y.to(device)
            if recurrent:
                r=Readouts(y);final=model._recur(model.token_embedding(x),max(TICKS),r);got=r.out
            else:
                logits=model(x)['logits'];got={1:measures(logits,y.reshape(-1))}
            for k,v in got.items():
                for m in v:acc[k][m].append(v[m])
    result={'run':run_dir.name,'arm':arm(run_dir.name),'tokens':windows*t['seq_len']}
    for k,v in acc.items():
        conf={m:torch.cat(v[m]) for m in v};c=conf['correct']
        result[str(k)]={'accuracy':float(c.float().mean()),'auroc_msp':auroc(conf['msp'],c),'auroc_certainty':auroc(conf['certainty'],c),
                        'aurc_msp':aurc(conf['msp'],c),'aurc_certainty':aurc(conf['certainty'],c)}
    OUT.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=1)+'\n')
    print(run_dir.name,{k:{m:round(x,4) for m,x in v.items()} for k,v in result.items() if k in ('1','4','16')},flush=True)


def holm(ps):
    """Holm-adjusted p-values, in the input order."""
    order=sorted(range(len(ps)),key=lambda i:ps[i]);adj=[0.0]*len(ps);run=0.0
    for rank,i in enumerate(order):run=max(run,min(1.0,(len(ps)-rank)*ps[i]));adj[i]=run
    return adj


def summarize():
    from scipy import stats
    rs=[json.loads(p.read_text()) for p in sorted(OUT.glob('*.json'))];mean=lambda v:sum(v)/len(v)
    by={};[by.setdefault(r['arm'],[]).append(r) for r in rs]
    at=lambda r:r.get('16',r.get('1'))
    L=['# Selective prediction, language models','','Protocol and rules: `scripts/lm_selective.py`. 1,024 held-out windows; 16 ticks (Transformers: one pass).','',
       '| Arm | Seeds | Top-1 accuracy | AUROC, max prob | AUROC, certainty | AURC, max prob | AUROC at 4 ticks |','|---|---:|---:|---:|---:|---:|---:|']
    for a in ('Dans','CTsq','CTsqS','T8','T20','T8x'):
        v=by.get(a,[])
        if v:L.append(f"| {a} | {len(v)} | {mean([at(r)['accuracy'] for r in v]):.4f} | {mean([at(r)['auroc_msp'] for r in v]):.4f} | {mean([at(r)['auroc_certainty'] for r in v]):.4f} | {mean([at(r)['aurc_msp'] for r in v]):.4f} | "+(f"{mean([r['4']['auroc_msp'] for r in v]):.4f}" if '4' in v[0] else '-')+' |')
    def welch(a,b):return stats.ttest_ind(a,b,equal_var=False)
    if all(len(by.get(a,[]))==5 for a in ('Dans','CTsq','CTsqS')):
        L+=['','## Rule outcomes','']
        for measure,label in (('auroc_msp','Primary, max-probability AUROC'),('auroc_certainty','Secondary, certainty AUROC')):
            d=[at(r)[measure] for r in by['Dans']];better=[];worse=[];diffs={}
            for a in ('CTsq','CTsqS'):
                x=[at(r)[measure] for r in by[a]];diffs[a]=mean(x)-mean(d)
                t=welch(x,d);sh=stats.ttest_ind([v-0.005 for v in x],d,equal_var=False)
                better.append(sh.pvalue/2 if sh.statistic>0 else 1-sh.pvalue/2);worse.append(t.pvalue/2 if t.statistic<0 else 1-t.pvalue/2)
            hb=holm(better);hw=holm(worse)
            for k,a in enumerate(('CTsq','CTsqS')):
                v='ranks better than Dans' if hb[k]<0.05 else 'ranks worse than Dans' if hw[k]<0.05 else 'no difference shown'
                L.append(f'- **{label}, {a}:** {v} (difference {diffs[a]:+.4f}; Holm p better-by-0.005 {hb[k]:.3f}, p worse {hw[k]:.3f})')
        d=[at(r)['auroc_msp'] for r in by['Dans']]
        for a in ('T8','T20','T8x'):
            if by.get(a):
                x=[at(r)['auroc_msp'] for r in by[a]];t=welch(x,d)
                L.append(f'- Reported, {a} against Dans (max-probability AUROC): {mean(x)-mean(d):+.4f}, two-sided p = {t.pvalue:.3f}')
    (OUT/'SELECTIVE.md').write_text('\n'.join(L)+'\n');print('\n'.join(L))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gpu',type=int,default=0);p.add_argument('--runs',nargs='*',default=[])
    p.add_argument('--summarize',action='store_true');a=p.parse_args()
    if a.summarize:summarize();return
    os.environ.setdefault('CUDA_VISIBLE_DEVICES',str(a.gpu))
    import torch
    for r in (a.runs or RUNS):evaluate(Path(r),torch.device('cuda'))


if __name__=='__main__':main()
