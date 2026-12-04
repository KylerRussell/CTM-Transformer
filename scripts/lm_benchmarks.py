"""Downstream benchmarks for the 400M-token language models (2026-12-04, second external review, concern 6).

The review: every language-model claim rests on FineWeb-Edu held-out loss. These two benchmarks are informative at
50M parameters (HellaSwag and ARC sit near chance at this scale):
- LAMBADA (OpenAI version, test split, 5,153 passages; EleutherAI/lambada_openai): predict a passage's last word from
  the rest. The context is the passage up to its last space; the target is the remaining tokens. Accuracy: every
  target token is the model's top-1 prediction under teacher forcing. Also the target's mean negative log-likelihood.
- BLiMP (nyu-mll/blimp, 67 paradigms of 1,000 minimal pairs): a pair is right if the grammatical sentence has the
  higher total log-probability. Accuracy over the 67,000 pairs.
Every sequence starts with the end-of-text token, as documents do in training. Recurrent models at 16 ticks;
Transformers one pass. Final checkpoints of the runs in scripts/lm_selective.py (Dans, CTsq, CTsqS, T8, T20 on five
seeds; T8x on three), and later those of scripts/lm_review2.py (CTnlm, T67) under the same rules.

Rules, fixed before any model is scored (Welch tests on per-seed values):
- Primary: a CTM arm (CTsq, CTsqS) differs from Dans on a benchmark's accuracy if two-sided p < 0.05, Holm-adjusted over
  the four tests (two arms x two benchmarks).
- Reported: LAMBADA NLL; T8, T20, T8x against Dans (two-sided, 95% interval); CTnlm and T67 against Dans under the
  primary rule's test, unadjusted, once they exist.

Usage: python -m scripts.lm_benchmarks --prepare | --gpu N --runs RUN_DIR... | --summarize
"""
import argparse,json
from pathlib import Path

DATA=Path('research/data/benchmarks');OUT=Path('research/results/lm_benchmarks');TICKS=16;MAX_LEN=1024


def prepare():
    from datasets import load_dataset,get_dataset_config_names
    DATA.mkdir(parents=True,exist_ok=True)
    lam=load_dataset('EleutherAI/lambada_openai','default',split='test')
    (DATA/'lambada_openai_test.jsonl').write_text(''.join(json.dumps({'text':r['text']})+'\n' for r in lam))
    rows=[]
    for c in sorted(get_dataset_config_names('nyu-mll/blimp')):
        for r in load_dataset('nyu-mll/blimp',c,split='train'):rows.append({'paradigm':c,'good':r['sentence_good'],'bad':r['sentence_bad']})
    (DATA/'blimp.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    print(len(lam),'LAMBADA passages;',len(rows),'BLiMP pairs in',len({r['paradigm'] for r in rows}),'paradigms')


def tokenizer(data):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(Path(data['tokenizer']) if Path(data['tokenizer']).exists() else Path('research/data/pretrain/fineweb_edu_32k/tokenizer.json')))


def token_logprobs(model,recurrent,seqs,device,batch=64):
    """Per sequence, the log-probability of each token after the first, and whether it was the top-1 prediction."""
    import torch
    out=[]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(0,len(seqs),batch):
            chunk=seqs[i:i+batch];n=max(len(s) for s in chunk);x=torch.zeros(len(chunk),n,dtype=torch.long)
            for j,s in enumerate(chunk):x[j,:len(s)]=torch.tensor(s)
            x=x.to(device);logits=model(x[:,:-1],max_thought_steps=TICKS if recurrent else None)['logits'].float()
            lp=torch.log_softmax(logits,-1);tgt=x[:,1:];got=lp.gather(-1,tgt[...,None])[...,0];top=logits.argmax(-1).eq(tgt)
            for j,s in enumerate(chunk):out.append((got[j,:len(s)-1].tolist(),top[j,:len(s)-1].tolist()))
    return out


def evaluate(run_dir,device):
    from scripts.lm_unified_eval import load
    out=OUT/f'{run_dir.name}.json'
    if out.exists():return
    model,run,data=load(run_dir,device);recurrent=run['family']=='rdt';tok=tokenizer(data);eot=data['eot_id']
    seqs=[];spans=[]
    for line in (DATA/'lambada_openai_test.jsonl').read_text().splitlines():
        text=json.loads(line)['text'];context,word=text.rsplit(' ',1)
        c=[eot]+tok.encode(context).ids;full=[eot]+tok.encode(text).ids
        target=full[len(c):] if full[:len(c)]==c else tok.encode(' '+word).ids
        s=(c+target)[-MAX_LEN:];seqs.append(s);spans.append(len(target))
    lam=token_logprobs(model,recurrent,seqs,device,batch=8)  # 8 and 64 (2026-12-04, from 32 and 256: memory beside recall workers); per-sequence results do not depend on the batch
    acc=sum(all(t[-k:]) for (_,t),k in zip(lam,spans))/len(lam);nll=sum(-sum(l[-k:]) for (l,_),k in zip(lam,spans))/len(lam)
    pairs=[json.loads(l) for l in (DATA/'blimp.jsonl').read_text().splitlines()]
    enc=lambda s:[eot]+tok.encode(s).ids
    scores=token_logprobs(model,recurrent,[enc(p['good']) for p in pairs]+[enc(p['bad']) for p in pairs],device,batch=64)
    good,bad=scores[:len(pairs)],scores[len(pairs):]
    right=[sum(g[0])>sum(b[0]) for g,b in zip(good,bad)];by={}
    for p,r in zip(pairs,right):by.setdefault(p['paradigm'],[]).append(r)
    result={'run':run_dir.name,'lambada':{'accuracy':acc,'nll':nll,'n':len(lam)},
            'blimp':{'accuracy':sum(right)/len(right),'n':len(right),'by_paradigm':{k:sum(v)/len(v) for k,v in sorted(by.items())}}}
    OUT.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=1)+'\n')
    print(run_dir.name,f"LAMBADA {100*acc:.2f}% nll {nll:.3f} BLiMP {100*result['blimp']['accuracy']:.2f}%",flush=True)


def summarize():
    import re
    from scipy import stats
    from scripts.lm_selective import arm
    vals={}
    for f in sorted(OUT.glob('*.json')):
        r=json.loads(f.read_text());a=arm(r['run']);vals.setdefault(a,{'lambada':[],'blimp':[],'nll':[]})
        vals[a]['lambada'].append(r['lambada']['accuracy']);vals[a]['blimp'].append(r['blimp']['accuracy']);vals[a]['nll'].append(r['lambada']['nll'])
    mean=lambda v:sum(v)/len(v)
    L=['# Downstream benchmarks','','Protocol and rules: `scripts/lm_benchmarks.py`. Recurrent models at 16 ticks.','',
       '| Arm | Seeds | LAMBADA accuracy (%) | LAMBADA NLL | BLiMP accuracy (%) |','|---|---:|---:|---:|---:|']
    for a,v in vals.items():L.append(f"| {a} | {len(v['lambada'])} | {100*mean(v['lambada']):.2f} | {mean(v['nll']):.3f} | {100*mean(v['blimp']):.2f} |")
    def welch(a,b,k):
        x,y=vals[a][k],vals[b][k];t=stats.ttest_ind(x,y,equal_var=False);ci=t.confidence_interval(0.95)
        return mean(x)-mean(y),ci.low,ci.high,t.pvalue
    if 'Dans' in vals:
        tests=[(a,k) for a in ('CTsq','CTsqS') for k in ('lambada','blimp') if a in vals and len(vals[a][k])>=2]
        ps=[welch(a,'Dans',k)[3] for a,k in tests];order=sorted(range(len(ps)),key=lambda i:ps[i]);adj=[0]*len(ps);run=0
        for j,i in enumerate(order):run=max(run,min(1,(len(ps)-j)*ps[i]));adj[i]=run
        L+=['','## Rule outcomes','']
        for (a,k),p in zip(tests,adj):
            d,lo,hi,_=welch(a,'Dans',k);L.append(f"- **{a} against Dans, {k}:** {'differs' if p<0.05 else 'no difference shown'} ({100*d:+.2f} points, 95% CI {100*lo:+.2f} to {100*hi:+.2f}; Holm p {p:.3f})")
        for a in ('T8','T20','T8x','CTnlm','T67'):
            if a in vals and len(vals[a]['lambada'])>=2:
                for k in ('lambada','blimp'):
                    d,lo,hi,p=welch(a,'Dans',k);L.append(f'- Reported, {a} against Dans, {k}: {100*d:+.2f} points (95% CI {100*lo:+.2f} to {100*hi:+.2f}; p {p:.3f})')
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'LM_BENCHMARKS.md').write_text('\n'.join(L)+'\n');print('\n'.join(L))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gpu',type=int,default=0);p.add_argument('--runs',nargs='*')
    p.add_argument('--prepare',action='store_true');p.add_argument('--summarize',action='store_true');a=p.parse_args()
    if a.prepare:return prepare()
    if a.summarize:return summarize()
    import torch
    for r in a.runs:evaluate(Path(r),torch.device(f'cuda:{a.gpu}'))


if __name__=='__main__':main()
