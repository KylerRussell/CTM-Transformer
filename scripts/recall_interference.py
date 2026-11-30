"""Harder recall inside text: more pairs, reassigned keys, five independent base models per arm (2026-11-30, after
external review, concern 9).

The first recall-in-text study (scripts/recall_in_text.py) put Dans and CTsqS at ceiling (100% ID, 97-100% OOD), and
its two replicates per model shared two base checkpoints, so it could not test for a difference. This study makes the
task harder in two ways and replicates over independently pretrained models:
- more assignments (up to 48 in training, 96 out of distribution, against 16 and 32);
- interference: keys are reassigned, and the query asks for a key's latest value, so earlier values of the same key
  are wrong answers in context (an overwrite, the kind of memory update the CMM targets).

Task (" Recall : k1 v1 ; k2 v2 ; ... ; kM vM ; ? k = v ."): M assignments over K = ceil(M / 2) distinct keys (letters
a-z, A-Z), each assignment a uniformly chosen key and a digit value different from that key's current value (so every
key is assigned about twice). Every key appears at least once (the first K assignments are the keys in random order).
The query is, with probability 1/2, a key assigned at least twice (when there is one), otherwise any key; its answer is
the key's last value. Train M 4-48 (stage s = 1..4 of 25M tokens: M uniform over [4, 4 + ceil(44 s / 4)]); ID M 4-48;
OOD M 49-96. Text and problem mixing as scripts/recall_in_text.py (a problem after every G text tokens, G ~ 1 +
Geometric(1/24)).

Arms: Dans, CTsqS and T8 (the 1-tick twin), each continued from its five 400M-token models (seeds 1234, 2, 3, 4, 5 of
scripts/lm_revision.py), so the five runs of an arm start from five independently pretrained models. Training as
scripts/recall_in_text.py: 100M tokens (381 updates of 262,144; warmup 50; cosine to 10%; peak lr 1e-3), the ordinary
language-model loss, the usual tick sampler (mean 15, at most 48) for the recurrent models.

Evaluation: 512 problems per split after 96 tokens of held-out text (validation_000.bin); a problem is right if the
argmax at the "=" position is the key's last value; stale if it is one of the key's earlier values. Recurrent models at
ticks 4, 8, 16, 32 and 64; T8 one pass. Text loss on 128 held-out windows.

Rules, fixed before any run (Welch tests over the five runs of each arm, ID and OOD accuracy at 16 ticks; T8 one pass):
- Ceiling check: if every arm's mean accuracy is at least 95% on both splits, the task is at ceiling and the comparison
  is reported as uninformative.
- CTsqS beats Dans on a split if its mean is at least 5 points higher (one-sided Welch test of CTsqS - 5 against Dans,
  p < 0.05, Holm over the two splits); Dans beats CTsqS likewise. Otherwise no difference is shown.
- Reported: each arm against T8 on both splits (two-sided Welch, 95% interval); accuracy by M; the stale rate on
  reassigned queries; ticks; text loss.

Usage: python -m scripts.recall_interference --build | --queue --gpu N | --summarize
"""
import argparse,fcntl,json,math,os,random,subprocess,sys,time
from pathlib import Path
import numpy as np

import scripts.reasoning_in_text as R
from scripts.recall_in_text import vocab,KEYS

DATA=Path('research/data/pretrain/recall_interference_32k');RUNS=Path('research/runs/recall_interference');OUT=Path('research/results/recall_interference')
BASES={'Dans':['research/runs/rdt_recipe/Dans_rand_lr0.002','research/runs/rdt_recipe/Dans_rand_lr0.002_s2']+[f'research/runs/revision/Dans_lr0.002_s{s}' for s in (3,4,5)],
       'CTsqS':['research/runs/ctm_transformer/CTsqS_lr0.002','research/runs/ctm_transformer/CTsqS_lr0.002_s2']+[f'research/runs/revision/CTsqS_lr0.002_s{s}' for s in (3,4,5)],
       'T8':['research/runs/rdt_recipe/T8_lr0.002','research/runs/rdt_recipe/T8_lr0.002_s2']+[f'research/runs/revision/T8_lr0.002_s{s}' for s in (3,4,5)]}
ARMS=('CTsqS','Dans','T8');SEEDS=(1234,2,3,4,5);SPLITS={'id':(4,48),'ood':(49,96)}
STAGES,STAGE_TOKENS,GAP=4,25_000_000,24;TICKS=(4,8,16,32,64);EVAL_N,PREFIX=512,96;NEED_GIB={'CTsqS':20,'Dans':18,'T8':6}


def problem(m,rng):
    """(question ids up to and including '=', answer id, ' .' id, ids of the key's earlier values)."""
    V=vocab();k=math.ceil(m/2);keys=rng.sample(KEYS,k);cur={};order=keys[:]+[rng.choice(keys) for _ in range(m-k)]  # keys come from rng.sample, so the first k are in random order
    q=[*V['Recall'],V[':']];history={}
    for key in order:
        v=rng.choice([d for d in range(10) if d!=cur.get(key)]);cur[key]=v;history.setdefault(key,[]).append(v);q+=[V[key],V[str(v)],V[';']]
    multi=[x for x in keys if len(history[x])>=2]
    key=rng.choice(multi) if multi and rng.random()<0.5 else rng.choice(keys)
    stale=sorted({V[str(v)] for v in history[key][:-1]}-{V[str(cur[key])]})
    return q+[V['?'],V[key],V['=']],V[str(cur[key])],V['.'],stale


def build():
    DATA.mkdir(parents=True,exist_ok=True);text=np.memmap(R.SRC/'train_002.bin',dtype=np.uint16,mode='r');rng=random.Random('recall-interference-build')
    src=0;count=0;share=[]
    for stage in range(1,STAGES+1):
        tokens=np.zeros(STAGE_TOKENS,dtype=np.uint16);pos=0
        while pos<STAGE_TOKENS:
            g=1
            while rng.random()>1/GAP:g+=1
            g=min(g,STAGE_TOKENS-pos);tokens[pos:pos+g]=text[src:src+g];pos+=g;src+=g
            if pos>=STAGE_TOKENS:break
            q,v,end,_=problem(rng.randint(4,4+math.ceil(44*stage/STAGES)),rng);ids=[*q,v,end][:STAGE_TOKENS-pos]
            tokens[pos:pos+len(ids)]=ids;pos+=len(ids);count+=1
        tokens.tofile(DATA/f'train_{stage-1:03d}.bin')
    m=json.loads((R.SRC/'manifest.json').read_text())
    manifest={'name':'recall_interference_32k','tokenizer':'../fineweb_edu_32k/tokenizer.json','tokenizer_sha256':m['tokenizer_sha256'],'vocab_size':32768,'eot_id':0,
              'dtype':'uint16','train':[f'train_{i:03d}.bin' for i in range(STAGES)],'validation':['../fineweb_edu_32k/validation_000.bin'],
              'text_source':'fineweb_edu_32k/train_002.bin, first %d tokens'%src,'problems':count,'gap_mean':GAP,'curriculum':'stage s: M uniform over [4, 4 + ceil(44 s / 4)]'}
    (DATA/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({k:manifest[k] for k in ('problems','text_source')}))


def name(arm,seed):return f'{arm}_s{seed}'


def config(arm,seed):
    base=Path(BASES[arm][SEEDS.index(seed)]);run=json.loads((base/'config.json').read_text());t=run['train']
    run.update(name=name(arm,seed),seed=seed,data=str(DATA/'manifest.json'),run_directory=str(RUNS/name(arm,seed)),
               init_from={'checkpoint':str(base/f'step_{t["total_steps"]:07d}.pt'),'prefixes':['']})
    t.update(total_steps=381,warmup_steps=50,lr=1e-3,eval_interval=381,eval_windows=64,final_eval_windows=128,eval_offset=40000,
             checkpoint_interval=50,snapshot_interval=10**12,delete_checkpoint_on_complete=False,stagewise=True)
    if run.get('ctm_transformer') is not None:t['compile_ctm']=True;t.pop('micro_batch_by_depth',None)
    return run


def evaluate(run,device):
    import torch
    from scripts.code_math_probe import load,window_loss
    from ctm_transformer.pretrain import TokenWindows
    out=OUT/f'{run}.json'
    if out.exists():return
    model,recurrent=load(RUNS/run,device);text=np.memmap(R.SRC/'validation_000.bin',dtype=np.uint16,mode='r');r={'run':run}
    for split,(lo,hi) in SPLITS.items():
        rng=random.Random(f'recall-interference-eval-{split}');rows=[]
        for _ in range(EVAL_N):
            start=rng.randrange(len(text)-PREFIX);m=rng.randint(lo,hi);q,v,_,stale=problem(m,rng);rows.append((m,[*text[start:start+PREFIX].tolist(),*q],v,stale))
        L=max(len(s) for _,s,_,_ in rows);x=torch.zeros((EVAL_N,L),dtype=torch.long);at=torch.tensor([len(s)-1 for _,s,_,_ in rows])
        for i,(_,s,_,_) in enumerate(rows):x[i,:len(s)]=torch.tensor(s)
        acc={};preds16=None
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            for t in (TICKS if recurrent else (None,)):
                preds=[]
                for i in range(0,EVAL_N,32):
                    logits=model(x[i:i+32].to(device),max_thought_steps=t)['logits'];preds+=logits[torch.arange(len(logits)),at[i:i+32].to(device)].argmax(-1).cpu().tolist()
                acc[str(t or 1)]=100*sum(p==v for p,(_,_,v,_) in zip(preds,rows))/EVAL_N
                if t in (16,None):preds16=preds
        by={};re=[p in s for p,(_,_,_,s) in zip(preds16,rows) if s]
        for (m,_,v,_),p in zip(rows,preds16):b=by.setdefault(m,[0,0]);b[0]+=p==v;b[1]+=1
        r[split]=acc;r[f'{split}_by_m']={str(m):round(100*h/c,1) for m,(h,c) in sorted(by.items())};r[f'{split}_stale']=100*sum(re)/max(1,len(re))
    r['text_loss']=window_loss(model,recurrent,TokenWindows([R.SRC/'validation_000.bin'],1024,0),list(range(40000,40128)),16 if recurrent else None,device)
    OUT.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(r,indent=1)+'\n')
    print(run,'text',round(r['text_loss'],4),'id',{k:round(v,1) for k,v in r['id'].items()},'ood',{k:round(v,1) for k,v in r['ood'].items()},'stale',round(r['id_stale'],1),round(r['ood_stale'],1),flush=True)
    del model;torch.cuda.empty_cache()


def worker(gpu):
    import torch
    RUNS.mkdir(parents=True,exist_ok=True);device=torch.device('cuda')
    while True:
        with open(RUNS/'.queue.lock','w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);ready=[(a,s) for s in SEEDS for a in ARMS if not (RUNS/name(a,s)/'claimed').exists()]
            if not ready:return print('queue empty',time.ctime(),flush=True)
            a,s=ready[0];d=RUNS/name(a,s);d.mkdir(parents=True,exist_ok=True);(d/'claimed').write_text(f'gpu {gpu} {time.ctime()}\n')
        while True:
            free=int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','-i',str(gpu)],capture_output=True,text=True).stdout.strip() or 0)/1024
            if free>=NEED_GIB[a]:break
            time.sleep(120)
        (d/'config.json').write_text(json.dumps(config(a,s),indent=2)+'\n');print('run',name(a,s),'gpu',gpu,time.ctime(),flush=True)
        env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','OMP_NUM_THREADS':'8'}
        with open(d/'train.log','a') as f:code=subprocess.run([sys.executable,'-u','-m','scripts.pretrain','--config',str(d/'config.json')],stdout=f,stderr=subprocess.STDOUT,env=env).returncode
        if code:(d/'failed').write_text(f'exit {code}\n');return print('run',name(a,s),'exit',code,flush=True)
        evaluate(name(a,s),device)


def summarize():
    from scipy import stats
    res={(a,s):json.loads((OUT/f'{name(a,s)}.json').read_text()) for a in ARMS for s in SEEDS if (OUT/f'{name(a,s)}.json').exists()}
    at=lambda r,split:r[split].get('16',r[split].get('1'));mean=lambda v:sum(v)/len(v)
    L=['# Harder recall inside text (reassigned keys; five base models per arm)','','Protocol and rules: `scripts/recall_interference.py`. Accuracy (%) of the last value at "="; 16 ticks (T8 one pass).','',
       '| Arm | Runs | ID | OOD | Stale (ID / OOD) | Text loss |','|---|---:|---|---|---|---:|']
    vals={}
    for a in ARMS:
        rs=[res[(a,s)] for s in SEEDS if (a,s) in res]
        if rs:
            vals[a]={sp:[at(r,sp) for r in rs] for sp in SPLITS}
            L.append(f"| {a} | {len(rs)} | {mean(vals[a]['id']):.1f} ({', '.join(f'{x:.0f}' for x in vals[a]['id'])}) | {mean(vals[a]['ood']):.1f} ({', '.join(f'{x:.0f}' for x in vals[a]['ood'])}) | {mean([r['id_stale'] for r in rs]):.1f} / {mean([r['ood_stale'] for r in rs]):.1f} | {mean([r['text_loss'] for r in rs]):.4f} |")
    if all(len(vals.get(a,{}).get('id',[]))==5 for a in ARMS):
        L+=['','## Rule outcomes','']
        if all(mean(vals[a][sp])>=95 for a in ARMS for sp in SPLITS):L.append('- **Ceiling:** every arm is at least 95% on both splits; the comparison is uninformative.')
        def p_up(x,y,shift):t=stats.ttest_ind([v-shift for v in x],y,equal_var=False);return t.pvalue/2 if t.statistic>0 else 1-t.pvalue/2
        from scripts.lm_selective import holm
        for a,b in (('CTsqS','Dans'),('Dans','CTsqS')):
            ps=holm([p_up(vals[a][sp],vals[b][sp],5) for sp in SPLITS])
            for sp,p in zip(SPLITS,ps):L.append(f"- {a} beats {b} by at least 5 points on {sp}: {'yes' if p<0.05 else 'no'} (difference {mean(vals[a][sp])-mean(vals[b][sp]):+.1f}; Holm p {p:.3f})")
        for a in ('CTsqS','Dans'):
            for sp in SPLITS:
                x,y=vals[a][sp],vals['T8'][sp];t=stats.ttest_ind(x,y,equal_var=False);L.append(f'- Reported, {a} minus T8 on {sp}: {mean(x)-mean(y):+.1f} (two-sided p = {t.pvalue:.3f})')
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'RECALL_INTERFERENCE.md').write_text('\n'.join(L)+'\n');print('\n'.join(L))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gpu',type=int,default=0)
    g=p.add_mutually_exclusive_group(required=True);[g.add_argument(f'--{k}',action='store_true') for k in ('build','queue','summarize')];a=p.parse_args()
    if a.build:build();return
    if a.summarize:summarize();return
    os.environ.setdefault('CUDA_VISIBLE_DEVICES',str(a.gpu));worker(a.gpu)


if __name__=='__main__':main()
