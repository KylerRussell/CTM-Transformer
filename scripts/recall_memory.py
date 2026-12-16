"""Synchronization as memory: associative recall trained until the binding is learned (2026-11-10).

The CTM paper's future work names synchronization as a memory mechanism. In the CMM-task grid (scripts/cmm_tasks.py)
no model learned associative recall in 5,000 updates. Every model, the Transformers included, sat at about 32% of
queries right, which is choosing among the values present without binding keys to values. So that test could not
compare memory. This one first finds a recipe in which the Transformer learns the binding, then compares the CTM
Transformer with Dans on it.

Task: the grid's recall (BOS k1 v1 .. kN vN, then QUERY k -> v; 64 keys, 16 values). Train N 2-16, ID N 2-16,
OOD N 17-32. Models and optimiser are the grid's at width 128 (AdamW lr 1e-3, warmup 200, cosine to 10%, batch 128,
clip 1, bf16). Recurrent models train with the LM tick sampler (log-normal Poisson, mean 15, max 48) and are
evaluated at 16 ticks (OOD also at 32 and 64). Primary measure: query accuracy (answers right / queries), on 512
fixed examples per split. Resume checkpoints every 500 updates.

Recipes (training changes only; evaluation uses the recipe's query format):
- long: the grid's task (4 queries per example), 40,000 updates.
- cur: as long, with a curriculum: N drawn from 2..min(16, 2 + step // 700) (full range from update 9,800).
- dense: every key is queried once, in random order (N answers per example), 40,000 updates.

Phase 1, screen (T8, seeds 0 and 1, each recipe; only T8 decides, and a recurrent run costs about 10x T8's
1.3-1.5 s per update alone against 0.12, so Dans first appears in phase 2). ID query accuracy on 256 examples every 1,000 updates.
A run stops early once that is at least 95% at two evaluations in a row. Rules, fixed before any run:
- A recipe makes recall learnable if T8 reaches 90% ID query accuracy on both seeds.
- The phase-2 recipe is the first learnable one in the order long, cur, dense (closest to the CMM task first).
  Its budget is the larger of 10,000 and twice the largest number of updates T8 needed to reach 90%, rounded up to
  a multiple of 5,000, at most 40,000.
- If no recipe is learnable, synchronization as memory cannot be tested on recall at this width, and that is
  reported.

Phase 2, comparison (the chosen recipe and budget, no early stop; seeds 0-4): T8, Dans, CTsq (sync query), CTsqS
(sync query + attention sink), CTfull (neuron models + sync query + sync output), CTnlmA (neuron models with their
activation). Rules, fixed before any run:
- A beats B on a measure if its 5-seed mean is at least 5 points higher and it is higher on at least 4 of 5 seeds
  (paired by seed). Measures: ID and OOD query accuracy at 16 ticks.
- Learning speed: updates until ID query accuracy (the 256-example check every 1,000 updates) first reaches 90%;
  a run that never does counts as the budget plus 1,000. A beats B on speed if its mean is at least 20% lower and it
  is lower on at least 4 of 5 seeds.
- A CTM win: a CT variant beats Dans on OOD accuracy, ID accuracy or speed. A CTM cost: Dans beats it.
- Ticks pay on OOD for a recurrent model if its mean OOD accuracy at 64 ticks is at least 5 points above 16.
- Reported: Dans against T8 by the same rules, accuracy by N, curves.

Phase 2 outcome (2026-11-11): CTsq and CTfull beat Dans on OOD accuracy; T8 beats Dans on OOD and speed; no tick
effect. Every run either bound keys to values (ID ~100%) or did not (~31%): bound on T8 4/5, CTsqS 4/5, CTsq 3/5,
CTfull 3/5, Dans 2/5, CTnlmA 2/5. Two of the 4 paired seeds behind each win are both-fail pairs differing by
chance-level noise (e.g. 16.0 vs 15.6).

Phase 3, confirmation on fresh seeds (seeds 5-14, the phase-2 recipe and budget): Dans, CTsq, CTfull (the wins),
CTsqS and T8 (reported). Rules, fixed before any run:
- A win is confirmed if, on seeds 5-14, the cell beats Dans on the same measure by the phase-2 rule scaled to 10
  seeds: mean at least 5 points higher and higher on at least 8 of 10 paired seeds.
- Binding (a run binds if its ID query accuracy is at least 90%), a hypothesis raised by phase 2 and so tested only
  on these fresh seeds: a cell binds more reliably than Dans if its binding count over seeds 5-14 is higher with a
  one-sided Fisher exact p < 0.05; synchronization helps binding if the sync-query cells pooled (CTsq, CTsqS,
  CTfull: 30 runs) bind more often than Dans (10 runs) with one-sided Fisher p < 0.05.
- Reported: OOD accuracy of bound runs only, per cell; a one-sided Mann-Whitney U test of each cell's OOD
  accuracy against Dans's; T8 against every cell.
- A confirmed win, or synchronization helping binding, is a CTM result on recall; it is not a CTM-over-Transformer
  result unless the cell also beats T8 by the same rule.

Phase 3 outcome (2026-11-13): synchronization helps binding (sync-query cells 18/30 vs Dans 1/10, p = 0.007); CTsq's
OOD win confirmed, CTfull's not; T8 binds 10/10 and beats every recurrent cell but CTsqS (neither by the rule).

Phase 4, learning-rate check (2026-11-15). Every arm so far used lr 1e-3, untuned, and the paper's standard is a
tuned learning rate. Cells T8, Dans, CTsq, CTsqS; the phase-2 recipe and budget; everything else unchanged.
Rules, fixed before any run:
- Tuning, on seeds 0-4: lr 3e-4 and 2e-3 are run (1e-3 is phase 2). A cell's best lr is the one with the most bound
  runs (ID query accuracy at least 90%), ties broken by higher mean OOD accuracy at 16 ticks, then by 1e-3.
- If every cell's best lr is 1e-3, the phase-3 results stand as the tuned comparison.
- Otherwise each cell whose best lr is not 1e-3 is rerun on the fresh seeds 5-14 at its best lr (phase `tuned`),
  and the phase-3 rules are re-applied with every cell at its best lr: CTsq's OOD win over Dans (mean at least 5
  points higher, higher on at least 8 of 10 seeds); per cell, binds more reliably than Dans (one-sided Fisher exact
  p < 0.05 on bound counts over seeds 5-14); synchronization helps binding, with the sync-query cells now CTsq and
  CTsqS pooled (20 runs) against Dans (10), one-sided Fisher p < 0.05.
- The synchronization result survives tuning if both CTsq's OOD win and synchronization helping binding hold at the
  tuned learning rates. Reported: binding and OOD by lr for every cell; T8 against every cell at tuned lrs.

Phase 4 outcome (2026-11-15): the synchronization result does not survive tuning (CTsq at its selected 2e-3 binds
2/10; CTsq + CTsqS pooled 9/20 vs Dans 1/10, p = 0.062). CTsqS alone binds 7/10 vs Dans 1/10, both at their best lr
1e-3 (p = 0.010).

Phase 5, replication of CTsqS against Dans (2026-11-16): CTsqS, Dans and T8 (reported) at lr 1e-3 (the tuned lr of
each), the phase-2 recipe and budget, on fresh seeds 15-24. Rules, fixed before any run:
- Primary: CTsqS binds more reliably than Dans if its bound count over seeds 15-24 is higher with a one-sided Fisher
  exact p < 0.05. The CTsqS binding result is replicated if this holds.
- Secondary: CTsqS beats Dans on OOD accuracy at 16 ticks (mean at least 5 points higher, higher on at least 8 of 10
  paired seeds).
- Reported: seeds 5-24 pooled (20 runs each, Fisher); OOD of bound runs; T8 against both; updates to 90%.

Phase 5 outcome (2026-11-16): replicated (CTsqS 8/10 vs Dans 1/10, p = 0.003; OOD 68.4 vs 24.5); over 25 seeds at
1e-3: CTsqS 19/25, Dans 4/25, T8 23/25. At d704 (scripts/recall_in_text.py, recall_speed.py) the advantage does not
reach the pretrained language model.

Phase 6, width 256 (2026-11-18): does the binding result hold at twice the width (about 6.3-6.5M parameters against
1.6M)? T8, Dans, CTsqS at width 256 (8 heads of 32, SwiGLU 672), the phase-2 recipe and budget. Rules, fixed before
any run:
- Tuning (phase `w256`, seeds 0-4, lr 5e-4 and 1e-3): a cell's best lr has the most bound runs (ID at least 90%),
  ties broken by higher mean OOD at 16 ticks, then by 1e-3.
- Test (phase `w256test`, fresh seeds 5-14, each cell at its best lr). Primary: CTsqS binds more reliably than Dans
  (one-sided Fisher exact p < 0.05 on bound counts); the binding result holds at width 256 if this holds. Secondary:
  CTsqS beats Dans on OOD (mean at least 5 points higher, higher on at least 8 of 10).
- Reported: T8 against both; bound counts and OOD of bound runs; the same at width 128 for comparison.

Phase 7, controls for the binding result (2026-11-21, after external review). Is CTsqS's binding advantage due to
synchronization, to the attention sink, or to a Dans baseline handicapped by its tick sampler at width 128? Seeds 5-24
(the seeds of the confirmatory CTsqS and Dans runs, so each control is paired with them), the phase-2 recipe and budget,
lr 1e-3. Binding: ID query accuracy at least 90% at the cell's evaluation ticks. Final weights are saved for probes.
Cells:
- DansS: Dans + the attention sink (no synchronization).
- DansT4: Dans trained with a small-tick sampler (log-normal Poisson, mean 4, max 16), evaluated at 4 ticks (16 reported).
- CTsq1S (stage 2): CTsqS with the synchronization replaced by a first-order decayed running mean of the same number of
  randomly chosen state neurons, through the same zero-initialized query projections (same parameters).
- CTsqST4 (stage 2, only if DansT4 qualifies): CTsqS with DansT4's sampler, evaluated at 4 ticks.
Rules, fixed before any run (one-sided Fisher exact tests on bound counts over the 20 seeds; Holm adjustment over the
primary tests run in this phase; log-rank tests on updates to 90%, censored at the budget, reported):
Stage 1 (DansS, DansT4):
- S1, sink: CTsqS binds more reliably than DansS (p < 0.05). If S1 fails, the binding gain is not attributed to
  synchronization beyond the sink, and CTsq1S is not run. Reported: DansS against Dans.
- B1, baseline: DansT4 binds more reliably than Dans (p < 0.05). If B1 holds, Dans's failures at width 128 come from its
  tick sampler, and CTsqST4 is run in stage 2.
Stage 2:
- S2 (if S1 holds), synchronization proper: CTsqS binds more reliably than CTsq1S (p < 0.05). If S2 fails, the gain
  comes from a query pathway carrying the state's tick history, not from second-order synchronization.
- B2 (if B1 holds): CTsqST4 binds more reliably than DansT4 (p < 0.05). If B2 fails, the CTsqS advantage does not
  survive a baseline with a suitable sampler.
- The binding result is attributed to synchronization only if S1, S2 and (when B1 holds) B2 all hold.

Phase 8, second-review controls (2026-12-04). A second review asks whether the binding gain needs the sink, temporal
accumulation, or second-order products specifically, and whether a simple fix to the RDT closes the gap. Seeds 5-24,
the phase-2 recipe and budget, lr 1e-3 (every cell's, as for CTsqS and Dans). Binding as in phase 7. Final weights and
the probe snapshots (PROBE_SNAPSHOTS) are saved for every run. Cells (scripts/cmm_tasks.py):
- CTsq: synchronization queries without the sink, rerun fresh on all 20 seeds (seeds 5-14 at lr 1e-3 bound 6 of 10 in
  phase 3, known when these rules were written; this phase's runs replace them in every test).
- CTsq0S: CTsqS without accumulation over ticks (query_decay False): the query carries the previous tick's pair
  products alone, the instantaneous bilinear feature.
- CTsqMS: CTsqS with the pair products replaced by a learned nonlinear feature silu(W z), accumulated as in CTsqS.
- CTsqM0S: CTsqMS without accumulation (an instantaneous two-layer query MLP).
- DansF: Dans with per-tick FiLM of the injected input (tick_film 48: a per-tick scale and a per-tick additive step
  embedding, zero-initialized).
- DansT2: Dans trained and evaluated at a fixed 2 ticks (at 1 tick Dans is T8, which binds 19 of 20).
- Probe retrains (phase `probe`, scripts/recall_probes.py's measure): DansS and CTsq1S on seeds 5-24 with snapshots.
Rules, fixed before any run (one-sided Fisher exact tests on bound counts over the 20 seeds; Holm over the five primary
tests together; log-rank tests on updates to 90% reported). CTsqS, Dans and T8 are the phase-3 and phase-5 runs.
Primary:
- F1, synchronization without the sink: CTsq binds more reliably than Dans.
- A1, temporal accumulation: CTsqS binds more reliably than CTsq0S.
- A2, products against a learned nonlinearity: CTsqS binds more reliably than CTsqMS.
- A3, against an instantaneous query MLP: CTsqS binds more reliably than CTsqM0S.
- R1, a simple RDT fix: DansF binds more reliably than Dans; R2: DansT2 binds more reliably than Dans. (R1 and R2 are
  in the Holm family with F1 and A1-A3; six tests.)
Conclusions, fixed now:
- The gain is attributed to temporal second-order synchronization only if A1, A2 and A3 all hold. If A1 fails, it is
  attributed to pairwise products of the state, not to their accumulation over ticks. If A1 holds and A2 or A3 fails,
  to a learned nonlinear query feature, not to the products specifically.
- A simple RDT fix closes the gap if R1 (or R2) holds and CTsqS does not bind more reliably than that cell (one-sided
  Fisher p >= 0.05, unadjusted).
- If F1 fails, the synchronization query is not shown to help without the sink, and the result is stated as the
  combination's.
Reported: CTsqS against CTsq (two-sided); every cell's bound count, OOD of bound runs and updates to 90%. Probes (rules
of scripts/recall_probes.py, applied to the new runs): the update-1,000 retrieval score of every phase-8 cell and of
DansS and CTsq1S against Dans and against CTsqS (one-sided Mann-Whitney U, reported); the sink is not the source of
CTsqS's early tilt if CTsqS's score exceeds DansS's at update 1,000 (one-sided p < 0.05).

Phase 9, third-review controls (2026-12-16; phase `control3`). A third review raises three points against phase 8:
(i) Dans backpropagates through every tick (up to 48), so its failure may be a gradient pathology of untruncated
many-tick training rather than of many ticks; (ii) the learned-feature cells (CTsqMS, CTsqM0S) differ from the products
in scale (feature RMS 0.58 against 0.99 at initialization, measured) and start with zero gradient into their inner W;
(iii) with 20 seeds, A1's failure does not show that accumulation adds nothing (power for 75% against 55% is low).
New cells (seeds 5-24 unless stated; curriculum, width 128, Dans's sampler, evaluation at 16 ticks):
- DansK2, DansK4: Dans with gradients through the last 2 or 4 ticks only (backprop_steps), forward unchanged.
- CTsqMSu: CTsqMS with the feature scaled to the products' RMS (query_order 'mlp_unit'; RMS 0.97 at initialization).
- CTsqFSu: the same feature fixed at its random initialization (query_order 'fixed_unit'; the inner W gets no gradient
  ever, so the query projection is the only learned part, as with the products).
- CTsqMSw: CTsqMS with warm-started query projections (warm_start 'queries': normal(0, 0.02); the sink stays zero).
- Seeds 25-84 for CTsqS, CTsq0S and CTsq (60 more each), so that each has 80 seeds (5-84).
Rules, fixed before any run (one-sided Fisher exact on bound counts; log-rank on updates to 90% reported):
- Family T (Holm over T1, T2, M1, M2, M3 together, five tests):
  - T1: DansK2 binds more reliably than Dans; T2: DansK4 binds more reliably than Dans (seeds 5-24).
  - If T1 or T2 holds, Dans's failure is attributed (at least in part) to backpropagating through many ticks, not to
    the many-tick forward pass. The gap closes if CTsqS does not bind more reliably than that cell (unadjusted p >= 0.05).
  - M1: CTsqS binds more reliably than CTsqMSu; M2: than CTsqFSu; M3: than CTsqMSw (seeds 5-24).
  - The products-specifically claim stands only if M1, M2 and M3 all hold. If M1 or M2 fails, the phase-8 gap over the
    learned feature is attributed (at least in part) to the feature's scale, and "the products specifically" is
    withdrawn. If only M3 fails, it is attributed to the query projection's zero initialization.
- Family E (Holm over E1 and E2; seeds 5-84, 80 per cell; CTsqS seeds 5-24 are the phase-3 and phase-5 runs, CTsq0S and
  CTsq seeds 5-24 the phase-8 runs):
  - E1, accumulation: CTsqS binds more reliably than CTsq0S. E2, the sink: CTsqS binds more reliably than CTsq.
  - Bounds (two one-sided tests at 0.05, margin 15 points): accumulation adds less than 15 points of binding rate if the
    90% Newcombe (Wilson score) interval of CTsqS minus CTsq0S lies below +0.15; likewise for the sink.
  - Wording: if E1 fails and the bound holds, "accumulation adds less than 15 points"; if E1 fails and the bound does
    not hold, "the data cannot separate accumulation's contribution from zero or from 15 points"; if E1 holds,
    "accumulation adds" with its interval. Never "accumulation adds nothing".
- Reported: every test on the 60 new seeds (25-84) alone; every cell's bound count with Wilson intervals; OOD of bound
  runs; updates to 90%.

Usage: python -m scripts.recall_memory --phase screen|compare|confirm|lr|tuned|replicate|w256|w256test|control --gpu N --runs CELL:RECIPE:SEED[:LR]...
       | --time CELL:RECIPE
       | --summarize
"""
import argparse,json,math,os,random,time
from pathlib import Path

from scripts.cmm_tasks import BATCH,BOS,PAD,PRI,QUERY,SYM,TRUNCATED,build

OUT=Path('research/results/recall_memory');CKPT=Path('research/runs/recall_memory')
RECIPES=('long','cur','dense');SCREEN_CELLS=('T8',);SCREEN_SEEDS=(0,1);MAX_STEPS=40000
COMPARE_CELLS=('T8','Dans','CTsq','CTsqS','CTfull','CTnlmA');COMPARE_SEEDS=(0,1,2,3,4)
CONFIRM_CELLS=('T8','Dans','CTsq','CTsqS','CTfull');CONFIRM_SEEDS=tuple(range(5,15));SYNC_QUERY=('CTsq','CTsqS','CTfull')
SPLITS={'train':(2,16),'id':(2,16),'ood':(17,32)};EVAL=512;CHECK=256;CHECK_EVERY=1000;RESUME_EVERY=500


def example(size,dense,rng):
    keys=rng.sample(PRI,size);vals=[rng.choice(SYM) for _ in keys];seq=[BOS]
    for k,v in zip(keys,vals):seq+=[k,v]
    mask=[False]*len(seq)
    order=rng.sample(range(size),size) if dense else (rng.sample(range(size),4) if size>=4 else [rng.randrange(size) for _ in range(4)])
    for q in order:seq+=[QUERY,keys[q],vals[q]];mask+=[False,True,False]
    return seq,mask


def batch(lo,hi,dense,n,rng):
    import torch
    rows=[example(rng.randint(lo,hi),dense,rng) for _ in range(n)];length=max(len(s) for s,_ in rows)-1
    x=torch.full((n,length),PAD);y=torch.full((n,length),-100)
    for i,(s,m) in enumerate(rows):
        x[i,:len(s)-1]=torch.tensor(s[:-1])
        for p in range(len(s)-1):
            if m[p]:y[i,p]=s[p+1]
    return x,y


def accuracy(model,recurrent,dense,split,ticks,n,device,by_size=False):
    """Query accuracy (%) on n fixed examples; with by_size, also per N."""
    import torch
    rng=random.Random(f'recall-memory-{split}-{dense}');lo,hi=SPLITS[split];hits=total=0;sizes={}
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for _ in range(n//64):
            ns=[rng.randint(lo,hi) for _ in range(64)];rows=[example(k,dense,rng) for k in ns];length=max(len(s) for s,_ in rows)-1
            x=torch.full((64,length),PAD);y=torch.full((64,length),-100)
            for i,(s,m) in enumerate(rows):
                x[i,:len(s)-1]=torch.tensor(s[:-1])
                for p in range(len(s)-1):
                    if m[p]:y[i,p]=s[p+1]
            x,y=x.to(device),y.to(device);pred=model(x,max_thought_steps=ticks if recurrent else None)['logits'].argmax(-1)
            mask=y.ne(-100);right=((pred==y)&mask).sum(1).tolist();count=mask.sum(1).tolist()
            for k,r,c in zip(ns,right,count):hits+=r;total+=c;h=sizes.setdefault(k,[0,0]);h[0]+=r;h[1]+=c
    acc=100*hits/total
    return (acc,{str(k):round(100*h/c,1) for k,(h,c) in sorted(sizes.items())}) if by_size else acc


PROBE_SNAPSHOTS=frozenset(range(0,3001,250))|frozenset(range(4000,10000,1000))  # phase `probe` (scripts/recall_probes.py); training unchanged
SMALL_TICKS={'DansT4':4,'CTsqST4':4,'DansT2':2}  # evaluation ticks; phase 7: trained with lognormal_poisson(4,0.5,16); phase 8: DansT2 fixed at 2


def train(cell,recipe,seed,phase,device,steps=None,timing=False,lr=1e-3):
    width=256 if phase.startswith('w256') else 128;small=cell in SMALL_TICKS;at=SMALL_TICKS.get(cell,16)
    import torch
    from ctm_transformer.depth_sampling import fixed,lognormal_poisson
    from ctm_transformer.pretrain import lr_at,set_lr,step_depth
    name=f'{phase}_{cell}_{recipe}'+(f'_lr{lr:g}' if phase in ('lr','tuned','w256','w256test') else '')+f'_seed{seed}';out=OUT/f'{name}.json'
    if out.exists() and not timing:return
    budget=steps or (MAX_STEPS if phase=='screen' else json.loads((OUT/'CHOICE.json').read_text())['budget'])
    dense=recipe=='dense';early=phase=='screen'
    torch.manual_seed(seed);model,recurrent=build(cell.removesuffix('T4').removesuffix('T2'),width);model=model.to(device)
    sampler=((fixed(2) if cell=='DansT2' else lognormal_poisson(4,0.5,16)) if small else lognormal_poisson(15,0.5,48)) if recurrent else None;norms=[]
    opt=torch.optim.AdamW(model.parameters(),lr=lr,betas=(0.9,0.95),weight_decay=0.1,fused=True)
    rng=random.Random(f'recall-memory-train-{seed}');start=time.time();curve=[];first=0
    resume=CKPT/f'{name}.resume.pt'
    if resume.exists() and not timing:
        st=torch.load(resume,map_location=device,weights_only=False);model.load_state_dict(st['model']);opt.load_state_dict(st['opt'])
        first=st['step'];curve=st['curve'];rng.setstate(st['rng']);torch.set_rng_state(st['torch_rng'].cpu());torch.cuda.set_rng_state(st['cuda_rng'].cpu())
        start-=st['seconds'];print(name,'resumed at step',first,flush=True)
    stop=budget
    for step in range(first,budget):
        if phase in ('probe','control2') and step in PROBE_SNAPSHOTS and not timing:  # scripts/recall_probes.py: weights after `step` updates
            (CKPT/'probe').mkdir(parents=True,exist_ok=True);torch.save(model.state_dict(),CKPT/'probe'/f'{name}.step{step:05d}.pt')
        if step and step%RESUME_EVERY==0 and not timing:
            CKPT.mkdir(parents=True,exist_ok=True);tmp=resume.with_suffix('.tmp')
            torch.save({'model':model.state_dict(),'opt':opt.state_dict(),'step':step,'curve':curve,'rng':rng.getstate(),'torch_rng':torch.get_rng_state(),
                        'cuda_rng':torch.cuda.get_rng_state(),'seconds':time.time()-start},tmp);__import__('scripts.pretrain',fromlist=['durable_replace']).durable_replace(tmp,resume)  # fsynced (2026-11-25)
        set_lr(opt,lr_at(step,lr,200,budget,0.1))
        hi=min(16,2+step//700) if recipe=='cur' else 16
        x,y=batch(2,hi,dense,BATCH,rng);x,y=x.to(device),y.to(device)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=cell not in TRUNCATED):loss=model(x,targets=y,max_thought_steps=step_depth(sampler,seed,step) if recurrent else None)['loss']
        loss.backward();norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)));opt.step();opt.zero_grad(set_to_none=True)
        if timing and step+1==first+200:
            torch.cuda.synchronize();print(cell,recipe,f'{(time.time()-start)/200:.3f} s/update, peak {torch.cuda.max_memory_allocated(device)/2**30:.2f} GiB',flush=True);return
        if (step+1)%CHECK_EVERY==0:
            model.eval();acc=accuracy(model,recurrent,dense,'id',at,CHECK,device);model.train()
            curve.append({'step':step+1,'loss':float(loss),'id_check':acc,'grad_norm':sum(norms)/max(1,len(norms))});norms=[]
            if early and len(curve)>=2 and min(c['id_check'] for c in curve[-2:])>=95:stop=step+1;break
    model.eval();reached=next((c['step'] for c in curve if c['id_check']>=90),None)
    ticks=((at,16,32,64) if small else (16,32,64)) if recurrent else (None,)
    result={'cell':cell,'recipe':recipe,'seed':seed,'phase':phase,'budget':budget,'stopped':stop,'seconds':time.time()-start,
            'parameters':sum(p.numel() for p in model.parameters()),'updates_to_90':reached,'curve':curve}
    result['id'],result['id_by_n']=accuracy(model,recurrent,dense,'id',at if recurrent else None,EVAL,device,True);result['eval_ticks']=at if recurrent else None
    if small:result['id_16']=accuracy(model,recurrent,dense,'id',16,EVAL,device)
    result['ood']={str(t):accuracy(model,recurrent,dense,'ood',t,EVAL,device) for t in ticks}
    _,result['ood_by_n']=accuracy(model,recurrent,dense,'ood',at if recurrent else None,EVAL,device,True)
    if phase in ('control','control2'):CKPT.mkdir(parents=True,exist_ok=True);torch.save(model.state_dict(),CKPT/f'{name}.final.pt')
    if phase in ('probe','control2'):(CKPT/'probe').mkdir(parents=True,exist_ok=True);torch.save(model.state_dict(),CKPT/'probe'/f'{name}.step{budget:05d}.pt')
    OUT.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=1)+'\n');resume.unlink(missing_ok=True)
    print(name,f"{result['seconds']:.0f}s stopped {stop} to90 {reached} id {result['id']:.1f} ood",{k:round(v,1) for k,v in result['ood'].items()},flush=True)


def results(phase):
    return {(r['cell'],r['recipe'],r['seed']):r for r in (json.loads(f.read_text()) for f in OUT.glob(f'{phase}_*.json'))}


def choose():
    res=results('screen');L=['# Recall memory: phase 1 screen','','| Cell | Recipe | Seed | Updates to 90% | Stopped | ID | OOD (16 ticks) |','|---|---|---:|---:|---:|---:|---:|']
    for (c,r,s),v in sorted(res.items()):
        L.append(f"| {c} | {r} | {s} | {v['updates_to_90'] or '-'} | {v['stopped']} | {v['id']:.1f} | {v['ood'].get('16',v['ood'].get('None')):.1f} |")
    choice=None
    for r in RECIPES:
        t8=[res.get(('T8',r,s)) for s in SCREEN_SEEDS]
        if all(t8) and all(v['updates_to_90'] for v in t8):
            need=max(v['updates_to_90'] for v in t8);choice={'recipe':r,'budget':min(MAX_STEPS,max(10000,5000*math.ceil(2*need/5000))),'t8_updates_to_90':need};break
    L+=['',f'Choice: {choice}' if choice else 'No recipe makes recall learnable for T8.']
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'SCREEN.md').write_text('\n'.join(L)+'\n');print('\n'.join(L))
    if choice:(OUT/'CHOICE.json').write_text(json.dumps(choice)+'\n')


def compare():
    res=results('compare');recipe=json.loads((OUT/'CHOICE.json').read_text())['recipe'];S=COMPARE_SEEDS
    cells=[c for c in COMPARE_CELLS if all((c,recipe,s) in res for s in S)]
    get=lambda c,m:[(res[(c,recipe,s)]['id'] if m=='id' else res[(c,recipe,s)]['ood'].get('16',res[(c,recipe,s)]['ood'].get('None')) if m=='ood'
                     else (res[(c,recipe,s)]['updates_to_90'] or res[(c,recipe,s)]['budget']+1000)) for s in S]
    mean=lambda v:sum(v)/len(v)
    def beats(a,b,m):
        va,vb=get(a,m),get(b,m)
        if m=='speed':return mean(va)<=0.8*mean(vb) and sum(x<y for x,y in zip(va,vb))>=4
        return mean(va)-mean(vb)>=5 and sum(x>y for x,y in zip(va,vb))>=4
    L=['# Recall memory: phase 2 comparison',f'Recipe {recipe}; protocol and rules: `scripts/recall_memory.py`.','',
       '| Cell | ID | OOD at 16 | OOD at 64 | Updates to 90% (per seed) |','|---|---:|---:|---:|---|']
    for c in cells:
        o64=[res[(c,recipe,s)]['ood'].get('64') for s in S]
        L.append(f"| {c} | {mean(get(c,'id')):.1f} | {mean(get(c,'ood')):.1f} | {mean(o64):.1f} | "+', '.join(str(res[(c,recipe,s)]['updates_to_90'] or '-') for s in S)+' |' if o64[0] is not None else
                 f"| {c} | {mean(get(c,'id')):.1f} | {mean(get(c,'ood')):.1f} | - | "+', '.join(str(res[(c,recipe,s)]['updates_to_90'] or '-') for s in S)+' |')
    L+=['','## Rule outcomes','']
    pairs=[('Dans','T8'),('T8','Dans')]+[(c,'Dans') for c in cells if c.startswith('CT')]+[('Dans',c) for c in cells if c.startswith('CT')]
    for a,b in pairs:
        if a in cells and b in cells:
            w=[m for m in ('id','ood','speed') if beats(a,b,m)]
            if w:L.append(f'- **{a} beats {b}:** '+', '.join(w))
    for c in cells:
        if c!='T8':
            o16,o64=mean(get(c,'ood')),mean([res[(c,recipe,s)]['ood']['64'] for s in S]);L.append(f'- {c}: OOD 16 -> 64 ticks {o16:.1f} -> {o64:.1f}'+(' (ticks pay)' if o64-o16>=5 else ''))
    (OUT/'COMPARE.md').write_text('\n'.join(L)+'\n');print('\n'.join(L))


def confirm():
    from scipy.stats import fisher_exact,mannwhitneyu
    res=results('confirm');recipe=json.loads((OUT/'CHOICE.json').read_text())['recipe'];S=CONFIRM_SEEDS
    cells=[c for c in CONFIRM_CELLS if all((c,recipe,s) in res for s in S)];mean=lambda v:sum(v)/len(v)
    ood=lambda c:[res[(c,recipe,s)]['ood'].get('16',res[(c,recipe,s)]['ood'].get('None')) for s in S]
    bound=lambda c:[res[(c,recipe,s)]['id']>=90 for s in S]
    L=['# Recall memory: phase 3 confirmation (seeds 5-14)',f'Recipe {recipe}; protocol and rules: `scripts/recall_memory.py`.','',
       '| Cell | Bound | ID | OOD at 16 | OOD of bound runs | Mann-Whitney p (OOD > Dans) |','|---|---:|---:|---:|---:|---:|']
    for c in cells:
        ob=[o for o,b in zip(ood(c),bound(c)) if b];mw=mannwhitneyu(ood(c),ood('Dans'),alternative='greater').pvalue if c!='Dans' and 'Dans' in cells else None
        L.append(f"| {c} | {sum(bound(c))}/10 | {mean([res[(c,recipe,s)]['id'] for s in S]):.1f} | {mean(ood(c)):.1f} | {mean(ob) if ob else float('nan'):.1f} | "+(f'{mw:.3f}' if mw is not None else '-')+' |')
    L+=['','## Rule outcomes','']
    def beats(a,b):va,vb=ood(a),ood(b);return mean(va)-mean(vb)>=5 and sum(x>y for x,y in zip(va,vb))>=8
    if 'Dans' in cells:
        for c in ('CTsq','CTfull'):
            if c in cells:L.append(f'- **{c} OOD win over Dans:** '+('confirmed' if beats(c,'Dans') else 'not confirmed')+f' (mean {mean(ood(c)):.1f} vs {mean(ood("Dans")):.1f}, higher on {sum(x>y for x,y in zip(ood(c),ood("Dans")))} of 10)')
        for c in cells:
            if c!='Dans':
                p=fisher_exact([[sum(bound(c)),10-sum(bound(c))],[sum(bound('Dans')),10-sum(bound('Dans'))]],alternative='greater')[1]
                L.append(f'- {c} binds more reliably than Dans: {"yes" if p<0.05 else "no"} ({sum(bound(c))}/10 vs {sum(bound("Dans"))}/10, p = {p:.3f})')
        sq=[c for c in SYNC_QUERY if c in cells]
        if len(sq)==3:
            k=sum(sum(bound(c)) for c in sq);d=sum(bound('Dans'));p=fisher_exact([[k,30-k],[d,10-d]],alternative='greater')[1]
            L.append(f'- **Synchronization helps binding (sync-query cells pooled vs Dans):** {"yes" if p<0.05 else "no"} ({k}/30 vs {d}/10, p = {p:.3f})')
    if 'T8' in cells:
        for c in cells:
            if c!='T8':L.append(f'- {c} against T8: '+('beats T8' if beats(c,'T8') else 'T8 beats it' if beats('T8',c) else 'neither')+f' (OOD {mean(ood(c)):.1f} vs {mean(ood("T8")):.1f}; bound {sum(bound(c))} vs {sum(bound("T8"))})')
    (OUT/'CONFIRM.md').write_text('\n'.join(L)+'\n');print('\n'.join(L))


LR_CELLS=('T8','Dans','CTsq','CTsqS');LRS=(3e-4,1e-3,2e-3)


def lr_check():
    from scipy.stats import fisher_exact
    recipe=json.loads((OUT/'CHOICE.json').read_text())['recipe'];mean=lambda v:sum(v)/len(v)
    def run(phase,c,lr,s):
        f=OUT/(f'compare_{c}_{recipe}_seed{s}.json' if phase=='lr' and lr==1e-3 else f'confirm_{c}_{recipe}_seed{s}.json' if lr==1e-3
               else f'{phase}_{c}_{recipe}_lr{lr:g}_seed{s}.json')
        return json.loads(f.read_text()) if f.exists() else None
    o16=lambda r:r['ood'].get('16',r['ood'].get('None'))
    L=['# Recall memory: phase 4 learning-rate check','Protocol and rules: `scripts/recall_memory.py`.','','## Tuning (seeds 0-4)','',
       '| Cell | '+' | '.join(f'lr {lr:g}: bound / OOD' for lr in LRS)+' | Best |','|---|'+'---:|'*len(LRS)+'---|']
    best={}
    for c in LR_CELLS:
        cols=[];score={}
        for lr in LRS:
            rs=[run('lr',c,lr,s) for s in COMPARE_SEEDS]
            if all(rs):b=sum(r['id']>=90 for r in rs);o=mean([o16(r) for r in rs]);score[lr]=(b,o,lr==1e-3);cols.append(f'{b}/5 / {o:.1f}')
            else:cols.append('-')
        if len(score)==len(LRS):best[c]=max(score,key=lambda k:score[k])
        L.append(f'| {c} | '+' | '.join(cols)+f" | {best.get(c,'-')} |")
    if len(best)<len(LR_CELLS):(OUT/'LR_CHECK.md').write_text('\n'.join(L)+'\n');print('\n'.join(L));return
    json.dump({c:best[c] for c in LR_CELLS},open(OUT/'BEST_LR.json','w'));L+=['',f'Best lr: {best}']
    if all(v==1e-3 for v in best.values()):L.append('Every best lr is 1e-3: the phase-3 results stand as the tuned comparison.')
    else:
        S=CONFIRM_SEEDS;rs={c:[run('tuned',c,best[c],s) for s in S] for c in LR_CELLS}
        missing=[c for c in LR_CELLS if not all(rs[c])]
        if missing:L.append(f'Tuned runs pending for: {missing}')
        else:
            ood={c:[o16(r) for r in rs[c]] for c in LR_CELLS};bound={c:sum(r['id']>=90 for r in rs[c]) for c in LR_CELLS}
            L+=['','## At tuned learning rates (seeds 5-14)','','| Cell | lr | Bound | OOD at 16 |','|---|---:|---:|---:|']
            L+=[f'| {c} | {best[c]:g} | {bound[c]}/10 | {mean(ood[c]):.1f} |' for c in LR_CELLS]
            win=mean(ood['CTsq'])-mean(ood['Dans'])>=5 and sum(x>y for x,y in zip(ood['CTsq'],ood['Dans']))>=8
            fp=lambda k,n,d:fisher_exact([[k,n-k],[d,10-d]],alternative='greater')[1]
            pooled=fp(bound['CTsq']+bound['CTsqS'],20,bound['Dans'])
            L+=['','## Rule outcomes','',f"- CTsq OOD win over Dans: {'holds' if win else 'does not hold'} (higher on {sum(x>y for x,y in zip(ood['CTsq'],ood['Dans']))} of 10)"]
            L+=[f"- {c} binds more reliably than Dans: {'yes' if fp(bound[c],10,bound['Dans'])<0.05 else 'no'} (p = {fp(bound[c],10,bound['Dans']):.3f})" for c in ('T8','CTsq','CTsqS')]
            L+=[f"- Synchronization helps binding (CTsq + CTsqS vs Dans): {'yes' if pooled<0.05 else 'no'} (p = {pooled:.3f})",
                f"- **The synchronization result {'survives' if win and pooled<0.05 else 'does not survive'} tuning.**"]
    (OUT/'LR_CHECK.md').write_text('\n'.join(L)+'\n');print('\n'.join(L))


REPLICATE_CELLS=('T8','Dans','CTsqS');REPLICATE_SEEDS=tuple(range(15,25))


def replicate():
    from scipy.stats import fisher_exact
    recipe=json.loads((OUT/'CHOICE.json').read_text())['recipe'];mean=lambda v:sum(v)/len(v)
    get=lambda ph,c,S:[json.loads(f.read_text()) if (f:=OUT/f'{ph}_{c}_{recipe}_seed{s}.json').exists() else None for s in S]
    rs={c:get('replicate',c,REPLICATE_SEEDS) for c in REPLICATE_CELLS}
    L=['# Recall memory: phase 5 replication (seeds 15-24)','Protocol and rules: `scripts/recall_memory.py`.','',
       '| Cell | Bound | ID | OOD at 16 | OOD of bound runs | Updates to 90% (bound runs) |','|---|---:|---:|---:|---:|---:|']
    done=[c for c in REPLICATE_CELLS if all(rs[c])]
    o16=lambda r:r['ood'].get('16',r['ood'].get('None'))
    for c in done:
        b=[r for r in rs[c] if r['id']>=90]
        L.append(f"| {c} | {len(b)}/10 | {mean([r['id'] for r in rs[c]]):.1f} | {mean([o16(r) for r in rs[c]]):.1f} | "
                 f"{mean([o16(r) for r in b]) if b else float('nan'):.1f} | {mean([r['updates_to_90'] for r in b]) if b else float('nan'):.0f} |")
    if 'Dans' in done and 'CTsqS' in done:
        k=lambda c,R:sum(r['id']>=90 for r in R);fp=lambda a,n,d,m:fisher_exact([[a,n-a],[d,m-d]],alternative='greater')[1]
        ka,kd=k('CTsqS',rs['CTsqS']),k('Dans',rs['Dans']);p=fp(ka,10,kd,10)
        oa,od=[o16(r) for r in rs['CTsqS']],[o16(r) for r in rs['Dans']];hi=sum(x>y for x,y in zip(oa,od))
        L+=['','## Rule outcomes','',f"- **Primary, CTsqS binds more reliably than Dans:** {'yes, replicated' if p<0.05 else 'no, not replicated'} ({ka}/10 vs {kd}/10, p = {p:.3f})",
            f"- Secondary, CTsqS OOD win over Dans: {'yes' if mean(oa)-mean(od)>=5 and hi>=8 else 'no'} (mean {mean(oa):.1f} vs {mean(od):.1f}, higher on {hi} of 10)"]
        pa=get('confirm','CTsqS',CONFIRM_SEEDS);pd=get('confirm','Dans',CONFIRM_SEEDS)
        if all(pa) and all(pd):
            ka2,kd2=ka+k('CTsqS',pa),kd+k('Dans',pd);L.append(f'- Reported, seeds 5-24 pooled: CTsqS {ka2}/20 vs Dans {kd2}/20, p = {fp(ka2,20,kd2,20):.4f}')
        if 'T8' in done:
            kt=k('T8',rs['T8']);L.append(f"- Reported, T8: {kt}/10 bound; T8 vs CTsqS p = {fp(kt,10,ka,10):.3f}, T8 vs Dans p = {fp(kt,10,kd,10):.4f}")
    (OUT/'REPLICATE.md').write_text('\n'.join(L)+'\n');print('\n'.join(L))


W256_CELLS=('T8','Dans','CTsqS');W256_LRS=(5e-4,1e-3)


def w256():
    from scipy.stats import fisher_exact
    recipe=json.loads((OUT/'CHOICE.json').read_text())['recipe'];mean=lambda v:sum(v)/len(v);o16=lambda r:r['ood'].get('16',r['ood'].get('None'))
    get=lambda ph,c,lr,S:[json.loads(f.read_text()) if (f:=OUT/f'{ph}_{c}_{recipe}_lr{lr:g}_seed{s}.json').exists() else None for s in S]
    L=['# Recall memory: phase 6, width 256','Protocol and rules: `scripts/recall_memory.py`.','','## Tuning (seeds 0-4)','',
       '| Cell | '+' | '.join(f'lr {lr:g}: bound / OOD' for lr in W256_LRS)+' | Best |','|---|'+'---:|'*len(W256_LRS)+'---|'];best={}
    for c in W256_CELLS:
        score={};cols=[]
        for lr in W256_LRS:
            rs=get('w256',c,lr,COMPARE_SEEDS)
            if all(rs):b=sum(r['id']>=90 for r in rs);o=mean([o16(r) for r in rs]);score[lr]=(b,o,lr==1e-3);cols.append(f'{b}/5 / {o:.1f}')
            else:cols.append('-')
        if len(score)==len(W256_LRS):best[c]=max(score,key=lambda k:score[k])
        L.append(f'| {c} | '+' | '.join(cols)+f" | {best.get(c,'-')} |")
    if len(best)==len(W256_CELLS):
        (OUT/'BEST_LR_W256.json').write_text(json.dumps(best)+'\n');rs={c:get('w256test',c,best[c],CONFIRM_SEEDS) for c in W256_CELLS}
        done=[c for c in W256_CELLS if all(rs[c])]
        if done:L+=['','## Test (seeds 5-14, best lr)','','| Cell | lr | Bound | OOD at 16 | OOD of bound runs |','|---|---:|---:|---:|---:|']
        for c in done:
            b=[r for r in rs[c] if r['id']>=90];L.append(f"| {c} | {best[c]:g} | {len(b)}/10 | {mean([o16(r) for r in rs[c]]):.1f} | {mean([o16(r) for r in b]) if b else float('nan'):.1f} |")
        if 'Dans' in done and 'CTsqS' in done:
            k=lambda c:sum(r['id']>=90 for r in rs[c]);p=fisher_exact([[k('CTsqS'),10-k('CTsqS')],[k('Dans'),10-k('Dans')]],alternative='greater')[1]
            oa,od=[o16(r) for r in rs['CTsqS']],[o16(r) for r in rs['Dans']];hi=sum(x>y for x,y in zip(oa,od))
            L+=['','## Rule outcomes','',f"- **Primary, CTsqS binds more reliably than Dans at width 256:** {'yes, holds' if p<0.05 else 'no'} ({k('CTsqS')}/10 vs {k('Dans')}/10, p = {p:.3f})",
                f"- Secondary, CTsqS OOD win over Dans: {'yes' if mean(oa)-mean(od)>=5 and hi>=8 else 'no'} (mean {mean(oa):.1f} vs {mean(od):.1f}, higher on {hi} of 10)"]
            if 'T8' in done:L.append(f"- Reported, T8 at width 256: {k('T8')}/10 bound; width 128 at 1e-3 over 25 seeds: CTsqS 19/25, Dans 4/25, T8 23/25")
    (OUT/'W256.md').write_text('\n'.join(L)+'\n');print('\n'.join(L))


CONTROL_SEEDS=tuple(range(5,25))


def logrank(a,b):
    """Two-sided log-rank test on (updates_to_90 or None, budget) lists; returns (z, p), z > 0 when a binds faster."""
    from scipy.stats import norm
    ta=[(t,1) if t else (B,0) for t,B in a];tb=[(t,1) if t else (B,0) for t,B in b];O=E=V=0.0
    for t in sorted({x for x,e in ta+tb if e}):
        na=sum(x>=t for x,_ in ta);nb=sum(x>=t for x,_ in tb);da=sum(x==t and e for x,e in ta);d=da+sum(x==t and e for x,e in tb);n=na+nb
        if n>1:O+=da;E+=d*na/n;V+=d*(na/n)*(1-na/n)*(n-d)/(n-1)
    if V==0:return 0.0,1.0
    z=(O-E)/V**0.5;return z,2*norm.sf(abs(z))


def control():
    from scipy.stats import fisher_exact
    recipe=json.loads((OUT/'CHOICE.json').read_text())['recipe'];S=CONTROL_SEEDS;mean=lambda v:sum(v)/len(v)
    def runs(c):
        fs=[OUT/(f'control_{c}_{recipe}_seed{s}.json' if c not in ('Dans','CTsqS','T8') else (f'confirm_{c}_{recipe}_seed{s}.json' if s<15 else f'replicate_{c}_{recipe}_seed{s}.json')) for s in S]
        return [json.loads(f.read_text()) for f in fs] if all(f.exists() for f in fs) else None
    cells=('T8','Dans','CTsqS','DansS','DansT4','CTsq1S','CTsqST4');R={c:runs(c) for c in cells};done=[c for c in cells if R[c]]
    k=lambda c:sum(r['id']>=90 for r in R[c]);fp=lambda a,b:fisher_exact([[k(a),20-k(a)],[k(b),20-k(b)]],alternative='greater')[1]
    L=['# Recall memory: phase 7 controls (seeds 5-24)','Protocol and rules: `scripts/recall_memory.py`.','',
       '| Cell | Eval ticks | Bound | ID | Updates to 90% (bound runs) |','|---|---:|---:|---:|---:|']
    for c in done:
        b=[r for r in R[c] if r['id']>=90];L.append(f"| {c} | {R[c][0].get('eval_ticks',16 if c!='T8' else '-')} | {len(b)}/20 | {mean([r['id'] for r in R[c]]):.1f} | {mean([r['updates_to_90'] for r in b]) if b else float('nan'):.0f} |")
    tests=[('S1','CTsqS','DansS'),('B1','DansT4','Dans'),('S2','CTsqS','CTsq1S'),('B2','CTsqST4','DansT4')]
    run=[(n,a,b,fp(a,b)) for n,a,b in tests if a in done and b in done]
    if run:
        ps=sorted(range(len(run)),key=lambda i:run[i][3]);adj=[0.0]*len(run);m=len(run);prev=0
        for j,i in enumerate(ps):prev=max(prev,min(1,(m-j)*run[i][3]));adj[i]=prev
        L+=['','## Rule outcomes (one-sided Fisher; Holm-adjusted over the primary tests run so far)','']
        for (n,a,b,p),q in zip(run,adj):
            z,lp=logrank([(r['updates_to_90'],r['budget']) for r in R[a]],[(r['updates_to_90'],r['budget']) for r in R[b]])
            L.append(f'- **{n}: {a} binds more reliably than {b}:** {"yes" if q<0.05 else "no"} ({k(a)}/20 vs {k(b)}/20, p = {p:.4f}, Holm {q:.4f}; log-rank z = {z:.2f}, p = {lp:.4f})')
    if 'DansS' in done and 'Dans' in done:L.append(f"- Reported: DansS against Dans: {k('DansS')}/20 vs {k('Dans')}/20, p = {fp('DansS','Dans'):.4f}")
    if 'DansS' in done and 'DansT4' in done and not (OUT/'STAGE2.json').exists():  # the stage-2 cells, by the stage-1 rules
        q=dict(zip([n for n,*_ in run],adj));stage2=(['CTsq1S'] if q['S1']<0.05 else [])+(['CTsqST4'] if q['B1']<0.05 else [])
        (OUT/'STAGE2.json').write_text(json.dumps({'S1_holm':q['S1'],'B1_holm':q['B1'],'cells':stage2})+'\n')
    if 'DansT4' in done:L.append(f"- Reported: DansT4 ID at 16 ticks, mean {mean([r['id_16'] for r in R['DansT4']]):.1f}")
    (OUT/'CONTROL.md').write_text('\n'.join(L)+'\n');print('\n'.join(L))


def control2():
    """Phase 8 (second review), by the rules in the docstring: six primary tests, Holm over all six."""
    from scipy.stats import fisher_exact
    recipe=json.loads((OUT/'CHOICE.json').read_text())['recipe'];S=CONTROL_SEEDS;mean=lambda v:sum(v)/len(v)
    def path(c,s):
        if c in ('Dans','CTsqS','T8'):return OUT/(f'confirm_{c}_{recipe}_seed{s}.json' if s<15 else f'replicate_{c}_{recipe}_seed{s}.json')
        if c in ('DansS','DansT4','CTsq1S'):return OUT/f'control_{c}_{recipe}_seed{s}.json'
        return OUT/f'control2_{c}_{recipe}_seed{s}.json'
    def runs(c):
        fs=[path(c,s) for s in S];return [json.loads(f.read_text()) for f in fs] if all(f.exists() for f in fs) else None
    cells=('T8','Dans','CTsqS','DansS','CTsq1S','DansT4','CTsq','CTsq0S','CTsqMS','CTsqM0S','DansF','DansT2');R={c:runs(c) for c in cells};done=[c for c in cells if R[c]]
    k=lambda c:sum(r['id']>=90 for r in R[c]);fp=lambda a,b:fisher_exact([[k(a),20-k(a)],[k(b),20-k(b)]],alternative='greater')[1]
    L=['# Recall memory: phase 8, second-review controls (seeds 5-24)','Protocol and rules: `scripts/recall_memory.py`.','',
       '| Cell | Eval ticks | Bound | ID | OOD of bound runs | Updates to 90% (bound runs) |','|---|---:|---:|---:|---:|---:|']
    for c in done:
        b=[r for r in R[c] if r['id']>=90];at=str(R[c][0].get('eval_ticks') or 16)
        ood=mean([r['ood'].get(at,r['ood'].get('16',next(iter(r['ood'].values())))) for r in b]) if b else float('nan')
        L.append(f"| {c} | {R[c][0].get('eval_ticks') or '-'} | {len(b)}/20 | {mean([r['id'] for r in R[c]]):.1f} | {ood:.1f} | {mean([r['updates_to_90'] for r in b]) if b else float('nan'):.0f} |")
    tests=[('F1','CTsq','Dans'),('A1','CTsqS','CTsq0S'),('A2','CTsqS','CTsqMS'),('A3','CTsqS','CTsqM0S'),('R1','DansF','Dans'),('R2','DansT2','Dans')]
    if all(a in done and b in done for _,a,b in tests):
        raw=[fp(a,b) for _,a,b in tests];order=sorted(range(6),key=lambda i:raw[i]);adj=[0.0]*6;prev=0
        for j,i in enumerate(order):prev=max(prev,min(1,(6-j)*raw[i]));adj[i]=prev
        q={n:adj[i] for i,(n,_,_) in enumerate(tests)}
        L+=['','## Rule outcomes (one-sided Fisher exact; Holm over the six primary tests)','']
        for (n,a,b),p,h in zip(tests,raw,adj):
            z,lp=logrank([(r['updates_to_90'],r['budget']) for r in R[a]],[(r['updates_to_90'],r['budget']) for r in R[b]])
            L.append(f'- **{n}: {a} binds more reliably than {b}:** {"yes" if h<0.05 else "no"} ({k(a)}/20 vs {k(b)}/20, p = {p:.4f}, Holm {h:.4f}; log-rank z = {z:.2f}, p = {lp:.4f})')
        A=[q[x]<0.05 for x in ('A1','A2','A3')]
        verdict=('temporal second-order synchronization' if all(A) else 'pairwise products of the state, not their accumulation over ticks' if not A[0]
                 else 'a learned nonlinear query feature, not the products specifically')
        L+=['',f'- **Attribution (fixed rule):** the binding gain is attributed to {verdict}.']
        for n,c in (('R1','DansF'),('R2','DansT2')):
            closes=q[n]<0.05 and fp('CTsqS',c)>=0.05
            L.append(f"- **{c} closes the gap:** {'yes' if closes else 'no'} ({n} Holm {q[n]:.4f}; CTsqS > {c} unadjusted p = {fp('CTsqS',c):.4f})")
        if q['F1']>=0.05:L.append('- F1 fails: the synchronization query is not shown to help without the sink; the result is the combination\'s.')
        from scipy.stats import fisher_exact as fe
        L.append(f"- Reported: CTsqS against CTsq, two-sided: {k('CTsqS')}/20 vs {k('CTsq')}/20, p = {fe([[k('CTsqS'),20-k('CTsqS')],[k('CTsq'),20-k('CTsq')]])[1]:.4f}")
    (OUT/'CONTROL2.md').write_text('\n'.join(L)+'\n');print('\n'.join(L))


def newcombe(x1,n1,x2,n2,z=1.6448536):
    """90% (default) Newcombe hybrid score interval for p1 - p2."""
    def wilson(x,n):
        p=x/n;c=(p+z*z/(2*n))/(1+z*z/n);h=z*((p*(1-p)/n+z*z/(4*n*n))**0.5)/(1+z*z/n);return c-h,c+h
    (l1,u1),(l2,u2)=wilson(x1,n1),wilson(x2,n2);d=x1/n1-x2/n2;p1,p2=x1/n1,x2/n2
    return d-((p1-l1)**2+(u2-p2)**2)**0.5,d+((u1-p1)**2+(p2-l2)**2)**0.5


def control3():
    """Phase 9 (third review), by the rules in the docstring."""
    from scipy.stats import fisher_exact
    recipe=json.loads((OUT/'CHOICE.json').read_text())['recipe'];mean=lambda v:sum(v)/len(v)
    def path(c,s):
        if c in ('Dans','CTsqS','T8') and s<25:return OUT/(f'confirm_{c}_{recipe}_seed{s}.json' if s<15 else f'replicate_{c}_{recipe}_seed{s}.json')
        if c in ('CTsq','CTsq0S','CTsqMS') and s<25:return OUT/f'control2_{c}_{recipe}_seed{s}.json'
        return OUT/f'control3_{c}_{recipe}_seed{s}.json'
    def runs(c,seeds):
        fs=[path(c,s) for s in seeds];return [json.loads(f.read_text()) for f in fs] if all(f.exists() for f in fs) else None
    S20,S80,S60=tuple(range(5,25)),tuple(range(5,85)),tuple(range(25,85))
    k=lambda rs:sum(r['id']>=90 for r in rs)
    fp=lambda a,b:fisher_exact([[k(a),len(a)-k(a)],[k(b),len(b)-k(b)]],alternative='greater')[1]
    def holm(ps):
        order=sorted(range(len(ps)),key=lambda i:ps[i]);adj=[0.0]*len(ps);prev=0
        for j,i in enumerate(order):prev=max(prev,min(1,(len(ps)-j)*ps[i]));adj[i]=prev
        return adj
    L=['# Recall memory: phase 9, third-review controls','Protocol and rules: `scripts/recall_memory.py`.','','| Cell | Seeds | Bound | ID | Updates to 90% (bound runs) |','|---|---|---:|---:|---:|']
    R={c:runs(c,S20) for c in ('Dans','CTsqS','CTsqMS','DansK2','DansK4','CTsqMSu','CTsqFSu','CTsqMSw')}
    R80={c:runs(c,S80) for c in ('CTsqS','CTsq0S','CTsq')}
    for name,d,lab in ((R,R,'5-24'),(R80,R80,'5-84')):
        for c,rs in d.items():
            if rs:b=[r for r in rs if r['id']>=90];L.append(f"| {c} | {lab} | {len(b)}/{len(rs)} | {mean([r['id'] for r in rs]):.1f} | {mean([r['updates_to_90'] for r in b]) if b else float('nan'):.0f} |")
    T=[('T1','DansK2','Dans'),('T2','DansK4','Dans'),('M1','CTsqS','CTsqMSu'),('M2','CTsqS','CTsqFSu'),('M3','CTsqS','CTsqMSw')]
    if all(R[a] and R[b] for _,a,b in T):
        raw=[fp(R[a],R[b]) for _,a,b in T];adj=holm(raw);q={n:h for (n,_,_),h in zip(T,adj)}
        L+=['','## Family T (one-sided Fisher exact; Holm over five)','']
        for (n,a,b),p,h in zip(T,raw,adj):
            z,lp=logrank([(r['updates_to_90'],r['budget']) for r in R[a]],[(r['updates_to_90'],r['budget']) for r in R[b]])
            L.append(f'- **{n}: {a} binds more reliably than {b}:** {"yes" if h<0.05 else "no"} ({k(R[a])}/20 vs {k(R[b])}/20, p = {p:.4f}, Holm {h:.4f}; log-rank z = {z:.2f}, p = {lp:.4f})')
        for n,c in (('T1','DansK2'),('T2','DansK4')):
            if q[n]<0.05:L.append(f"- {c}: Dans's failure attributed (at least in part) to backpropagating through many ticks; gap {'closes' if fp(R['CTsqS'],R[c])>=0.05 else 'does not close'} (CTsqS > {c} p = {fp(R['CTsqS'],R[c]):.4f})")
        if not (q['T1']<0.05 or q['T2']<0.05):L.append("- Truncation does not rescue Dans: its failure is not shown to come from backpropagating through many ticks.")
        M=[q[x]<0.05 for x in ('M1','M2','M3')]
        L.append('- **Products specifically:** '+('stands (M1, M2, M3 hold)' if all(M) else 'withdrawn: the gap over the learned feature is attributed (at least in part) to its scale' if not (M[0] and M[1]) else 'gap attributed to the zero-initialized query projection (only M3 fails)'))
    if all(R80.values()):
        E=[('E1','CTsqS','CTsq0S','accumulation'),('E2','CTsqS','CTsq','the sink')];raw=[fp(R80[a],R80[b]) for _,a,b,_ in E];adj=holm(raw)
        L+=['','## Family E (80 seeds; one-sided Fisher exact, Holm over two; 90% Newcombe intervals, margin 15 points)','']
        for (n,a,b,what),p,h in zip(E,raw,adj):
            lo,hi=newcombe(k(R80[a]),80,k(R80[b]),80);d=(k(R80[a])-k(R80[b]))/80
            if h<0.05:v=f'{what} adds ({100*d:+.1f} points, 90% CI {100*lo:+.1f} to {100*hi:+.1f})'
            elif hi<0.15:v=f'{what} adds less than 15 points ({100*d:+.1f}, 90% CI {100*lo:+.1f} to {100*hi:+.1f})'
            else:v=f'the data cannot separate the contribution of {what} from zero or from 15 points ({100*d:+.1f}, 90% CI {100*lo:+.1f} to {100*hi:+.1f})'
            L.append(f'- **{n}:** {k(R80[a])}/80 vs {k(R80[b])}/80, p = {p:.4f}, Holm {h:.4f}: {v}')
        n60={c:runs(c,S60) for c in ('CTsqS','CTsq0S','CTsq')}
        if all(n60.values()):
            for n,a,b,_ in E:L.append(f'- Reported, seeds 25-84 only, {n}: {k(n60[a])}/60 vs {k(n60[b])}/60, p = {fp(n60[a],n60[b]):.4f}')
    (OUT/'CONTROL3.md').write_text('\n'.join(L)+'\n');print('\n'.join(L))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=('screen','compare','confirm','lr','tuned','replicate','w256','w256test','control','control2','probe','control3'),default='screen');p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--runs',nargs='*',default=[]);p.add_argument('--time');p.add_argument('--summarize',action='store_true');a=p.parse_args()
    if a.summarize:
        choose()
        if (OUT/'CHOICE.json').exists() and any(OUT.glob('compare_*.json')):compare()
        if any(OUT.glob('confirm_*.json')):confirm()
        if any(OUT.glob('lr_*.json')):lr_check()
        if any(OUT.glob('replicate_*.json')):replicate()
        if any(OUT.glob('w256_*.json')):w256()
        if any(OUT.glob('control_*.json')):control()
        if any(OUT.glob('control2_*.json')):control2()
        if any(OUT.glob('control3_*.json')):control3()
        return
    os.environ.setdefault('CUDA_VISIBLE_DEVICES',str(a.gpu))
    import torch;device=torch.device('cuda')
    if a.time:c,r,*w=a.time.split(':');train(c,r,0,'w256' if w else 'screen',device,timing=True);return
    for x in a.runs:
        c,r,s,*l=x.split(':');train(c,r,int(s),a.phase,device,lr=float(l[0]) if l else 1e-3)


if __name__=='__main__':main()
