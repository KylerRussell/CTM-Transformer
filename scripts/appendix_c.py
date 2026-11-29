"""Appendix C, step 2: each test's rules commit against the start of its first run. Run scripts/rule_commits.py first."""
import json,glob,os,re,subprocess,datetime as dt
from pathlib import Path
SP=Path('research/results/appendix_c');C=json.load(open(SP/'rule_commits.json'))
U=lambda t:dt.datetime.fromtimestamp(t,dt.timezone.utc)
def commit(script,block):
    if script=='reference_ctm':return '6e3430e','2026-11-23T03:34'
    if script=='rdt_recipe':return 'e4ee3d1','2026-10-08T17:58'
    for k,h,d,_ in C[f'scripts/{script}.py']:
        if k==block:return h,d
def res(pattern):  # results with recorded seconds: start = mtime - seconds
    out=[]
    for f in glob.glob(pattern):
        try:r=json.load(open(f))
        except Exception:continue
        if isinstance(r,dict) and 'seconds' in r:out.append(os.path.getmtime(f)-r['seconds'])
    return out
def runs(pattern):  # training runs: run.json created_utc
    out=[]
    for d in glob.glob(pattern):
        f=Path(d)/'run.json'
        if f.exists():out.append(dt.datetime.fromisoformat(json.load(open(f))['created_utc'].replace('Z','+00:00')).timestamp())
    return out
def mtimes(pattern):return [os.path.getmtime(f) for f in glob.glob(pattern)]
R='research/results/';W='research/runs/';PT=R+'parity_ticks/'
def pt(*cells):return [x for c in cells for x in res(PT+f'{c}_seed*.json')]
TESTS=[
 ('LM','CTfull against Dans','ctm_transformer_study',1,lambda:runs(W+'ctm_transformer/CTfull_*'),'run'),
 ('LM','Ablations CTsq, CTnlm, CTso','ctm_transformer_study',2,lambda:runs(W+'ctm_transformer/CTsq_lr0.002*')+runs(W+'ctm_transformer/CTnlm_*')+runs(W+'ctm_transformer/CTso_*'),'run'),
 ('LM','Dans and the Transformers (recipe study)','rdt_recipe',1,lambda:runs(W+'rdt_recipe/*'),'run'),
 ('LM','CTsqS; CTM loss (CTsqL)','ctm_transformer_study',3,lambda:runs(W+'ctm_transformer/CTsqS_*')+runs(W+'ctm_transformer/CTsqL_lr0.002')+runs(W+'ctm_transformer/CTsqL_lr0.002_s2'),'run'),
 ('LM','CTM loss fixes (pilots, CTsqLD)','ctm_transformer_study',4,lambda:runs(W+'ctm_transformer/*_pilot')+runs(W+'ctm_transformer/CTsqLD_lr0.002')+runs(W+'ctm_transformer/CTsqLD_lr0.002_s2'),'run'),
 ('LM','Homeostasis (CTsqH)','ctm_transformer_study',5,lambda:runs(W+'ctm_transformer/CTsqH_*'),'run'),
 ('LM','Learning-rate grid','lm_revision',1,lambda:[x for lr in ('0.001','0.0014','0.0028','0.004') for x in runs(W+f'revision/*_lr{lr}_s1234')],'run'),
 ('LM','Five seeds, TOST; T8x; T20','lm_revision',2,lambda:runs(W+'revision/*_lr0.002_s[345]')+runs(W+'revision/T20_lr0.002_s2')+runs(W+'revision/T8x_*'),'run'),
 ('LM','Adaptive compute, calibration (ECE)','exit_calibration',1,lambda:mtimes(R+'exit_calibration/*.json'),'first result written'),
 ('LM','Per-token budgets (label-ranked)','per_token_pilot',1,lambda:runs(W+'per_token_pilot/*_sampler_s*')+runs(W+'per_token_pilot/*_pertoken_s*')+runs(W+'per_token_pilot/*_fast_s*'),'run'),
 ('LM','Per-token budgets (label-free)','per_token_pilot',2,lambda:runs(W+'per_token_pilot/*_entropy_s*'),'run'),
 ('LM','Tick contribution (FiLM, MTP, deeper ticks)','tick_contribution',1,lambda:runs(W+'per_token_pilot/*_film_s*')+runs(W+'per_token_pilot/*_mtp_s*')+runs(W+'per_token_pilot/*_m32_s*'),'run'),
 ('LM','Selective prediction (AUROC)','lm_selective',1,lambda:mtimes(R+'lm_selective/*.json'),'first result written'),
 ('Algorithmic','CMM-style task grid','cmm_tasks',1,lambda:res(R+'cmm_tasks/*.json'),'run'),
 ('Algorithmic','Parity: base cells','parity_ticks',1,lambda:pt('Dans','CTsq','CTsqS'),'run'),
 ('Algorithmic','Parity: mean-32 ticks','parity_ticks',2,lambda:pt('Dans_m32','CTsq_m32'),'run'),
 ('Algorithmic','Parity: length curriculum','parity_ticks',3,lambda:pt('Dans_cur','CTsq_cur'),'run'),
 ('Algorithmic','Parity: Leon mechanisms','parity_ticks',4,lambda:pt('DansH','CTsqH','CTsqHS'),'run'),
 ('Algorithmic','Parity: progressive, monotone, length-scaled, width 256','parity_ticks',5,lambda:pt(*[f'{m}_{s}' for m in ('Dans','CTsq') for s in ('prog','mono','lent','w256')]),'run'),
 ('Algorithmic','Parity: width 256, lower lr','parity_ticks',6,lambda:pt('Dans_w256lr','CTsq_w256lr'),'run'),
 ('Algorithmic','Parity: length-scaled ticks + curriculum','parity_ticks',7,lambda:pt('Dans_lentcur','CTsq_lentcur'),'run'),
 ('Algorithmic','Parity: neuron-level activation','parity_ticks',8,lambda:pt('CTnlm_lent','CTnlmA_lent','CTnlmA'),'run'),
 ('Algorithmic','Parity: larger neuron-level models','parity_ticks',9,lambda:pt('CTnlmAm16_lent','CTnlmAm32_lent','CTnlmAh16_lent','CTnlmAm16h16_lent'),'run'),
 ('Algorithmic','Parity inside text','parity_in_text',1,lambda:res(R+'parity_in_text/*.json'),'run'),
 ('Algorithmic','Reasoning in text','reasoning_in_text',1,lambda:runs(W+'reasoning_in_text/*_r[12]'),'run'),
 ('Algorithmic','Reasoning in text, addition reliability','addition_reliability',1,lambda:[x for r in range(3,11) for x in runs(W+f'reasoning_in_text/*_sampler_r{r}')],'run'),
 ('Algorithmic','Reasoning mix','reasoning_mix',1,lambda:runs(W+'reasoning_mix/*'),'run'),
 ('Recall','Phase 1, recipe screen','recall_memory',1,lambda:res(R+'recall_memory/screen_*.json'),'run'),
 ('Recall','Phase 2, comparison','recall_memory',2,lambda:res(R+'recall_memory/compare_*.json'),'run'),
 ('Recall','Phase 3, confirmation (seeds 5-14)','recall_memory',3,lambda:res(R+'recall_memory/confirm_*.json'),'run'),
 ('Recall','Phase 4, learning-rate check','recall_memory',4,lambda:res(R+'recall_memory/lr_*.json')+res(R+'recall_memory/tuned_*.json'),'run'),
 ('Recall','Phase 5, replication (seeds 15-24)','recall_memory',5,lambda:res(R+'recall_memory/replicate_*.json'),'run'),
 ('Recall','Phase 6, width 256','recall_memory',6,lambda:res(R+'recall_memory/w256*.json'),'run'),
 ('Recall','Phase 7, controls','recall_memory',7,lambda:res(R+'recall_memory/control_*.json'),'run'),
 ('Recall','Recall in text','recall_in_text',1,lambda:runs(W+'recall_in_text/*'),'run'),
 ('Recall','Recall emergence','recall_speed',1,lambda:runs(W+'recall_speed/*'),'run'),
 ('Recall','Two-hop, screen','twohop_memory',1,lambda:res(R+'twohop_memory/screen_*.json'),'run'),
 ('Recall','Two-hop, recurrent screen','twohop_memory',4,lambda:res(R+'twohop_memory/rscreen_*.json'),'run'),
 ('Recall','Reference CTM (R1-R3)','reference_ctm',0,lambda:res(R+'reference_ctm/R*_seed*.json'),'run'),
 ('Recall','Probes','recall_probes',1,lambda:res(R+'recall_memory/probe_*.json'),'run'),
 ('Lifelong','Pilot (no replay)','lifelong',1,lambda:res(R+'lifelong/pilot_*.json'),'run'),
 ('Lifelong','Main stream','lifelong',2,lambda:res(R+'lifelong/stream_*.json'),'run'),
 ('Lifelong','Replay (pilot and main)','lifelong',3,lambda:res(R+'lifelong/replay_*.json'),'run'),
]
rows=[]
for fam,test,script,block,ev,kind in TESTS:
    h,d=commit(script,block);t=dt.datetime.fromisoformat(d+'+00:00');e=ev()
    first=U(min(e)) if e else None;ok=None if first is None else first>t
    rows.append({'family':fam,'test':test,'script':script,'commit':h,'rules':t.strftime('%Y-%m-%d %H:%M'),'first':first.strftime('%Y-%m-%d %H:%M') if first else None,'n':len(e),'kind':kind,'rules_first':ok,'lead_h':round((first-t).total_seconds()/3600,1) if first else None})
for r in rows:print(f"{'OK ' if r['rules_first'] else 'NO ' if r['rules_first'] is False else '?  '}{r['family']:11s} {r['test'][:48]:48s} {r['commit']} {r['rules']} -> {r['first']} ({r['lead_h']} h, n={r['n']}, {r['kind']})")
json.dump(rows,open(SP/'appendix_c.json','w'),indent=1)
