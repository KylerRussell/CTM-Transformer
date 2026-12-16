"""Pretrain one language-model arm on two GPUs (launch with torchrun --nproc_per_node 2).

    torchrun --nproc_per_node 2 -m scripts.pretrain --config research/configs/pretrain/<arm>.json

The run config names the family (transformer | rdt | ctm_lm), the model overrides
applied to the family's recipe, the depth sampler, and the training settings. An
RDT run may list CTM `mechanisms` (ctm_transformer/ctm_rdt.py); a CTM-LM run may
list `ctm_adaptations` (ctm_transformer/ctm_lm_adapt.py).
The run directory holds `run.json` (config, hashes, environment), `metrics.jsonl`
(rank 0), `latest.pt` (model, optimizer, step; written atomically every
`checkpoint_interval` steps) and periodic `step_XXXXXXX.pt` snapshots. A relaunch
resumes from `latest.pt`: data order and depths are functions of (seed, step),
so a resumed run sees exactly the batches and depths it would have seen.

Optional training settings: `eval_offset` (first validation window evaluated, so
that hyperparameter selection and the reported evaluation use disjoint windows),
`final_eval_windows` (a larger evaluation at the last step) and
`delete_checkpoint_on_complete`. A non-finite gradient norm ends the run with
`diverged.json` (a result, not a crash).

Per-token ticks (2026-11-02, research/PER_TOKEN_TICKS_DESIGN.md): a run with `per_token_ticks`
{difficulty_ticks, scale, jitter} gives every position its own tick budget. Each micro-batch first runs a
no-gradient pass at `difficulty_ticks`; each token's difficulty is its cross-entropy there. The tokens are ranked
within the micro-batch (quantile q), and position i gets 1 + round(scale * q_i) + j_i ticks, j_i ~ U{0..jitter}
(drawn from a generator seeded by seed, step, micro-batch and rank). The depth sampler is not used.
`signal` (2026-11-03): 'cross_entropy' (the default, as above) or 'entropy', the entropy of the 2-tick prediction,
which does not use the labels. Budgets set from the cross-entropy carry information about the target, and a model
that can sense its own budget learns to read it (research/CTM_TRANSFORMER_DESIGN.md, Stage B).
Span budgets (2026-11-05, scripts/reasoning_in_text.py): a run with `span_budgets` {scale, jitter} reads the data
manifest's `side` shards (uint16, aligned with the token shards: each problem token holds its problem's question
length q, other tokens 0). A problem position gets ceil(scale * q) + j ticks, j ~ U{0..jitter}; every other position
the step's sampler count. The budgets use the input only, never the labels.
"""
import argparse,contextlib,datetime,hashlib,json,os,time
from dataclasses import asdict,replace
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from ctm_transformer.ctm_lm import lm_config
from ctm_transformer.ctm_rdt import ctm_rdt_factory
from ctm_transformer.ctm_lm_adapt import adapted_factory
from ctm_transformer.rdt_recipe import recipe_factory
from ctm_transformer.hybrid_rdt import hybrid_factory
from ctm_transformer.ctm_transformer import ctm_transformer_factory
from ctm_transformer.depth_sampling import lognormal_poisson
from ctm_transformer.experiment import file_hash
from ctm_transformer.lm_scale import scaled_factory
from ctm_transformer.pretrain import OffloadedAdamW,TokenWindows,evaluate_lm,lr_at,micro_indices,set_lr,step_depth
from ctm_transformer.research import load_research_config

RECIPES={'transformer':'research/configs/presentation_control_v1/transformer_shuffled_seed23.json',
         'rdt':'research/configs/presentation_control_v1/recurrent_depth_shuffled_seed23.json',
         'ctm_lm':'research/configs/presentation_control_v1/ctm_shuffled_seed23.json'}
SOURCES=['scripts/pretrain.py','ctm_transformer/pretrain.py','ctm_transformer/lm_scale.py','ctm_transformer/positions.py','ctm_transformer/ctm_lm.py',
         'ctm_transformer/baselines.py','ctm_transformer/ctm_variants.py','ctm_transformer/depth_sampling.py','ctm_transformer/ctm_rdt.py','ctm_transformer/ctm_lm_adapt.py','ctm_transformer/rdt_recipe.py','ctm_transformer/hybrid_rdt.py','ctm_transformer/ctm_transformer.py']


def build_config(run,vocab):
    c,_=load_research_config(RECIPES[run['family']])
    if run['family']=='ctm_lm':c=lm_config(c)
    t=run['train'];over=dict(run['model']);over.setdefault('n_heads',over['d_model']//64)
    c=replace(c,vocab_size=vocab,seq_len=t['seq_len'],max_seq_len=t['seq_len'],use_positional_encoding=False,dtype='bfloat16',
              learning_rate=t['lr'],batch_size=t['micro_batch'],**over)
    if run['family']=='rdt':c=replace(c,max_thought_steps=run['eval_depth'],train_depth_min=run['eval_depth'],train_depth_max=run['eval_depth'])
    return c


def sampler_for(run):
    s=run.get('depth_sampler')
    if not s:return None
    assert s['kind']=='lognormal_poisson';return lognormal_poisson(s['mean'],s['sigma'],s['maximum'])


def per_token_budgets(model,x,y,spec,seed,step,micro,rank):
    """Tick budgets [B, S] from the model's own no-gradient loss at spec['difficulty_ticks'] (see the docstring)."""
    from torch.nn import functional as F
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        logits=model(x,max_thought_steps=spec['difficulty_ticks'])['logits']
        if spec.get('signal','cross_entropy')=='entropy':
            ce=torch.stack([-(lambda lp:(lp.exp()*lp).sum(-1))(logits[b].float().log_softmax(-1)) for b in range(len(x))])
        else:ce=torch.stack([F.cross_entropy(logits[b].float(),y[b],reduction='none') for b in range(len(x))])
    order=ce.flatten().argsort();q=torch.empty_like(ce.flatten());q[order]=torch.arange(len(order),device=ce.device,dtype=q.dtype)/max(1,len(order)-1)
    g=torch.Generator(device='cpu').manual_seed(((seed*1_000_003+step)*1009+micro)*31+rank)
    jitter=torch.randint(0,spec['jitter']+1,ce.shape,generator=g).to(ce.device)
    return 1+torch.round(spec['scale']*q.view_as(ce)).long()+jitter


def span_budgets(side,depth,spec,seed,step,micro,rank):
    """Tick budgets [B, S] from the question lengths in `side` (0 outside problems; see the docstring)."""
    g=torch.Generator(device='cpu').manual_seed(((seed*1_000_003+step)*1009+micro)*31+rank)
    jitter=torch.randint(0,spec['jitter']+1,side.shape,generator=g)
    return torch.where(side>0,torch.ceil(spec['scale']*side.float()).long()+jitter,torch.full_like(side,depth))


def atomic_save(payload,path):
    """Write to a temporary file, force it to disk, rename it into place, and force the rename to disk. Without the
    fsyncs a power cut can leave the renamed file empty (2026-11-25: a 0-byte latest.pt after a machine restart)."""
    tmp=path.with_suffix('.tmp');torch.save(payload,tmp);durable_replace(tmp,path)


def durable_replace(tmp,path):
    with open(tmp,'rb') as f:os.fsync(f.fileno())
    os.replace(tmp,path);d=os.open(Path(path).parent,os.O_RDONLY)
    try:os.fsync(d)
    finally:os.close(d)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--max-steps',type=int,help='stop early (smoke tests)')
    a=p.parse_args()
    distributed='RANK' in os.environ
    if distributed:dist.init_process_group('nccl')
    rank,world=(dist.get_rank(),dist.get_world_size()) if distributed else (0,1)
    device=torch.device(f'cuda:{int(os.environ.get("LOCAL_RANK",0))}');torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    # Compiled blocks run inside activation checkpoints; DDP-aware graph splitting would make the
    # recomputation save different tensors than the forward pass, so it is disabled.
    torch._dynamo.config.optimize_ddp=False;torch._dynamo.config.cache_size_limit=64
    run=json.loads(Path(a.config).read_text());t=run['train'];family=run['family']
    data=json.loads(Path(run['data']).read_text());root=Path(run['data']).parent
    out=Path(run['run_directory']);out.mkdir(parents=True,exist_ok=True)
    config=build_config(run,data['vocab_size']);sampler=sampler_for(run)
    torch.manual_seed(run['seed'])
    if run.get('mechanisms'):  # CTM-augmented RDT (ctm_transformer/ctm_rdt.py)
        assert family=='rdt';factory=ctm_rdt_factory(set(run['mechanisms']),t.get('checkpointing',False),t.get('backprop_steps'),t.get('compile',False),run.get('sync_pairs'))
    elif run.get('ctm_transformer') is not None:  # the CTM Transformer (ctm_transformer/ctm_transformer.py, 2026-10-14)
        assert family=='rdt';factory=ctm_transformer_factory(set(run['ctm_transformer']),run['rdt_recipe'],t.get('checkpointing',False),t.get('backprop_steps'),t.get('compile_ctm',False),run.get('ctm_options'))
    elif run.get('hybrid_mechanisms') is not None:  # RDT + CTM hybrids on a recipe (ctm_transformer/hybrid_rdt.py, 2026-10-12)
        assert family=='rdt';factory=hybrid_factory(set(run['hybrid_mechanisms']),run['rdt_recipe'],t.get('checkpointing',False),t.get('backprop_steps'),t.get('compile',False))
    elif run.get('rdt_recipe'):  # RDT recipe variants (ctm_transformer/rdt_recipe.py, 2026-10-08)
        assert family=='rdt';factory=recipe_factory(run['rdt_recipe'],t.get('checkpointing',False),t.get('backprop_steps'),t.get('compile',False))
    elif run.get('ctm_adaptations') is not None:  # CTM-LM with candidate fixes (ctm_transformer/ctm_lm_adapt.py)
        assert family=='ctm_lm';factory=adapted_factory(set(run['ctm_adaptations']),t.get('checkpointing',False),t.get('compile',False),run.get('unet_width'))
    else:factory=scaled_factory(family,t.get('checkpointing',False),t.get('backprop_steps'),t.get('compile',False))
    model=factory(config)
    if run.get('embedding_init_std'):torch.nn.init.normal_(model.token_embedding.weight,std=run['embedding_init_std'])  # input-embedding scale probe (2026-10-02)
    if run.get('init_from'):  # parameters copied from a trained checkpoint, by name prefix (tick-use tests, 2026-10-06)
        source=torch.load(run['init_from']['checkpoint'],map_location='cpu',weights_only=False)['model'];prefixes=tuple(run['init_from']['prefixes'])
        copied={k:v for k,v in source.items() if k.startswith(prefixes)};missing=[k for k in copied if k not in model.state_dict()]
        if missing or not copied:raise ValueError(f'init_from: nothing to copy or unknown keys {missing[:5]}')
        model.load_state_dict(copied,strict=False)
    for name,p in model.named_parameters():
        if name.startswith(tuple(run.get('freeze_prefixes',()))):p.requires_grad_(False)
    model=model.to(device)
    train=TokenWindows([root/s for s in data['train']],t['seq_len'],run['seed'],t.get('stagewise',False),t.get('data_windows'),t.get('data_epochs',1))  # data_windows: multi-epoch on fixed data (2026-12-16)  # stagewise: curricula (2026-11-06)
    valid=TokenWindows([root/s for s in data['validation']],t['seq_len'],0)
    side=TokenWindows([root/s for s in data['side']],t['seq_len'],run['seed'],t.get('stagewise',False)) if run.get('span_budgets') else None  # same shapes and seed: the same order
    offset=t.get('eval_offset',0);windows=lambda n:list(range(offset,min(offset+n,len(valid))))
    eval_indices,final_indices=windows(t['eval_windows']),windows(t.get('final_eval_windows',t['eval_windows']))
    params=[p for p in model.parameters() if p.requires_grad]
    if t.get('no_decay_norms_embeddings'):  # weight decay only on matrices other than the input embedding (2026-10-08)
        decayed=[p for n,p in model.named_parameters() if p.requires_grad and p.ndim>=2 and not n.startswith('token_embedding')]
        groups=[{'params':decayed},{'params':[p for p in params if all(p is not q for q in decayed)],'weight_decay':0.0}]
    else:groups=params
    if t.get('offload_optimizer') and t.get('no_decay_norms_embeddings'):raise ValueError('OffloadedAdamW has a single weight-decay group')
    if t.get('offload_optimizer'):optimizer=OffloadedAdamW(params,t['lr'],betas=tuple(t['betas']),weight_decay=t['weight_decay'],threads=t.get('cpu_threads',16))
    else:optimizer=torch.optim.AdamW(groups,lr=t['lr'],betas=tuple(t['betas']),weight_decay=t['weight_decay'],fused=True)
    start=0;latest=out/'latest.pt'
    if latest.exists():
        state=torch.load(latest,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);start=state['step']
        if rank==0 and (out/'metrics.jsonl').exists():  # drop rows logged after the checkpoint; they are recomputed identically
            rows=[r for r in (out/'metrics.jsonl').read_text().splitlines() if r.strip() and json.loads(r)['step']<=start]
            (out/'metrics.jsonl').write_text(''.join(r+'\n' for r in rows))
    if rank==0 and not (out/'run.json').exists():
        (out/'run.json').write_text(json.dumps({'run':run,'run_config_sha256':file_hash(a.config),'data_manifest_sha256':file_hash(run['data']),
            'effective_config':asdict(config),'parameters':sum(p.numel() for p in params),
            'non_embedding_parameters':sum(p.numel() for n,p in model.named_parameters() if not n.startswith(('token_embedding','lm_head'))),
            'source_sha256':{s:file_hash(s) for s in SOURCES},'world_size':world,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(device),
            'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2)+'\n')
    net=DDP(model,device_ids=[device.index]) if distributed else model
    acc,micro=t['accumulation'],t['micro_batch'];tokens_per_step=world*micro*acc*t['seq_len']
    stop=min(t['total_steps'],a.max_steps) if a.max_steps else t['total_steps']
    log=open(out/'metrics.jsonl','a') if rank==0 else None
    if rank==0:print(json.dumps({'event':'start','step':start,'stop':stop,'tokens_per_step':tokens_per_step,'world':world}),flush=True)
    if t.get('diagnostics'):model.record_stats=True  # per-step diagnostics (2026-10-21): model.stats and per-module gradient norms
    for step in range(start,stop):
        tick=time.perf_counter();lr=lr_at(step,t['lr'],t['warmup_steps'],t['total_steps'],t.get('lr_floor',0.1));set_lr(optimizer,lr)
        depth=step_depth(sampler,run['seed'],step) or (run.get('eval_depth') if family!='transformer' else None)
        spec=run.get('per_token_ticks')
        if spec:depth=1+spec['scale']+spec['jitter']  # the largest budget: sets the micro-batch below; the logged depth is the step's maximum
        span=run.get('span_budgets')
        total=torch.zeros((),device=device)
        acc,micro=t['accumulation'],t['micro_batch']
        for limit,small in t.get('micro_batch_by_depth',[]):  # [[depth, micro_batch], ...] (2026-10-14): smaller micro-batches for deep steps;
            if depth is not None and depth>limit:acc,micro=acc*micro//small,small  # a step's windows and averaged gradient are unchanged
        for m in range(acc):
            indices=micro_indices(step,m,rank,world,micro,acc);x,y=train.batch(indices);x,y=x.to(device,non_blocking=True),y.to(device,non_blocking=True)
            sync=net.no_sync() if distributed and m<acc-1 else contextlib.nullcontext()
            budgets=per_token_budgets(model,x,y,spec,run['seed'],step,m,rank) if spec else span_budgets(side.batch(indices)[0],depth,span,run['seed'],step,m,rank).to(device) if span else None
            if spec or span:max_budget=max(int(budgets.max()),max_budget if m else 0)
            with sync:
                with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=t.get('backprop_steps') is None):  # truncated backprop + checkpointing needs the cast cache off (2026-12-06; recomputed casts differ otherwise)
                    loss=net(x,targets=y,tick_budgets=budgets)['loss'] if budgets is not None else net(x,targets=y,max_thought_steps=depth)['loss']
                (loss/acc).backward()
            total+=loss.detach()/acc
        if t.get('diagnostics'):
            groups_sq={}
            for n,p in model.named_parameters():
                if p.grad is not None:
                    parts=n.split('.');g='.'.join(parts[:2]) if parts[0] in ('prelude','core','coda','sync_queries') else parts[0]
                    groups_sq[g]=groups_sq.get(g,0.0)+p.grad.detach().float().pow(2).sum()
            diagnostics={'grad_norm_by_module':{g:round(float(v)**0.5,4) for g,v in sorted(groups_sq.items())},
                         **{k:[round(float(e),4) for e in v] for k,v in getattr(model,'stats',{}).items()}}
        norm=torch.nn.utils.clip_grad_norm_(params,t['grad_clip'])
        if not torch.isfinite(norm):  # identical on every rank: the gradients are all-reduced
            if rank==0:(out/'diverged.json').write_text(json.dumps({'diverged':True,'step':step,'loss':float(total),'lr':lr})+'\n')
            break
        optimizer.step();optimizer.zero_grad(set_to_none=True)
        if hasattr(model,'bio_step'):model.bio_step(step,t['total_steps'])  # Leon (2026) homeostasis / structural plasticity (2026-10-27)
        if distributed:dist.all_reduce(total);total/=world
        if spec or span:depth=max_budget
        done=step+1;row={'step':done,'tokens':done*tokens_per_step,'loss':float(total),'lr':lr,'grad_norm':float(norm),'depth':depth,
             'seconds':time.perf_counter()-tick,'peak_gib':torch.cuda.max_memory_allocated(device)/2**30}
        row['tokens_per_second']=tokens_per_step/row['seconds']
        if t.get('diagnostics'):row['diagnostics']=diagnostics  # the last micro-batch's model statistics
        if done%t['eval_interval']==0 or done==t['total_steps']:
            if rank==0:row['validation']=evaluate_lm(model,valid,final_indices if done==t['total_steps'] else eval_indices,t['eval_micro_batch'],device,family,
                depths=tuple(run.get('eval_depths',[run.get('eval_depth')])) if family=='rdt' else (None,))
            if distributed:dist.barrier()
        if rank==0:
            log.write(json.dumps(row)+'\n');log.flush()
            if done%t['log_interval']==0 or 'validation' in row:print(json.dumps(row),flush=True)
        if done%t['checkpoint_interval']==0 or done==t['total_steps']:
            if rank==0:
                payload={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':done,'run_config_sha256':file_hash(a.config)}
                atomic_save(payload,latest)
                if done%t.get('snapshot_interval',10**12)==0 or done==t['total_steps']:atomic_save(payload,out/f'step_{done:07d}.pt')
            if distributed:dist.barrier()
    if rank==0 and stop==t['total_steps'] and not (out/'diverged.json').exists():
        (out/'complete.json').write_text(json.dumps({'complete':True,'steps':stop,'tokens':stop*tokens_per_step})+'\n')
        if t.get('delete_checkpoint_on_complete'):latest.unlink(missing_ok=True)
    if distributed:dist.destroy_process_group()

if __name__=='__main__':main()
