"""Why the output stops changing while the state keeps moving (third review, concern 7). Exploratory: measures fixed
before running, reported without tests.

For Dans (five seeds, the 400M-token runs at 2e-3), on 32 held-out windows (32,768 tokens):
- drift: Delta = s_32 - s_16 per position, relative to |s_16|;
- the coda's response to it: KL(p(s_32) || p(s_16)), against KL(p(s_16 + r) || p(s_16)) for r a random direction with
  Delta's per-position norm (three draws). The ratio below 1 means the drift lies in directions the coda reads less
  than a random direction of the same size;
- the same response for an early update of the same size (s_4 - s_3 rescaled to |Delta|), as a check that the coda
  responds to directions the recurrence moves in;
- the geometry of late updates d_t = s_t - s_{t-1}, t = 17..48: the cosine between consecutive updates (near -1:
  oscillation; near 1: steady drift) and the effective rank (exp of the entropy of normalized squared singular values)
  of the 32 updates per position, averaged over 256 positions.

Usage: python -m scripts.state_drift --gpu N
"""
import argparse,json,os
from pathlib import Path

OUT=Path('research/results/state_drift');WINDOWS=32;OFFSET=40000


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gpu',type=int,default=1);a=p.parse_args()
    os.environ.setdefault('CUDA_VISIBLE_DEVICES',str(a.gpu))
    import torch,torch.nn.functional as F
    import scripts.lm_revision as LR
    from ctm_transformer.pretrain import TokenWindows
    from scripts.lm_unified_eval import load
    dev=torch.device('cuda');res={}
    for seed in (1234,2,3,4,5):
        model,run,data=load(Path(LR.directory('Dans',2e-3,seed)),dev);t=run['train']
        valid=TokenWindows([Path(run['data']).parent/s for s in data['validation']],t['seq_len'],0)
        out=lambda x:F.log_softmax(model.lm_head(model.final_norm(model._blocks(model.coda,model._coda_in(x)))).float(),-1)
        kl=lambda lp,lq:(lp.exp()*(lp-lq)).sum(-1).mean().item()
        acc={'rel_drift':[],'kl_drift':[],'kl_random':[],'kl_early':[],'cos_consecutive':[],'eff_rank':[]}
        g=torch.Generator(device=dev).manual_seed(seed)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            for i in range(OFFSET,OFFSET+WINDOWS,4):
                x,_=valid.batch(list(range(i,i+4)));x=x.to(dev)
                emb=model._blocks(model.prelude,model.token_embedding(x));inj=model.inject_norm(emb);s=model._state(emb);states=[s]
                for k in range(48):
                    s=model.exit_norm(model._blocks(model.core,model.injection(torch.cat((model.state_norm(s),model._inject_at(inj,k)),dim=-1))));states.append(s.float())
                s3,s4,s16,s32=states[3],states[4],states[16],states[32];d=s32-s16;n=d.norm(dim=-1,keepdim=True)
                acc['rel_drift'].append((n.squeeze(-1)/s16.norm(dim=-1)).mean().item())
                base=out(s16);acc['kl_drift'].append(kl(out(s32),base))
                for _ in range(3):
                    r=torch.randn(s16.shape,generator=g,device=dev);r=r/r.norm(dim=-1,keepdim=True)*n;acc['kl_random'].append(kl(out(s16+r),base))
                e=s4-s3;e=e/e.norm(dim=-1,keepdim=True).clamp_min(1e-9)*n;acc['kl_early'].append(kl(out(s16+e),base))
                upd=torch.stack([states[t]-states[t-1] for t in range(17,49)],dim=-2)  # [B,S,32,d]
                c=F.cosine_similarity(upd[...,1:,:],upd[...,:-1,:],dim=-1);acc['cos_consecutive'].append(c.mean().item())
                pos=upd.reshape(-1,32,upd.shape[-1])[torch.randperm(upd.shape[0]*upd.shape[1],generator=g,device=dev)[:64]]
                sv=torch.linalg.svdvals(pos);q=sv**2/(sv**2).sum(-1,keepdim=True);acc['eff_rank'].append(torch.exp(-(q*torch.log(q.clamp_min(1e-12))).sum(-1)).mean().item())
        m={k:sum(v)/len(v) for k,v in acc.items()};m['ratio_drift_random']=m['kl_drift']/m['kl_random'];m['ratio_early_random']=m['kl_early']/m['kl_random']
        res[str(seed)]=m;print(seed,{k:round(v,6) for k,v in m.items()},flush=True)
        del model;torch.cuda.empty_cache()
    keys=next(iter(res.values())).keys();res['mean']={k:sum(r[k] for r in res.values())/5 for k in keys}
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'state_drift.json').write_text(json.dumps(res,indent=1)+'\n');print('mean',{k:round(v,6) for k,v in res['mean'].items()})


if __name__=='__main__':main()
