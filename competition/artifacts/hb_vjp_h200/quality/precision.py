"""Same initial adapters, same fresh batches, full forward/backward and AdamW per mode."""
import gc,json,logging,sys,statistics,time
from pathlib import Path
import torch
from halo.kernels import inkling2_scaled as sc, inkling2 as residual
from speed_bf import build,make_data,hb
from halo.distributed.expert_parallel.families import inkling2 as ep
logging.basicConfig(level=logging.INFO)
hb.logger.setLevel(logging.INFO)
data,docs,pad=make_data()
model,params,layers=build()
body=model.base_model.model.model
init=[p.detach().clone() for p in params]
results={}
initial=torch.cuda.get_rng_state()
def clear():
    model.zero_grad(set_to_none=True)
    if hasattr(body,'_inkling_plan'):
        del body._inkling_plan
    gc.collect()
    torch.cuda.empty_cache()

def inputs(n,b,i):
    if b>1 or n<=2048:
        x=torch.full((b,n),pad,device='cuda',dtype=torch.long)
        mask=torch.zeros_like(x)
        pos=torch.arange(n,device='cuda').expand(b,-1).contiguous()
        for j,(a,z) in enumerate(docs[i:i+b]):
            size=min(n,z-a)
            x[j,:size],mask[j,:size]=data[:2,a:a+size]
    else:
        a=i*4096
        x,mask,pos=data[:,a:a+n].contiguous().reshape(3,1,n)
        pos=pos.clone()
        resets=(pos[0]==0).nonzero().flatten()
        end=int(resets[0]) if len(resets) else n
        if end:pos[0,:end]-=pos[0,0].clone()
    y=x.masked_fill((mask==0)|(pos==0),-100)
    assert int((y[:,1:]!=-100).sum())>0
    return dict(input_ids=x,labels=y,position_ids=pos,use_cache=False)

def run(mode,n,b,ref):
    clear()
    torch.cuda.set_rng_state(initial)
    with torch.no_grad():
        for p,v in zip(params,init):p.copy_(v)
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=0.,fused=True)
    hb._MESSAGES=True
    residual._REUSE_DOTS=mode!='protected'
    sc._BACK=mode in ('back','both')
    sc._FORWARD=mode=='both'
    for param in model.parameters():
        for attr in ('_inkling_input_map','_inkling_output_map'):
            if hasattr(param, attr):delattr(param,attr)
    ep._COMPACT=True
    ep._INDEXED=mode=='indexed'
    rows=[]
    for i in range(10):
        if mode=='protected':
            snapshots.append([p.detach().cpu().clone() for p in params])
        else:
            with torch.no_grad():
                for p,v in zip(params,snapshots[i],strict=True):p.copy_(v)
        batch=inputs(n,b,i)
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        out=model(**batch)
        out.loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,1.0)
        opt.step()
        torch.cuda.synchronize()
        ms=(time.perf_counter()-t)*1000
        plan=body._inkling_plan
        row=dict(step=i,loss=out.loss.item(),ms=ms,peak=torch.cuda.max_memory_allocated()/2**30,
            norm=norm.item(),direct=len(plan.direct),graph=plan.graph is not None)
        assert norm.isfinite() and norm>0 and out.loss.isfinite() and all(p.grad is not None for p in params)
        g=torch.cat([p.grad.detach().flatten().float() for p in params])
        if mode=='protected':ref.append((g.cpu(),row))
        else:
            prev,old=ref[i]
            prev=prev.cuda()
            row.update(cos=float(torch.cosine_similarity(prev,g,dim=0)),grad_rel=float((g-prev).norm()/prev.norm()),loss_delta=row['loss']-old['loss'])
            del prev
        del g,out
        rows.append(row)
        print('STEP',key,mode,i,round(ms),round(row['peak'],2),row['direct'],row['graph'],round(row['loss'],5),round(row.get('cos',1),5),flush=True)
    print('MEDIAN',key,mode,round(statistics.median(r['ms'] for r in rows[4:]),2),flush=True)
    return rows

for key in sys.argv[2:]:
    n,b=map(int,key.split('x'))
    results[key]={}
    ref=[]
    snapshots=[]
    for mode in ['protected','dots','back','both']:
        try:results[key][mode]=run(mode,n,b,ref)
        except torch.cuda.OutOfMemoryError:
            print('OOM',key,mode,flush=True)
            results[key][mode]='OOM'
        Path('/results/'+sys.argv[1]+'.json').write_text(json.dumps(results,indent=2))
        clear()
        if results[key][mode]=='OOM' and mode=='protected':break
