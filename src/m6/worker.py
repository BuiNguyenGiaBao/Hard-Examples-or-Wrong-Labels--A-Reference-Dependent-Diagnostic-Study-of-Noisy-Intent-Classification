import os,sys,time,json,math,random,tempfile,traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import BertForSequenceClassification,AutoTokenizer
from sklearn.metrics import f1_score
root=Path(__file__).resolve().parent
cfg=json.loads(Path(sys.argv[1]).read_text())
def seed(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if gpu:torch.cuda.manual_seed_all(s)
def save(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False))
    tmp.replace(p)
ROOT=root
def arrays(ds):
    with np.load(ROOT/(ds+'.npz'),allow_pickle=False) as f: data=dict(f)
    if 'add_near' in data:
        idx=data['fit'];eligible=np.zeros(len(data['hard']),bool);eligible[idx]=True
        n=data['near'][idx];sim=data['sim'][idx];good=eligible[n]
        keep=np.arange(10)<good.sum(1)[:,None]
        nn=np.empty_like(n);w=np.empty_like(sim)
        nn[keep]=n[good];nn[~keep]=data['add_near']
        w[keep]=sim[good];w[~keep]=data['add_sim']
        assert eligible[nn].all()
        data.update(vnear=nn,vsim=w)
    return data
def semantic(a,z,validation=False):
    prefix='v' if validation and 'vnear' in a else ''
    ids=a['fit'] if validation else np.arange(len(z))
    nn=a[prefix+'near'];sim=a[prefix+'sim'].astype('f8');rows=np.arange(len(ids))
    assert len(nn)==len(ids)
    votes=np.zeros((len(ids),len(a['orig'])))
    np.add.at(votes,(rows[:,None],z[nn]),sim)
    votes/=sim.sum(1,keepdims=True)+1e-12
    return (votes.max(1)-votes[rows,z[ids]]).astype('f4')
def load_data(ds):
    raw=json.loads((root/(ds+'.json')).read_text())
    arr=arrays(ds)
    tokens={};labels={}
    for k,tab in raw.items():
        labels[k]=torch.tensor(tab['label'],dtype=torch.long,device=device)
        t=tok(tab['text'],padding='max_length',truncation=True,max_length=128,return_tensors='pt')
        tokens[k]=(t['input_ids'].to(device),t['attention_mask'].to(device),t['attention_mask'].sum(1).numpy())
    return labels,tokens,arr
def run_one(job):
    ds,kind,rate,sd,arm=job
    clock=time.monotonic()
    if ds not in cache:cache[ds]=load_data(ds)
    labels,tokdata,arr=cache[ds]
    early=arm=='early'
    epochs=10 if early else 5
    n=len(labels['train']);nc=int(labels['train'].max())+1
    ids=arr['fit'].astype(np.int64) if early else np.arange(n)
    observed=torch.tensor(arr[f'{kind}_{rate}_{sd}'],device=device,dtype=torch.long)
    assert len(observed)==n and int((observed!=labels['train']).sum())==round(n*rate/100)
    seed(sd)
    model=BertForSequenceClassification.from_pretrained(cfg['model'],num_labels=nc,local_files_only=True,attn_implementation='eager').to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01,eps=1e-8,fused=gpu,foreach=False)
    steps=math.ceil(len(ids)/16)*epochs
    wu=int(.06*steps)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda j:j/max(1,wu) if j<wu else max(0.,(steps-j)/(steps-wu)))
    amp=gpu and cfg['fp16']
    scaler=torch.amp.GradScaler('cuda',enabled=amp,init_scale=1024.,growth_interval=2000)
    mem=torch.zeros(n,nc,device=device) if arm=='ELR' else None
    def batch(k,ii):
        x,a,l=tokdata[k];end=min(128,8*((int(l[ii].max())+7)//8))
        j=torch.as_tensor(ii,device=device,dtype=torch.long)
        return j,x.index_select(0,j)[:,:end],a.index_select(0,j)[:,:end]
    @torch.no_grad()
    def evaluate(k):
        model.eval(); pred=[]
        for ii in np.array_split(np.arange(len(labels[k])),math.ceil(len(labels[k])/64)):
            _,x,a=batch(k,ii)
            pred.append(model(input_ids=x,attention_mask=a).logits.argmax(1))
        yh=torch.cat(pred).cpu().numpy();y=labels[k].cpu().numpy()
        return dict(macro_f1=float(f1_score(y,yh,average='macro',labels=np.arange(nc),zero_division=0)),
                    accuracy=float((y==yh).mean()),pred=yh.tolist())
    hist=[];retries=0
    split=early or arm=='CE'
    if split:
        scores=semantic(arr,observed.cpu().numpy(),early)
        weights=torch.ones(n,device=device)
        weights[torch.as_tensor(ids,device=device)]=torch.as_tensor(np.maximum(.05,1-scores),device=device)
    metrics={};chosen_epochs={};stops={}
    def train_epoch(ep,weighted):
        nonlocal retries
        start=time.monotonic();seed(sd+97*ep);model.train()
        order=np.random.default_rng([sd,ep,140]).permutation(ids)
        total=torch.zeros((),device=device)
        for i in range(0,len(order),16):
            if i%1024==0 and time.time()>cfg['deadline']:return None
            j,x,a=batch('train',order[i:i+16]);target=observed[j]
            for attempt in range(12):
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=amp):
                    u=model(input_ids=x,attention_mask=a).logits
                u=u.float()
                if weighted:
                    w=weights[j]
                    loss=(F.cross_entropy(u,target,reduction='none')*(w/w.sum())).sum()
                elif arm=='GCE':
                    p=u.log_softmax(1).gather(1,target[:,None]).squeeze(1)
                    loss=(-torch.expm1(.7*p)/.7).mean()
                else:loss=F.cross_entropy(u,target)
                if mem is not None:
                    p=u.softmax(1).clamp(1e-4,1-1e-4)
                    updated=.7*mem[j]+.3*(p.detach()/p.detach().sum(1,keepdim=True))
                    loss=loss+3.*torch.log((1-(updated*p).sum(1)).clamp_min(1e-6)).mean()
                if not torch.isfinite(loss):raise FloatingPointError('Non-finite loss. Use a separate FP32 run.')
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=not amp)
                scale=scaler.get_scale();scaler.step(opt);scaler.update()
                if scaler.get_scale()>=scale:
                    if mem is not None:mem[j]=updated
                    sched.step();total+=loss.detach()*len(j);break
                retries+=1
            else:raise FloatingPointError('Persistent AMP overflow')
        row=dict(epoch=ep,loss=total.item()/len(ids),lr_next=opt.param_groups[0]['lr'])
        if early:row['val_f1']=evaluate('val')['macro_f1']
        row.update(seconds=time.monotonic()-start,branch='S' if weighted else ('shared' if ep<=3 and split else ('CE' if early else arm)))
        hist.append(row)
        print(job,row['branch'],'epoch',ep,'seconds',round(row['seconds'],1),'val',row.get('val_f1','-'),flush=True)
        return row
    from copy import deepcopy
    def snap():
        return (deepcopy(model.state_dict()),deepcopy(opt.state_dict()),deepcopy(sched.state_dict()),deepcopy(scaler.state_dict()))
    def reset(saved):
        model.load_state_dict(saved[0]);opt.load_state_dict(saved[1]);sched.load_state_dict(saved[2]);scaler.load_state_dict(saved[3])
    def cpu_copy():
        return {k:v.detach().to('cpu',copy=True) for k,v in model.state_dict().items()}
    def select(key,ep,score):
        if key in stops:return
        prev=selection.get(key)
        if prev is None or score>prev[0]:
            selection[key]=(score,ep,cpu_copy())
        elif ep-prev[1]>=2:stops[key]=ep
    selection={}
    if split:
        for ep in (1,2,3):
            row=train_epoch(ep,False)
            if row is None:return None
            if early:select('CE_early',ep,row['val_f1'])
        opt.zero_grad(set_to_none=True)
        warm=snap()
    pending={}
    for weighted in ([False,True] if split else [False]):
        if weighted:reset(warm)
        tag='S' if weighted else ('CE' if early else arm)
        track=['S_early'] if weighted else ['CE_early','CE_matched']
        for ep in range(4 if split else 1,epochs+1):
            row=train_epoch(ep,weighted)
            if row is None:return None
            if early:
                for key in track:select(key,ep,row['val_f1'])
                if ep==5:pending[tag+'_val5']=(5,cpu_copy())
                if ep>=5 and all(k in stops for k in track):break
        if not early:pending[tag]=(5,cpu_copy())
    if early:
        for k,(score,ep,weights_cpu) in selection.items():
            pending[k]=(ep,weights_cpu);chosen_epochs[k]=ep
    # Only score test after all selections have been frozen.
    for key,(epoch,state) in pending.items():
        model.load_state_dict(state)
        metrics[key]=dict(epoch=epoch,**evaluate('test'))
    return dict(job=job,train_n=len(ids),changed=int((observed[ids]!=labels['train'][ids]).sum()),
       history=hist,metrics=metrics,stop=stops,selected=chosen_epochs,amp_retries=retries,seconds=time.monotonic()-clock,
       signature=cfg['signature'],device=torch.cuda.get_device_name(0) if gpu else 'cpu-test')
gpu=not cfg.get('test_cpu',False)
device=torch.device('cuda:0' if gpu else 'cpu')
if gpu:
    assert torch.cuda.device_count()==1
    torch.cuda.set_device(0)
else:torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
tok=AutoTokenizer.from_pretrained(cfg['model'],use_fast=True,local_files_only=True)
cache={}
# Parent assigns one job at a time via stdin. stdout carries status only.
for line in sys.stdin:
    command=json.loads(line)
    record=run_one(command['job'])
    if record is None:break
    save(Path(command['file']),record)
