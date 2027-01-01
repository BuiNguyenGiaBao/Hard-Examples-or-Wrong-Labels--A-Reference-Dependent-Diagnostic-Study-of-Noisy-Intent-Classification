"""One persistent worker per visible GPU. Never save model checkpoints into Kaggle Output."""
from shared import *
import random,sys,copy,io
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer,BertForSequenceClassification
from sklearn.metrics import f1_score
cfg=get(Path(sys.argv[1]))
dest=Path(cfg['state'])
gpu=not cfg.get('test_cpu',False)
amp=gpu and cfg['fp16']
device=torch.device('cuda:0' if gpu else 'cpu')
if gpu:
    assert torch.cuda.device_count()==1
    torch.cuda.set_device(0)
else:torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
tok=AutoTokenizer.from_pretrained(cfg['model'],local_files_only=True,use_fast=True)
def seed(sd):
    torch.manual_seed(sd);np.random.seed(sd);random.seed(sd)
    if gpu:torch.cuda.manual_seed_all(sd)
def load(ds):
    raw=get(ROOT/(ds+'.json'));arr=arrays(ds);tokens={};true={}
    for k,tab in raw.items():
        true[k]=np.asarray(tab['label'],dtype='i8')
        t=tok(tab['text'],padding='max_length',truncation=True,max_length=128,return_tensors='pt')
        tokens[k]=(t['input_ids'].to(device),t['attention_mask'].to(device),t['attention_mask'].sum(1).numpy())
    return true,tokens,arr
cache={}
class StopTrial(Exception):pass
def checktime():
    if time.time()>cfg['deadline']:raise StopTrial()
def record(key,info,**npdata):
    p=dest/(key+'.npz')
    with p.with_suffix('.part').open('wb') as f:np.savez_compressed(f,**npdata)
    p.with_suffix('.part').replace(p)
    info.update(key=key,signature=cfg['signature'],sha256=hashfile(p))
    save(dest/(key+'.json'),info)
def run(job):
    checktime()
    tag,ds,kind,r,sd=job
    if ds not in cache:cache[ds]=load(ds)
    true,tokens,a=cache[ds]
    y=true['train'];nc=len(a['orig'])
    curve=tag=='curve';prefix=base(job)+'_'
    ids=a['fit'].astype('i8') if curve else np.arange(len(y))
    z,mask,mapping=labels(job,y,a)
    M=mask[ids];H=a['hard'][ids]&~M
    observed=torch.as_tensor(z,device=device)
    S=semantic(a,z,curve)
    seed(sd)
    model=BertForSequenceClassification.from_pretrained(cfg['model'],num_labels=nc,
         local_files_only=True,attn_implementation='eager').to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,eps=1e-8,weight_decay=.01,foreach=False,fused=gpu)
    steps=math.ceil(len(ids)/16)*(10 if curve else 5)
    wu=int(.06*steps)
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda j:j/max(1,wu) if j<wu else max(0.,(steps-j)/(steps-wu)))
    scaler=torch.amp.GradScaler('cuda',enabled=amp,init_scale=1024.,growth_interval=2000)
    def batch(k,ii):
        x,att,l=tokens[k]
        end=min(128,8*((int(l[ii].max())+7)//8))
        j=torch.as_tensor(ii,dtype=torch.long,device=device)
        return j,x.index_select(0,j)[:,:end],att.index_select(0,j)[:,:end]
    @torch.no_grad()
    def predict(k,ii=None):
        model.eval();is_score=ii is not None
        if ii is None:ii=np.arange(len(true[k]))
        # Reduce padding at inference then return to canonical row order.
        perm=np.argsort(tokens[k][2][ii],kind='stable');segments=[]
        for b in range(0,len(ii),64):
            j,x,att=batch(k,ii[perm[b:b+64]])
            u=model(input_ids=x,attention_mask=att).logits.float()
            segments.append(u.softmax(1).gather(1,observed[j,None])[:,0] if is_score else u.argmax(1))
        v=torch.cat(segments).cpu().numpy()[np.argsort(perm)]
        if is_score:
            if not np.isfinite(v).all():raise FloatingPointError('Evaluation failed')
            return v
        return float(f1_score(true[k],v,labels=np.arange(nc),average='macro',zero_division=0)),float((true[k]==v).mean()),v.astype('u1')
    def train(ep,w,norm='window'):
        checktime()
        clock=time.monotonic();seed(sd+97*ep)
        order=order_for(ids,sd,ep)
        c=coefficients(w,order,norm)
        cg=torch.as_tensor(c,dtype=torch.float32,device=device)
        model.train();total=torch.zeros((),device=device);retries=0
        for start in range(0,len(order),16):
            if start%1024==0:checktime()
            j,x,att=batch('train',order[start:start+16]);target=observed[j]
            for attno in range(12):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16,enabled=amp):
                    logits=model(input_ids=x,attention_mask=att).logits
                losses=F.cross_entropy(logits.float(),target,reduction='none')
                loss=(losses*cg[start:start+len(j)]).sum()
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss. Use separate FP32 run.')
                scaler.scale(loss).backward();scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=not amp)
                scale=scaler.get_scale();scaler.step(opt);scaler.update()
                if scaler.get_scale()>=scale:
                    sch.step();total+=loss.detach();break
                retries+=1
            else:raise FloatingPointError('Repeated FP16 overflow. Use a new FP32 run.')
        log=dict(epoch=ep,loss=total.item()/math.ceil(len(ids)/16),lr_next=opt.param_groups[0]['lr'],
            retries=retries,train_sec=time.monotonic()-clock)
        return log,order,c
    hist=[];traces=[];unit=np.ones(len(y),'f4');best=-1.
    vals=[]
    for ep in range(1,11 if curve else 4):
        log,_,_=train(ep,unit)
        obs=predict('train',ids)
        hist.append(obs)
        T=1-np.mean(hist,axis=0)
        log.update(T=auc(T,M,H),last=auc(1-obs,M,H),S=auc(S,M,H),TSD=auc(T*S,M,H))
        if curve:
            score,_,v=predict('val');vals.append(v)
            log.update(val_f1=score)
            if score>best:
                best=score;best_ep=ep;best_state=copy.deepcopy(model.state_dict())
        traces.append(log)
        if ep in (1,3,5,10):print(job,'epoch',ep,'T M/H',round(log['T'],4),flush=True)
    raw=dict(fit=ids.astype('i4'),z=z[ids].astype('u1'),M=M,H=H,O=~(M|H),
             history=np.array(hist).T,T=T,S=S,TSD=T*S)
    if curve:
        model.load_state_dict(best_state)
        f1,acc,pred=predict('test')
        record(prefix+'curve',dict(**header(job),part='M5',logs=traces,fit_n=len(ids),val_n=len(true['val']),
            selected=best_ep,val_f1=best,test_f1=f1,accuracy=acc),**raw,vi=a['vi'],validation_pred=np.array(vals),test_pred=pred)
        return
    var='orig' if tag=='train' else tag
    k=prefix+var
    # A second pass over an interrupted M1 cell may need to recreate its warmup.
    hh=hashlib.sha256(raw['history'].tobytes()+z.tobytes()).hexdigest()
    if (dest/(k+'.json')).exists():
        prev=get(dest/(k+'.json'))
        if hh!=prev['history_id']:raise ValueError('Warmup differs on resume. Do not combine incompatible results: '+k)
    else:
        maps=(kind=='asymmetric' and r==40)
        rec=dict(**header(job),part='scores',variant=var,logs=traces,history_id=hh,M=int(M.sum()),H=int(H.sum()),
            T=traces[-1]['T'],S=traces[-1]['S'],TSD=traces[-1]['TSD'])
        if maps:
            orig=a[f'asymmetric_40_{sd}']
            rec.update(targets=int(len(np.unique(mapping))),
                retained_pairs=float((mapping==a['orig']).mean()) if var!='two' else None,
                retained_noisy_labels=float((z[M]==orig[M]).mean()))
            raw.update(mapping=mapping)
        record(k,rec,**raw)
    if tag!='train':return
    W=make_weights(T,S,M,H,y,sd)
    # Frozen copies stay in VRAM only while this one cell is active.
    opt.zero_grad(set_to_none=True)
    warm=copy.deepcopy(model.state_dict())
    opt3=copy.deepcopy(opt.state_dict());sch3=copy.deepcopy(sch.state_dict());amp3=copy.deepcopy(scaler.state_dict())
    for norm,arm in methods(job,cfg):
        key=prefix+norm+'_'+arm
        if (dest/(key+'.json')).exists():continue
        checktime()
        model.load_state_dict(warm);opt.load_state_dict(copy.deepcopy(opt3))
        sch.load_state_dict(copy.deepcopy(sch3));scaler.load_state_dict(copy.deepcopy(amp3))
        w=W[arm];logs=[];eff=[];arr={}
        for ep in (4,5):
            row,order,c=train(ep,w,norm);logs.append(row)
            eff.append(dict(epoch=ep,**effects(w,order,c,M,H)))
            arr['rows_'+str(ep)]=order.astype('u2');arr['coef_'+str(ep)]=c
        f1,acc,pred=predict('test')
        record(key,dict(**header(job),part='M1',norm=norm,method=arm,logs=logs,effects=eff,history_id=hh,
                macro_f1=f1,accuracy=acc),weight=w,test_pred=pred,**arr)
        print('Saved',key,'macro-F1',round(f1,4),flush=True)
for line in sys.stdin:
    msg=json.loads(line)
    try:run(msg['job'])
    except StopTrial:break
    save(Path(msg['done']),{'ok':True})
