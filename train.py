"""Launch the archived BERT workers outside a notebook. Planning is offline."""
import argparse, json, os, sys, tempfile, shutil, subprocess, hashlib, math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from experiment import ROOT, DATA, SRC, RUNS, CFG, shared, sha, verify_sources, require, read, dump

FILES=('config.json','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.txt','special_tokens_map.json')

def fingerprint(p):
    h=hashlib.sha256()
    for name in sorted(FILES):
        f=p/name
        if f.is_file():
            h.update(name.encode())
            with f.open('rb') as stream:
                for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
    return 'bert-base-uncased:'+h.hexdigest()

def model_path(args):
    if args.model:return args.model.resolve()
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id='google-bert/bert-base-uncased',
                                  revision=args.revision,allow_patterns=list(FILES)))

def plan(tag,stage):
    if tag=='m145':
        config=dict(CFG,stage=stage)
        jobs=list(shared.tasks(config))
        return dict(tasks=len(jobs),records=sum(len(shared.keys(j,config)) for j in jobs),
                    max_updates=sum(shared.cost(j,config) for j in jobs))
    return dict(tasks={'pilot':8,'headline':48,'all':144,'five':240}[stage])

def stage_sources(tag,target,workers):
    for f in DATA.iterdir():
        if f.suffix in ('.npz','.json'):shutil.copyfile(f,target/f.name)
    for f in (SRC/tag).glob('*.py'):shutil.copyfile(f,target/f.name)
    for f in (ROOT/'licenses').glob('*.txt'):shutil.copyfile(f,target/f.name)
    entry=target/('drive.py' if tag=='m6' else 'manager.py')
    # One-device runs alter dispatch only. Keep the archived model workers byte-identical.
    if workers==1:
        source=entry.read_text(encoding='utf8')
        edits=([('workers=2','workers=1'),('if len(indices)<workers:', 'if not indices[0].strip():'),('/7200,2)','/3600,2)')] if tag=='m6' else
               [('if len(visible)<2:', 'if not visible[0].strip():'),('range(2):','range(1):'),('2*effort*3600','effort*3600')])
        for old,new in edits:
            require(source.count(old)==1,'Unexpected scheduler version')
            source=source.replace(old,new)
        entry.write_text(source,encoding='utf8')
    compile(entry.read_bytes(),str(entry),'exec')
    return entry

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite',choices=['m145','m6'])
    parser.add_argument('--stage',help='m145: pilot/main/m1/m4/m5/all. m6: pilot/headline/all (3 seeds)/five (5 seeds).')
    parser.add_argument('--run',action='store_true',help='Start GPU training. If omitted, only validate inputs and plan.')
    parser.add_argument('--gpus',type=int,choices=[1,2],default=2)
    parser.add_argument('--hours',type=float,default=10.)
    parser.add_argument('--model',type=Path,help='Local BERT folder. Otherwise fetch google-bert/bert-base-uncased.')
    parser.add_argument('--revision',default='main',help='Optional Hugging Face model commit.')
    parser.add_argument('--resume',type=Path,help='Optional compatible previous ZIP, e.g. M145_summary.zip or M6_5seed.zip.')
    parser.add_argument('--out',type=Path,help='Separate output directory for this suite.')
    args=parser.parse_args()
    tag=args.suite
    stage=args.stage or ('all' if tag=='m145' else 'five')
    if stage not in (shared.STAGES if tag=='m145' else ['pilot','headline','all','five']):
        parser.error('Unsupported stage for '+tag)
    require(math.isfinite(args.hours) and args.hours>0,'Invalid time budget')
    verify_sources()
    cfg=read(RUNS/(tag+'_settings.json'))
    print(tag,stage,plan(tag,stage),'GPUs',args.gpus,flush=True)
    if args.resume:require(args.resume.is_file(),'Resume must point to an existing ZIP')
    with tempfile.TemporaryDirectory(prefix='tsd_') as temp:
        folder=Path(temp)
        entry=stage_sources(tag,folder,args.gpus)
        for name,expected in cfg['source'].items():require(sha(folder/name)==expected,name)
        if not args.run:
            print('Plan only. Supply --run to launch the workers.');return
        os.environ.update(USE_TF='0',USE_FLAX='0',HF_HUB_DISABLE_XET='1',
                          TOKENIZERS_PARALLELISM='false',MPLBACKEND='Agg',HF_HUB_DISABLE_TELEMETRY='1')
        import torch
        require(torch.cuda.device_count()>=args.gpus,'Select the requested CUDA devices first.')
        devices=[torch.cuda.get_device_name(i) for i in range(args.gpus)]
        model=model_path(args)
        require((model/'model.safetensors').is_file(),'Expected model.safetensors')
        model_id=fingerprint(model)
        require(model_id==cfg['model_id'],'Model fingerprint mismatch. Use the archived BERT files or specify another --revision.')
        out=(args.out or ROOT/'reruns'/tag).resolve()
        out.mkdir(parents=True,exist_ok=True)
        options=dict(stage=stage,hours=args.hours,fp16=True,out=str(out),model=str(model),
                     id=model_id,resume=[str(args.resume.resolve())] if args.resume else [])
        if tag=='m145':
            options.update(dict(CFG,stage=stage),devices=devices,data_hash=cfg['data'])
        dump(folder/'options.json',options)
        # Worker logs and ZIPs live outside the temporary source directory.
        subprocess.run([sys.executable,'-u',str(entry)],cwd=folder,check=True)

if __name__=='__main__':main()
