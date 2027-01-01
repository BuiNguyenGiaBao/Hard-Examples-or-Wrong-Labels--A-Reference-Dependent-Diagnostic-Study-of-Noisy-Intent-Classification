"""Run locally after independent ratings. Use the extracted folder as it stands."""
from pathlib import Path
import csv,math,json,collections
folder=Path(__file__).resolve().parent
def read(p):
    with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows,fields):
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        a=csv.DictWriter(f,fieldnames=fields);a.writeheader();a.writerows(rows)
categories=['correct','ambiguous','wrong','uncertain']
res=[]
for ds in ('banking77','clinc150'):
    p=folder/ds
    original=read(p/'original.csv')
    scores=[]
    for name in ('rater_A','rater_B','adjudicated'):
        rows=read(p/(name+'.csv'))
        if len(rows)!=len(original) or len(rows)!=200:raise ValueError('Expected 200 rows '+ds)
        for x,y in zip(rows,original):
            if any(x[k]!=y[k] for k in ['sample_id','text','label']):raise ValueError('Row order or text changed')
        decisions=[r['decision'].strip().lower() for r in rows]
        if set(decisions)-set(categories+['']):raise ValueError('Use correct, ambiguous, wrong, uncertain')
        scores.append(decisions)
        n=sum(bool(y) for y in decisions)
        res.append(dict(dataset=ds,rater=name,completed=n,**{k:decisions.count(k) for k in categories},
                  **{k+'_fraction':decisions.count(k)/n if n==200 else '' for k in categories}))
    a,b,_=scores
    valid=[i for i in range(len(a)) if a[i] and b[i]]
    write(p/'disagreements.csv',[{'sample_id':original[i]['sample_id']} for i in valid if a[i]!=b[i]],['sample_id'])
    if valid:
        n=len(valid);agree=sum(a[i]==b[i] for i in valid)/n
        expected=sum(sum(a[i]==c for i in valid)*sum(b[i]==c for i in valid) for c in categories)/n**2
        res[-1].update(paired=n,agreement=agree,kappa=(agree-expected)/(1-expected) if expected<1 else '')
write(folder/'summary.csv',res,list(res[0])+['paired','agreement','kappa'])
for row in res:print(row['dataset'],row['rater'],row['completed'],'/ 200')
