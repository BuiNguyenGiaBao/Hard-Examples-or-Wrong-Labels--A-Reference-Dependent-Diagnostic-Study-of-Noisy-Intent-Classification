"""Optional offline reference replay. No stored masks are modified."""
import json,numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits
from types import SimpleNamespace
root=Path(__file__).resolve().parents[2]/"data"
def independent(d):
    # Predict each original training label with a classifier excluding that row.
    margin=np.zeros(d.n);fold=np.zeros(d.n,int)
    for j,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=210).split(d.x,d.y)):
        vector=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,sublinear_tf=True)
        X=vector.fit_transform([d.x[i] for i in tr])
        clf=LinearSVC(C=1,dual=True,random_state=210,max_iter=4000).fit(X,d.y[tr])
        sc=clf.decision_function(vector.transform([d.x[i] for i in te]))
        y=d.y[te];ix=np.arange(len(te));obs=sc[ix,y];sc[ix,y]=-np.inf
        margin[te]=obs-sc.max(1);fold[te]=j
    # Match the primary reference size before removing M.
    hard=np.zeros(d.n,bool);hard[np.argsort(margin,kind='stable')[:d.h.sum()]]=True
    return hard,fold,margin
if __name__=='__main__':
    with threadpool_limits(limits=2):
        for ds in ['banking77','clinc150']:
            tab=json.loads((root/(ds+'.json')).read_text())['train']
            with np.load(root/(ds+'_ref.npz')) as f:ref=dict(f)
            d=SimpleNamespace(x=tab['text'],y=np.array(tab['label']),h=ref['primary'],n=len(tab['text']))
            hard,fold,margin=independent(d)
            assert np.array_equal(fold,ref['fold'])
            print(ds,'different memberships',int((hard!=ref['tfidf']).sum()),'max margin drift',float(abs(margin-ref['margin']).max()))
