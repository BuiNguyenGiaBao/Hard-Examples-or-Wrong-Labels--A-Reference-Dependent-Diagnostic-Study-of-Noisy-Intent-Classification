"""CPU replication of the ten tables and the numerical figures in the 12-page paper."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, spearmanr, t

from src import noise
from src.metrics import (auc, batch_metrics, bootstrap, classification, interval,
                         knn_reference, review, semantic)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
DS = ['banking77', 'clinc150']
CONDITION = ['dataset', 'noise', 'rate_pct']
KEY = CONDITION + ['seed']
SEEDS = (42, 52, 62, 72, 82)
ARMS = ['CE', 'T', 'S', 'TSD', 'GCE']
CONTROLS = ['T', 'T_permuted', 'H_ratio', 'class_matched', 'T_floor01', 'T_floor10']
SELECT = ['CE', 'S', 'CE_matched', 'S_early']


def read(name):
    return pd.read_csv(DATA / (name + '.csv'), float_precision='round_trip')


def inject(kind, y, a, rate, sd):
    targets = dict(enumerate(map(int, a['orig'])))
    if kind == 'symmetric':
        return noise.inject_symmetric_noise(y, len(targets), rate / 100, sd)
    if kind == 'asymmetric':
        return noise.inject_semantic_asymmetric_noise(y, targets, rate / 100, sd)
    return noise.inject_instance_dependent_noise(y, a['difficulty'], targets, rate / 100, sd)


def selected_epoch(history):
    best, epoch = -1, 0
    for r in history.sort_values('epoch').itertuples():
        if r.val_f1 > best:
            best, epoch = r.val_f1, r.epoch
        elif r.epoch - epoch >= 2:
            break
    return epoch


def seeds(rebootstrap):
    rows = defaultdict(list)
    log = read('comparison_log').set_index(KEY + ['method'], verify_integrity=True)
    val5 = read('validation_epoch5_log').set_index(KEY+['method'],verify_integrity=True)
    train = read('comparison_history').query("arm == 'early' and epoch >= 4")
    selected = {k: selected_epoch(v) for k, v in train.groupby(KEY + ['branch'])}
    fixed = read('M1_F1_seed').set_index(KEY + ['method'], verify_integrity=True)
    ranking = read('AUROC_bootstrap_by_seed').set_index(KEY + ['score'], verify_integrity=True)
    verified = set()
    for ds in DS:
        with np.load(DATA / f'{ds}.npz') as src:
            a = dict(src)
        y, test, ref, near = a['train'], a['test'], a['primary'], a['near']
        p = a['reference_prob']
        d = 1 - p.mean(1)
        np.testing.assert_array_equal(d, a['difficulty'])
        quant = {q: (d >= np.quantile(d, q)) & (p[:, 2] > p[:, 0]) for q in (.7, .8, .9)}
        np.testing.assert_array_equal(quant[.8], ref)
        np.testing.assert_array_equal(a['refits'].sum(0) >= 2, a['majority'])
        np.testing.assert_array_equal(np.sort(np.argsort(a['margin'], kind='stable')[:ref.sum()]),
                                      np.flatnonzero(a['tfidf']))
        refs = {k: a[k] for k in ('primary', 'majority', 'distil', 'tfidf')}
        refs['kNN'] = knn_reference(y, near, ref.sum())
        masks = {}
        for kind, rate, sd in product(('symmetric','asymmetric','instance'), (20,40), SEEDS):
            key = (ds, kind, rate, sd)
            base = dict(zip(KEY, key))
            with np.load(DATA / ds / f'{kind}_{rate}_{sd}.npz') as src:
                b = dict(src)
            z, m = inject(kind, y, a, rate, sd)
            np.testing.assert_array_equal(z, b['z'])
            np.testing.assert_array_equal(m, z != y)
            np.testing.assert_equal(m.sum(), round(len(y) * rate / 100))
            h = ref & ~m
            n, changed, overlap = len(y), int(m.sum()), int((m & ref).sum())
            tail = np.nan
            if kind != 'instance':
                tail = hypergeom.sf(overlap - 1, n, ref.sum(), changed)
                if kind == 'symmetric':
                    masks[rate, sd] = m
                    if rate == 40:
                        np.testing.assert_equal((masks[20, sd] & ~m).sum(), 0)
                else:
                    np.testing.assert_array_equal(m, masks[rate, sd])
            rows['mask_audit'].append(dict(**base, n=n, changed=changed, H_ref=ref.sum(),
                overlap=overlap, H=h.sum(), O=n-changed-h.sum(), uniform_upper_tail=tail))
            for c, count in enumerate(np.bincount(y[m], minlength=len(a['orig']))):
                rows['changes_by_class'].append(dict(**base, source=c, changed=count))
            T, S = 1 - b['history'].mean(1), semantic(z, a)
            np.testing.assert_array_equal(T, b['T'])
            np.testing.assert_array_equal(S, b['S'])
            scores = {'T': T, 'S': S, 'TSD': T*S, 'K10': (z[near] != z[:, None]).mean(1)}
            asym = kind == 'asymmetric' and rate == 40
            structured = rate == 40 and kind != 'symmetric'
            # Post hoc three-epoch variability, larger values ranked first.
            var = np.std(b['history'].astype(float), axis=1, ddof=0)
            rows['variability'].append(dict(**base, mh=auc(var,m,ref), mc=auc(var,m,~m)))
            for method, score in scores.items():
                mh, mc = auc(score, m, ref), auc(score, m, ~m)
                mo = auc(score,m,~ref)
                np.testing.assert_allclose(mc,(mh*h.sum()+mo*(~(m|h)).sum())/(~m).sum(),atol=1e-12,rtol=0)
                rows['ranking'].append(dict(**base, score=method, mh=mh, mc=mc, mo=mo))
                if method == 'K10':
                    continue
                r = ranking.loc[key + (method,)]
                np.testing.assert_allclose([mh, mc, mo], [r.mh, r.overall, r.mo], atol=1e-12, rtol=0)
                if asym:
                    for target in ('10','20','recall80'):
                        rows['review'].append(dict(**base, score=method, target=target,
                                                   **review(score, m, h, target)))
                if method == 'TSD':
                    continue
                rows['weights'].append(dict(**base, method=method,
                                             **batch_metrics(score, sd, m, h, b, method)))
                if asym:
                    bounds = [r.boot_lo, r.boot_hi]
                    if rebootstrap:
                        bounds = bootstrap(score, m, h, 170000 + sd + 4000 + 10000*DS.index(ds))
                        np.testing.assert_allclose(bounds, [r.boot_lo,r.boot_hi], atol=1e-12, rtol=0)
                    rows['fig02'].append(dict(**base, score=method, mh=mh, lo=bounds[0], hi=bounds[1]))
            if structured:
                for name, mask in refs.items():
                    J = np.minimum(ref, mask).sum() / np.maximum(ref, mask).sum()
                    rows['reference'].append(dict(**base, reference=name, J=J,
                        T=auc(T,m,mask), S=auc(S,m,mask)))
                for q, mask in quant.items():
                    rows['quantiles'].append(dict(**base, q=q, H_ref=mask.sum(), H=mask[~m].sum(),
                                                 T=auc(T,m,mask), S=auc(S,m,mask)))
                    all_hard = d >= np.quantile(d,q)
                    rows['cutoff'].append(dict(**base, q=q, T=auc(T,m,mask), S=auc(S,m,mask),
                        T_no_progress_filter=auc(T,m,all_hard), S_no_progress_filter=auc(S,m,all_hard),
                        H=mask[~m].sum(), H_no_progress_filter=all_hard[~m].sum()))
                fit = a['fit']
                curve = b['curve']
                for e in range(1,11):
                    rows['epochs'].append(dict(**base, epoch=e, fit_n=len(fit), val_n=len(a['vi']),
                        T=auc(1 - curve[:,:e].mean(1), m[fit], ref[fit]),
                        last=auc(1 - curve[:,e-1], m[fit], ref[fit])))
            if asym:
                for name in ['orig', 'map1', 'map2', 'map3', 'map4', 'map5', 'two']:
                    cand, mapped, mapping = z.copy(), T, a['orig']
                    if name.startswith('map'):
                        perm = np.random.default_rng(91000 + int(name[-1])).permutation(len(mapping))
                        mapping = perm[mapping[np.argsort(perm)]]
                        cand[m] = mapping[y[m]]
                    if name == 'two':
                        j = np.random.default_rng(sd + 81100).integers(0, 2, size=changed)
                        cand[m] = a['two'][y[m], j]
                    if name != 'orig':
                        np.testing.assert_array_equal(cand, b[name + '_z'])
                        mapped = b[name + '_T']
                    np.testing.assert_array_equal(cand != y, m)
                    other = semantic(cand, a)
                    np.testing.assert_array_equal(other, b['S' if name == 'orig' else name + '_S'])
                    rows['mapping'].append(dict(**base, variant=name, T=auc(mapped,m,ref),
                        S=auc(other,m,ref), TSD=auc(mapped*other,m,ref),
                        retained_pairs=(mapping==a['orig']).sum() if name!='two' else np.nan))
            terms = {}
            f = dict(base)
            for field in b:
                if not field.startswith('fixed_'):
                    continue
                method = field[6:]
                value, mapped, other = classification(test, b[field], a['orig'])
                np.testing.assert_allclose(value, 100*fixed.loc[key + (method,), 'macro_f1'], atol=1e-10, rtol=0)
                verified.add(('fixed',key,method))
                f[method] = value
                terms[method] = np.array([mapped,other])
            if asym:
                gap = terms['T'] - terms['CE']
                rows['decomposition'].append(dict(**base, mapped_gap_pp=gap[0], other_gap_pp=gap[1],
                                                  CE_minus_T_pp=f['CE']-f['T']))
            comp = dict(base)
            for method in SELECT + ['GCE']:
                pred = b['comparison_' + method]
                value = classification(test,pred,a['orig'])[0]
                logged = log.loc[key+(method,)]
                np.testing.assert_allclose(value,100*logged.macro_f1,atol=1e-10,rtol=0)
                verified.add(('comparison',key,method))
                if method == 'GCE':
                    f[method] = value
                else:
                    comp[method] = value
                if method in ('CE_matched','S_early'):
                    epoch = selected[key + (method.split('_')[0],)]
                    np.testing.assert_equal(epoch,int(logged.epoch))
                    comp[method+'_epoch'] = epoch
            for method in ('CE_val5','S_val5'):
                value = classification(test,b['comparison_'+method],a['orig'])[0]
                np.testing.assert_allclose(value,100*val5.loc[key+(method,), 'macro_f1'],atol=1e-10,rtol=0)
                verified.add(('validation_epoch5',key,method))
                comp[method] = value
            comp['delta'] = comp['S_early'] - comp['CE_matched']
            rows['fixed'].append(f)
            rows['comparison'].append(comp)
            rows['S_check'].append(dict(**base, table06_S=f['S'], table09_S=comp['S'],
                delta_pp=comp['S']-f['S'], differing_predictions=(b['fixed_S']!=b['comparison_S']).sum()))
        print(ds, 'completed')
    if len(verified) != len(fixed) + len(log) + len(val5) or len(verified) != 710:
        raise ValueError('Missing test prediction vector')
    return {key:pd.DataFrame(value) for key,value in rows.items()}


def means(df, keys, fields, sd=False):
    g = df.groupby(keys, sort=False)
    if not g.size().eq(5).all() or not g.seed.nunique().eq(5).all():
        raise ValueError('Expected five seeds for each group')
    if sd:
        ans = g[fields].agg(['mean', 'std'])
        ans.columns = ['_'.join(k) for k in ans.columns]
    else:
        ans = g[fields].mean()
    return ans.reset_index()


def check(df, reference, keys, fields, tolerance=1e-10):
    joined = df.merge(reference, on=keys, suffixes=('', '_log'), validate='1:1')
    if len(joined) != len(df):
        raise ValueError('Log coverage mismatch')
    for col in fields:
        np.testing.assert_allclose(joined[col], joined[col+'_log'], rtol=0, atol=tolerance)


def tables(s):
    check(s['mapping'], read('M4_map_seed'), KEY+['variant'], ['T','S','TSD'])
    check(s['epochs'], read('M5_epoch_seed'), KEY+['epoch'], ['T','last'])
    check(s['decomposition'], read('epoch_and_error_log'), KEY, ['mapped_gap_pp','other_gap_pp','CE_minus_T_pp'])
    check(s['quantiles'].query("noise=='asymmetric'"),read('quantiles_asymmetric40').rename(columns={'S_mh':'S'}),
          ['dataset','seed','q'],['S'])
    check(s['quantiles'].query("noise=='instance'"),read('quantiles_by_seed').rename(columns={'rate':'rate_pct','S_mh':'S'}),
          KEY+['q'], ['S','H','H_ref'])
    cols = ['weight_M','weight_H','weight_O','coef_M','coef_H','coef_O','eta_H_O']
    check(s['weights'],read('M1_coefficients_seed'),KEY+['method'],cols,2e-7)
    out = {}
    out['table01_ranking'] = means(s['ranking'],CONDITION+['score'],['mh','mc','mo'],True)
    out['confidence_variability'] = means(s['variability'],CONDITION,['mh','mc'],True)
    out['table10_cutoffs'] = means(s['cutoff'],CONDITION+['q'],['T','S','T_no_progress_filter','S_no_progress_filter'])
    out['validation_controls'] = means(s['comparison'],CONDITION,
        ['CE','S','CE_val5','S_val5','CE_matched','S_early','CE_matched_epoch','S_early_epoch'])
    tails = []
    for ds, g in s['mask_audit'].query("noise=='asymmetric'").groupby('dataset'):
        for seed, two in g.groupby('seed'):
            first, full = two.sort_values('rate_pct').itertuples(index=False)
            pop = int(full.n-first.changed)
            available = int(full.H_ref-first.overlap)
            draws = int(full.changed-first.changed)
            hits = int(full.overlap-first.overlap)
            tails.append(dict(dataset=ds,seed=seed,first_n=first.changed,first_hits=first.overlap,
                first_expected=first.changed*first.H_ref/first.n,first_tail=first.uniform_upper_tail,
                full_n=full.changed,full_hits=full.overlap,full_expected=full.changed*full.H_ref/full.n,
                full_tail=full.uniform_upper_tail,extra_n=draws,extra_hits=hits,
                extra_conditional_expected=draws*available/pop,
                extra_conditional_tail=hypergeom.sf(hits-1,pop,available,draws)))
    out['nested_uniform_masks'] = pd.DataFrame(tails)
    ranks = s['ranking'].pivot(index=KEY,columns='score',values='mh').reset_index()
    structured = ranks.query("rate_pct==40 and noise!='symmetric'")
    contrasts = []
    for key, g in structured.groupby(CONDITION):
        for x,y in [('S','T'),('S','TSD'),('TSD','T')]:
            mu,lo,hi = interval(g[x]-g[y])
            contrasts.append(dict(zip(CONDITION,key), contrast=x+'-'+y,mean=mu,lo=lo,hi=hi))
    out['table02_paired'] = pd.DataFrame(contrasts)
    out['table03_review'] = means(s['review'].query("score!='TSD'"), CONDITION+['score','target'],
                                  ['queue','precision','recall','flag_H','flag_O'])
    out['table04_references'] = means(s['reference'], CONDITION+['reference'], ['J','T','S'])
    maps = means(s['mapping'], CONDITION+['variant'], ['T','S','TSD'])
    out['map_means'] = maps
    m = maps.copy()
    m.loc[m.variant.str.startswith('map'),'variant'] = 'permutations'
    span = m.groupby(CONDITION+['variant'],sort=False)[['T','S','TSD']].agg(['min','max'])
    span.columns = ['_'.join(x) for x in span.columns]
    out['table05_maps'] = span.reset_index()
    out['table06_fixed'] = means(s['fixed'],CONDITION,ARMS,True)
    weights = means(s['weights'], CONDITION+['method'], cols)
    out['table07_weights'] = weights.query("noise=='asymmetric' and rate_pct==40")
    contrasts, controls = [], []
    for key,g in s['fixed'].groupby(CONDITION,sort=False):
        for method in ARMS[1:]:
            mu,lo,hi = interval(g[method]-g.CE)
            contrasts.append(dict(zip(CONDITION,key), method=method, delta=mu, lo=lo, hi=hi))
        if g['T_permuted'].notna().any():
            for method in CONTROLS:
                mu,lo,hi = interval(g[method]-g.CE)
                controls.append(dict(zip(CONDITION,key), method=method, delta=mu, lo=lo,hi=hi))
    out['table08_controls'] = pd.DataFrame(controls)
    out['fixed_vs_CE'] = pd.DataFrame(contrasts)
    selection = []
    for key,g in s['comparison'].groupby(CONDITION,sort=False):
        mu,lo,hi = interval(g.delta)
        selection.append(dict(zip(CONDITION,key),**g[SELECT].mean().to_dict(),delta=mu,lo=lo,hi=hi))
    out['table09_selection'] = pd.DataFrame(selection)
    pair = means(s['S_check'],CONDITION,['table06_S','table09_S','delta_pp'])
    pair['abs_delta_pp'] = pair.delta_pp.abs()
    pair['displayed_gap_pp'] = (pair.table09_S.round(2)-pair.table06_S.round(2)).abs().round(2)
    if pair.abs_delta_pp.max() > .04 or pair.displayed_gap_pp.max() > .04:
        raise ValueError('The Table 9 caption is inconsistent with the means')
    out['table06_vs_09_S'] = pair
    out['figure02_seeds'] = s['fig02']
    curves = means(s['epochs'], CONDITION+['epoch'], ['T','last'], True)
    radius = t.ppf(.975,4) * curves.T_std / np.sqrt(5)
    curves['T_lo'], curves['T_hi'] = curves.T_mean-radius, curves.T_mean+radius
    out['figure03_epochs'] = curves
    out['quantile_sensitivity'] = means(s['quantiles'],CONDITION+['q'],['T','S'])
    out['error_decomposition'] = means(s['decomposition'],CONDITION,['mapped_gap_pp','other_gap_pp','CE_minus_T_pp'])
    full = out['fixed_vs_CE'].merge(weights,on=CONDITION+['method']).merge(
        out['table01_ranking'].rename(columns={'score':'method'}), on=CONDITION+['method'])
    correlations = []
    for (ds,method), g in full.groupby(['dataset','method']):
        for predictor in ('mh_mean','eta_H_O'):
            correlations.append(dict(dataset=ds, method=method, predictor=predictor, n=len(g),
                                     rho=spearmanr(g[predictor],g.delta).statistic))
    out['spearman'] = pd.DataFrame(correlations)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bootstrap',action='store_true',help='Regenerate all Figure 2 intervals from the scores')
    p.add_argument('--output',type=Path,default=ROOT/'rebuilt')
    args = p.parse_args()
    ref = ROOT/'results'
    target = args.output.resolve()
    
    if not ref.is_dir():
        raise FileNotFoundError(ref)
    if target == ref or ref in target.parents or target == DATA or DATA in target.parents:
        p.error('Use a fresh output folder outside data/ and results/.')
    raw = seeds(args.bootstrap)
    outputs = tables(raw)
    outputs.update({'seed/'+k:v for k,v in raw.items() if k!='fig02'})
    for name,df in outputs.items():
        dest = target/(name+'.csv')
        dest.parent.mkdir(parents=True,exist_ok=True)
        df.to_csv(dest,index=False, float_format='%.12g')
        expected = ref/(name+'.csv')
        if ref.exists():
            if not expected.is_file():
                raise FileNotFoundError(expected)
            pd.testing.assert_frame_equal(pd.read_csv(dest),pd.read_csv(expected),
                                          check_dtype=False,rtol=1e-8,atol=1e-9)
    print('Matched 60 corruption vectors and 710 test prediction vectors.')
    print('Rebuilt ten tables and figure data in',target)
    if ref.exists():
        print('All',len(outputs),'CSV files agree with the frozen release.')
    print('Maximum absolute S mean difference (percentage points):',
          outputs['table06_vs_09_S'].abs_delta_pp.max())


if __name__ == '__main__':
    main()
