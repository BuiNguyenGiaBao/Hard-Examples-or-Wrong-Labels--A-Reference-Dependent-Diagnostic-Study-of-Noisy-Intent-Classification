"""Check all displayed numeric result cells of the matching 12-page LaTeX source."""
from pathlib import Path
import argparse
import re

import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('source', type=Path, help='path to the matching main.tex')
parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parent / 'results')
args = parser.parse_args()


def read(n):
    names = [f for f in args.results.glob(f'table{n:02d}_*.csv') if 'vs_09' not in f.name]
    if len(names) != 1:
        raise ValueError(f'Expected one file for Table {n} in {args.results}')
    return pd.read_csv(names[0])


def values(n):
    """Convert long-form result rows to manuscript column order."""
    a = read(n)
    if n == 1:
        for _, g in a.groupby(['dataset','noise','rate_pct'], sort=False):
            yield [v for row in g.itertuples() for v in (row.mh_mean, row.mh_std)] + [g.mc_mean.iloc[i] for i in (0,1,3)] + [g.mo_mean.iloc[0]]
    elif n == 2:
        for _, g in a.groupby(['dataset','noise'], sort=False):
            yield g[['mean','lo','hi']].to_numpy().flatten()
    elif n == 3:
        yield from a.iloc[:,5:].to_numpy()
    elif n == 4:
        for _, g in a.groupby(['dataset','reference'], sort=False):
            yield [g.J.iloc[0]] + list(g[['T','S']].to_numpy().flatten())
    elif n == 5:
        for _, r in a.iterrows():
            yield r.iloc[4:].to_list()[::1 if r.variant == 'permutations' else 2]
    elif n == 6:
        yield from a.iloc[:,3:11].to_numpy()
    elif n == 10:
        for _, g in a.groupby(['dataset','noise'],sort=False):
            yield g.iloc[:,4:8].to_numpy().flatten()
    elif n == 9:
        yield from a.iloc[:,3:].to_numpy()
    elif n == 7:
        yield from a.iloc[:,4:].to_numpy()
    elif n == 8:
        for _, g in a.groupby('method',sort=False):
            yield g[['delta','lo','hi']].to_numpy().flatten()


source = args.source.read_text(encoding='utf-8')
tables = re.findall(r'\\begin\{tabular\*\}[^\n]*\n(.*?)\\end\{tabular\*\}',source,re.S)
if len(tables) != 10:
    raise ValueError('Expected the ten tabular* environments of the accompanying paper')
total = 0
for n, table in enumerate(tables,1):
    body = table.split(r'\midrule',1)[-1]
    skip = [2,1,3,2,2,2,2,1,2,1][n-1]
    lines = [line for line in body.splitlines() if '&' in line]
    count = 0
    for i, (line,row) in enumerate(zip(lines, values(n), strict=True),1):
        data = ' '.join(line.split('&')[skip:]).replace('--',' ')
        strings = re.findall(r'-?\d*\.\d+', data)
        for text, number in zip(strings, row, strict=True):
            places = len(text.split('.')[-1])
            if not abs(float(text)-float(number)) <= .500001 * 10**(-places):
                raise ValueError(f'Table {n}, row {i}: found {text}, computed {number}')
            count += 1
    total += count
    print(f'Table {n}: {count} values agree at displayed precision')
if total != 606:
    raise ValueError(f'Expected 606 values, got {total}')
print(total, 'displayed numerical results checked')
