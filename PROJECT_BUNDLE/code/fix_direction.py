#!/usr/bin/env python3
"""
FIX + AUDIT for drugbank_extract.classify_interaction()

Bug: direction is searched over the WHOLE description. DrugBank's excretion template
  "X may decrease the excretion rate of Y which could result in a higher serum level."
contains both a decrease-word (governing excretion) and an increase-word (governing
the downstream serum level). The original code lets 'increase' win, inverting the fact.

Fix: truncate the trailing consequence clause ("which could result in ...",
"resulting in ...") before searching for the direction word, so the direction that is
matched is the one governing the interaction TYPE keyword.
"""
import re
import pandas as pd

CONSEQUENCE = re.compile(
    r'\b(which (could|can|may) result|resulting in|which may lead|leading to)\b', re.I)
INC = re.compile(r'\b(increase|increased|higher)\b', re.I)
DEC = re.compile(r'\b(decrease|decreased|lower|reduced)\b', re.I)


def classify_old(desc):
    d = (desc or '').lower()
    itype = 'other/unknown'
    if 'metabolism' in d: itype = 'metabolism'
    elif 'serum concentration' in d: itype = 'serum_concentration'
    elif 'excretion' in d: itype = 'excretion'
    elif 'absorption' in d: itype = 'absorption'
    direction = 'unknown'
    if INC.search(d): direction = 'increase'
    if DEC.search(d):
        direction = 'decrease' if direction == 'unknown' else direction
    return itype, direction


def classify_fixed(desc):
    d = (desc or '')
    low = d.lower()
    itype = 'other/unknown'
    if 'metabolism' in low: itype = 'metabolism'
    elif 'serum concentration' in low: itype = 'serum_concentration'
    elif 'excretion' in low: itype = 'excretion'
    elif 'absorption' in low: itype = 'absorption'

    # keep only the governing clause: drop the downstream consequence
    m = CONSEQUENCE.search(d)
    gov = d[:m.start()] if m else d
    gov = gov.lower()

    if itype == 'other/unknown':
        # risk/severity template - direction refers to the risk, not a PK process
        direction = 'increase' if INC.search(gov) else ('decrease' if DEC.search(gov) else 'unknown')
        return itype, direction

    # direction is whichever word sits closest to the type keyword in the governing clause
    kw = {'metabolism': 'metabolism', 'serum_concentration': 'serum concentration',
          'excretion': 'excretion', 'absorption': 'absorption'}[itype]
    pos = gov.find(kw)
    best, bestdist = 'unknown', 10 ** 9
    for rx, lab in ((INC, 'increase'), (DEC, 'decrease')):
        for mm in rx.finditer(gov):
            dist = abs(mm.start() - pos)
            if dist < bestdist:
                best, bestdist = lab, dist
    return itype, best


d = pd.read_csv('drugbank_53_interactions.csv')
old = d.interaction_description.apply(lambda s: pd.Series(classify_old(s),
                                                          index=['t_old', 'dir_old']))
new = d.interaction_description.apply(lambda s: pd.Series(classify_fixed(s),
                                                          index=['t_new', 'dir_new']))
a = pd.concat([d, old, new], axis=1)

print('=' * 72)
print('DIRECTION-PARSING AUDIT  (493 DrugBank interactions among the 53 agents)')
print('=' * 72)
assert (a.t_old == a.t_new).all(), 'type assignment unchanged by the fix (expected)'
print('interaction_type: unchanged by the fix (only direction is affected)\n')

chg = a[a.dir_old != a.dir_new]
print(f'rows whose DIRECTION changes: {len(chg)} / {len(a)}  ({len(chg)/len(a):.1%})\n')
print(pd.crosstab(a.dir_old, a.dir_new, rownames=['OLD'], colnames=['FIXED']).to_string())

print('\nby interaction type:')
for t in ['metabolism', 'serum_concentration', 'excretion', 'absorption', 'other/unknown']:
    s = a[a.t_new == t]
    if not len(s):
        continue
    n_ch = (s.dir_old != s.dir_new).sum()
    print(f'  {t:22s} n={len(s):4d}   changed={n_ch:4d}  ({n_ch/len(s):5.1%})')

print('\nexcretion direction, before vs after:')
ex = a[a.t_new == 'excretion']
print('  OLD  ', dict(ex.dir_old.value_counts()))
print('  FIXED', dict(ex.dir_new.value_counts()))

print('\nexamples of corrected rows:')
for _, r in chg.head(5).iterrows():
    print(f'  [{r.dir_old} -> {r.dir_new}]  {r.interaction_description[:105]}')

a[['drugA', 'drugB', 'drugbank_id_A', 'drugbank_id_B', 'interaction_description',
   't_new', 'dir_new']].rename(columns={'t_new': 'interaction_type',
                                        'dir_new': 'direction'}).to_csv(
    'drugbank_53_interactions_FIXED.csv', index=False)
print('\nwrote drugbank_53_interactions_FIXED.csv')
