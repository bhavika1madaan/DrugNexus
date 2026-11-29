#!/usr/bin/env python3
"""
Phase 4 (prerequisite) - DrugBank interaction extraction for the 53 P4-LUCAT oncology agents
============================================================================================
RUN THIS LOCALLY, against your licensed DrugBank. It produces a small, PROJECT-SPECIFIC
derived interaction table restricted to OUR 53 oncology agents. It does NOT copy or
redistribute DrugBank: only (a) the DrugBank IDs of our 53 drugs, and (b) the pairwise
interaction descriptions among those 53 drugs are written out. Keep the derived CSV under
your DrugBank license terms; do not publish it as DrugBank data.

SCOPE (v1, deliberately narrow):
  * ONLY interactions among the 53 oncology agents in our cleaned P4-LUCAT vocabulary.
  * NO non-oncology comedications (that is a later exploratory extension).

PRIMARY SOURCE: the full DrugBank XML release (full_database.xml, ~1.5 GB).
The XML parser is streaming (iterparse), so it will not load the whole file into memory.
The module is structured so a CSV interaction export can be plugged in later via
`load_interactions_from_csv()` without touching the rest.

WHAT IT DOES
  1. read our 53-drug vocabulary (p4_lucat_drug_vocab.csv)
  2. map each P4-LUCAT name -> DrugBank ID via canonical name + synonyms + light normalization
  3. write drugbank_id_mapping.csv          (matched: p4 name, drugbank id, matched-on)
  4. write unmatched_drugs.csv               (need manual DrugBank-ID review)
  5. extract pairwise interactions where BOTH drugs are in the mapped 53
  6. write drugbank_53_interactions.csv with:
       drugA, drugB, drugbank_id_A, drugbank_id_B,
       interaction_description, interaction_type, direction
  7. interaction_type in {metabolism, serum_concentration, excretion, absorption, other/unknown}
  8. direction in {increase, decrease, unknown}

USAGE
  python3 drugbank_extract.py --xml /path/to/full_database.xml --vocab p4_lucat_drug_vocab.csv
  # later, alternatively:
  # python3 drugbank_extract.py --csv /path/to/drug_interactions.csv --vocab p4_lucat_drug_vocab.csv

MANUAL STEP
  After running, open unmatched_drugs.csv. For each unmatched P4-LUCAT name, look up the
  correct DrugBank ID (DBnnnnn) and add it to a file `manual_id_overrides.csv` with
  columns: p4lucat_drug_name,drugbank_id   -- then re-run with --overrides manual_id_overrides.csv
"""

import argparse, csv, os, re, sys
from collections import defaultdict

# ----------------------------------------------------------------------
# 1. Name normalization + manual aliases for known P4-LUCAT oddities
# ----------------------------------------------------------------------
# Maps a P4-LUCAT vocab name -> a cleaner name to match against DrugBank.
# Trial codes / parentheticals are stripped; a few explicit aliases are given.
MANUAL_ALIASES = {
    'Etoposide VP16': 'Etoposide',
    'Durvalumab (MEDI4736)': 'Durvalumab',
    'Onartuzumab (MetMAb)': 'Onartuzumab',
    'Emibetuzumab (LY2875358)': 'Emibetuzumab',
    'Custirsen(OGX-011)': 'Custirsen',
    'Veliparib(ABT-888)': 'Veliparib',
    'Prexasertib(LY2606368)': 'Prexasertib',
    'Lurbinectedin(PM1183)': 'Lurbinectedin',
    'Vadimezan (ASA404)': 'Vadimezan',
}


def normalize(name):
    """Lowercase, strip trial codes / parentheticals / punctuation for matching."""
    n = MANUAL_ALIASES.get(name, name)
    n = re.sub(r'\(.*?\)', '', n)         # drop parentheticals
    n = re.sub(r'\bVP\s*16\b', '', n, flags=re.I)
    n = re.sub(r'[^a-zA-Z0-9 ]', ' ', n)  # punctuation -> space
    n = re.sub(r'\s+', ' ', n).strip().lower()
    return n


# ----------------------------------------------------------------------
# 2. Load our 53-drug vocabulary
# ----------------------------------------------------------------------
def load_vocab(path):
    drugs = []
    with open(path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            drugs.append(row['p4lucat_drug_name'])
    return drugs


def load_overrides(path):
    if not path or not os.path.exists(path):
        return {}
    out = {}
    with open(path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            out[row['p4lucat_drug_name']] = row['drugbank_id'].strip()
    return out


# ----------------------------------------------------------------------
# 3. DrugBank XML parsing (streaming)
# ----------------------------------------------------------------------
def parse_drugbank_xml(xml_path):
    """Stream the full DrugBank XML. Returns:
         id_index : {normalized_name_or_synonym -> primary DrugBank ID}
         interactions : {drugbank_id -> [(target_db_id, description), ...]}
         name_of : {drugbank_id -> primary name}
    Memory-safe via iterparse with element clearing."""
    import xml.etree.ElementTree as ET
    ns = '{http://www.drugbank.ca}'

    id_index = {}
    interactions = defaultdict(list)
    name_of = {}

    context = ET.iterparse(xml_path, events=('end',))
    for event, elem in context:
        if elem.tag != f'{ns}drug':
            continue
        # Only top-level <drug> elements have a direct <drugbank-id primary="true">
        prim = None
        for did in elem.findall(f'{ns}drugbank-id'):
            if did.get('primary') == 'true':
                prim = (did.text or '').strip()
                break
        if not prim:
            elem.clear(); continue

        name_el = elem.find(f'{ns}name')
        pname = (name_el.text or '').strip() if name_el is not None else ''
        if pname:
            name_of[prim] = pname
            id_index.setdefault(normalize(pname), prim)
        # synonyms
        syn_block = elem.find(f'{ns}synonyms')
        if syn_block is not None:
            for syn in syn_block.findall(f'{ns}synonym'):
                if syn.text:
                    id_index.setdefault(normalize(syn.text), prim)
        # products / international brand names sometimes help, but keep it conservative
        # drug-drug interactions
        ddi_block = elem.find(f'{ns}drug-interactions')
        if ddi_block is not None:
            for ddi in ddi_block.findall(f'{ns}drug-interaction'):
                tgt = ddi.find(f'{ns}drugbank-id')
                desc = ddi.find(f'{ns}description')
                if tgt is not None and tgt.text:
                    interactions[prim].append(
                        ((tgt.text or '').strip(), (desc.text or '').strip() if desc is not None else ''))
        elem.clear()  # free memory
    return id_index, interactions, name_of


# ----------------------------------------------------------------------
# 3b. (Future) CSV interaction source — modular hook, not used in v1 XML path
# ----------------------------------------------------------------------
def load_interactions_from_csv(csv_path):
    """Placeholder for a future DrugBank CSV interaction export.
    Expected columns (adapt when we have the real export):
      drugbank_id_A, drugbank_id_B, description
    Returns interactions dict {id_A: [(id_B, description)]}. Not used in v1."""
    interactions = defaultdict(list)
    with open(csv_path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            a = row.get('drugbank_id_A') or row.get('drug_id_1')
            b = row.get('drugbank_id_B') or row.get('drug_id_2')
            d = row.get('description', '')
            if a and b:
                interactions[a.strip()].append((b.strip(), d))
    return interactions


# ----------------------------------------------------------------------
# 4. Typed-interaction parsing (metabolism / serum conc / excretion / absorption + direction)
# ----------------------------------------------------------------------
def classify_interaction(desc):
    """Parse interaction_type and direction from the free-text description.
    DrugBank descriptions are templated, e.g.:
      'The metabolism of X can be decreased when combined with Y.'
      'The serum concentration of X can be increased when ...'
    """
    d = (desc or '').lower()
    itype = 'other/unknown'
    if 'metabolism' in d:
        itype = 'metabolism'
    elif 'serum concentration' in d:
        itype = 'serum_concentration'
    elif 'excretion' in d:
        itype = 'excretion'
    elif 'absorption' in d:
        itype = 'absorption'

    direction = 'unknown'
    # the direction word usually attaches to the affected process
    if re.search(r'\b(increase|increased|higher)\b', d):
        direction = 'increase'
    if re.search(r'\b(decrease|decreased|lower|reduced)\b', d):
        # if both appear, prefer the one closest to the type keyword; simple heuristic:
        direction = 'decrease' if direction == 'unknown' else direction
    # risk/severity templates (no PK process) -> keep type other/unknown, direction unknown
    if itype == 'other/unknown' and re.search(r'risk or severity', d):
        direction = 'unknown'
    return itype, direction


# ----------------------------------------------------------------------
# 5. Main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xml', help='Path to full_database.xml (primary source)')
    ap.add_argument('--csv', help='Path to a DrugBank CSV interaction export (future/alt source)')
    ap.add_argument('--vocab', default='p4_lucat_drug_vocab.csv')
    ap.add_argument('--overrides', help='Optional manual_id_overrides.csv (p4lucat_drug_name,drugbank_id)')
    ap.add_argument('--outdir', default='drugbank_out')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    vocab = load_vocab(args.vocab)
    overrides = load_overrides(args.overrides)
    print(f'Loaded {len(vocab)} P4-LUCAT drugs; {len(overrides)} manual overrides.')

    if not args.xml and not args.csv:
        sys.exit('ERROR: provide --xml /path/to/full_database.xml (or --csv for the alt path).')

    if args.xml:
        print('Parsing DrugBank XML (streaming; this can take a few minutes)...')
        id_index, interactions, name_of = parse_drugbank_xml(args.xml)
        print(f'  indexed {len(id_index)} name/synonym keys; '
              f'{sum(len(v) for v in interactions.values())} total interaction edges.')
    else:
        # CSV alt path: we still need an id_index for name->id; without XML we rely on overrides
        id_index, name_of = {}, {}
        interactions = load_interactions_from_csv(args.csv)
        print('  CSV interaction source loaded (name->ID mapping will rely on --overrides).')

    # ---- map our 53 drugs to DrugBank IDs ----
    mapping = {}      # p4 name -> (db_id, matched_on)
    unmatched = []
    for name in vocab:
        if name in overrides:
            mapping[name] = (overrides[name], 'manual_override')
            continue
        key = normalize(name)
        if key in id_index:
            mapping[name] = (id_index[key], 'name_or_synonym')
        else:
            unmatched.append(name)

    # write mapping + unmatched
    with open(f'{args.outdir}/drugbank_id_mapping.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['p4lucat_drug_name', 'drugbank_id', 'drugbank_primary_name', 'matched_on'])
        for name, (dbid, how) in sorted(mapping.items()):
            w.writerow([name, dbid, name_of.get(dbid, ''), how])
    with open(f'{args.outdir}/unmatched_drugs.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['p4lucat_drug_name', 'normalized_guess', 'note'])
        for name in unmatched:
            w.writerow([name, normalize(name), 'add DrugBank ID to manual_id_overrides.csv and re-run'])
    print(f'  matched {len(mapping)}/{len(vocab)}; unmatched {len(unmatched)} '
          f'(see unmatched_drugs.csv).')

    # ---- extract pairwise interactions among mapped 53 ----
    id_to_name = {dbid: name for name, (dbid, _) in mapping.items()}
    our_ids = set(id_to_name)
    rows = []
    seen_pairs = set()
    for name, (dbid, _) in mapping.items():
        for (tgt_id, desc) in interactions.get(dbid, []):
            if tgt_id in our_ids:
                a, b = sorted([dbid, tgt_id])  # canonical unordered pair (dedupe both directions)
                if (a, b) in seen_pairs:
                    continue
                seen_pairs.add((a, b))
                itype, direction = classify_interaction(desc)
                rows.append({
                    'drugA': id_to_name[a], 'drugB': id_to_name[b],
                    'drugbank_id_A': a, 'drugbank_id_B': b,
                    'interaction_description': desc,
                    'interaction_type': itype, 'direction': direction})

    with open(f'{args.outdir}/drugbank_53_interactions.csv', 'w', newline='', encoding='utf-8') as f:
        cols = ['drugA', 'drugB', 'drugbank_id_A', 'drugbank_id_B',
                'interaction_description', 'interaction_type', 'direction']
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in sorted(rows, key=lambda x: (x['drugA'], x['drugB'])):
            w.writerow(r)

    # quick type summary to console
    from collections import Counter
    tc = Counter(r['interaction_type'] for r in rows)
    print(f'\nExtracted {len(rows)} pairwise interactions among the 53 agents.')
    print('  by type:', dict(tc))
    print(f'\nDerived files in ./{args.outdir}/ :')
    print('  drugbank_id_mapping.csv, unmatched_drugs.csv, drugbank_53_interactions.csv')
    print('\nNOTE: drugbank_53_interactions.csv is a PROJECT-SPECIFIC derived table restricted')
    print('to our 53 agents. It is not a redistribution of DrugBank; keep it under your license.')
    if unmatched:
        print('\nACTION: resolve unmatched_drugs.csv -> manual_id_overrides.csv, then re-run to finalize.')


if __name__ == '__main__':
    main()
