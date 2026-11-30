#!/usr/bin/env python3
"""Build the merged CV pool table: one row per complex, with every attribute the
fold assignment needs to avoid leakage.

Pool = the bond-repaired train + val + test sets merged (3036 + 1001 + 718).
Merging is safe with respect to the PRETRAINED model: the de-leak filter that
built its training data was run against ALL of our receptors at once (train,
val and test together), so no rearrangement of our own rows can introduce
pretrain leakage.  Only fold-vs-fold leakage has to be handled here.

Columns
    id, origin_split, assay_id, measurement_type, pAff, mw,
    n_lig_atoms, lig_smiles, n_rec_chains, rec_seqs (';'-joined), rec_key
`rec_key` is the sha1 of the sorted chain sequences -- exact receptor identity.
"""
import json, hashlib, glob, os, sys, csv
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONS = '/home/nilsbeham/boltz_finetune/run_003_arch_verify/data/vanilla/consolidated'
FIX  = f'{ROOT}/data/finetune_fixed'

THREE = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G',
         'HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S',
         'THR':'T','TRP':'W','TYR':'Y','VAL':'V'}


def receptor_chains(sid):
    st = np.load(f'{CONS}/structures/pre_affinity_{sid}.npz', allow_pickle=True)
    res = st['residues']
    out = []
    for c in st['chains']:
        if int(c['mol_type']) != 0:
            continue
        r0, rn = int(c['res_idx']), int(c['res_num'])
        out.append(''.join(THREE.get(str(res[i]['name']).strip(), 'X')
                           for i in range(r0, r0 + rn)))
    return out


def main():
    aff = {}
    for mf in ('manifest_v2.json', 'manifest_val_v2.json', 'manifest_test_v2.json'):
        for r in json.load(open(f'{CONS}/{mf}'))['records']:
            aff[r['id']] = r['affinity']

    rows = []
    for split in ('train', 'val', 'test'):
        ids = sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{FIX}/{split}/*.sdf'))
        for n, sid in enumerate(ids, 1):
            a = aff[sid]
            chains = receptor_chains(sid)
            key = hashlib.sha1(';'.join(sorted(chains)).encode()).hexdigest()[:12]
            mol = next(Chem.SDMolSupplier(f'{FIX}/{split}/{sid}.sdf', sanitize=False))
            try:
                Chem.SanitizeMol(mol); smi = Chem.MolToSmiles(mol)
            except Exception:
                smi = ''
            rows.append(dict(
                id=sid, origin_split=split, assay_id=a['assay_id'],
                measurement_type=a['measurement_type'],
                pAff=round(6.0 - float(a['value']), 4), mw=round(float(a['mw']), 3),
                n_lig_atoms=mol.GetNumAtoms(), lig_smiles=smi,
                n_rec_chains=len(chains), rec_seqs=';'.join(chains), rec_key=key))
            if n % 500 == 0:
                print(f'  {split} {n}/{len(ids)}', flush=True)

    out = f'{ROOT}/data/cv/pool.csv'
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    keys = {r['rec_key'] for r in rows}
    print(f'\n{out}: {len(rows)} complexes, {len(keys)} exact receptors, '
          f'{len({r["assay_id"] for r in rows})} assays')
    # a receptor that spans origin splits is expected only if the v2 split leaked;
    # report it as a sanity check on the incoming data
    from collections import defaultdict
    spl = defaultdict(set)
    for r in rows:
        spl[r['rec_key']].add(r['origin_split'])
    multi = [k for k, v in spl.items() if len(v) > 1]
    print(f'exact receptors spanning >1 origin split: {len(multi)} '
          f'(v2 splits claim receptor-disjoint, so this should be 0)')


if __name__ == '__main__':
    sys.exit(main())
