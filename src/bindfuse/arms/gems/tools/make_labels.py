#!/usr/bin/env python3
"""Emit GEMS y-data JSON from the Boltz manifests.

GEMS wants log_kd_ki = pAff (higher = tighter).  The manifests store Boltz's
affinity convention, value = log10(IC50 in uM) = 6 - pAff, so we invert it.
Rounded to 4 dp because source pAff is given at 3-4 dp -- this recovers the
    original CSV value exactly (unrounded 6-value gives e.g. 4.69037 for 4.6904).
    Verified against data/finetune/{train,val}_labels.json: 0 mismatches.
"""
import json, sys, os, glob

CONS = '/home/nilsbeham/boltz_finetune/run_003_arch_verify/data/vanilla/consolidated'

def load_manifests():
    aff = {}
    for mf in ('manifest_v2.json', 'manifest_val_v2.json', 'manifest_test_v2.json'):
        for r in json.load(open(os.path.join(CONS, mf)))['records']:
            aff[r['id']] = r['affinity']
    return aff

def main(data_dir, out):
    aff = load_manifests()
    ids = sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{data_dir}/*.sdf'))
    d = {i: {'log_kd_ki': round(6.0 - float(aff[i]['value']), 4), 'dataset': ['general']} for i in ids}
    json.dump(d, open(out, 'w'), indent=0)
    print(f'{out}: {len(d)} labels')

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
