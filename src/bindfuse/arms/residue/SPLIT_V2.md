# v2 evaluation split: residue arm

Adopted from trex's handoff bundle (incoming/handoff_split_v2/, md5 verified).

## Counts

    train   3234   (v1 train 3241 minus 7 identity-leak rows)
    val      997   of trex's 1003
    test     683   of trex's 726
    parked   303   unused_v2.txt: we built them, trex never did
    absent    49   missing_from_build_v2.txt: trex has them, we cannot build them

Every row we share with trex lands on the same side. Our lists are a strict
subset of theirs; exclude missing_from_build_v2.txt on their side to make the
two arms score identical rows.

## The 49 we cannot build

All ChEMBL, all flag_ncaa=1, 35 of 49 cyclic, 35 of 49 multi-chain peptide_seq.
Residue encoding needs a single-chain binder, so these were never in our build.
6 are v2-val, 43 are v2-test, which is why our test half skews canonical.

## The 7 dropped training rows

v2 promotes 251 rows out of `buffer` into evaluation. 21 of them share receptor
cluster rc0321 with 7 of our training rows, so those 7 became >=90%-identity
leaks and were dropped (trex's policy: the eval set keeps the receptor, train
gives it up). Under v1 the equivalent count was 0. Ids in
dropped_identity_leak_v2.txt.

## Superseded

v1 lists and manifests are in archive/split_v1_2026-08-22/. Nothing from v1 is
comparable to a v2 number: v1 val was 1132 different rows.
