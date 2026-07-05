"""Categorize why ground-truth single-chain steps mis-decode under ELECTRO's rule."""

import multiprocessing as mp
import sys

import numpy as np

from chem import (
    Changes, apply_changes, be_matrix_from_smiles, canonical_match_smiles,
    electron_path, extract_changes, featurize_be, mol_from_mapped_smiles,
    path_bond_changes, product_smiles_from_be,
)
from data import load_steps


def decode_path(path, rbe):
    bonds = path_bond_changes(path, rbe)
    bond_sum = {}
    for i, j, d in bonds:
        bond_sum[i] = bond_sum.get(i, 0) + d
        bond_sum[j] = bond_sum.get(j, 0) + d
    lone = [(i, -s) for i, s in bond_sum.items() if s != 0]
    return apply_changes(rbe, Changes(bonds=bonds, lone=lone))


def probe(step):
    reactant, product, _ = step
    if reactant == product:
        return None
    rmol = mol_from_mapped_smiles(reactant)
    _, _, rbe = featurize_be(rmol)
    changes = extract_changes(rbe, be_matrix_from_smiles(product))
    path = electron_path(changes)
    if path is None:
        return None
    gt = canonical_match_smiles(product)
    pred = product_smiles_from_be(rmol, decode_path(path, rbe))
    if pred == gt:
        return "ok"
    # Categorize the failure.
    interior = set(path[1:-1])
    gt_lone = dict(changes.lone)
    mag2_bond = any(abs(d) > 2 for _, _, d in changes.bonds)          # |order change| > 1
    interior_lone = any(gt_lone.get(a, 0) != 0 for a in interior)
    # Does the true set of changed bonds equal the path's consecutive pairs?
    path_pairs = {frozenset((path[i], path[i + 1])) for i in range(len(path) - 1)}
    gt_pairs = {frozenset((i, j)) for i, j, _ in changes.bonds}
    pair_mismatch = path_pairs != gt_pairs
    endpoint_lone_multi = any(abs(gt_lone.get(a, 0)) > 2 for a in (path[0], path[-1]))
    if mag2_bond:
        return "mag2_bond"
    if pair_mismatch:
        return "pair_mismatch"
    if interior_lone:
        return "interior_lone"
    if endpoint_lone_multi:
        return "endpoint_lone_mag2"
    return "other"


def main():
    num = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    steps = load_steps("data/flower_new_dataset/val.txt", limit=num)
    with mp.Pool(16) as pool:
        res = [r for r in pool.map(probe, steps, chunksize=64) if r is not None]
    fails = [r for r in res if r != "ok"]
    total_chain = len(res)
    print(f"single-chain steps: {total_chain}, decode failures: {len(fails)} ({len(fails)/total_chain:.4f})")
    for k in sorted(set(fails)):
        c = fails.count(k)
        print(f"  {k:20s} {c:6d}  {c/len(fails):.4f} of failures  ({c/total_chain:.4f} of chains)")


if __name__ == "__main__":
    main()
