"""Oracle ceiling for ELECTRO: decode the GROUND-TRUTH path and score Top-1.

For each step we take the true electron path (chem.electron_path on the extracted
changes), run it through ELECTRO's exact deterministic decode (path_bond_changes +
endpoint lone-pair rule), reconstruct the product and check it matches the canonical
ground truth.  This is the accuracy a *perfect* path predictor would reach, so it
upper-bounds ELECTRO on this dataset and localizes the gap (representation/decode vs
model quality).

Also breaks down the failure classes so we know whether to fix representation,
orientation, or the model.

Run on a CPU node::

    python scripts/electro_ceiling.py [num_steps]
"""

import multiprocessing as mp
import sys

import numpy as np

from chem import (
    Changes,
    apply_changes,
    be_matrix_from_smiles,
    canonical_match_smiles,
    electron_path,
    extract_changes,
    featurize_be,
    mol_from_mapped_smiles,
    path_bond_changes,
    product_smiles_from_be,
)
from data import load_steps


def decode_path(path, rbe):
    """ELECTRO's exact deterministic decode of an atom path -> product BE."""
    bonds = path_bond_changes(path, rbe)
    bond_sum = {}
    for i, j, d in bonds:
        bond_sum[i] = bond_sum.get(i, 0) + d
        bond_sum[j] = bond_sum.get(j, 0) + d
    lone = [(i, -s) for i, s in bond_sum.items() if s != 0]
    return apply_changes(rbe, Changes(bonds=bonds, lone=lone))


def probe(step):
    reactant, product, _ = step
    rmol = mol_from_mapped_smiles(reactant)
    _, _, rbe = featurize_be(rmol)
    gt = canonical_match_smiles(product)
    if reactant == product:
        return "identity_ok" if gt == canonical_match_smiles(reactant) else "identity_bad"
    changes = extract_changes(rbe, be_matrix_from_smiles(product))
    path = electron_path(changes)
    if path is None:
        return "nonchain_unrepr"
    pred = product_smiles_from_be(rmol, decode_path(path, rbe))
    return "chain_ok" if pred == gt else "chain_decode_fail"


def main():
    num = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    steps = load_steps("data/flower_new_dataset/val.txt", limit=num)
    with mp.Pool(16) as pool:
        res = pool.map(probe, steps, chunksize=64)
    total = len(res)
    kinds = {k: res.count(k) for k in sorted(set(res))}
    for k, c in kinds.items():
        print(f"  {k:20s} {c:6d}  {c/total:.4f}")
    ceiling = (kinds.get("identity_ok", 0) + kinds.get("chain_ok", 0)) / total
    print(f"\nORACLE Top-1 ceiling (perfect path predictor): {ceiling:.4f}")
    repr_ok = ceiling + kinds.get("chain_decode_fail", 0) / total
    print(f"representable (incl. decode-imperfect): {repr_ok:.4f}")


if __name__ == "__main__":
    main()
