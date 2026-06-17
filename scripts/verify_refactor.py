"""Verify the refactored chem/collate functions match the previous behaviour."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from rdkit import Chem

from data import read_steps
from chem import (
    mol_from_mapped_smiles, be_matrix_from_smiles, graph_distance,
    featurize_be, atom_types_and_be, ATOM_TO_IDX, NUM_ATOM_SCALARS,
    _scalars_for_atom, _lone_pairs, _BOND_TO_ELECTRON,
)
from models.utils import CollateElectro, CollateReactron, CollateFlower


def old_featurize_mapped(mol):
    n = mol.GetNumAtoms()
    ai = np.zeros(n, dtype=np.int64)
    asc = np.zeros((n, NUM_ATOM_SCALARS), dtype=np.float32)
    bo = np.zeros((n, n), dtype=np.float32)
    for atom in mol.GetAtoms():
        idx = atom.GetIntProp("molAtomMapNumber") - 1
        ai[idx] = ATOM_TO_IDX[atom.GetSymbol()]
        asc[idx] = _scalars_for_atom(atom)
    for bond in mol.GetBonds():
        a1 = bond.GetBeginAtom().GetIntProp("molAtomMapNumber") - 1
        a2 = bond.GetEndAtom().GetIntProp("molAtomMapNumber") - 1
        o = bond.GetBondTypeAsDouble()
        bo[a1, a2] = o; bo[a2, a1] = o
    return ai, asc, bo


def old_be(mol):
    n = mol.GetNumAtoms()
    m = np.zeros((n, n), dtype=np.float64)
    for atom in mol.GetAtoms():
        idx = atom.GetIntProp("molAtomMapNumber") - 1
        m[idx, idx] = _lone_pairs(atom)
    for bond in mol.GetBonds():
        a1 = bond.GetBeginAtom().GetIntProp("molAtomMapNumber") - 1
        a2 = bond.GetEndAtom().GetIntProp("molAtomMapNumber") - 1
        s = _BOND_TO_ELECTRON[bond.GetBondType()] / 2.0
        m[a1, a2] = s; m[a2, a1] = s
    return m


def old_graph_distance(bond_order, max_dist=8):
    n = bond_order.shape[0]
    adj = bond_order > 0
    dist = np.full((n, n), max_dist + 2, dtype=np.int64)
    for src in range(n):
        dist[src, src] = 0
        frontier = [src]; depth = 0; visited = {src}
        while frontier:
            depth += 1; nxt = []
            for u in frontier:
                for v in np.nonzero(adj[u])[0]:
                    if v not in visited:
                        visited.add(int(v)); dist[src, v] = min(depth, max_dist + 1); nxt.append(int(v))
            frontier = nxt
    return dist


steps = read_steps("data/flower_new_dataset/train.txt", limit=2000)
nfeat = nbe = ndist = 0
for r, p, _ in steps:
    mol = mol_from_mapped_smiles(r)
    ai, asc, be = featurize_be(mol)
    oai, oasc, obo = old_featurize_mapped(mol)
    obe = old_be(mol)
    bo = be.astype(np.float32); np.fill_diagonal(bo, 0.0)
    assert np.array_equal(ai, oai), "atom_index mismatch"
    assert np.allclose(asc, oasc), "atom_scalars mismatch"
    assert np.allclose(bo, obo), "bond_order mismatch"
    assert np.allclose(be, obe), "be mismatch"
    fai, fbe = atom_types_and_be(mol)
    assert np.array_equal(fai, oai) and np.allclose(fbe, obe), "flower mismatch"
    nfeat += 1
    assert np.array_equal(graph_distance(bo), old_graph_distance(bo)), "dist mismatch"
    ndist += 1
print(f"featurize OK ({nfeat}), graph_distance OK ({ndist})")

# Eval-mode collate must contain eval-only keys; train-mode must not.
for Coll, extra in [(CollateFlower, {"reactant_mols"}),
                    (CollateElectro, {"reactant_mols", "reactant_be"}),
                    (CollateReactron, {"reactant_mols", "reactant_be"})]:
    e = Coll(eval_mode=True)(steps[:32])
    t = Coll(eval_mode=False)(steps[:32])
    assert "canonical_products" in e and extra <= set(e)
    assert "canonical_products" not in t and not (extra & set(t))
    assert "reactants" in t
    # shared tensors identical between modes
    for k in t:
        if hasattr(t[k], "shape"):
            assert t[k].shape == e[k].shape, f"{Coll.__name__} {k} shape"
    print(f"{Coll.__name__}: eval keys={sorted(set(e)-set(t))}  OK")
print("ALL CHECKS PASSED")
