"""Test which sign-assignment decode rule maximizes ELECTRO's oracle ceiling."""
import multiprocessing as mp, sys
import numpy as np
from chem import (Changes, apply_changes, be_matrix_from_smiles, canonical_match_smiles,
    electron_path, extract_changes, featurize_be, mol_from_mapped_smiles,
    path_bond_changes, product_smiles_from_be)
from data import load_steps

def decode_with_signs(path, rbe, signs):
    """signs: list of +/-2 (electron units) per consecutive edge."""
    bonds, bsum = [], {}
    for (a,b), s in zip(zip(path[:-1], path[1:]), signs):
        i,j = (a,b) if a<b else (b,a)
        bonds.append((i,j,s)); bsum[i]=bsum.get(i,0)+s; bsum[j]=bsum.get(j,0)+s
    lone=[(i,-s) for i,s in bsum.items() if s!=0]
    return apply_changes(rbe, Changes(bonds=bonds, lone=lone))

def try_parity(path, rbe, first_remove):
    s = -2 if first_remove else 2
    signs=[]
    for _ in range(len(path)-1):
        signs.append(s); s=-s
    return decode_with_signs(path, rbe, signs)

def probe(step):
    reactant, product,_ = step
    if reactant==product: return ("id", True)
    rmol=mol_from_mapped_smiles(reactant); _,_,rbe=featurize_be(rmol)
    ch=extract_changes(rbe, be_matrix_from_smiles(product))
    path=electron_path(ch)
    if path is None: return None
    gt=canonical_match_smiles(product)
    # Rule A: existence-based (current)
    a = product_smiles_from_be(rmol, apply_changes(rbe, _current_changes(path,rbe)))==gt
    # Rule B: best of both parities
    b = (product_smiles_from_be(rmol, try_parity(path,rbe,True))==gt or
         product_smiles_from_be(rmol, try_parity(path,rbe,False))==gt)
    # Rule C: GT per-edge signs
    gtb={frozenset((i,j)):d for i,j,d in ch.bonds}
    signs=[gtb[frozenset((path[k],path[k+1]))] for k in range(len(path)-1)]
    c = product_smiles_from_be(rmol, decode_with_signs(path,rbe,signs))==gt
    return (a,b,c)

def _current_changes(path,rbe):
    bonds=path_bond_changes(path,rbe); bsum={}
    for i,j,d in bonds: bsum[i]=bsum.get(i,0)+d; bsum[j]=bsum.get(j,0)+d
    return Changes(bonds=bonds, lone=[(i,-s) for i,s in bsum.items() if s!=0])

def main():
    steps=load_steps("data/flower_new_dataset/val.txt", limit=int(sys.argv[1]) if len(sys.argv)>1 else 8000)
    with mp.Pool(16) as p: res=[r for r in p.map(probe, steps, chunksize=64) if r is not None]
    ids=sum(1 for r in res if r==("id",True)); chains=[r for r in res if r!=("id",True)]
    n=len(res)
    A=(ids+sum(r[0] for r in chains))/n; B=(ids+sum(r[1] for r in chains))/n; C=(ids+sum(r[2] for r in chains))/n
    print(f"steps={n} chains={len(chains)}")
    print(f"Rule A existence-based (CURRENT): {A:.4f}")
    print(f"Rule B best-of-both-parities:     {B:.4f}")
    print(f"Rule C GT-per-edge-signs (repr):  {C:.4f}")

if __name__=="__main__": main()
