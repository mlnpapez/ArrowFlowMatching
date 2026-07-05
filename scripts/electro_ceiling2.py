"""Ceiling with the new fixed-parity self-bond ELECTRO path."""
import multiprocessing as mp, sys
from chem import (apply_changes, be_matrix_from_smiles, canonical_match_smiles,
    electro_orient_path, electro_path_to_changes, featurize_be, mol_from_mapped_smiles,
    product_smiles_from_be)
from data import load_steps

def probe(step):
    r,p,_=step
    rmol=mol_from_mapped_smiles(r); _,_,rbe=featurize_be(rmol)
    gt=canonical_match_smiles(p)
    if r==p: return "id_ok" if gt==canonical_match_smiles(r) else "id_bad"
    path=electro_orient_path(rbe, be_matrix_from_smiles(p))
    if path is None: return "unrepr"
    pred=product_smiles_from_be(rmol, apply_changes(rbe, electro_path_to_changes(path, rbe)))
    return "chain_ok" if pred==gt else "chain_fail"

def main():
    steps=load_steps("data/flower_new_dataset/val.txt", limit=int(sys.argv[1]) if len(sys.argv)>1 else 8000)
    with mp.Pool(16) as pool: res=pool.map(probe, steps, chunksize=64)
    n=len(res); k={x:res.count(x) for x in sorted(set(res))}
    for key,c in k.items(): print(f"  {key:12s} {c:6d} {c/n:.4f}")
    print(f"ORACLE ceiling (fixed-parity self-bond): {(k.get('id_ok',0)+k.get('chain_ok',0))/n:.4f}")

if __name__=="__main__": main()
