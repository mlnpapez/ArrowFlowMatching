"""Measure typed-arrow coverage of the generalized electron_arrows decomposition.

Samples training steps and reports which fraction decomposes into verified typed
arrows, the arrow-count distribution, and the failure breakdown.

Run on a CPU node::

    python scripts/probe_arrows.py [num_steps]
"""

import multiprocessing as mp
import sys

import numpy as np

from chem import be_matrix_from_smiles, electron_arrows, extract_changes, electron_path, featurize_be, mol_from_mapped_smiles
from data import load_steps


def probe(step: tuple[str, str, str]) -> tuple[str, int]:
    """Classify one step: identity / arrows-ok(n) / chain-only / fail."""
    reactant, product, _ = step
    if reactant == product:
        return "identity", 0
    _, _, rbe = featurize_be(mol_from_mapped_smiles(reactant))
    pbe = be_matrix_from_smiles(product)
    arrows = electron_arrows(rbe, pbe)
    chain = electron_path(extract_changes(rbe, pbe))
    if arrows is not None:
        kind = "arrows" if chain is not None else "arrows_nonchain"
        return kind, len(arrows)
    return ("fail_chain" if chain is not None else "fail"), 0


def main() -> None:
    num = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    steps = load_steps("data/flower_new_dataset/train.txt", limit=None, subsample=num, seed=0)
    with mp.Pool(16) as pool:
        results = pool.map(probe, steps, chunksize=64)
    kinds = [k for k, _ in results]
    counts = {k: kinds.count(k) for k in sorted(set(kinds))}
    total = len(results)
    print(f"total steps: {total}")
    for k, c in counts.items():
        print(f"  {k:16s} {c:7d}  {c / total:.4f}")
    ok = counts.get("arrows", 0) + counts.get("arrows_nonchain", 0) + counts.get("identity", 0)
    print(f"representable (incl. identity): {ok / total:.4f}")
    lens = np.array([n for k, n in results if k.startswith("arrows")])
    print(f"arrow count: mean {lens.mean():.2f}  p50 {np.percentile(lens, 50):.0f}  "
          f"p95 {np.percentile(lens, 95):.0f}  p99 {np.percentile(lens, 99):.0f}  max {lens.max()}")
    for cap in (6, 8, 10, 12, 16):
        print(f"  arrows <= {cap:2d}: {(lens <= cap).mean():.4f}")


if __name__ == "__main__":
    main()
