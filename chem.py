"""Chemistry utilities: BE matrix, electron arrows, SMILES handling, graph featurization.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from rdkit import Chem
from rdkit import RDLogger
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# BE matrix
# ---------------------------------------------------------------------------

#: Padding token (index 0) followed by every element symbol the models support.
ELEM_LIST: list[str] = [
    "PAD", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Na", "Mg", "Al",
    "Si", "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "Cr", "Mn", "Fe", "Co",
    "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Sr", "Y", "Zr", "Mo", "Tc",
    "Ru", "Rh", "Pd", "Ag", "In", "Sn", "Sb", "Te", "I", "Cs", "Ba", "La", "Ce",
    "Eu", "Yb", "Ta", "W", "Os", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "V", "Sm",
]

ATOM_TO_IDX: dict[str, int] = {elem: i for i, elem in enumerate(ELEM_LIST)}

#: Padding value for BE matrices in a batch.
MATRIX_PAD: float = -30.0

_BOND_TO_ELECTRON: dict[Chem.rdchem.BondType, int] = {
    Chem.rdchem.BondType.SINGLE: 2,
    Chem.rdchem.BondType.DOUBLE: 4,
    Chem.rdchem.BondType.TRIPLE: 6,
    Chem.rdchem.BondType.AROMATIC: 3,
    Chem.rdchem.BondType.DATIVE: 2,
}
_ELECTRON_TO_BOND: dict[int, Chem.rdchem.BondType] = {
    2: Chem.rdchem.BondType.SINGLE,
    4: Chem.rdchem.BondType.DOUBLE,
    6: Chem.rdchem.BondType.TRIPLE,
}

_PERIODIC_TABLE = Chem.GetPeriodicTable()

_PARSER = Chem.SmilesParserParams()
_PARSER.removeHs = False
_PARSER.sanitize = True


def mol_from_mapped_smiles(smiles: str) -> Chem.Mol:
    """Parse an atom-mapped SMILES string into a Kekulized RDKit molecule.

    Parameters
    ----------
    smiles : str
        Atom-mapped SMILES; every atom must carry a ``molAtomMapNumber``.

    Returns
    -------
    Chem.Mol
        Parsed, Kekulized molecule.
    """
    mol = Chem.MolFromSmiles(smiles, _PARSER)
    Chem.Kekulize(mol)
    return mol


def _lone_pairs(atom: Chem.Atom) -> int:
    """Return the lone-pair electron count placed on the BE-matrix diagonal."""
    valence = _PERIODIC_TABLE.GetNOuterElecs(atom.GetAtomicNum())
    charge = atom.GetFormalCharge()
    bonds = sum(bond.GetBondTypeAsDouble() for bond in atom.GetBonds())
    hydrogens = atom.GetTotalNumHs()
    return int(valence - charge - bonds - hydrogens)


def _traverse_mapped(
    mol: Chem.Mol, want_scalars: bool
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Single pass over a Kekulized, atom-mapped molecule.

    Returns ``(atom_index, atom_scalars, be)`` ordered by ``molAtomMapNumber``.
    Because the molecule is Kekulized, every bond order is an integer, so the
    off-diagonal of the BE matrix *is* the bond-order adjacency — graph models
    read both their ``bond_order`` input and the reactant BE matrix from this one
    traversal instead of featurising the molecule twice.  ``atom_scalars`` is
    ``None`` when ``want_scalars`` is False (matrix-only callers skip the six
    per-atom RDKit property lookups).

    Parameters
    ----------
    mol : Chem.Mol
        Kekulized molecule with contiguous 1-based map numbers.
    want_scalars : bool
        Compute the per-atom scalar feature block.

    Returns
    -------
    tuple of np.ndarray
        ``(atom_index, atom_scalars_or_None, be)``.
    """
    n = mol.GetNumAtoms()
    atom_index = np.zeros(n, dtype=np.int64)
    atom_scalars = np.zeros((n, NUM_ATOM_SCALARS), dtype=np.float32) if want_scalars else None
    be = np.zeros((n, n), dtype=np.float64)
    for atom in mol.GetAtoms():
        idx = atom.GetIntProp("molAtomMapNumber") - 1
        atom_index[idx] = ATOM_TO_IDX[atom.GetSymbol()]
        be[idx, idx] = _lone_pairs(atom)
        if want_scalars:
            atom_scalars[idx] = _scalars_for_atom(atom)
    for bond in mol.GetBonds():
        a1 = bond.GetBeginAtom().GetIntProp("molAtomMapNumber") - 1
        a2 = bond.GetEndAtom().GetIntProp("molAtomMapNumber") - 1
        shared = _BOND_TO_ELECTRON[bond.GetBondType()] / 2.0
        be[a1, a2] = shared
        be[a2, a1] = shared
    return atom_index, atom_scalars, be


def be_matrix_from_mol(mol: Chem.Mol) -> np.ndarray:
    """Build the BE matrix of a Kekulized, atom-mapped molecule.

    Parameters
    ----------
    mol : Chem.Mol
        Kekulized molecule with contiguous 1-based map numbers.

    Returns
    -------
    np.ndarray
        Symmetric ``(N, N)`` float matrix; diagonal = lone pairs, off-diagonal =
        half the bonding electrons.
    """
    return _traverse_mapped(mol, want_scalars=False)[2]


def atom_types_and_be(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(atom_index, be)`` from one traversal (for the FlowER collate)."""
    atom_index, _, be = _traverse_mapped(mol, want_scalars=False)
    return atom_index, be


def featurize_be(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(atom_index, atom_scalars, be)`` from one traversal.

    The graph baselines (Electro, Reactron) derive their ``bond_order`` input by
    zeroing the BE diagonal, and reuse ``be`` directly as the reactant BE matrix.
    """
    return _traverse_mapped(mol, want_scalars=True)


def be_matrix_from_smiles(smiles: str) -> np.ndarray:
    """Convenience wrapper: parse ``smiles`` then build its BE matrix."""
    return be_matrix_from_mol(mol_from_mapped_smiles(smiles))


def be_to_sparse(be: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compress a symmetric BE matrix to its nonzero upper triangle.

    Only the upper triangle (including the lone-pair diagonal) is stored: the
    matrix is symmetric, so the lower triangle is redundant.  This is the on-disk
    form of the featurization cache — a dense ``(N, N)`` BE matrix would cost
    ``O(N²)`` per step (hundreds of GB over the dataset), whereas the bond/lone
    structure is ``O(N)``.  All BE values (0, ½, 1, 1½, 2, … and integer lone
    pairs) are exactly representable in float16, so the round-trip is lossless.

    Parameters
    ----------
    be : np.ndarray
        Symmetric ``(N, N)`` BE matrix.

    Returns
    -------
    tuple of np.ndarray
        ``(rows, cols, vals)`` for the nonzero upper-triangular entries.
    """
    iu, ju = np.triu_indices(be.shape[0])
    vals = be[iu, ju]
    nz = vals != 0.0
    return iu[nz].astype(np.int16), ju[nz].astype(np.int16), vals[nz].astype(np.float16)


def sparse_to_be(n: int, rows: np.ndarray, cols: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Rebuild a dense symmetric BE matrix from :func:`be_to_sparse` output.

    Parameters
    ----------
    n : int
        Number of atoms.
    rows, cols, vals : np.ndarray
        Nonzero upper-triangular entries.

    Returns
    -------
    np.ndarray
        Dense ``(N, N)`` float64 BE matrix.
    """
    be = np.zeros((n, n), dtype=np.float64)
    be[rows, cols] = vals
    be[cols, rows] = vals
    return be


def atom_types_from_mol(mol: Chem.Mol) -> np.ndarray:
    """Return per-atom element indices ordered by ``molAtomMapNumber``.

    Parameters
    ----------
    mol : Chem.Mol
        Kekulized, atom-mapped molecule.

    Returns
    -------
    np.ndarray
        Integer array of length ``N`` with :data:`ATOM_TO_IDX` indices.
    """
    return _traverse_mapped(mol, want_scalars=False)[0]


def atom_types_from_smiles(smiles: str) -> np.ndarray:
    """Return per-atom element indices ordered by ``molAtomMapNumber``.

    Parameters
    ----------
    smiles : str
        Atom-mapped SMILES.

    Returns
    -------
    np.ndarray
        Integer array of length ``N`` with :data:`ATOM_TO_IDX` indices.
    """
    return atom_types_from_mol(mol_from_mapped_smiles(smiles))


def _formal_charge(atom: Chem.Atom, lone_pair_electrons: float) -> int:
    """Recover the formal charge implied by a lone-pair count on ``atom``."""
    valence = _PERIODIC_TABLE.GetNOuterElecs(atom.GetAtomicNum())
    bonds = sum(bond.GetBondTypeAsDouble() for bond in atom.GetBonds())
    hydrogens = atom.GetTotalNumHs()
    return int(valence - lone_pair_electrons - bonds - hydrogens)


def mol_from_be_matrix(template: Chem.Mol, matrix: np.ndarray) -> Chem.Mol:
    """Rebuild a molecule from a template plus an integer BE matrix.

    Parameters
    ----------
    template : Chem.Mol
        Molecule defining the atom set (typically the step reactant).
    matrix : np.ndarray
        Integer BE matrix of shape ``(N, N)``.

    Returns
    -------
    Chem.Mol
        Editable molecule with bonds and formal charges set from ``matrix``.
    """
    rw = Chem.RWMol(template)
    rw.UpdatePropertyCache(strict=False)
    amap: dict[int, int] = {
        atom.GetIntProp("molAtomMapNumber") - 1: atom.GetIdx()
        for atom in rw.GetAtoms()
    }
    for bond in list(rw.GetBonds()):
        rw.RemoveBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
    sym = matrix + matrix.T
    n = matrix.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    bond_orders = sym[iu, ju]
    for i, j, electrons in zip(
        iu[bond_orders != 0], ju[bond_orders != 0], bond_orders[bond_orders != 0]
    ):
        rw.AddBond(amap[int(i)], amap[int(j)], _ELECTRON_TO_BOND[int(round(electrons))])
    diag = np.diagonal(matrix)
    for i in range(n):
        atom = rw.GetAtomWithIdx(amap[i])
        atom.SetFormalCharge(_formal_charge(atom, float(diag[i])))
    return rw


def _saferound(values: np.ndarray, target: int) -> np.ndarray:
    """Round ``values`` to integers summing to ``target`` (largest-fractional-part strategy).

    Parameters
    ----------
    values : np.ndarray
        Flat float array to round.
    target : int
        Required integer sum of the result.

    Returns
    -------
    np.ndarray
        Integer array with same shape as ``values`` summing to ``target``.
    """
    floor = np.floor(values).astype(np.int64)
    residual = int(target - floor.sum())
    order = np.argsort(-(values - floor))
    chosen = order[: abs(residual)]
    floor[chosen] += int(np.sign(residual))
    return floor


def round_be_matrix(matrix: np.ndarray) -> np.ndarray:
    """Discretize a continuous BE matrix to integers, conserving the total sum.

    Mirrors FlowER's ``redistribute_round``.

    Parameters
    ----------
    matrix : np.ndarray
        Continuous ``(N, N)`` BE matrix from ODE integration.

    Returns
    -------
    np.ndarray
        Integer ``(N, N)`` matrix with the same total sum.
    """
    target = int(round(float(matrix.sum())))
    flat = _saferound(matrix.reshape(-1), target)
    return flat.reshape(matrix.shape)


# ---------------------------------------------------------------------------
# Electron arrows / Changes
# ---------------------------------------------------------------------------

@dataclass
class Changes:
    """Integer electron redistribution of one elementary step.

    Attributes
    ----------
    bonds : list of (int, int, int)
        ``(i, j, delta_order)`` with ``i < j``.
    lone : list of (int, int)
        ``(i, delta_electrons)`` change in lone-pair electrons on atom ``i``.
    """

    bonds: list[tuple[int, int, int]] = field(default_factory=list)
    lone: list[tuple[int, int]] = field(default_factory=list)

    def is_empty(self) -> bool:
        """Return ``True`` when nothing changes (a terminating pseudo-step)."""
        return len(self.bonds) == 0 and len(self.lone) == 0


def extract_changes(reactant_be: np.ndarray, product_be: np.ndarray) -> Changes:
    """Compute the integer Changes between two BE matrices.

    Parameters
    ----------
    reactant_be, product_be : np.ndarray
        Symmetric BE matrices (same atom indexing).

    Returns
    -------
    Changes
        Bond-order and lone-pair differences (product minus reactant).
    """
    delta = product_be - reactant_be
    n = delta.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    bond_delta = np.rint((delta + delta.T)[iu, ju]).astype(int)
    bonds = [
        (int(i), int(j), int(d))
        for i, j, d in zip(iu[bond_delta != 0], ju[bond_delta != 0], bond_delta[bond_delta != 0])
    ]
    lone_delta = np.rint(np.diagonal(delta)).astype(int)
    lone = [(int(i), int(d)) for i, d in enumerate(lone_delta) if d != 0]
    return Changes(bonds=bonds, lone=lone)


def apply_changes(reactant_be: np.ndarray, changes: Changes) -> np.ndarray:
    """Apply Changes to a reactant BE matrix, returning the product.

    Parameters
    ----------
    reactant_be : np.ndarray
        Symmetric reactant BE matrix.
    changes : Changes
        Electron redistribution to apply.

    Returns
    -------
    np.ndarray
        Product BE matrix.
    """
    product = reactant_be.copy()
    for i, j, d in changes.bonds:
        product[i, j] += d / 2.0
        product[j, i] += d / 2.0
    for i, d in changes.lone:
        product[i, i] += d
    return product


def electron_path(changes: Changes) -> list[int] | None:
    """Order a step's changed bonds into an ELECTRO-style electron path.

    Parameters
    ----------
    changes : Changes
        Electron redistribution of the step.

    Returns
    -------
    list of int or None
        The ordered atom-index path, or ``None`` if not a single alternating chain.
    """
    if len(changes.bonds) == 0:
        return None
    adjacency: dict[int, list[tuple[int, int]]] = {}
    for i, j, d in changes.bonds:
        sign = 1 if d > 0 else -1
        adjacency.setdefault(i, []).append((j, sign))
        adjacency.setdefault(j, []).append((i, sign))
    endpoints = [a for a, nbrs in adjacency.items() if len(nbrs) == 1]
    if len(endpoints) != 2:
        return None
    # An electron path alternates broken/formed bonds but may *start* with either:
    # a lone-pair-sourced chain forms a bond first.  Try both endpoints as the start
    # and accept whichever yields a consistent alternation, so add-first chains are
    # not wrongly rejected (the ordering is inverted by ``path_bond_changes`` using
    # the reactant BE to fix the first edge's sign).
    for start in sorted(endpoints):
        path = [start]
        visited_edges: set[frozenset[int]] = set()
        current = start
        expected = adjacency[start][0][1]
        consistent = True
        while True:
            nexts = [(nbr, sign) for nbr, sign in adjacency[current] if frozenset((current, nbr)) not in visited_edges]
            if len(nexts) == 0:
                break
            nbr, sign = nexts[0]
            if sign != expected:
                consistent = False
                break
            visited_edges.add(frozenset((current, nbr)))
            path.append(nbr)
            current = nbr
            expected = -expected
        if consistent and len(visited_edges) == len(changes.bonds):
            return path
    return None


def path_to_changes(path: list[int]) -> Changes:
    """Invert electron_path: build full Changes from an atom path.

    The bond deltas are in the same electron units as :func:`extract_changes`
    and :func:`apply_changes` (i.e. ``+/-2`` per alternating remove/add edge, not
    ``+/-1`` bond-order steps).  Breaking or forming a bond relocates that bond's
    pair of electrons, so the per-atom change in bonding electrons is compensated
    by an equal and opposite lone-pair change; for an alternating chain only the
    two path endpoints carry a net change.  Emitting these endpoint lone pairs is
    what makes the reconstructed product BE matrix (and hence the formal charges)
    correct — without them every non-trivial decoded path is invalid.

    Parameters
    ----------
    path : list of int
        Ordered atom indices; bonds alternate remove/add.

    Returns
    -------
    Changes
        Bond and lone-pair changes implied by the alternating path.
    """
    bonds: list[tuple[int, int, int]] = []
    bond_sum: dict[int, int] = {}
    sign = -2
    for a, b in zip(path[:-1], path[1:]):
        i, j = (a, b) if a < b else (b, a)
        bonds.append((i, j, sign))
        bond_sum[i] = bond_sum.get(i, 0) + sign
        bond_sum[j] = bond_sum.get(j, 0) + sign
        sign = -sign
    lone = [(i, -s) for i, s in bond_sum.items() if s != 0]
    return Changes(bonds=bonds, lone=lone)


def electron_arrows(reactant_be: np.ndarray, product_be: np.ndarray) -> list[tuple[int, int]] | None:
    """Decompose a step into an ordered list of single-electron-pair arrows.

    Reactron predicts the reaction one **arrow** at a time (source -> sink electron
    pair).  A linear-electron-flow step's electron path ``[a_0, ..., a_L]`` (ordered
    from the lone-pair **donor** endpoint to the **acceptor** endpoint) is exactly
    the sequence of arrows ``(a_i, a_{i+1})``: each arrow moves one pair from
    ``a_i`` to ``a_{i+1}``.  Whether that pair *forms* a new bond or *breaks* an
    existing one is inferred from the running bond-electron matrix at decode time
    (see :func:`apply_arrow`), so the atom-pair sequence is all that is stored.

    The donor endpoint is the path end whose lone-pair electrons decrease; the
    acceptor endpoint is the end whose lone-pair electrons increase.  Steps that are
    not a single alternating chain, or whose endpoints do not show the expected
    donor/acceptor lone-pair change, return ``None`` (unrepresentable — treated as a
    terminating/null step, the linear-electron-flow ceiling).

    Parameters
    ----------
    reactant_be, product_be : np.ndarray
        Symmetric BE matrices (same atom indexing).

    Returns
    -------
    list of (int, int) or None
        Ordered ``(source_atom, sink_atom)`` arrows, or ``None`` if not representable.
    """
    changes = extract_changes(reactant_be, product_be)
    chain = electron_path(changes)
    if chain is None:
        return None
    lone_map = dict(changes.lone)
    donor, acceptor = lone_map.get(chain[0], 0), lone_map.get(chain[-1], 0)
    if donor < 0 and acceptor > 0:
        ordered = chain
    elif acceptor < 0 and donor > 0:
        ordered = chain[::-1]
    else:
        return None
    return [(ordered[i], ordered[i + 1]) for i in range(len(ordered) - 1)]


def apply_arrow(be: np.ndarray, source: int, sink: int) -> np.ndarray:
    """Apply one electron-pair arrow ``source -> sink`` to a BE matrix.

    If the two atoms are already bonded the arrow **breaks** one bond order and
    localizes the freed pair as a lone pair on the ``sink``; otherwise it **forms**
    one bond order, drawing the pair from a lone pair on the ``source``.  Every arrow
    conserves electrons (a pair leaves one site and arrives at another).

    Parameters
    ----------
    be : np.ndarray
        Symmetric BE matrix (modified copy returned).
    source, sink : int
        Ordered arrow endpoints.

    Returns
    -------
    np.ndarray
        The BE matrix after the arrow.
    """
    out = be.copy()
    if out[source, sink] > 0:
        out[source, sink] -= 1.0
        out[sink, source] -= 1.0
        out[sink, sink] += 2.0
    else:
        out[source, sink] += 1.0
        out[sink, source] += 1.0
        out[source, source] -= 2.0
    return out


def path_bond_changes(path: list[int], reactant_be: np.ndarray) -> list[tuple[int, int, int]]:
    """Bond-order changes along an electron path, signs read from the reactant BE.

    The first edge is a bond removal (delta ``-2``) if that bond already exists in
    the reactant, otherwise a bond formation (``+2``); subsequent edges strictly
    alternate.  Reading the first sign from the reactant makes both remove-first and
    lone-pair-sourced (form-first) chains decode correctly.  Unlike
    :func:`path_to_changes` this returns *only* the bond changes -- the lone-pair
    localization (which a bare atom path cannot encode) is predicted separately by
    the model, making the reconstruction lossless for the chains it represents.

    Parameters
    ----------
    path : list of int
        Ordered atom indices of the electron path.
    reactant_be : np.ndarray
        Reactant BE matrix, used to sign the first edge.

    Returns
    -------
    list of (int, int, int)
        ``(i, j, delta)`` bond-order changes with ``i < j`` in electron units.
    """
    i0, j0 = (path[0], path[1]) if path[0] < path[1] else (path[1], path[0])
    sign = -2 if reactant_be[i0, j0] > 0 else 2
    bonds: list[tuple[int, int, int]] = []
    for a, b in zip(path[:-1], path[1:]):
        i, j = (a, b) if a < b else (b, a)
        bonds.append((i, j, sign))
        sign = -sign
    return bonds


def encode_moves(changes: Changes) -> str:
    """Serialize Changes as an exactly invertible electron-movement string.

    Parameters
    ----------
    changes : Changes
        Electron redistribution of the step.

    Returns
    -------
    str
        Space-separated move tokens (``""`` for a terminating step).
    """
    tokens: list[str] = []
    for i, j, d in changes.bonds:
        tokens.append(f"B {i + 1} {j + 1} {d}")
    for i, d in changes.lone:
        tokens.append(f"L {i + 1} {d}")
    return " ".join(tokens)


def _is_int(token: str) -> bool:
    """Return ``True`` if ``token`` is a (possibly negative) integer literal."""
    return token.removeprefix("-").isdigit()


def parse_moves(text: str) -> Changes:
    """Invert encode_moves, rebuilding Changes from its string.

    Parameters
    ----------
    text : str
        A move string as produced by encode_moves.

    Returns
    -------
    Changes
        The decoded electron redistribution.
    """
    tokens = text.split()
    bonds: list[tuple[int, int, int]] = []
    lone: list[tuple[int, int]] = []
    pos = 0
    while pos < len(tokens):
        kind = tokens[pos]
        if kind == "B" and pos + 3 < len(tokens) and all(_is_int(tokens[pos + k]) for k in (1, 2, 3)):
            bonds.append((int(tokens[pos + 1]) - 1, int(tokens[pos + 2]) - 1, int(tokens[pos + 3])))
            pos += 4
        elif kind == "L" and pos + 2 < len(tokens) and all(_is_int(tokens[pos + k]) for k in (1, 2)):
            lone.append((int(tokens[pos + 1]) - 1, int(tokens[pos + 2])))
            pos += 3
        else:
            pos += 1
    return Changes(bonds=bonds, lone=lone)


# ---------------------------------------------------------------------------
# SMILES utilities
# ---------------------------------------------------------------------------

#: Token regex from Schwaller et al. (Molecular Transformer).
_TOKEN_RE = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])"
)

_SANITIZE_PARSER = Chem.SmilesParserParams()
_SANITIZE_PARSER.removeHs = False
_SANITIZE_PARSER.sanitize = True


def tokenize_smiles(smiles: str) -> list[str]:
    """Split a SMILES string into chemically meaningful tokens.

    Parameters
    ----------
    smiles : str
        Input SMILES.

    Returns
    -------
    list of str
        Ordered tokens covering the whole string.
    """
    return _TOKEN_RE.findall(smiles)


def canonical_match_smiles(smiles: str) -> str:
    """Canonical, atom-map-free, sanitized SMILES for equality testing.

    Parameters
    ----------
    smiles : str
        Possibly atom-mapped SMILES.

    Returns
    -------
    str
        Canonical non-isomeric SMILES, or ``""`` if unparseable.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def represent(smiles: str, explicit_h: bool = False) -> str:
    """Map-free SMILES representation for the sequence/graph baselines.

    Parameters
    ----------
    smiles : str
        Atom-mapped SMILES.
    explicit_h : bool
        When ``True`` produce Kekulé SMILES with explicit hydrogens (G2S+H).

    Returns
    -------
    str
        Canonical atom-map-free SMILES, or ``""`` if unparseable.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    if explicit_h:
        mol = Chem.AddHs(mol)
        Chem.Kekulize(mol, clearAromaticFlags=True)
        return Chem.MolToSmiles(mol, kekuleSmiles=True)
    return Chem.MolToSmiles(mol)


def product_from_be_matrix(reactant_mol: Chem.Mol, matrix: np.ndarray) -> tuple[str, bool]:
    """Reconstruct the product of an elementary step from a predicted BE matrix.

    Parameters
    ----------
    reactant_mol : Chem.Mol
        Template molecule supplying the atom set.
    matrix : np.ndarray
        Continuous BE matrix predicted by a model.

    Returns
    -------
    tuple of (str, bool)
        ``(mapped_product_smiles, valid)``.
    """
    rounded = round_be_matrix(matrix)
    product = _safe_build(reactant_mol, rounded)
    if product is None:
        return "", False
    parsed = Chem.MolFromSmiles(product, _SANITIZE_PARSER)
    if parsed is None:
        return "", False
    return Chem.MolToSmiles(parsed), True


def _safe_build(reactant_mol: Chem.Mol, rounded: np.ndarray) -> str | None:
    """Build a SMILES from an integer BE matrix, returning ``None`` if invalid.

    Arbitrary model output can encode chemically impossible states; this is the
    single place where catching exceptions is warranted because the failure modes
    of arbitrary matrices are unbounded.
    """
    try:
        return Chem.MolToSmiles(mol_from_be_matrix(reactant_mol, rounded))
    except (KeyError, ValueError, RuntimeError):
        return None


def product_smiles_from_be(reactant_mol: Chem.Mol, matrix: np.ndarray) -> str:
    """Reconstruct a canonical map-free product SMILES from a BE matrix in one pass.

    Builds, sanitizes, removes hydrogens, strips atom maps, and canonicalizes
    directly on the editable molecule, avoiding the two intermediate SMILES
    round-trips of ``product_from_be_matrix`` followed by
    ``canonical_match_smiles`` (which roughly triples the RDKit work per
    candidate).

    Parameters
    ----------
    reactant_mol : Chem.Mol
        Template molecule supplying the atom set.
    matrix : np.ndarray
        Continuous BE matrix predicted by a model.

    Returns
    -------
    str
        Canonical non-isomeric product SMILES, or ``""`` if invalid.
    """
    rounded = round_be_matrix(matrix)
    try:
        mol = mol_from_be_matrix(reactant_mol, rounded)
        Chem.SanitizeMol(mol)
        mol = Chem.RemoveHs(mol)
    except (KeyError, ValueError, RuntimeError):
        return ""
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def product_mapped_smiles_from_be(reactant_mol: Chem.Mol, matrix: np.ndarray) -> str:
    """Reconstruct an atom-mapped product SMILES from a BE matrix, or ``""``.

    FlowER's recursive pathway generation re-feeds mapped products as reactants,
    so it needs the atom-mapped form rather than the canonical map-free one.

    Parameters
    ----------
    reactant_mol : Chem.Mol
        Template molecule supplying the atom set.
    matrix : np.ndarray
        Continuous BE matrix predicted by a model.

    Returns
    -------
    str
        Atom-mapped product SMILES, or ``""`` if invalid.
    """
    smiles, valid = product_from_be_matrix(reactant_mol, matrix)
    return smiles if valid else ""


class SmilesVocab:
    """Token vocabulary with special symbols for sequence-to-sequence models.

    Parameters
    ----------
    tokens : list of str
        Sorted list of unique content tokens from training data.
    """

    PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"

    def __init__(self, tokens: list[str]):
        specials = [self.PAD, self.BOS, self.EOS, self.UNK]
        self.itos: list[str] = specials + tokens
        self.stoi: dict[str, int] = {tok: i for i, tok in enumerate(self.itos)}
        self.pad_id = self.stoi[self.PAD]
        self.bos_id = self.stoi[self.BOS]
        self.eos_id = self.stoi[self.EOS]
        self.unk_id = self.stoi[self.UNK]

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def from_smiles_iter(cls, smiles_iter) -> "SmilesVocab":
        """Build a vocabulary from an iterable of SMILES strings."""
        vocab: set[str] = set()
        for smi in smiles_iter:
            vocab.update(tokenize_smiles(smi))
        return cls(sorted(vocab))

    def encode(self, smiles: str, add_bos_eos: bool = True) -> list[int]:
        """Encode a SMILES string to token ids.

        Parameters
        ----------
        smiles : str
            Input SMILES.
        add_bos_eos : bool
            Prepend BOS and append EOS tokens.

        Returns
        -------
        list of int
            Token ids.
        """
        ids = [self.stoi.get(tok, self.unk_id) for tok in tokenize_smiles(smiles)]
        if add_bos_eos:
            ids = [self.bos_id, *ids, self.eos_id]
        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode token ids back to a SMILES string.

        Parameters
        ----------
        ids : list of int
            Token ids.

        Returns
        -------
        str
            Decoded SMILES string.
        """
        specials = {self.pad_id, self.bos_id, self.eos_id, self.unk_id}
        return "".join(self.itos[i] for i in ids if i not in specials)


# ---------------------------------------------------------------------------
# Graph featurization
# ---------------------------------------------------------------------------

#: Number of scalar (non-embedding) atom features.
NUM_ATOM_SCALARS: int = 6


def _scalars_for_atom(atom: Chem.Atom) -> list[float]:
    """Return the per-atom scalar feature vector."""
    return [
        float(atom.GetFormalCharge()),
        float(atom.GetDegree()),
        float(atom.GetTotalNumHs()),
        float(atom.GetIsAromatic()),
        float(atom.IsInRing()),
        float(atom.GetTotalValence()),
    ]


def featurize_mapped(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Featurize a Kekulized, atom-mapped molecule (uses ``molAtomMapNumber`` ordering).

    Parameters
    ----------
    mol : Chem.Mol
        Kekulized molecule with contiguous 1-based map numbers.

    Returns
    -------
    tuple of np.ndarray
        ``(atom_index, atom_scalars, bond_order)`` where ``atom_index`` has shape
        ``(N,)``, ``atom_scalars`` has shape ``(N, NUM_ATOM_SCALARS)`` and
        ``bond_order`` has shape ``(N, N)``.
    """
    atom_index, atom_scalars, be = _traverse_mapped(mol, want_scalars=True)
    bond_order = be.astype(np.float32)
    np.fill_diagonal(bond_order, 0.0)
    return atom_index, atom_scalars, bond_order


def featurize(smiles: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Featurize an atom-mapped molecule into dense arrays.

    Parameters
    ----------
    smiles : str
        Atom-mapped SMILES.

    Returns
    -------
    tuple of np.ndarray
        ``(atom_index, atom_scalars, bond_order)``.
    """
    return featurize_mapped(mol_from_mapped_smiles(smiles))


def featurize_mol(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Featurize a molecule in RDKit atom order (no map numbers required).

    Parameters
    ----------
    mol : Chem.Mol
        Any RDKit molecule.

    Returns
    -------
    tuple of np.ndarray
        ``(atom_index, atom_scalars, bond_order)``.
    """
    n = mol.GetNumAtoms()
    atom_index = np.zeros(n, dtype=np.int64)
    atom_scalars = np.zeros((n, NUM_ATOM_SCALARS), dtype=np.float32)
    bond_order = np.zeros((n, n), dtype=np.float32)
    for atom in mol.GetAtoms():
        i = atom.GetIdx()
        atom_index[i] = ATOM_TO_IDX[atom.GetSymbol()]
        atom_scalars[i] = _scalars_for_atom(atom)
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        order = bond.GetBondTypeAsDouble()
        bond_order[i, j] = order
        bond_order[j, i] = order
    return atom_index, atom_scalars, bond_order


def graph_mol(smiles: str, explicit_h: bool = False) -> Chem.Mol:
    """Return a map-free, Kekulized molecule for graph featurization.

    Parameters
    ----------
    smiles : str
        Atom-mapped SMILES.
    explicit_h : bool
        When ``True`` add explicit hydrogen atoms.

    Returns
    -------
    Chem.Mol
        The molecule with atom maps cleared and, optionally, hydrogens added.
    """
    mol = mol_from_mapped_smiles(smiles)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    if explicit_h:
        mol = Chem.AddHs(mol)
    return mol


def graph_distance(bond_order: np.ndarray, max_dist: int = 8) -> np.ndarray:
    """Bucketed pairwise graph distances for Reactron's path features.

    Uses SciPy's C-level all-pairs unweighted BFS instead of a per-source Python
    BFS (the data-loading bottleneck of the Reactron collate).  Exact hop counts
    up to ``max_dist`` are kept; connected pairs beyond it share the
    ``max_dist + 1`` bucket and disconnected (different-molecule) pairs take the
    ``max_dist + 2`` sentinel — identical buckets to the former Python BFS.

    Parameters
    ----------
    bond_order : np.ndarray
        ``(N, N)`` bond-order adjacency.
    max_dist : int
        Distances above this are bucketed to ``max_dist + 1``.

    Returns
    -------
    np.ndarray
        ``(N, N)`` integer distance buckets in ``[0, max_dist + 2]``.
    """
    adjacency = csr_matrix(bond_order > 0)
    raw = shortest_path(adjacency, method="D", unweighted=True, directed=False)
    # raw holds true hop counts (np.inf for disconnected, different-molecule
    # pairs).  Bucket: exact distances up to max_dist, one shared "far" bucket
    # for connected pairs beyond it, and the sentinel for disconnected pairs.
    dist = np.full(raw.shape, max_dist + 1, dtype=np.int64)
    dist[np.isinf(raw)] = max_dist + 2
    close = raw <= max_dist
    dist[close] = raw[close].astype(np.int64)
    return dist


def spectator_mask(bond_order: np.ndarray, path_atoms: list[int]) -> np.ndarray:
    """Mark atoms whose molecule (connected component) is untouched by the step.

    ELECTRO's reagent embedding ``g^reagent(M_e)`` is a graph-level embedding of the
    reagent (spectator) molecules — the reactant fragments that take no part in the
    electron path.  A molecule is a spectator iff none of its atoms appear on the
    path.  This is the per-step analogue of the reference implementation's
    reactant/reagent split (``split_reagents``), computed here from the bond-order
    connectivity so no separate reagent field is needed in the data.

    Parameters
    ----------
    bond_order : np.ndarray
        ``(N, N)`` bond-order adjacency (BE off-diagonal).
    path_atoms : list of int
        Atom indices lying on the step's electron path (empty for a terminating step).

    Returns
    -------
    np.ndarray
        ``(N,)`` float mask, ``1.0`` for spectator (reagent) atoms.
    """
    n = bond_order.shape[0]
    _, labels = connected_components(csr_matrix(bond_order != 0), directed=False)
    touched = {int(labels[a]) for a in path_atoms}
    return np.array([labels[i] not in touched for i in range(n)], dtype=np.float32)


def pad_stack(arrays: list[np.ndarray], pad_value: float = 0.0) -> np.ndarray:
    """Pad a list of arrays to a common leading size.

    Parameters
    ----------
    arrays : list of np.ndarray
        Arrays whose first axis (number of atoms) varies.
    pad_value : float
        Value used for padding.

    Returns
    -------
    np.ndarray
        Stacked array of shape ``(B, N_max, *trailing)``.
    """
    n_max = max(a.shape[0] for a in arrays)
    trailing = arrays[0].shape[1:]
    out = np.full((len(arrays), n_max, *trailing), pad_value, dtype=arrays[0].dtype)
    for k, arr in enumerate(arrays):
        out[k, : arr.shape[0]] = arr
    return out


def pad_stack_matrix(matrices: list[np.ndarray], pad_value: float = 0.0) -> np.ndarray:
    """Pad a list of square matrices to a common ``(B, N_max, N_max)`` block.

    Parameters
    ----------
    matrices : list of np.ndarray
        Square ``(N, N)`` matrices of varying size.
    pad_value : float
        Value used for padding outside each matrix.

    Returns
    -------
    np.ndarray
        Padded array of shape ``(B, N_max, N_max)``.
    """
    n_max = max(m.shape[0] for m in matrices)
    out = np.full((len(matrices), n_max, n_max), pad_value, dtype=matrices[0].dtype)
    for k, mat in enumerate(matrices):
        out[k, : mat.shape[0], : mat.shape[0]] = mat
    return out
