"""Arrow Flow Matching: a generative model that cannot emit an impossible molecule.

Design note: ``.claude/afm.tex``.

``flower_discrete`` transports the reactant bond--electron matrix to the product
matrix by flipping every entry independently, which is a product measure over
matrix positions.  A product measure cannot be supported on a level set of a
non-trivial linear functional unless every one of its factors is a point mass, so
an entrywise head is compatible with exact electron conservation only if it is
deterministic everywhere -- any calibrated uncertainty anywhere in the matrix
puts mass on states carrying the wrong number of electrons.  Measured, that model
conserves electrons on 95.5% of its candidates and produces a parseable molecule
on 97.4% of them.

This model removes both failure modes by construction rather than by reward or
repair.  A bond--electron matrix is read as an occupation-number configuration of
a lattice gas: the sites are the matrix positions -- one lone-pair site per atom
on the diagonal, one bond site per atom pair off it -- and the particles are
Lewis electron pairs.  A step is a sequence of *hops* of one particle between two
sites sharing an atom, which is what a chemist draws as a curly arrow, and each
hop is the difference of two unit occupations, so it leaves the particle number,
hence the valence-electron count, unchanged as an algebraic identity rather than
as a learned regularity.  Validity is enforced the same way: the terminating move
is *masked off* unless the current matrix is one the reconstruction accepts, so a
candidate can only leave the chain from a state that is already a molecule.

What results is a categorical sequence model over moves.  Its head is dense --
four move types over ordered atom pairs, plus one stop class -- its likelihood is
exact along a trajectory, and it decodes by beam search, which the entrywise
formulation cannot do at all, having no sequential factorisation to extend.

Notes
-----
Off the diagonal a matrix entry counts electron *pairs* (the bond order); on the
diagonal it counts *electrons*.  That unit mismatch is inherited from the data
format, and it is what makes each move's increments cancel in electrons:
``DII + DJJ + 2 * DIJ == 0`` row by row of the tables below.
"""

from __future__ import annotations

import math
import os
import random
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from torch import nn

from chem import ELEM_LIST, extract_changes, product_mapped_smiles_from_be, searched_arrows
from utils import composition
from models.base import BaseMechModel, Score
from models.flower import _SAMPLE_BUDGET, RelAttentionLayer, timestep_embedding
from models.flower_discrete import (
    NUM_BOND_CODES,
    NUM_BOND_VALUES,
    NUM_LONE_CODES,
    NUM_LONE_VALUES,
)
from models.recon import MappedCandidates, canonicalize, reconstruct
from models.utils import CollateFlower

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# The move alphabet
# ---------------------------------------------------------------------------

#: Move-type codes, in the order the head scores them:
#:
#: ``LONE_TO_BOND``
#:     a lone pair on ``i`` becomes a bonding pair shared with ``j`` -- the
#:     nucleophilic attack drawn as an arrow from a lone pair to an atom;
#: ``BOND_TO_LONE``
#:     the bond ``i-j`` breaks heterolytically, both its electrons localising as
#:     a lone pair on ``j``;
#: ``HOMOLYSIS``
#:     the bond ``i-j`` breaks homolytically, one electron to each atom;
#: ``COLLIGATION``
#:     one single electron on each of ``i`` and ``j`` pairs into a bond -- the
#:     reverse of homolysis.
#:
#: The first two move one electron *pair* and are ordered in ``(i, j)``; the last
#: two move one *electron* to each atom and are symmetric, so they are offered on
#: the upper triangle only.  The four are closed under inversion -- reversing a
#: ``LONE_TO_BOND`` is a ``BOND_TO_LONE`` with its atoms swapped, and homolysis
#: and colligation are each other's reverse -- so a chain can always undo its last
#: move, and no reachable state has an empty candidate list.
LONE_TO_BOND, BOND_TO_LONE, HOMOLYSIS, COLLIGATION = range(4)
NUM_MOVES = 4

#: Increments of the three entries a move touches -- ``x[i,i]``, ``x[j,j]`` and
#: ``x[i,j] == x[j,i]`` -- one entry per move type.  Every move of every type
#: changes exactly these three entries, which is what lets the admissibility
#: test, the state update and the loss each be written once instead of four times.
DII = (-2, 0, 1, -1)
DJJ = (0, 2, 1, -1)
DIJ = (1, -1, -1, 1)
#: Whether a move type is unchanged by swapping its two atoms.
SYMMETRIC = (False, False, True, True)

#: Where a move type is offered: on every ordered pair of distinct atoms, on the
#: upper triangle only (a type unchanged by swapping its atoms), or on the
#: diagonal only (a type that touches one atom).
ORDERED, UPPER, DIAGONAL = range(3)


@dataclass(frozen=True)
class Alphabet:
    """The elementary events of a chain, :data:`NUM_MOVES` types over atom pairs.

    Every event type adds ``dii`` to ``x[i, i]``, ``djj`` to ``x[j, j]`` and ``dij``
    to ``x[i, j] == x[j, i]``, and is offered on the pairs its ``placement`` names.
    An event of a type with ``placement`` :data:`DIAGONAL` has ``i == j`` and
    ``djj == dij == 0``, so it changes ``x[i, i]`` by ``dii`` alone.
    """

    dii: tuple[int, ...]
    djj: tuple[int, ...]
    dij: tuple[int, ...]
    placement: tuple[int, ...]


#: The paper's alphabet, the four moves above, each of which conserves electrons.
ARROWS = Alphabet(DII, DJJ, DIJ, (ORDERED, ORDERED, UPPER, UPPER))
#: The ablation's alphabet, a unit change of one matrix entry.  ``LONE_UP`` and
#: ``LONE_DOWN`` add and remove one lone-pair electron of an atom, ``BOND_UP`` and
#: ``BOND_DOWN`` raise and lower the order of one bond.  No event conserves
#: electrons, and each move of :data:`ARROWS` is the sum of three of them.
LONE_UP, LONE_DOWN, BOND_UP, BOND_DOWN = range(4)
INCREMENTS = Alphabet((1, -1, 0, 0), (0, 0, 0, 0), (0, 0, 1, -1), (DIAGONAL, DIAGONAL, UPPER, UPPER))
ALPHABETS = {"arrows": ARROWS, "increments": INCREMENTS}

#: Highest bond order the reconstruction can express (``chem._ELECTRON_TO_BOND``
#: covers single, double and triple bonds only).
MAX_BOND = NUM_BOND_VALUES - 1
#: Widest lone-pair electron count representable, fixed by the entry alphabet the
#: encoder shares with ``flower_discrete``; the dataset reaches exactly 14, so the
#: alphabet is tight rather than generous.
MAX_DIAG = NUM_LONE_VALUES - 1
#: Widest bonding-pair count the validity table covers.  The dataset's own maximum
#: is 9, on chromium; the margin costs only table rows, and a state beyond the
#: extent is inadmissible, so the only effect of a bound set too tight would be to
#: make a legitimate molecule unstoppable.
MAX_BETA = 12

#: Valence electrons in a filled second-row shell.  A probe's fluorine ligand is
#: given ``_OCTET - 2 * order`` lone-pair electrons, which fills its octet exactly
#: at every bond order, so that only the probed atom can make a probe fail.
_OCTET = 8

#: Where the enumerated validity table is cached.  It depends only on RDKit and
#: :data:`chem.ELEM_LIST`, not on any dataset, so it lives beside this module.
_TABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "local_table.npy")
_TABLE: np.ndarray | None = None


def _partitions(total: int, largest: int = MAX_BOND) -> list[tuple[int, ...]]:
    """Every way of splitting ``total`` bonding pairs into bonds of order <= ``largest``.

    A bonding-pair count says how many pairs an atom shares, not how they are
    distributed over its neighbours, and the two are not interchangeable to the
    reconstruction: three pairs spread over three single bonds survive the round
    trip where the same three concentrated into one triple bond need not.  The
    table has to hold for whichever the model produces, so a local state is
    admitted only when every splitting of it survives.
    """
    if total == 0:
        return [()]
    return [
        (first, *rest)
        for first in range(min(total, largest), 0, -1)
        for rest in _partitions(total - first, first)
    ]


def probe_smiles(symbol: str, diag: int, orders: tuple[int, ...]) -> tuple[str, int]:
    """Rebuild the probe molecule of one splitting of a local state.

    The probe is the smallest molecule realising the state: the atom carrying
    ``diag`` lone-pair electrons, bonded to one fluorine per entry of ``orders``
    at that bond order, each fluorine given the lone-pair count that fills its
    octet exactly so that it is never itself the reason a probe fails.  The probe
    is passed through the very function the evaluation uses to rebuild a predicted
    product.

    Parameters
    ----------
    symbol : str
        Element symbol.
    diag : int
        Lone-pair electron count on the probe atom.
    orders : tuple of int
        One bond order per ligand.

    Returns
    -------
    tuple of (str, int)
        The rebuilt SMILES and the electron count the probe matrix specifies.
    """
    parser = Chem.SmilesParserParams()
    parser.removeHs = False
    parser.sanitize = False
    template = Chem.MolFromSmiles(
        f"[{symbol}:1]" + "".join(f"([F:{k + 2}])" for k in range(len(orders))), parser
    )
    template.UpdatePropertyCache(strict=False)
    matrix = np.zeros((1 + len(orders), 1 + len(orders)))
    matrix[0, 0] = diag
    for k, order in enumerate(orders):
        matrix[0, k + 1] = matrix[k + 1, 0] = order
        matrix[k + 1, k + 1] = _OCTET - 2 * order
    return product_mapped_smiles_from_be(template, matrix), int(matrix.sum())


def _probe(symbol: str, diag: int, orders: tuple[int, ...]) -> bool:
    """Does one splitting of a local state survive the evaluation intact?

    The probe of :func:`probe_smiles` is passed through the very function the
    evaluation uses to score a predicted product, and both scored properties are
    required back unchanged: the molecule must parse, and it must still carry the
    electrons the matrix put into it.

    Requiring the second is what a parse test alone misses.  RDKit constrains the
    valence of main-group elements only, so a parse test admits states such as a
    doubly bonded hydrogen; those parse, but the metric re-reads them through
    RDKit's hydrogen handling and recovers a different formal charge, and so a
    different electron count, from the one the matrix specified.  Building the
    table against both checks is what makes "the chain may stop here" and "the
    metric will score this a success" the same statement.

    Parameters
    ----------
    symbol : str
        Element symbol.
    diag : int
        Lone-pair electron count on the probe atom.
    orders : tuple of int
        One bond order per ligand.

    Returns
    -------
    bool
        Whether the reconstruction and the metric both return the state intact.
    """
    smiles, electrons = probe_smiles(symbol, diag, orders)
    scored = composition(smiles)
    atoms = Counter({symbol: 1})
    atoms["F"] += len(orders)
    return scored is not None and scored[1] == atoms and scored[2] == electrons


def _build_table() -> np.ndarray:
    """Enumerate every local state against the reconstruction and cache the result."""
    table = np.zeros((len(ELEM_LIST), MAX_DIAG + 1, MAX_BETA + 1), dtype=bool)
    table[0, 0, 0] = True
    for z, symbol in enumerate(ELEM_LIST[1:], start=1):
        for diag in range(MAX_DIAG + 1):
            for beta in range(MAX_BETA + 1):
                table[z, diag, beta] = all(
                    _probe(symbol, diag, orders) for orders in _partitions(beta)
                )
    # ``np.save`` appends the extension itself, so the temporary already carries it.
    tmp = f"{_TABLE_PATH}.{os.getpid()}.npy"
    np.save(tmp, table)
    os.replace(tmp, _TABLE_PATH)
    return table


def local_table() -> np.ndarray:
    """Return the per-atom validity table, enumerating and caching it on first use.

    Returns
    -------
    np.ndarray
        Boolean ``(len(ELEM_LIST), MAX_DIAG + 1, MAX_BETA + 1)`` array; entry
        ``[z, d, b]`` is True when element ``z`` may carry ``d`` lone-pair
        electrons and ``b`` bonding pairs.  Row 0 is the padding element, whose
        only admissible state is the all-zero one padded atoms hold -- so padding
        never blocks the stop move.
    """
    global _TABLE
    if _TABLE is None:
        _TABLE = np.load(_TABLE_PATH) if os.path.exists(_TABLE_PATH) else _build_table()
    return _TABLE


def apply_move(x: np.ndarray, kind: int, i: int, j: int, alphabet: Alphabet = ARROWS) -> None:
    """Apply one move to the bond--electron matrix ``x``, in place.

    Parameters
    ----------
    x : np.ndarray
        Symmetric ``(N, N)`` bond--electron matrix, modified in place.
    kind : int
        A move type of ``alphabet``.
    i, j : int
        The move's two atoms.
    alphabet : Alphabet
        The alphabet ``kind`` belongs to.
    """
    x[i, i] += alphabet.dii[kind]
    x[j, j] += alphabet.djj[kind]
    x[i, j] += alphabet.dij[kind]
    x[j, i] += alphabet.dij[kind]


def local_state(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the per-atom ``(lone-pair electrons, bonding pairs)`` of ``x``."""
    diag = np.rint(np.diagonal(x)).astype(np.int64)
    return diag, np.rint(x.sum(1)).astype(np.int64) - diag


def in_sector(x: np.ndarray, atom_ids: np.ndarray) -> bool:
    """Is every atom of ``x`` in a local state the reconstruction accepts?

    Together with the range checks of :func:`admissible` this is the whole
    membership test for the physical sector.  The global electron count needs no
    test at all: it is an invariant of the move alphabet, not a condition on the
    state.
    """
    diag, beta = local_state(x)
    if diag.max() > MAX_DIAG or beta.max() > MAX_BETA:
        return False
    return bool(local_table()[atom_ids, diag, beta].all())


def admissible(
    x: np.ndarray, diag: np.ndarray, beta: np.ndarray, kind: int, i: int, j: int, alphabet: Alphabet = ARROWS
) -> bool:
    """Would the move keep the three entries it touches inside their ranges?

    This is the same predicate :func:`move_mask` applies on the device, written
    for one move rather than for all of them at once, so the states the bridge
    walks through and the states the sampler may reach are decided by one rule.
    A move that leaves ``x[i, j]`` unchanged passes its bond test, which is how a
    move on the diagonal escapes a bond test on a lone-pair entry.

    Parameters
    ----------
    x : np.ndarray
        The running ``(N, N)`` matrix.
    diag, beta : np.ndarray
        Its per-atom lone-pair electron and bonding-pair counts, kept alongside so
        the test costs O(1) rather than a pass over the matrix.
    kind, i, j : int
        The move.
    alphabet : Alphabet
        The alphabet ``kind`` belongs to.
    """
    dii, djj, dij = alphabet.dii[kind], alphabet.djj[kind], alphabet.dij[kind]
    return (
        0 <= diag[i] + dii <= MAX_DIAG
        and 0 <= diag[j] + djj <= MAX_DIAG
        and (dij == 0 or 0 <= x[i, j] + dij <= MAX_BOND)
        and 0 <= beta[i] + dij <= MAX_BETA
        and 0 <= beta[j] + dij <= MAX_BETA
    )


def pair_moves(reactant_be: np.ndarray, product_be: np.ndarray) -> list[tuple] | None:
    """The step's electron-pair curly arrows, rewritten as moves of this alphabet.

    :func:`chem.electron_arrows` factors a conserving redistribution into arrows
    of three kinds; the third, a bond-to-bond migration, is not in this alphabet
    -- deliberately, so that every move is indexed by an atom *pair* and the head
    stays a dense tensor -- and is expanded into the two moves it equals: the bond
    breaks onto the shared atom, and that atom's new lone pair forms the receiving
    bond.
    """
    arrows = searched_arrows(reactant_be, product_be)
    if arrows is None:
        return None
    moves: list[tuple] = []
    for si, sj, ti, tj in arrows:
        if si == sj:
            moves.append((LONE_TO_BOND, si, ti))
        elif ti == tj:
            moves.append((BOND_TO_LONE, si + sj - ti, ti))
        else:
            shared = ti if ti in (si, sj) else tj
            moves.append((BOND_TO_LONE, si + sj - shared, shared))
            moves.append((LONE_TO_BOND, shared, ti + tj - shared))
    return moves


def radical_moves(changes) -> list[tuple] | None:
    """The single-electron move of a step whose diagonal changes by an odd amount.

    A step of odd parity is written only when it is a single bond breaking
    homolytically or two radicals combining, which is one move.  On this dataset
    that covers most such steps, mainly palladium--phosphorus bonds; the rest
    return None and give no training target.
    """
    if len(changes.bonds) != 1 or len(changes.lone) != 2:
        return None
    i, j, bond_delta = changes.bonds[0]
    (u, du), (v, dv) = changes.lone
    if {u, v} != {i, j} or du != dv or du * bond_delta != -2:
        return None
    return [(HOMOLYSIS if bond_delta < 0 else COLLIGATION, i, j)]


def _diagonal(moves) -> Counter:
    """Change of every diagonal entry that a multiset of moves makes, zeros dropped."""
    lone = Counter()
    for kind, i, j in moves:
        lone[i] += DII[kind]
        lone[j] += DJJ[kind]
    return Counter({a: d for a, d in lone.items() if d})


def half_arrow_moves(changes) -> list[tuple] | None:
    """The single-electron moves of a step, read the way a chemist reads half-arrows.

    A bond whose order drops by ``d`` is broken by ``d`` homolyses, and a bond
    whose order rises by ``d`` is made by ``d`` colligations: two half-arrows
    leaving one bond, or two reaching one bond.  A hydrogen abstraction is then
    one homolysis and one colligation.  The reading holds only when these moves
    change every diagonal entry exactly as the step does.
    """
    moves = [(HOMOLYSIS if d < 0 else COLLIGATION, i, j) for i, j, d in changes.bonds for _ in range(abs(d) // 2)]
    return moves if _diagonal(moves) == Counter(dict(changes.lone)) else None


def odd_moves(reactant_be: np.ndarray, product_be: np.ndarray, changes, largest: int = 4) -> list[tuple] | None:
    """The moves of a step whose diagonal changes by an odd amount.

    Such a step is first read entirely by half-arrows (:func:`half_arrow_moves`),
    which covers single homolyses and colligations, hydrogen abstractions,
    radical additions and several metal--ligand bonds changing at once.  A step
    that also moves an electron pair has no such reading.  Then the smallest set
    of single-electron moves on its changed bonds (at most ``largest``) that
    leaves every diagonal change even is split off, and the remainder is
    factorised into pair moves (:func:`pair_moves`).

    Returns
    -------
    list of (kind, i, j) or None
        The unordered moves, or None when no such split factorises.
    """
    whole = half_arrow_moves(changes)
    candidates = [(HOMOLYSIS if d < 0 else COLLIGATION, i, j) for i, j, d in changes.bonds]
    lone = Counter(dict(changes.lone))
    even = (list(s) for size in range(1, largest + 1) for s in combinations(candidates, size)
            for diag in [_diagonal(s)] if all((lone[a] - diag[a]) % 2 == 0 for a in set(lone) | set(diag)))
    splits = (s + rest for s in even for rest in [pair_moves(_applied(reactant_be, s), product_be)] if rest is not None)
    return whole if whole is not None else next(splits, None)


def _applied(x: np.ndarray, moves: list[tuple]) -> np.ndarray:
    """A copy of ``x`` with ``moves`` applied."""
    out = x.copy()
    for move in moves:
        apply_move(out, *move)
    return out


def _order(reactant_be: np.ndarray, moves: list[tuple], alphabet: Alphabet = ARROWS) -> list[tuple] | None:
    """Order ``moves`` so that every prefix of the path is a representable matrix.

    A step's moves are a multiset, not a sequence: the product is their sum
    whatever order they are applied in.  Not every order is usable, though, since
    an intermediate matrix may carry no negative entry and no bond order the
    parser cannot write, so this greedily takes any move that is admissible at the
    running state.  Greedy suffices because a move blocked now stays available:
    nothing another move of the same step does can consume its source.  A
    sequence whose every prefix is already admissible comes back unchanged.

    Returns
    -------
    list of (kind, i, j) or None
        The reordered moves, or None when no admissible order exists.
    """
    x = reactant_be.copy()
    diag, beta = local_state(x)
    remaining = list(moves)
    ordered: list[tuple] = []
    while remaining:
        usable = next(
            (p for p, move in enumerate(remaining) if admissible(x, diag, beta, *move, alphabet)), None
        )
        if usable is None:
            return None
        kind, i, j = remaining.pop(usable)
        apply_move(x, kind, i, j, alphabet)
        diag[i] += alphabet.dii[kind]
        diag[j] += alphabet.djj[kind]
        beta[i] += alphabet.dij[kind]
        beta[j] += alphabet.dij[kind]
        ordered.append((kind, i, j))
    return ordered


def increments(moves) -> list[tuple]:
    """The events of :data:`INCREMENTS` that make up each move of a path, move by move.

    A move changes ``x[i, i]`` by ``DII``, ``x[j, j]`` by ``DJJ`` and the bond
    ``i-j`` by ``DIJ``, and each unit of these changes is one event.  The events of
    a move take its decreases first and its increases after, so every entry runs
    monotonically from its value before the move to its value after it, and every
    prefix of the events is admissible wherever the path of moves is.  The events
    of a path of ``M`` moves are ``3 M``, and they end at the same product.

    Parameters
    ----------
    moves : iterable of (kind, i, j)
        A path of moves of :data:`ARROWS`.

    Returns
    -------
    list of (kind, i, j)
        The path of events of :data:`INCREMENTS`, a bond event on ``(min, max)``
        of its atoms and a lone-pair event on ``(a, a)``.
    """
    events: list[tuple] = []
    for kind, i, j in moves:
        changes = sorted(((DII[kind], (LONE_UP, LONE_DOWN), i, i), (DJJ[kind], (LONE_UP, LONE_DOWN), j, j),
                          (DIJ[kind], (BOND_UP, BOND_DOWN), min(i, j), max(i, j))), key=lambda c: c[0])
        events += [(types[delta < 0], a, b) for delta, types, a, b in changes for _ in range(abs(delta))]
    return events


#: How a cached ``(M, 3)`` path of moves is written in each alphabet of :data:`ALPHABETS`.
WRITERS = {
    "arrows": lambda moves: moves,
    "increments": lambda moves: np.array(increments(moves), dtype=np.int16).reshape(-1, 3),
}


def decompose(
    atom_ids: np.ndarray, reactant_be: np.ndarray, product_be: np.ndarray
) -> list[tuple] | None:
    """Write a step as an ordered sequence of moves from the alphabet.

    This is the bridge preprocessing.  It is deterministic per step, so it is
    computed once and cached with the rest of the featurisation.  A step is
    returned only when the whole path is usable as a training target: every prefix
    admissible, and the product itself a state the chain is allowed to stop in.

    Parameters
    ----------
    atom_ids : np.ndarray
        ``(N,)`` element indices into :data:`chem.ELEM_LIST`.
    reactant_be, product_be : np.ndarray
        Symmetric bond--electron matrices over the same atom indexing.

    Returns
    -------
    list of (kind, i, j) or None
        The ordered moves -- empty for a terminating step, whose product *is* its
        reactant -- or None when the step is not expressible.
    """
    if not in_sector(product_be, atom_ids):
        return None
    changes = extract_changes(reactant_be, product_be)
    if changes.is_empty():
        return []
    moves = (
        odd_moves(reactant_be, product_be, changes)
        if any(delta % 2 for _, delta in changes.lone)
        else pair_moves(reactant_be, product_be)
    )
    return None if moves is None else _order(reactant_be, moves)


# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------

def _dense(n: int, sparse: tuple) -> np.ndarray:
    """Rebuild a dense symmetric bond--electron matrix from its sparse record form."""
    rows, cols, vals = sparse
    matrix = np.zeros((n, n))
    matrix[rows, cols] = vals
    matrix[cols, rows] = vals
    return matrix


class CollateAFM(CollateFlower):
    """FlowER's bond--electron tensors, plus the step's cached move sequence.

    The featurisation is FlowER's, so the input side of the two models is
    identical; the only addition is the ordered move sequence
    (:func:`decompose`), which is the target the head is trained against and far
    too expensive to recompute every epoch.

    Parameters
    ----------
    eval_mode : bool
        See :class:`models.utils._Collate`.
    random_order : bool
        Whether a training batch orders the cached moves of every step afresh,
        greedily from a random permutation, so that each step is seen along every
        admissible order the greedy rule reaches.  The cached order is kept for a
        step whose permutation the greedy rule cannot order.
    alphabet : str
        Key of :data:`ALPHABETS` the batch writes its paths in.  The cached path
        of moves is written as is under ``"arrows"`` and as its events
        (:func:`increments`) under ``"increments"``.
    """

    def __init__(self, eval_mode: bool = True, random_order: bool = False, alphabet: str = "arrows"):
        super().__init__(eval_mode)
        self.random_order = random_order
        self.write = WRITERS[alphabet]

    @staticmethod
    def shuffled(record: dict) -> np.ndarray:
        """The cached moves of a step in a random admissible order."""
        moves = [tuple(int(v) for v in m) for m in record["moves"]]
        ordered = _order(_dense(record["n"], record["rbe"]), random.sample(moves, len(moves)))
        return np.array(ordered if ordered is not None else moves, dtype=np.int16).reshape(-1, 3)

    def featurize(self, step: tuple[str, str, str]) -> dict:
        record = super().featurize(step)
        moves = decompose(
            record["atom_index"].astype(np.int64),
            _dense(record["n"], record["rbe"]),
            _dense(record["n"], record["tgt"]),
        )
        record.update(
            moves=np.array(moves if moves else [], dtype=np.int16).reshape(-1, 3),
            usable=moves is not None,
        )
        return record

    @staticmethod
    def trainable(record: dict) -> bool:
        """Keep the steps whose redistribution this alphabet can express."""
        return record["usable"]

    def collate(self, records: list[dict]) -> dict:
        batch = super().collate(records)
        moves = [self.write(self.shuffled(r) if self.random_order else r["moves"]) for r in records]
        # At least one column, so that a batch of purely terminating steps still
        # has a slot for the (unused) move index the loss gathers.
        padded = np.zeros((len(moves), max(1, max(len(m) for m in moves)), 3), dtype=np.int64)
        for row, m in enumerate(moves):
            padded[row, : len(m)] = m
        batch.update(
            moves=torch.as_tensor(padded, dtype=torch.long),
            move_count=torch.as_tensor([len(m) for m in moves], dtype=torch.long),
        )
        return batch


# ---------------------------------------------------------------------------
# Masking: which moves keep the matrix representable, and when it may stop
# ---------------------------------------------------------------------------

def _increment(values: tuple, device: torch.device, shape: tuple) -> torch.Tensor:
    """One of the increment tables, as a tensor broadcastable over ``shape``.

    The table is copied to the device once and then reused: a fresh copy on
    every call is a host-to-device transfer, and one per move of a long path
    stalls the training step.
    """
    return _device_table(values, device).view(shape)


@lru_cache(maxsize=None)
def _device_table(values: tuple, device: torch.device) -> torch.Tensor:
    """``values`` as a long tensor on ``device``, made once per table and device."""
    return torch.tensor(values, device=device, dtype=torch.long)


def _real(lengths: torch.Tensor, n: int) -> torch.Tensor:
    """``(B, N)`` True on the real atoms of rows of ``lengths`` atoms padded to ``n``."""
    return torch.arange(n, device=lengths.device)[None, :] < lengths[:, None]


def move_mask(state: torch.Tensor, node_mask: torch.Tensor, alphabet: Alphabet = ARROWS) -> torch.Tensor:
    """Which moves leave ``state`` a representable bond--electron matrix.

    A move is admissible exactly when the three entries it touches stay inside the
    ranges the representation can express: no negative occupation, no bond order
    above :data:`MAX_BOND`, and per-atom counts within the validity table's
    extent.  Because every move type touches the same three entries, the whole
    test is one branch-free expression over a leading move-type axis.

    Parameters
    ----------
    state : torch.Tensor
        ``(B, N, N)`` integer bond--electron matrices.
    node_mask : torch.Tensor
        ``(B, N)`` True on real atoms.
    alphabet : Alphabet
        The move types.

    Returns
    -------
    torch.Tensor
        ``(B, NUM_MOVES, N, N)`` boolean admissibility mask.
    """
    device, shape = state.device, (NUM_MOVES, 1, 1, 1)
    dii, djj, dij = (_increment(v, device, shape) for v in (alphabet.dii, alphabet.djj, alphabet.dij))
    diag = torch.diagonal(state, dim1=-2, dim2=-1)
    beta = state.sum(-1) - diag

    def ranged(value: torch.Tensor, hi: int) -> torch.Tensor:
        return (value >= 0) & (value <= hi)

    # Every per-atom test broadcasts against one axis only, so it costs O(B*N)
    # per move type.  The bond test is the sole O(B*N^2) one, and is reduced to a
    # choice between two boolean grids -- room to grow, or a pair to give up --
    # so that no integer tensor of that size is ever materialised.
    # A move that leaves the bond unchanged, one on the diagonal, passes the bond test.
    bond = state - torch.diag_embed(diag)
    bond_ok = torch.where(dij > 0, (bond <= MAX_BOND - 1)[None], (bond >= 1)[None] | (dij == 0))
    ok = (
        ranged(diag[None, :, :, None] + dii, MAX_DIAG)
        & ranged(diag[None, :, None, :] + djj, MAX_DIAG)
        & ranged(beta[None, :, :, None] + dij, MAX_BETA)
        & ranged(beta[None, :, None, :] + dij, MAX_BETA)
        & bond_ok
    )
    index = torch.arange(state.shape[-1], device=device)
    # A symmetric move type is offered on the upper triangle only, so the same
    # physical move is not two classes of the same softmax, and a move type on one
    # atom on the diagonal only.
    placement = _increment(alphabet.placement, device, shape)
    pair = torch.where(placement == UPPER, index[:, None] < index[None, :],
                       torch.where(placement == DIAGONAL, index[:, None] == index[None, :],
                                   index[:, None] != index[None, :]))
    real = node_mask[:, :, None] & node_mask[:, None, :]
    return (ok & pair & real[None]).permute(1, 0, 2, 3)


def stop_mask(state: torch.Tensor, atom_ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Is ``state`` a matrix the reconstruction accepts, atom by atom?

    This is the one place the chemistry enters the model's dynamics, and it enters
    as a *precondition of terminating*: a candidate can only leave the chain from
    a state that is already a molecule.  Padded atoms sit at the all-zero local
    state, which the table admits, so padding never blocks it.

    Parameters
    ----------
    state : torch.Tensor
        ``(B, N, N)`` integer bond--electron matrices.
    atom_ids : torch.Tensor
        ``(B, N)`` element indices.
    table : torch.Tensor
        The device-resident validity table from :func:`local_table`.

    Returns
    -------
    torch.Tensor
        ``(B,)`` boolean; True where the chain may stop.
    """
    diag = torch.diagonal(state, dim1=-2, dim2=-1)
    beta = state.sum(-1) - diag
    # The table covers counts up to its own extents, and a count beyond them is
    # inadmissible by definition; clamping keeps the lookup in bounds so that an
    # out-of-range atom makes the state unstoppable rather than an indexing fault.
    inside = (diag <= MAX_DIAG) & (beta <= MAX_BETA)
    admissible = table[atom_ids, diag.clamp(max=MAX_DIAG), beta.clamp(max=MAX_BETA)]
    return (admissible & inside).all(dim=1)


def scatter_moves(
    state: torch.Tensor, kind: torch.Tensor, i: torch.Tensor, j: torch.Tensor, active: torch.Tensor,
    alphabet: Alphabet = ARROWS,
) -> None:
    """Apply moves to the rows of ``state``, in place, where ``active``.

    Each row takes one move, or a whole sequence of moves at once when the
    move tensors carry a second axis: the moves of a row commute, since each only
    adds its increments, so a prefix of a path is applied in one call.

    Parameters
    ----------
    state : torch.Tensor
        ``(B, N, N)`` matrices, modified in place.
    kind, i, j : torch.Tensor
        ``(B,)`` or ``(B, P)`` move types and atom indices; ignored where
        ``active`` is False.
    active : torch.Tensor
        Boolean, of the shape of ``kind``.
    alphabet : Alphabet
        The alphabet ``kind`` belongs to.
    """
    device = state.device
    rows = torch.arange(state.shape[0], device=device).view(-1, *[1] * (kind.dim() - 1)).expand_as(kind)
    gate = active.to(state.dtype)
    # The stop class indexes one past the move types; it is never active, so
    # clamping keeps the increment lookup in range without a branch.
    safe = kind.clamp(0, NUM_MOVES - 1)
    dii, djj, dij = (
        _increment(v, device, (NUM_MOVES,))[safe].to(state.dtype) * gate
        for v in (alphabet.dii, alphabet.djj, alphabet.dij)
    )
    state.index_put_((rows, i, i), dii, accumulate=True)
    state.index_put_((rows, j, j), djj, accumulate=True)
    state.index_put_((rows, i, j), dij, accumulate=True)
    state.index_put_((rows, j, i), dij, accumulate=True)


def masked_log_probs(
    move_logits: torch.Tensor,
    stop_logit: torch.Tensor,
    moves_ok: torch.Tensor,
    stop_ok: torch.Tensor,
) -> torch.Tensor:
    """Flatten the head into one masked log-softmax over ``NUM_MOVES * N * N + 1``.

    Inadmissible classes are driven to ``-inf`` *before* the normalisation, so no
    probability mass whatever is assigned to a move that would leave the matrix
    unrepresentable, or to a stop that would emit a state the reconstruction
    rejects.  That is the mechanism by which both guarantees are properties of the
    parameterisation and not of the sampler.

    Returns
    -------
    torch.Tensor
        ``(B, NUM_MOVES * N * N + 1)`` log-probabilities; the last class is stop.
    """
    b = move_logits.shape[0]
    logits = torch.cat([move_logits.reshape(b, -1), stop_logit[:, None]], dim=1).float()
    admissible = torch.cat([moves_ok.reshape(b, -1), stop_ok[:, None]], dim=1)
    return logits.masked_fill(~admissible, -math.inf).log_softmax(dim=1)


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

class ArrowFlowMatchingEncoder(nn.Module):
    """Graph transformer scoring every move of the alphabet at the current state.

    The body is ``flower_discrete``'s, unchanged: the joint ``(reactant, current)``
    code of each entry -- where the chain started and where it stands, so the
    encoder can see what it has already done -- carried per atom pair off the
    diagonal and per atom on it, then FlowER's relative self-attention.  Only the
    head differs.  In place of a categorical distribution per matrix entry it
    emits one logit per move: a low-rank bilinear form per move type over the
    ordered atom pair, offset by a learned prior over that pair's entry code, plus
    a single stop logit read off the pooled molecule.

    Parameters
    ----------
    dim : int
        Model dimension; must be divisible by ``heads``.
    layers : int
        Number of transformer layers.
    heads : int
        Number of attention heads.
    d_ff : int
        Feed-forward hidden size.
    dropout : float
        Dropout probability.

    Notes
    -----
    Two widths are derived from ``dim`` rather than exposed as knobs, so a size
    sweep scales the model with ``dim`` alone: the pairwise tensor takes
    ``dim // 2`` channels (the other half carries the step term of the relative
    bias, as in FlowER) and each move type gets a ``dim // 8``-dimensional
    bilinear form -- twice the entrywise model's, because this head has to single
    out one atom *pair* out of $N^2$ rather than assign four classes to each of
    them independently, and a rank-$d/8$ form is a poor approximation of an
    $N\times N$ logit matrix at $N$ in the hundreds.
    """

    def __init__(self, dim: int, layers: int, heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.dim_per_head = dim // heads
        self.pair_dim = dim // 2
        self.time_dim = dim - self.pair_dim
        self.rank = dim // 4
        self.atom_embedding = nn.Embedding(len(ELEM_LIST), dim, padding_idx=0)
        self.lone_embedding = nn.Embedding(NUM_LONE_CODES, dim)
        self.pair_proj = nn.Sequential(nn.Linear(NUM_BOND_CODES, self.pair_dim), nn.GELU())
        self.time_embed = nn.Sequential(
            nn.Linear(self.time_dim, self.time_dim),
            nn.SiLU(),
            nn.Linear(self.time_dim, self.time_dim),
        )
        self.layers = nn.ModuleList(
            [RelAttentionLayer(dim, heads, d_ff, dropout) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.move_q = nn.Linear(dim, NUM_MOVES * self.rank)
        self.move_k = nn.Linear(dim, NUM_MOVES * self.rank)
        self.move_prior = nn.Linear(NUM_BOND_CODES, NUM_MOVES, bias=False)
        self.move_time = nn.Linear(self.time_dim, NUM_MOVES)
        self.stop_head = nn.Linear(2 * dim + self.time_dim, 1)

    def embed_atoms(self, atom_ids: torch.Tensor) -> torch.Tensor:
        """Return scaled atom embeddings ``(B, N, dim)`` -- constant along a chain."""
        return self.atom_embedding(atom_ids) * math.sqrt(self.dim)

    def forward(self, atom_ids, lengths, state, source, step, atom_emb=None):
        """Score every move and the stop class at the current state.

        Parameters
        ----------
        atom_ids : torch.Tensor
            ``(B, N)`` element ids.
        lengths : torch.Tensor
            ``(B,)`` true atom counts.
        state : torch.Tensor
            ``(B, N, N)`` integer bond--electron matrix of the current state.
        source : torch.Tensor
            ``(B, N, N)`` integer reactant bond--electron matrix.
        step : torch.Tensor
            ``(B,)`` number of moves already applied.
        atom_emb : torch.Tensor, optional
            Pre-computed ``(B, N, dim)`` atom embeddings.

        Returns
        -------
        move_logits : torch.Tensor
            ``(B, NUM_MOVES, N, N)`` per-move logits.
        stop_logit : torch.Tensor
            ``(B,)`` logit of the terminating class.
        """
        b, n = atom_ids.shape
        node_mask = _real(lengths, n)
        pad_mask = ~node_mask.unsqueeze(1)

        lone_code = torch.diagonal(source, dim1=-2, dim2=-1) * NUM_LONE_VALUES + torch.diagonal(
            state, dim1=-2, dim2=-1
        )
        bond_code = torch.diagonal_scatter(
            source * NUM_BOND_VALUES + state, torch.zeros_like(lone_code), dim1=-2, dim2=-1
        )
        bond_onehot = F.one_hot(bond_code, NUM_BOND_CODES).float()
        pair = self.pair_proj(bond_onehot)

        time = self.time_embed(timestep_embedding(step, self.time_dim))
        time_hd = F.pad(time, (self.pair_dim, 0)).view(b, self.heads, self.dim_per_head)

        atoms = self.embed_atoms(atom_ids) if atom_emb is None else atom_emb
        x = atoms + self.lone_embedding(lone_code) * math.sqrt(self.dim)
        for layer in self.layers:
            x = layer(x, pad_mask, pair, time_hd)
        x = self.norm(x)

        shape = (b, n, NUM_MOVES, self.rank)
        q = self.move_q(x).view(shape).permute(0, 2, 1, 3)
        k = self.move_k(x).view(shape).permute(0, 2, 1, 3)
        move_logits = (
            torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.rank)
            + self.move_prior(bond_onehot).permute(0, 3, 1, 2)
            + self.move_time(time).view(b, NUM_MOVES, 1, 1)
        )
        # Stopping is decided from the whole molecule, so the atom features are
        # pooled two ways: the mean says what the molecule is like on average, and
        # the max says whether *some* atom still looks reactive -- which is the
        # actual question, and which a mean over a hundred and fifty atoms buries.
        real = node_mask.unsqueeze(-1)
        mean = (x * real).sum(1) / lengths.unsqueeze(-1)
        peak = x.masked_fill(~real, -torch.inf).amax(1)
        return move_logits, self.stop_head(torch.cat([mean, peak, time], dim=-1)).squeeze(-1)


# ---------------------------------------------------------------------------
# Roll-out
# ---------------------------------------------------------------------------

def _sample_step(log_probs, score, done, width):
    """Draw one continuation per chain; a finished chain keeps its state and score.

    Returns
    -------
    choice, score, parent : torch.Tensor
        The chosen class, the updated running score, and the row each surviving
        slot continues -- the identity here, since independent chains never
        compete for slots.
    """
    noise = torch.rand_like(log_probs)
    choice = (log_probs - noise.log().neg().log()).argmax(dim=1)
    taken = log_probs.gather(1, choice[:, None]).squeeze(1)
    parent = torch.arange(log_probs.shape[0], device=log_probs.device)
    return choice, torch.where(done, score, score + taken), parent


def _beam_step(log_probs, score, done, width):
    """Keep, per step, the ``width`` highest-scoring continuations of its hypotheses.

    A finished hypothesis is carried forward by giving it exactly one
    continuation -- itself, at its own score -- so it competes for a slot on equal
    terms with the extensions of the live ones rather than being pinned into one.

    Returns
    -------
    choice, score, parent : torch.Tensor
        The chosen class, the surviving scores, and the row each surviving slot
        was expanded from.
    """
    rows, classes = log_probs.shape
    b, stop_index = rows // width, classes - 1
    best = (score[:, None] + log_probs).topk(width, dim=1)
    values = torch.where(done[:, None], torch.full_like(best.values, -math.inf), best.values)
    indices = best.indices.clone()
    values[:, 0] = torch.where(done, score, values[:, 0])
    indices[:, 0] = torch.where(done, torch.full_like(indices[:, 0], stop_index), indices[:, 0])
    pooled = values.view(b, width * width).topk(width, dim=1)
    choice = indices.view(b, width * width).gather(1, pooled.indices)
    offset = torch.arange(b, device=log_probs.device)[:, None] * width
    parent = pooled.indices // width + offset
    return choice.reshape(-1), pooled.values.reshape(-1), parent.reshape(-1)


#: How candidates are generated, keyed by the ``decode`` setting.
DECODERS = {"sample": _sample_step, "beam": _beam_step}


class ArrowFlowMatching(MappedCandidates, BaseMechModel):
    """Sequential model over the constrained move alphabet (see module docstring).

    Parameters
    ----------
    emb_dim : int
        Transformer model dimension.
    enc_num_layers : int
        Number of encoder layers.
    enc_heads : int
        Number of attention heads.
    enc_filter_size : int
        Feed-forward hidden size.
    dropout : float
        Dropout probability.
    max_moves : int
        Roll-out budget.  Measured over the test split, 99.4% of steps need at
        most ten moves and none needs more than sixteen.
    alphabet : str
        Key of :data:`ALPHABETS`, the elementary events of a chain.
    """

    def __init__(
        self,
        emb_dim: int = 512,
        enc_num_layers: int = 6,
        enc_heads: int = 16,
        enc_filter_size: int = 2048,
        dropout: float = 0.0,
        max_moves: int = 12,
        alphabet: str = "arrows",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.max_moves = max_moves
        self.alphabet = ALPHABETS[alphabet]
        self.encoder = ArrowFlowMatchingEncoder(
            emb_dim, enc_num_layers, enc_heads, enc_filter_size, dropout
        )
        self.register_buffer("table", torch.as_tensor(local_table()), persistent=False)
        # Same compilation policy as FlowER: plain inductor with dynamic shapes,
        # since BucketBatchSampler feeds many distinct molecule sizes.
        self.encoder = torch.compile(self.encoder, dynamic=True)

    @property
    def model_name(self) -> str:
        return "afm"

    @staticmethod
    def _source(batch: dict) -> torch.Tensor:
        """The reactant matrices as occupation numbers, with padding zeroed.

        The FlowER collate pads matrices with a sentinel float, which has to go
        before the matrix can be read as a configuration of the lattice gas.
        """
        src, lengths = batch["src"], batch["lengths"]
        n = src.shape[1]
        node_mask = _real(lengths, n)
        return src.masked_fill(~(node_mask[:, None] & node_mask[:, :, None]), 0.0).long()

    def _score(self, atom_ids, lengths, movable, state, source, step, atom_emb=None):
        """Masked log-probabilities over the moves admissible at ``state``, plus stop.

        ``movable`` is ``(B, N)``, True on the atoms a move may touch: the real
        atoms, less any a chemist rules out.
        """
        move_logits, stop_logit = self.encoder(
            atom_ids, lengths, state, source, step, atom_emb=atom_emb
        )
        return masked_log_probs(
            move_logits,
            stop_logit,
            move_mask(state, movable, self.alphabet),
            stop_mask(state, atom_ids, self.table),
        )

    def training_loss(self, batch: dict) -> torch.Tensor:
        """Cross-entropy of the next move at a uniformly drawn point along the path.

        A step's move sequence is a path from the reactant to the product through
        states that are all representable matrices.  A position ``K`` is drawn
        uniformly over the ``M + 1`` points of that path, the first ``K`` moves are
        applied, and the network scores what comes next -- the ``K``-th move, or
        the stop class when the path is already complete.  Drawing a prefix of a
        pre-computed order, rather than choosing greedily among the admissible
        moves at each point, is what keeps every training state one the sampler
        can actually reach.

        The target is admissible by construction, so it always carries finite mass
        under the mask.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.

        Returns
        -------
        torch.Tensor
            Mean cross-entropy over the batch.
        """
        counts = batch["move_count"]
        taken = (torch.rand(counts.shape[0], device=counts.device) * (counts + 1)).long().clamp(max=counts)
        return -self.next_log_prob(batch, taken).mean()

    def next_log_prob(self, batch: dict, taken: torch.Tensor) -> torch.Tensor:
        """Log-probability of the reference decision after the first ``taken`` moves of each path.

        The first ``taken`` moves of the reference path are applied to the
        reactant, and the network scores what the path does next: its next move,
        or the stop class when the path is complete.

        Parameters
        ----------
        batch : dict
            Collated on-device batch with the reference moves.
        taken : torch.Tensor
            ``(B,)`` number of moves already applied, at most the path length.

        Returns
        -------
        torch.Tensor
            ``(B,)`` log-probabilities.
        """
        source = self._source(batch)
        moves, counts = batch["moves"], batch["move_count"]
        b, n, _ = source.shape
        state = source.clone()
        positions = torch.arange(moves.shape[1], device=source.device)
        scatter_moves(state, moves[..., 0], moves[..., 1], moves[..., 2], positions[None, :] < taken[:, None],
                      self.alphabet)

        log_probs = self._score(batch["atom_ids"], batch["lengths"], _real(batch["lengths"], n), state, source,
                                taken.float())
        rows = torch.arange(b, device=source.device)
        chosen = moves[rows, taken.clamp(max=moves.shape[1] - 1)]
        move_index = (chosen[:, 0] * n + chosen[:, 1]) * n + chosen[:, 2]
        stop_index = torch.full_like(move_index, NUM_MOVES * n * n)
        return log_probs[rows, torch.where(taken < counts, move_index, stop_index)]

    @torch.no_grad()
    def reference_log_probs(self, batch: dict) -> torch.Tensor:
        """Log-probability of every decision along each step's reference trajectory.

        Parameters
        ----------
        batch : dict
            Collated on-device batch with the reference moves.

        Returns
        -------
        torch.Tensor
            ``(B, M + 1)`` log-probabilities of the moves and then the stop, for
            the longest path ``M`` of the batch, zero past a step's stop.
        """
        counts = batch["move_count"]
        return torch.stack([
            torch.where(k <= counts, self.next_log_prob(batch, counts.clamp(max=k)).float(), 0.0)
            for k in range(int(counts.max()) + 1)
        ], dim=1)

    @torch.no_grad()
    def reference_log_prob(self, batch: dict) -> torch.Tensor:
        """``(B,)`` exact log-probability of each step's reference trajectory, stop included."""
        return self.reference_log_probs(batch).sum(1)

    @torch.no_grad()
    def _rollout(self, atom_ids, lengths, source, width, first, forced, frozen):
        """Roll out ``width`` move sequences per row and return their endpoints.

        A row whose ``forced`` flag is set starts every one of its trajectories with
        the move ``first``, so that a chemist can fix one arrow and the model
        completes the mechanism from it.  No move touches an atom that ``frozen``
        marks, so that a chemist can rule out part of a molecule.

        Every hypothesis carries its own running matrix.  At each position the
        state is re-encoded and the hypothesis either stops -- which the mask
        allows only from a state the reconstruction accepts -- or applies one
        move.  A hypothesis that never stops within the budget falls back to the
        last state it *was* allowed to stop in, which starts as the reactant, so a
        representable candidate exists from the very first position and both
        guarantees hold whatever the budget.

        Returns
        -------
        state, score, step : torch.Tensor
            ``(B * width, N, N)`` endpoint matrices, their trajectory
            log-probabilities, and how many moves each trajectory took.  The move
            count is what a length-penalised ranking reads: a short trajectory
            sums fewer negative terms than a long one and outranks it for no
            reason beyond being short.
        """
        advance = DECODERS[self.hparams.decode]
        rows = atom_ids.shape[0] * width
        atom_ids = atom_ids.repeat_interleave(width, dim=0)
        lengths = lengths.repeat_interleave(width, dim=0)
        source = source.repeat_interleave(width, dim=0)
        first = first.repeat_interleave(width, dim=0)
        forced = forced.repeat_interleave(width, dim=0)
        movable = _real(lengths, source.shape[-1]) & ~frozen.repeat_interleave(width, dim=0)
        atom_emb = self.encoder.embed_atoms(atom_ids)

        state = source.clone()
        scatter_moves(state, first[:, 0], first[:, 1], first[:, 2], forced, self.alphabet)
        settled = source.clone()
        # Beam search grows one root into `width` continuations, so its duplicate
        # roots start unreachable and fill up as the first position is expanded;
        # independent chains all start live.
        score = torch.full((rows,), -math.inf if advance is _beam_step else 0.0, device=source.device)
        score[::width] = 0.0
        done = torch.zeros(rows, dtype=torch.bool, device=source.device)
        real = torch.isfinite(score)
        step = forced.float()
        n = source.shape[-1]

        for _ in range(self.max_moves):
            # Only the hypotheses still running are scored.  A finished one takes
            # no move under either decoder, so its head is left at a certain stop.
            active = ~done
            log_probs = torch.full((rows, NUM_MOVES * n * n + 1), -math.inf, device=source.device)
            log_probs[:, -1] = 0.0
            log_probs[active] = self._score(atom_ids[active], lengths[active], movable[active], state[active],
                                            source[active], step[active], atom_emb=atom_emb[active])
            settled = torch.where((active & (log_probs[:, -1] > -math.inf))[:, None, None], state, settled)
            choice, score, parent = advance(log_probs, score, done, width)
            state, settled, done, step = (t[parent] for t in (state, settled, done, step))
            # A slot whose running score is not finite holds no trajectory at all:
            # a beam wider than the number of admissible continuations pads itself
            # out with `-inf` slots, and the class index that comes back with one
            # of those is an arbitrary masked class, not a move that may be taken.
            real = torch.isfinite(score)
            kind, rest = choice // (n * n), choice % (n * n)
            live = real & ~(done | (choice == NUM_MOVES * n * n))
            scatter_moves(state, kind, rest // n, rest % n, live, self.alphabet)
            step = step + live.float()
            done = ~live
            if bool(done.all()):
                break
        # Only a slot that stopped from a state it was allowed to stop in emits
        # that state; every other slot emits the last state at which it was.
        return torch.where((done & real)[:, None, None], state, settled), score, step

    @torch.no_grad()
    def mapped_candidates(self, batch: dict, num_samples: int) -> list[list[tuple[str, Score]]]:
        """Reconstruct one mapped product per rolled-out move sequence.

        A candidate's score is the exact log-probability of its trajectory, which
        is what lets this model rank by score as well as by frequency, and search
        with a beam rather than only sample.

        Parameters
        ----------
        batch : dict
            Collated on-device batch.  An optional ``forced`` flag per step makes
            every trajectory of that step start with the first of its ``moves``,
            and an optional ``(B, N)`` ``frozen`` mask rules out every move that
            touches a marked atom.
        num_samples : int
            Beams to search, or trajectories to draw.

        Returns
        -------
        list of list of (str, Score)
            Per step, ``num_samples`` ``(mapped_smiles_or_empty, score)`` pairs.
        """
        source = self._source(batch)
        lengths = batch["lengths"]
        b, n, _ = source.shape
        first = batch["moves"][:, 0].to(source.device)
        forced = batch.get("forced", torch.zeros(b, dtype=torch.bool)).to(source.device)
        frozen = batch.get("frozen", torch.zeros(b, n, dtype=torch.bool)).to(source.device)
        # The roll-out holds `chunk * num_samples` states and their O(N^2) attention
        # at once, so molecules are processed in groups small enough to bound it.
        chunk = max(1, _SAMPLE_BUDGET // (num_samples * n * n))
        matrices: list[list[np.ndarray]] = []
        scores: list[list[Score]] = []
        for start in range(0, b, chunk):
            stop = min(start + chunk, b)
            state, score, moves = self._rollout(
                batch["atom_ids"][start:stop], lengths[start:stop], source[start:stop], num_samples,
                first[start:stop], forced[start:stop], frozen[start:stop],
            )
            grid = state.cpu().numpy()
            values = score.float().cpu().numpy()
            taken = moves.long().cpu().numpy()
            for row in range(stop - start):
                size = int(lengths[start + row].item())
                block = slice(row * num_samples, (row + 1) * num_samples)
                matrices.append([m[:size, :size] for m in grid[block]])
                # A trajectory of no moves still made one decision -- to stop at
                # once -- so the penalised length never reaches zero.
                scores.append(
                    [Score(float(v), int(t) + 1) for v, t in zip(values[block], taken[block])]
                )
        return _emit(
            batch["reactant_mols"],
            source.cpu().numpy(),
            lengths,
            reconstruct(batch["reactant_mols"], matrices, scores, product_mapped_smiles_from_be),
        )


def _emit(mols, reactant, lengths, candidates):
    """Replace any candidate the evaluation cannot read back with the reactant.

    Sector membership is decided atom by atom, and that is not quite the same
    predicate as "the evaluation can use this".  Aromaticity is perceived over a
    *ring*: a state whose atoms are each admissible can still be one whose rings
    RDKit marks aromatic and then cannot kekulise, and such a molecule has no
    consistent form at all -- ``Chem.Kekulize`` raises on it just as re-parsing
    does, so it cannot be written around either.  No per-atom table can see that
    coming, so the table alone cannot make the emission total.

    The test has to be the one the metric applies.  Rebuilding the matrix is not
    it: the reconstruction *succeeds* on these states and hands back a full
    aromatic SMILES, and only the canonicalisation that follows fails.  So the
    candidates are canonicalised here, and a slot that comes back empty falls back
    to the reactant -- a state the chain occupied, which reached the model as a
    parsed molecule and always rebuilds.  This is the same device the roll-out
    budget uses and not a repair: nothing is rounded, projected or patched.

    Parameters
    ----------
    mols : list
        Per-step reactant templates.
    reactant : np.ndarray
        ``(B, N, N)`` reactant matrices.
    lengths : torch.Tensor
        ``(B,)`` true atom counts.
    candidates : list of list of (str, float)
        Per step, the reconstructed ``(mapped_smiles, score)`` pairs.

    Returns
    -------
    list of list of (str, float)
        The same list with every unusable slot filled by the reactant.
    """
    usable = canonicalize([[smiles for smiles, _ in group] for group in candidates])
    broken = [i for i, group in enumerate(usable) if not all(group)]
    sizes = [int(lengths[i].item()) for i in broken]
    rebuilt = reconstruct(
        [mols[i] for i in broken],
        [[reactant[i, :size, :size]] for i, size in zip(broken, sizes)],
        [[Score(0.0, 1)] for _ in broken],
        product_mapped_smiles_from_be,
    )
    for i, group in zip(broken, rebuilt):
        fallback = group[0][0]
        candidates[i] = [
            (smiles if canon else fallback, score)
            for canon, (smiles, score) in zip(usable[i], candidates[i])
        ]
    return candidates
