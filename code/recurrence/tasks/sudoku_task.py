"""Task B2a: 9x9 Sudoku — Difficulty-Stratified Generator, Exact Solver, Symmetry Augmentation & Evaluator.

Specifications (benchmark_spec.md Section 3, Task B2a):
  - Sequence length L = 81 (row-major 9x9 grid), vocab V = 10 (0=blank, 1..9=clues),
    out_classes = 9 (classes 0..8 -> digits 1..9).
  - Structured features [B, 81, 4]: [digit (0..9), row (0..8), col (0..8), box (0..8)],
    matching TokEmb(x_i) + RowEmb(r_i) + ColEmb(c_i) + BoxEmb(b_i).
  - Fast bitmask MRV exact solver + Human-Logic Wave Grader (naked singles, hidden singles,
    locked candidates, naked pairs, backtracking depth).
  - Strictly deduplicated disjoint splits (cached to .pt):
      * Train (Easy-Medium):  8,000 puzzles, 32..44 clues, D_solve <= 12 (no backtracking)
      * Test-ID (Medium):     1,000 puzzles, 32..38 clues, D_solve in [7, 12] (no backtracking)
      * Test-OOD-Hard:        1,000 puzzles, 24..28 clues, D_solve in [13, 24]
      * Test-OOD-Extreme:       500 puzzles, 17..23 clues
  - Online exact 9x9 Sudoku symmetry augmentation (train ONLY):
      digit perm (9!) x band/stack perms (6^2) x row/col-within-band perms (6^6) x transpose (2).
  - Evaluation across T in {8, 16, 32, 48, 64}: BoardEM, Constraint Validity Rate,
    Blank-Cell Accuracy, Clue Preservation, and OOD Extra-Loop Gain Delta_loop.
"""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn

SEQ_LEN = 81
VOCAB_SIZE = 10
OUT_CLASSES = 9
FEATURE_DIMS = [10, 9, 9, 9]  # digit (0..9), row (0..8), col (0..8), box (0..8)
EVAL_LOOPS = (8, 16, 32, 48, 64)

ALL_MASK = 0x1FF  # bits 0..8 represent digits 1..9

# Precomputed 9x9 grid geometry tables
CELL_ROW: Tuple[int, ...] = tuple(i // 9 for i in range(81))
CELL_COL: Tuple[int, ...] = tuple(i % 9 for i in range(81))
CELL_BOX: Tuple[int, ...] = tuple((i // 27) * 3 + (i % 9) // 3 for i in range(81))

ROW_UNITS: Tuple[Tuple[int, ...], ...] = tuple(
    tuple(r * 9 + c for c in range(9)) for r in range(9)
)
COL_UNITS: Tuple[Tuple[int, ...], ...] = tuple(
    tuple(r * 9 + c for r in range(9)) for c in range(9)
)
BOX_UNITS: Tuple[Tuple[int, ...], ...] = tuple(
    tuple((br * 3 + dr) * 9 + (bc * 3 + dc) for dr in range(3) for dc in range(3))
    for br in range(3)
    for bc in range(3)
)
ALL_UNITS: Tuple[Tuple[int, ...], ...] = ROW_UNITS + COL_UNITS + BOX_UNITS

CELL_PEERS: Tuple[Tuple[int, ...], ...] = tuple(
    tuple(
        sorted(
            (set(ROW_UNITS[CELL_ROW[i]]) | set(COL_UNITS[CELL_COL[i]]) | set(BOX_UNITS[CELL_BOX[i]]))
            - {i}
        )
    )
    for i in range(81)
)

POPCOUNT: Tuple[int, ...] = tuple(bin(m).count("1") for m in range(512))
BIT_TO_DIGIT: Dict[int, int] = {1 << d: d + 1 for d in range(9)}
DIGIT_TO_BIT: Tuple[int, ...] = (0,) + tuple(1 << d for d in range(9))

# Static grid coordinate arrays for building structured_tokens [B, 81, 4]
GRID_ROWS_NP = np.array(CELL_ROW, dtype=np.int64)
GRID_COLS_NP = np.array(CELL_COL, dtype=np.int64)
GRID_BOXES_NP = np.array(CELL_BOX, dtype=np.int64)
GRID_POS_NP = np.arange(81, dtype=np.int64)


# ---------------------------------------------------------------------------
# Fast Bitmask Exact Solver & Complete Board Generator
# ---------------------------------------------------------------------------

def _init_masks(board: Sequence[int]) -> Optional[Tuple[List[int], List[int], List[int], List[int]]]:
    """Initialize available-digit bitmasks (row, col, box) and empty cell indices."""
    row_av = [ALL_MASK] * 9
    col_av = [ALL_MASK] * 9
    box_av = [ALL_MASK] * 9
    empties: List[int] = []

    for i, val in enumerate(board):
        if val == 0:
            empties.append(i)
        else:
            bit = 1 << (val - 1)
            r = CELL_ROW[i]
            c = CELL_COL[i]
            b = CELL_BOX[i]
            if not (row_av[r] & col_av[c] & box_av[b] & bit):
                return None
            row_av[r] ^= bit
            col_av[c] ^= bit
            box_av[b] ^= bit
    return row_av, col_av, box_av, empties


def solve_sudoku(
    board: Sequence[int],
    limit: int = 2,
    max_nodes: Optional[int] = None,
) -> Tuple[int, Optional[List[int]], int]:
    """Exact bitmask MRV backtracking solver with naked-single propagation.

    Args:
        board: 81-cell Sudoku board (0 = blank, 1..9 = digits).
        limit: Stop searching once `limit` solutions are found (default 2 for uniqueness check).
        max_nodes: Optional cap on MRV branch nodes. If reached before exhausting the tree,
            aborts early and returns `sol_count = limit` (inconclusive -> conservatively not unique),
            so `count_solutions(..., limit=2, max_nodes=1500) == 1` remains 100% sound for uniqueness.

    Returns:
        (num_solutions_up_to_limit, first_solution_or_None, backtrack_nodes)
    """
    init = _init_masks(board)
    if init is None:
        return 0, None, 0
    row_av, col_av, box_av, empties = init
    work = list(board)
    first_sol: Optional[List[int]] = None
    sol_count = 0
    bt_nodes = 0
    aborted = False

    def search(rem: List[int]) -> None:
        nonlocal sol_count, first_sol, bt_nodes, aborted
        if sol_count >= limit or aborted:
            return

        # Propagate forced naked singles iteratively and track MRV cell
        assigned: List[Tuple[int, int, int, int, int]] = []
        cur = rem
        while True:
            if not cur:
                sol_count += 1
                if first_sol is None:
                    first_sol = work.copy()
                # Undo forced assignments before returning
                for cell, r, c, b, bit in reversed(assigned):
                    work[cell] = 0
                    row_av[r] |= bit
                    col_av[c] |= bit
                    box_av[b] |= bit
                return

            next_cur: List[int] = []
            progressed = False
            best_cell = -1
            best_mask = 0
            best_cnt = 10

            for cell in cur:
                r = CELL_ROW[cell]
                c = CELL_COL[cell]
                b = CELL_BOX[cell]
                mask = row_av[r] & col_av[c] & box_av[b]
                if mask == 0:
                    for a_cell, ar, ac, ab, abit in reversed(assigned):
                        work[a_cell] = 0
                        row_av[ar] |= abit
                        col_av[ac] |= abit
                        box_av[ab] |= abit
                    return
                cnt = POPCOUNT[mask]
                if cnt == 1:
                    work[cell] = BIT_TO_DIGIT[mask]
                    row_av[r] ^= mask
                    col_av[c] ^= mask
                    box_av[b] ^= mask
                    assigned.append((cell, r, c, b, mask))
                    progressed = True
                else:
                    next_cur.append(cell)
                    if cnt < best_cnt:
                        best_cnt = cnt
                        best_cell = cell
                        best_mask = mask

            cur = next_cur
            if not progressed:
                break

        # Enforce optional node budget before branching
        if max_nodes is not None and bt_nodes >= max_nodes:
            aborted = True
            for a_cell, ar, ac, ab, abit in reversed(assigned):
                work[a_cell] = 0
                row_av[ar] |= abit
                col_av[ac] |= abit
                box_av[ab] |= abit
            return

        # Branch on MRV cell
        bt_nodes += 1
        r = CELL_ROW[best_cell]
        c = CELL_COL[best_cell]
        b = CELL_BOX[best_cell]
        rem_after = [x for x in cur if x != best_cell]

        m = best_mask
        while m and sol_count < limit and not aborted:
            bit = m & -m
            m ^= bit
            work[best_cell] = BIT_TO_DIGIT[bit]
            row_av[r] ^= bit
            col_av[c] ^= bit
            box_av[b] ^= bit

            search(rem_after)

            work[best_cell] = 0
            row_av[r] |= bit
            col_av[c] |= bit
            box_av[b] |= bit

        for a_cell, ar, ac, ab, abit in reversed(assigned):
            work[a_cell] = 0
            row_av[ar] |= abit
            col_av[ac] |= abit
            box_av[ab] |= abit

    search(empties)
    if aborted:
        return limit, first_sol, bt_nodes
    return sol_count, first_sol, bt_nodes


def count_solutions(board: Sequence[int], limit: int = 2, max_nodes: Optional[int] = None) -> int:
    cnt, _, _ = solve_sudoku(board, limit=limit, max_nodes=max_nodes)
    return cnt


def generate_complete_board(rng: np.random.Generator) -> List[int]:
    """Generate a uniform-ish random valid complete 9x9 Sudoku grid in <0.15 ms."""
    for _attempt in range(32):
        board = [0] * 81
        row_av = [ALL_MASK] * 9
        col_av = [ALL_MASK] * 9
        box_av = [ALL_MASK] * 9

        # Seed the 3 diagonal independent 3x3 boxes with random permutations of 1..9 (instant!)
        for box_idx in (0, 4, 8):
            digits = rng.permutation(9) + 1
            for cell, val in zip(BOX_UNITS[box_idx], digits.tolist()):
                board[cell] = val
                bit = 1 << (val - 1)
                row_av[CELL_ROW[cell]] ^= bit
                col_av[CELL_COL[cell]] ^= bit
                box_av[CELL_BOX[cell]] ^= bit

        empties = [i for i in range(81) if board[i] == 0]
        nodes = 0

        def fill(rem: List[int]) -> bool:
            nonlocal nodes
            if not rem:
                return True
            nodes += 1
            if nodes > 2000:
                return False
            # MRV cell selection
            best_idx = -1
            best_cnt = 10
            best_mask = 0
            for idx, cell in enumerate(rem):
                mask = row_av[CELL_ROW[cell]] & col_av[CELL_COL[cell]] & box_av[CELL_BOX[cell]]
                if mask == 0:
                    return False
                cnt = POPCOUNT[mask]
                if cnt < best_cnt:
                    best_cnt = cnt
                    best_idx = idx
                    best_mask = mask
                    if cnt == 1:
                        break

            cell = rem[best_idx]
            r = CELL_ROW[cell]
            c = CELL_COL[cell]
            b = CELL_BOX[cell]
            next_rem = rem[:best_idx] + rem[best_idx + 1 :]

            # Extract candidate bits and shuffle order
            bits: List[int] = []
            m = best_mask
            while m:
                bit = m & -m
                bits.append(bit)
                m ^= bit
            if len(bits) > 1:
                order = rng.permutation(len(bits))
                bits = [bits[k] for k in order]

            for bit in bits:
                board[cell] = BIT_TO_DIGIT[bit]
                row_av[r] ^= bit
                col_av[c] ^= bit
                box_av[b] ^= bit
                if fill(next_rem):
                    return True
                board[cell] = 0
                row_av[r] |= bit
                col_av[c] |= bit
                box_av[b] |= bit
            return False

        if fill(empties):
            return board
    raise RuntimeError("Failed to generate complete Sudoku board.")


# ---------------------------------------------------------------------------
# Human-Logic Wave Grader
# ---------------------------------------------------------------------------

def grade_puzzle(board: Sequence[int]) -> Tuple[int, bool, bool]:
    """Deterministic Human-Logic Wave Solver grading puzzle difficulty.

    Runs parallel propagation waves:
      1. Naked Singles wave          (+1 wave)
      2. Hidden Singles wave         (+2 waves)
      3. Locked Candidates wave      (+3 waves)
      4. Naked Pairs wave            (+3 waves)
      5. Backtracking fallback       (+6 + ceil(log2(1 + bt_nodes)), needs_bt=True)

    Returns:
        (logic_wave_depth, needs_backtracking, solved_by_logic_alone)
    """
    init = _init_masks(board)
    if init is None:
        return 999, True, False
    row_av, col_av, box_av, _ = init

    work = list(board)
    cand = [0] * 81
    remaining = 0
    for i, val in enumerate(work):
        if val == 0:
            cand[i] = row_av[CELL_ROW[i]] & col_av[CELL_COL[i]] & box_av[CELL_BOX[i]]
            if cand[i] == 0:
                return 999, True, False
            remaining += 1

    def assign(cell: int, bit: int) -> bool:
        nonlocal remaining
        if work[cell] != 0:
            return work[cell] == BIT_TO_DIGIT[bit]
        work[cell] = BIT_TO_DIGIT[bit]
        cand[cell] = 0
        remaining -= 1
        inv = ALL_MASK ^ bit
        for p in CELL_PEERS[cell]:
            if work[p] == 0:
                new_m = cand[p] & inv
                if new_m == 0:
                    return False
                cand[p] = new_m
        return True

    depth = 0
    while remaining > 0:
        # 1. Parallel Naked Singles wave
        naked = [(i, cand[i]) for i in range(81) if work[i] == 0 and POPCOUNT[cand[i]] == 1]
        if naked:
            depth += 1
            for cell, bit in naked:
                if not assign(cell, bit):
                    return 999, True, False
            continue

        # 2. Parallel Hidden Singles wave across all 27 units
        hidden_assigns: Dict[int, int] = {}
        for unit in ALL_UNITS:
            once = 0
            more = 0
            for cell in unit:
                if work[cell] == 0:
                    m = cand[cell]
                    more |= once & m
                    once |= m
            unique_bits = once & (ALL_MASK ^ more)
            if unique_bits:
                for cell in unit:
                    if work[cell] == 0:
                        hit = cand[cell] & unique_bits
                        if hit:
                            # If multiple unique bits land on one cell, puzzle is invalid
                            if POPCOUNT[hit] > 1:
                                return 999, True, False
                            prev = hidden_assigns.get(cell)
                            if prev is not None and prev != hit:
                                return 999, True, False
                            hidden_assigns[cell] = hit
        if hidden_assigns:
            depth += 2
            for cell, bit in hidden_assigns.items():
                if not assign(cell, bit):
                    return 999, True, False
            continue

        # 3. Locked Candidates (Pointing: box -> row/col; Claiming: row/col -> box)
        eliminated = False
        for box_idx, box_cells in enumerate(BOX_UNITS):
            for d in range(9):
                bit = 1 << d
                cells_with_d = [c for c in box_cells if work[c] == 0 and (cand[c] & bit)]
                if len(cells_with_d) >= 2:
                    rows = {CELL_ROW[c] for c in cells_with_d}
                    if len(rows) == 1:
                        r = next(iter(rows))
                        for c in ROW_UNITS[r]:
                            if CELL_BOX[c] != box_idx and work[c] == 0 and (cand[c] & bit):
                                cand[c] ^= bit
                                if cand[c] == 0:
                                    return 999, True, False
                                eliminated = True
                    cols = {CELL_COL[c] for c in cells_with_d}
                    if len(cols) == 1:
                        col_i = next(iter(cols))
                        for c in COL_UNITS[col_i]:
                            if CELL_BOX[c] != box_idx and work[c] == 0 and (cand[c] & bit):
                                cand[c] ^= bit
                                if cand[c] == 0:
                                    return 999, True, False
                                eliminated = True
        if eliminated:
            depth += 3
            continue

        # 4. Naked Pairs across all 27 units
        for unit in ALL_UNITS:
            pairs: Dict[int, List[int]] = {}
            for cell in unit:
                if work[cell] == 0 and POPCOUNT[cand[cell]] == 2:
                    pairs.setdefault(cand[cell], []).append(cell)
            for pmask, pcells in pairs.items():
                if len(pcells) == 2:
                    inv = ALL_MASK ^ pmask
                    for cell in unit:
                        if work[cell] == 0 and cell not in pcells and (cand[cell] & pmask):
                            cand[cell] &= inv
                            if cand[cell] == 0:
                                return 999, True, False
                            eliminated = True
        if eliminated:
            depth += 3
            continue

        # 5. Stalled -> requires backtracking / bifurcation
        break

    if remaining == 0:
        return depth, False, True

    # Measure backtracking effort on remaining partial board
    sol_cnt, _, bt_nodes = solve_sudoku(work, limit=2)
    if sol_cnt != 1:
        return 999, True, False
    depth += 6 + int(math.ceil(math.log2(1 + max(bt_nodes, 1))))
    return depth, True, False


# ---------------------------------------------------------------------------
# Canonical Signature (Anti-Leakage Deduplication) & Puzzle Diggers
# ---------------------------------------------------------------------------

def canonical_puzzle_signature(puzzle: Sequence[int]) -> bytes:
    """Fast digit-relabeling + transpose invariant signature for anti-leakage dedup."""
    def norm_digits(arr: Sequence[int]) -> bytes:
        mapping = [0] * 10
        nxt = 1
        out = bytearray(81)
        for i, v in enumerate(arr):
            if v != 0:
                m = mapping[v]
                if m == 0:
                    m = nxt
                    mapping[v] = m
                    nxt += 1
                out[i] = m
        return bytes(out)

    s1 = norm_digits(puzzle)
    transposed = [puzzle[(i % 9) * 9 + (i // 9)] for i in range(81)]
    s2 = norm_digits(transposed)
    return s1 if s1 <= s2 else s2


DIG_MAX_NODES = 1500


def _dig_easy_med(
    rng: np.random.Generator,
    min_clues: int,
    max_clues: int,
    min_depth: int,
    max_depth: int,
) -> Optional[Tuple[List[int], List[int], int, int]]:
    """Generate a single unique Easy-Medium puzzle solved purely by human logic (no BT)."""
    sol = generate_complete_board(rng)
    target_clues = int(rng.integers(min_clues, max_clues + 1))
    puzzle = sol.copy()
    order = rng.permutation(81).tolist()
    clues = 81

    # Fast initial batch removal down to 48 clues (check uniqueness once with node cap)
    batch_drop = order[:33]
    for idx in batch_drop:
        puzzle[idx] = 0
    if count_solutions(puzzle, limit=2, max_nodes=DIG_MAX_NODES) == 1:
        clues = 48
        rem_order = order[33:]
    else:
        for idx in batch_drop:
            puzzle[idx] = sol[idx]
        rem_order = order

    for idx in rem_order:
        if clues <= target_clues:
            break
        saved = puzzle[idx]
        puzzle[idx] = 0
        if count_solutions(puzzle, limit=2, max_nodes=DIG_MAX_NODES) == 1:
            clues -= 1
        else:
            puzzle[idx] = saved

    if not (min_clues <= clues <= max_clues):
        return None
    depth, needs_bt, solved_logic = grade_puzzle(puzzle)
    if needs_bt or not solved_logic:
        return None
    if min_depth <= depth <= max_depth:
        return puzzle, sol, clues, depth
    return None


def _dig_hard_or_extreme(
    rng: np.random.Generator,
    mode: str,
) -> Optional[Tuple[List[int], List[int], int, int]]:
    """Generate a unique OOD-Hard (24..28 clues, D in [13, 24]) or OOD-Extreme (17..23 clues) puzzle."""
    sol = generate_complete_board(rng)
    puzzle = sol.copy()
    order = rng.permutation(81).tolist()
    clues = 81

    # Fast batch removal of first 36 cells
    batch_drop = order[:36]
    for idx in batch_drop:
        puzzle[idx] = 0
    if count_solutions(puzzle, limit=2, max_nodes=DIG_MAX_NODES) == 1:
        clues = 45
        rem_order = order[36:]
    else:
        for idx in batch_drop:
            puzzle[idx] = sol[idx]
        rem_order = order

    if mode == "hard":
        target_clues = int(rng.integers(24, 29))
        for idx in rem_order:
            if clues <= target_clues:
                break
            saved = puzzle[idx]
            puzzle[idx] = 0
            if count_solutions(puzzle, limit=2, max_nodes=DIG_MAX_NODES) == 1:
                clues -= 1
            else:
                puzzle[idx] = saved
        if 24 <= clues <= 28:
            # Exact final uniqueness check + grading (max_nodes=None)
            if count_solutions(puzzle, limit=2, max_nodes=None) != 1:
                return None
            depth, _, _ = grade_puzzle(puzzle)
            if 13 <= depth <= 24:
                return puzzle, sol, clues, depth
        return None

    # Mode == "extreme": dig all the way to minimal puzzle, then try local 1-add/2-remove reduction
    for idx in rem_order:
        saved = puzzle[idx]
        puzzle[idx] = 0
        if count_solutions(puzzle, limit=2, max_nodes=DIG_MAX_NODES) == 1:
            clues -= 1
        else:
            puzzle[idx] = saved

    # If minimal landed at 24..26 clues, try a few fast 1-add + 2-remove swaps to reach <=23 clues
    if 24 <= clues <= 26:
        for _ in range(4):
            if clues <= 23:
                break
            blanks = [i for i in range(81) if puzzle[i] == 0]
            add_idx = blanks[int(rng.integers(0, len(blanks)))]
            puzzle[add_idx] = sol[add_idx]
            cur_clues = clues + 1
            filled = [i for i in range(81) if puzzle[i] != 0 and i != add_idx]
            rng.shuffle(filled)
            removed_list: List[int] = []
            for f_idx in filled:
                saved = puzzle[f_idx]
                puzzle[f_idx] = 0
                if count_solutions(puzzle, limit=2, max_nodes=DIG_MAX_NODES) == 1:
                    cur_clues -= 1
                    removed_list.append(f_idx)
                    if cur_clues <= 23:
                        break
                else:
                    puzzle[f_idx] = saved
            if cur_clues < clues:
                clues = cur_clues
            else:
                # Revert swap
                for r_idx in removed_list:
                    puzzle[r_idx] = sol[r_idx]
                puzzle[add_idx] = 0

    if 17 <= clues <= 23:
        # Exact final uniqueness check + grading (max_nodes=None)
        if count_solutions(puzzle, limit=2, max_nodes=None) != 1:
            return None
        depth, _, _ = grade_puzzle(puzzle)
        if depth < 999:
            return puzzle, sol, clues, depth
    return None


def _worker_generate_chunk(args: Tuple[str, int, int, int, int, int, int]) -> List[Tuple[List[int], List[int], int, int]]:
    """Worker process generating a deterministic batch of puzzles for one difficulty pool."""
    mode, count, seed, min_clues, max_clues, min_depth, max_depth = args
    rng = np.random.default_rng(seed)
    out: List[Tuple[List[int], List[int], int, int]] = []
    attempts = 0
    max_attempts = max(count * 40, 500)
    while len(out) < count and attempts < max_attempts:
        attempts += 1
        if mode == "easy_med":
            res = _dig_easy_med(rng, min_clues, max_clues, min_depth, max_depth)
        else:
            res = _dig_hard_or_extreme(rng, mode)
        if res is not None:
            out.append(res)
    return out


def _generate_pool_parallel(
    mode: str,
    target_count: int,
    base_seed: int,
    seen_sigs: Set[bytes],
    *,
    min_clues: int = 32,
    max_clues: int = 44,
    min_depth: int = 1,
    max_depth: int = 12,
    num_workers: int = 0,
) -> Dict[str, torch.Tensor]:
    """Generate a deduplicated pool of target_count puzzles using multi-core CPU workers."""
    if num_workers <= 0:
        num_workers = max(1, min(os.cpu_count() or 1, 16))
    if target_count <= 20:
        num_workers = 1

    puzzles: List[List[int]] = []
    solutions: List[List[int]] = []
    clue_counts: List[int] = []
    depths: List[int] = []

    round_idx = 0
    while len(puzzles) < target_count:
        needed = target_count - len(puzzles)
        # Slight over-request on first round to absorb any rare dedup collisions
        req_total = int(math.ceil(needed * 1.05))
        chunk_sizes = [req_total // num_workers + (1 if i < req_total % num_workers else 0) for i in range(num_workers)]
        tasks = [
            (mode, csz, base_seed + round_idx * 10007 + w * 997, min_clues, max_clues, min_depth, max_depth)
            for w, csz in enumerate(chunk_sizes)
            if csz > 0
        ]
        round_idx += 1

        if num_workers == 1:
            results = [_worker_generate_chunk(tasks[0])]
        else:
            with ProcessPoolExecutor(max_workers=num_workers) as pool:
                results = list(pool.map(_worker_generate_chunk, tasks))

        for chunk in results:
            for puz, sol, cc, dp in chunk:
                if len(puzzles) >= target_count:
                    break
                sig = canonical_puzzle_signature(puz)
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                puzzles.append(puz)
                solutions.append(sol)
                clue_counts.append(cc)
                depths.append(dp)
            if len(puzzles) >= target_count:
                break

    return {
        "puzzles": torch.tensor(puzzles, dtype=torch.uint8),
        "solutions": torch.tensor(solutions, dtype=torch.uint8),
        "clue_counts": torch.tensor(clue_counts, dtype=torch.uint8),
        "depths": torch.tensor(depths, dtype=torch.int16),
    }


def generate_or_load_sudoku_dataset(
    cache_path: str | Path,
    *,
    n_train: int = 8000,
    n_id: int = 1000,
    n_hard: int = 1000,
    n_extreme: int = 500,
    seed: int = 3000,
    num_workers: int = 0,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    """Generate (or load cached) strictly disjoint 9x9 Sudoku splits."""
    cache_path = Path(cache_path)
    if cache_path.exists() and not force_rebuild:
        data = torch.load(cache_path, map_location="cpu", weights_only=False)
        meta = data.get("meta", {})
        if (
            meta.get("n_train") == n_train
            and meta.get("n_id") == n_id
            and meta.get("n_hard") == n_hard
            and meta.get("n_extreme") == n_extreme
        ):
            return data

    t0 = time.perf_counter()
    seen_sigs: Set[bytes] = set()

    # Build test splits FIRST so they are guaranteed disjoint from train
    test_extreme = _generate_pool_parallel(
        "extreme", n_extreme, seed + 400000, seen_sigs, num_workers=num_workers
    )
    test_hard = _generate_pool_parallel(
        "hard", n_hard, seed + 300000, seen_sigs, num_workers=num_workers
    )
    test_id = _generate_pool_parallel(
        "easy_med",
        n_id,
        seed + 200000,
        seen_sigs,
        min_clues=32,
        max_clues=38,
        min_depth=7,
        max_depth=12,
        num_workers=num_workers,
    )
    train = _generate_pool_parallel(
        "easy_med",
        n_train,
        seed + 100000,
        seen_sigs,
        min_clues=32,
        max_clues=44,
        min_depth=1,
        max_depth=12,
        num_workers=num_workers,
    )

    elapsed = time.perf_counter() - t0
    dataset = {
        "train": train,
        "test_id": test_id,
        "ood_hard": test_hard,
        "ood_extreme": test_extreme,
        "meta": {
            "n_train": n_train,
            "n_id": n_id,
            "n_hard": n_hard,
            "n_extreme": n_extreme,
            "seed": seed,
            "gen_time_sec": round(elapsed, 3),
        },
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, cache_path)
    return dataset


# ---------------------------------------------------------------------------
# Online Exact 9x9 Sudoku Symmetry Augmentation (Train ONLY)
# ---------------------------------------------------------------------------

def augment_sudoku_batch_np(
    puzzles: np.ndarray,
    solutions: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply exact random 9x9 Sudoku group symmetries independently per board in batch.

    Group order: 9! (digits) * 6^2 (band/stack) * 6^6 (rows/cols in band) * 2 (transpose) ~ 1.2e12.
    Input shapes: [B, 81] uint8/int64 with digits 0..9 (puzzles) and 1..9 (solutions).
    """
    bsz = puzzles.shape[0]
    puz_out = np.empty_like(puzzles)
    sol_out = np.empty_like(solutions)

    for i in range(bsz):
        # 1. Digit permutation (keep 0 -> 0 fixed)
        dmap = np.empty(10, dtype=puzzles.dtype)
        dmap[0] = 0
        dmap[1:] = rng.permutation(9) + 1

        # 2. Row band & within-band permutation
        rbands = rng.permutation(3)
        rperm = np.concatenate([b * 3 + rng.permutation(3) for b in rbands])

        # 3. Col stack & within-stack permutation
        cstacks = rng.permutation(3)
        cperm = np.concatenate([s * 3 + rng.permutation(3) for s in cstacks])

        p2d = dmap[puzzles[i].reshape(9, 9)][rperm][:, cperm]
        s2d = dmap[solutions[i].reshape(9, 9)][rperm][:, cperm]

        # 4. Random transpose
        if rng.random() < 0.5:
            p2d = p2d.T
            s2d = s2d.T

        puz_out[i] = p2d.reshape(81)
        sol_out[i] = s2d.reshape(81)

    return puz_out, sol_out


def pack_sudoku_batch(puzzles: np.ndarray, solutions: np.ndarray) -> Dict[str, torch.Tensor]:
    """Pack numpy [B, 81] puzzles (0..9) & solutions (1..9) into training/eval batch tensors."""
    bsz = puzzles.shape[0]
    tok = puzzles.astype(np.int64, copy=False)
    sol = solutions.astype(np.int64, copy=False)

    # Structured grid geometry features: [digit (0..9), row (0..8), col (0..8), box (0..8)]
    structured = np.empty((bsz, SEQ_LEN, 4), dtype=np.int64)
    structured[:, :, 0] = tok
    structured[:, :, 1] = GRID_ROWS_NP[None, :]
    structured[:, :, 2] = GRID_COLS_NP[None, :]
    structured[:, :, 3] = GRID_BOXES_NP[None, :]

    pos_ids = np.broadcast_to(GRID_POS_NP[None, :], (bsz, SEQ_LEN)).copy()

    return {
        "tokens": torch.from_numpy(tok.copy()),
        "structured_tokens": torch.from_numpy(structured),
        "pos_ids": torch.from_numpy(pos_ids),
        "targets": torch.from_numpy((sol - 1).copy()),  # 0..8 representing digits 1..9
        "solution_digits": torch.from_numpy(sol.copy()),  # 1..9
        "blank_mask": torch.from_numpy((tok == 0).copy()),
    }


def sudoku_train_iterator(
    train_split: Dict[str, torch.Tensor],
    batch_size: int = 256,
    seed: int = 3000,
    *,
    augment: bool = True,
) -> Iterator[Dict[str, torch.Tensor]]:
    """Infinite shuffled iterator over Sudoku train pool with online symmetry augmentation."""
    puz_all = train_split["puzzles"].numpy()
    sol_all = train_split["solutions"].numpy()
    n_total = puz_all.shape[0]
    rng = np.random.default_rng(seed)

    while True:
        idx = rng.integers(0, n_total, size=batch_size)
        puz = puz_all[idx]
        sol = sol_all[idx]
        if augment:
            puz, sol = augment_sudoku_batch_np(puz, sol, rng)
        yield pack_sudoku_batch(puz, sol)


# ---------------------------------------------------------------------------
# Exact Constraint Validity Checker & Evaluation Harness
# ---------------------------------------------------------------------------

def check_sudoku_valid_batch(pred_digits: np.ndarray, puzzles: np.ndarray) -> np.ndarray:
    """Vectorized exact 9x9 Sudoku constraint checker.

    Checks:
      1. All digits in 1..9
      2. 100% clue preservation on given cells (puzzles > 0)
      3. All 9 rows, 9 cols, and 9 boxes contain every digit 1..9 exactly once.
    Returns:
        Boolean array [B] where True = 100% valid board preserving all clues.
    """
    bsz = pred_digits.shape[0]
    in_range = np.all((pred_digits >= 1) & (pred_digits <= 9), axis=1)
    clue_ok = np.all((puzzles == 0) | (pred_digits == puzzles), axis=1)

    valid = in_range & clue_ok
    if not np.any(valid):
        return valid

    # Bitmask check on grids for candidates passing basic checks
    idx = np.nonzero(valid)[0]
    g = pred_digits[idx].reshape(-1, 9, 9)
    bits = 1 << (g - 1)  # [M, 9, 9]

    row_ok = np.all(np.bitwise_or.reduce(bits, axis=2) == ALL_MASK, axis=1)
    col_ok = np.all(np.bitwise_or.reduce(bits, axis=1) == ALL_MASK, axis=1)
    boxes = bits.reshape(-1, 3, 3, 3, 3).transpose(0, 1, 3, 2, 4).reshape(-1, 9, 9)
    box_ok = np.all(np.bitwise_or.reduce(boxes, axis=2) == ALL_MASK, axis=1)

    valid[idx] = row_ok & col_ok & box_ok
    return valid


def _model_input_for_sudoku(model: nn.Module, batch: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    if getattr(model, "supports_structured_tokens", False):
        return batch["structured_tokens"].to(device)
    return batch["tokens"].to(device)


@torch.no_grad()
def evaluate_sudoku_split(
    model: nn.Module,
    split: Dict[str, torch.Tensor],
    num_loops: int,
    device: torch.device,
    *,
    batch_size: int = 256,
) -> Dict[str, float]:
    """Evaluate BoardEM, Constraint Validity Rate, Blank-Cell Acc, and Clue Preservation."""
    model.eval()
    puz_all = split["puzzles"].numpy()
    sol_all = split["solutions"].numpy()
    n_total = puz_all.shape[0]

    board_em_cnt = 0.0
    valid_cnt = 0.0
    blank_correct = 0.0
    blank_total = 0.0
    clue_correct = 0.0
    clue_total = 0.0

    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        batch = pack_sudoku_batch(puz_all[start:end], sol_all[start:end])
        inp = _model_input_for_sudoku(model, batch, device)
        pos = batch["pos_ids"].to(device)

        out = model(
            inp,
            num_loops=num_loops,
            pos_ids=pos,
            causal=False,
            return_all_logits=False,
            return_trajectory=False,
        )
        # out.logits: [B, 81, 9] (or >=9); argmax + 1 gives digits 1..9
        logits = out.logits
        if logits.shape[-1] == 10:
            # If model used 10 classes (0..9), mask out blank class 0
            pred_digits = (logits[..., 1:10].argmax(dim=-1) + 1).cpu().numpy()
        else:
            pred_digits = (logits[..., :OUT_CLASSES].argmax(dim=-1) + 1).cpu().numpy()

        puz_np = puz_all[start:end].astype(np.int64)
        sol_np = sol_all[start:end].astype(np.int64)

        matches = (pred_digits == sol_np)
        board_em_cnt += float(np.all(matches, axis=1).sum())
        valid_cnt += float(check_sudoku_valid_batch(pred_digits, puz_np).sum())

        blank_m = (puz_np == 0)
        clue_m = ~blank_m
        blank_correct += float((matches & blank_m).sum())
        blank_total += float(blank_m.sum())
        clue_correct += float((matches & clue_m).sum())
        clue_total += float(clue_m.sum())

    return {
        "num_loops": int(num_loops),
        "board_em": board_em_cnt / max(n_total, 1),
        "valid_rate": valid_cnt / max(n_total, 1),
        "blank_acc": blank_correct / max(blank_total, 1.0),
        "clue_pres_acc": clue_correct / max(clue_total, 1.0),
    }


def evaluate_sudoku_val(
    model: nn.Module,
    dataset: Dict[str, Any],
    device: torch.device,
    *,
    num_loops: int = 16,
    batch_size: int = 256,
) -> Dict[str, float]:
    """Fast ID validation (Test-ID at T=16) during training."""
    r_id = evaluate_sudoku_split(model, dataset["test_id"], num_loops, device, batch_size=batch_size)
    return {
        "val_primary": r_id["board_em"],
        "ID_board_em": r_id["board_em"],
        "ID_valid_rate": r_id["valid_rate"],
        "ID_blank_acc": r_id["blank_acc"],
    }


def evaluate_sudoku_full(
    model: nn.Module,
    dataset: Dict[str, Any],
    device: torch.device,
    *,
    eval_loops: Sequence[int] = EVAL_LOOPS,
    batch_size: int = 256,
    is_fixed_depth: bool = False,
) -> Dict[str, Any]:
    """Full Task B2a evaluation across Test-ID, OOD-Hard, OOD-Extreme and T in {8,16,32,48,64}."""
    loops_to_run = (eval_loops[0],) if is_fixed_depth else tuple(eval_loops)
    grid: Dict[str, Dict[str, float]] = {}

    for split_name in ("test_id", "ood_hard", "ood_extreme"):
        for t_loops in loops_to_run:
            res = evaluate_sudoku_split(
                model, dataset[split_name], t_loops, device, batch_size=batch_size
            )
            grid[f"{split_name}_T{t_loops}"] = res

    summary: Dict[str, Any] = {"grid": grid}
    if not is_fixed_depth and 16 in loops_to_run and 64 in loops_to_run:
        summary["delta_loop_hard_64_16"] = (
            grid["ood_hard_T64"]["board_em"] - grid["ood_hard_T16"]["board_em"]
        )
        summary["delta_loop_extreme_64_16"] = (
            grid["ood_extreme_T64"]["board_em"] - grid["ood_extreme_T16"]["board_em"]
        )
        summary["id_retention_64_16"] = grid["test_id_T64"]["board_em"] / max(
            grid["test_id_T16"]["board_em"], 1e-12
        )
    return summary
