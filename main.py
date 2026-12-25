"""Set Cover Blitz: exact minimum set cover, least CPU wins.

Reads one batch from /input/<id>.in (or MAKEFUN_INPUT_DIR) and writes the
answers to /output/<id>.out (or MAKEFUN_OUTPUT_DIR). Falls back to stdin /
stdout when no input directory is present (local runs only; the graders
always mount an input directory).

Method: exact solver, bitmask sets.
  - drop empty sets, dedupe, drop dominated sets (A subset of B -> drop A)
  - -1 iff some element is in no set
  - greedy cover for an upper bound
  - lower bound: ceil(remaining / largest set) and sum-of-largest-sets
  - iterative deepening DFS from the lower bound upward, branching on the
    uncovered element with the fewest covering sets, candidates ordered by
    new coverage, with a transposition table of proven failures
Python 3.13, standard library only, deterministic.
"""

import os
import sys

sys.setrecursionlimit(10000)


def solve_one(U, masks):
    full = (1 << U) - 1

    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1

    # Preprocess: drop empty sets, dedupe, drop dominated sets.
    uniq = sorted({m for m in masks if m}, key=lambda m: -m.bit_count())
    kept = []
    for m in uniq:
        dominated = False
        for k in kept:
            if m | k == k:
                dominated = True
                break
        if not dominated:
            kept.append(m)
    masks = kept
    if len(masks) == 1:
        return 1

    # Element -> list of set masks containing it.
    elem_sets = [[] for _ in range(U)]
    for m in masks:
        mm = m
        while mm:
            lsb = mm & -mm
            elem_sets[lsb.bit_length() - 1].append(m)
            mm ^= lsb

    # Greedy upper bound on the full universe.
    rem = full
    ub = 0
    while rem:
        best = 0
        best_cov = 0
        for m in masks:
            c = (m & rem).bit_count()
            if c > best_cov:
                best_cov = c
                best = m
        rem &= ~best
        ub += 1

    # Lower bounds on the full universe.
    maxsize = 0
    sizes = []
    for m in masks:
        c = m.bit_count()
        if c:
            sizes.append(c)
            if c > maxsize:
                maxsize = c
    sizes.sort(reverse=True)
    lb = (U + maxsize - 1) // maxsize
    total = 0
    for i, c in enumerate(sizes):
        total += c
        if total >= U:
            if i + 1 > lb:
                lb = i + 1
            break

    if lb >= ub:
        return ub

    # Iterative deepening DFS. Memo: rem -> greatest depth proven unsolvable.
    failed = {}
    maxsize_local = maxsize

    def dfs(rem, depth):
        if rem == 0:
            return True
        if depth == 0:
            return False
        if rem.bit_count() > depth * maxsize_local:
            return False
        fd = failed.get(rem)
        if fd is not None and fd >= depth:
            return False
        # Branch on the uncovered element with the fewest covering sets.
        best_cands = None
        m = rem
        while m:
            lsb = m & -m
            cands = elem_sets[lsb.bit_length() - 1]
            if best_cands is None or len(cands) < len(best_cands):
                best_cands = cands
                if len(cands) <= 1:
                    break
            m ^= lsb
        scored = sorted(
            (((s & rem).bit_count(), s) for s in best_cands), reverse=True
        )
        for _, s in scored:
            if dfs(rem & ~s, depth - 1):
                return True
        prev = failed.get(rem)
        if prev is None or depth > prev:
            failed[rem] = depth
        return False

    for k in range(lb, ub):
        if dfs(full, k):
            return k
    return ub


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR")
    data = None
    out_path = None

    if in_dir:
        path = in_dir
        if os.path.isdir(path):
            names = sorted(
                n for n in os.listdir(path) if n.endswith(".in")
            )
            if names:
                path = os.path.join(path, names[0])
        if os.path.isfile(path):
            with open(path, "rb") as f:
                data = f.read()
            stem = os.path.splitext(os.path.basename(path))[0]
            base_out = out_dir or "/output"
            out_path = os.path.join(base_out, stem + ".out")
    if data is None and not in_dir:
        # No input directory at all: plain stdin/stdout (local runs).
        data = sys.stdin.buffer.read()
    if data is None:
        # Input dir given but unreadable: fall back to stdin.
        data = sys.stdin.buffer.read()

    nums = iter(map(int, data.split()))
    t = next(nums, 0)
    answers = []
    for _ in range(t):
        try:
            U = next(nums)
            M = next(nums)
        except StopIteration:
            break
        masks = []
        for _ in range(M):
            try:
                k = next(nums)
            except StopIteration:
                k = 0
            mask = 0
            for _ in range(k):
                try:
                    e = next(nums)
                except StopIteration:
                    break
                mask |= 1 << e
            masks.append(mask)
        answers.append(str(solve_one(U, masks)))

    out = "\n".join(answers)
    if answers:
        out += "\n"
    if out_path is not None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(out)
    else:
        sys.stdout.write(out)


if __name__ == "__main__":
    main()
