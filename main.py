"""Set Cover Blitz: exact minimum set cover, least CPU wins.

Reads one batch from /input/<id>.in (or MAKEFUN_INPUT_DIR) and writes the
answers to /output/<id>.out (or MAKEFUN_OUTPUT_DIR). Falls back to stdin /
stdout when no input directory is present (local runs only; the graders
always mount an input directory).

Method: exact solver, bitmask sets.
  - drop empty sets, dedupe, drop dominated sets (A subset of B -> drop A)
  - -1 iff some element is in no set
  - forced propagation: an element in exactly one set forces that set
  - greedy cover for an upper bound
  - lower bounds: ceil(remaining / largest set), sum-of-largest-sets, a
    packing bound (elements pairwise sharing no set each need their own),
    and a primal-dual fractional-packing bound
  - iterative deepening DFS from the lower bound upward, branching on the
    uncovered element with the fewest covering sets, candidates ordered by
    new coverage with dominated candidates skipped, a direct cover test at
    depth 1, and a transposition table of proven failures
Python 3.13, standard library only, deterministic.
"""

import math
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

    # Forced propagation: an element covered by exactly one set forces it.
    forced = 0
    rem = full
    cur = masks
    while True:
        cover_count = [0] * U
        cover_set = [0] * U
        for m in cur:
            mm = m & rem
            while mm:
                lsb = mm & -mm
                e = lsb.bit_length() - 1
                cover_count[e] += 1
                cover_set[e] = m
                mm ^= lsb
        forced_sets = set()
        m = rem
        while m:
            lsb = m & -m
            e = lsb.bit_length() - 1
            if cover_count[e] == 1:
                forced_sets.add(cover_set[e])
            m ^= lsb
        if not forced_sets:
            break
        forced += len(forced_sets)
        for s in forced_sets:
            rem &= ~s
        cur = [m for m in cur if m & rem]
        if rem == 0:
            return forced
        # Re-drop sets dominated within what is left to cover.
        order = sorted(cur, key=lambda m: -(m & rem).bit_count())
        kept2 = []
        for m in order:
            mr = m & rem
            dominated = False
            for k in kept2:
                if mr | (k & rem) == (k & rem):
                    dominated = True
                    break
            if not dominated:
                kept2.append(m)
        cur = kept2
    masks = cur

    # Element -> list of set masks containing it (within rem).
    elem_sets = [[] for _ in range(U)]
    for m in masks:
        mm = m & rem
        while mm:
            lsb = mm & -mm
            elem_sets[lsb.bit_length() - 1].append(m)
            mm ^= lsb

    # Greedy upper bound on what is left.
    r = rem
    ub = 0
    while r:
        best = 0
        best_cov = 0
        for m in masks:
            c = (m & r).bit_count()
            if c > best_cov:
                best_cov = c
                best = m
        r &= ~best
        ub += 1

    # Lower bounds on what is left.
    sizes = []
    for m in masks:
        c = (m & rem).bit_count()
        if c:
            sizes.append(c)
    sizes.sort(reverse=True)
    maxsize = sizes[0]
    rem_n = rem.bit_count()
    lb = (rem_n + maxsize - 1) // maxsize
    total = 0
    for i, c in enumerate(sizes):
        total += c
        if total >= rem_n:
            if i + 1 > lb:
                lb = i + 1
            break

    # Packing bound: elements pairwise sharing no set each need their own.
    compat = {}
    m = rem
    while m:
        lsb = m & -m
        e = lsb.bit_length() - 1
        c = 0
        for s in elem_sets[e]:
            c |= s
        compat[e] = c & rem
        m ^= lsb
    for key in (0, 1):
        rest = rem
        packing = 0
        while rest:
            best_e = -1
            best_n = None
            mm = rest
            while mm:
                lsb = mm & -mm
                e = lsb.bit_length() - 1
                if key == 0:
                    n = (compat[e] & rest).bit_count()
                else:
                    n = len(elem_sets[e])
                if best_n is None or n < best_n:
                    best_n = n
                    best_e = e
                    if n <= 1:
                        break
                mm ^= lsb
            packing += 1
            rest &= ~compat[best_e]
        if packing > lb:
            lb = packing

    # Primal-dual lower bound (fractional packing): raise the dual weights
    # of uncovered elements uniformly until a set goes tight; the dual sum
    # stays feasible (no set's weights sum past 1), so its ceiling is a
    # valid lower bound. Cheap; take the max with the other bounds.
    slists = []
    for m in masks:
        mm = m & rem
        lst = []
        while mm:
            lsb = mm & -mm
            lst.append(lsb.bit_length() - 1)
            mm ^= lsb
        if lst:
            slists.append(lst)
    y = [0.0] * U
    uncovered = [False] * U
    m = rem
    while m:
        lsb = m & -m
        uncovered[lsb.bit_length() - 1] = True
        m ^= lsb
    n_unc = rem_n
    for _ in range(64):
        if n_unc == 0:
            break
        best_delta = None
        for lst in slists:
            ssum = 0.0
            n = 0
            for e in lst:
                ssum += y[e]
                if uncovered[e]:
                    n += 1
            if n:
                d = (1.0 - ssum) / n
                if d < 0.0:
                    d = 0.0
                if best_delta is None or d < best_delta:
                    best_delta = d
        if best_delta is None:
            break
        if best_delta > 0.0:
            for e in range(U):
                if uncovered[e]:
                    y[e] += best_delta
        best_lst = None
        best_cov = 0
        for lst in slists:
            cov = 0
            ssum = 0.0
            for e in lst:
                ssum += y[e]
                if uncovered[e]:
                    cov += 1
            if cov > best_cov and ssum >= 1.0 - 1e-9:
                best_cov = cov
                best_lst = lst
        if best_lst is None:
            break
        for e in best_lst:
            if uncovered[e]:
                uncovered[e] = False
                n_unc -= 1
    pd_lb = math.ceil(sum(y) - 1e-6)
    if pd_lb > lb:
        lb = pd_lb

    if lb >= ub:
        return forced + ub

    # Elements in order of fewest covering sets: the branch element is the
    # first of this order still uncovered (covering counts are static).
    elem_order = sorted(
        (e for e in range(U) if (rem >> e) & 1),
        key=lambda e: len(elem_sets[e]),
    )
    elem_bit = [1 << e for e in range(U)]

    # Iterative deepening DFS. Memo: rem -> greatest depth proven unsolvable.
    failed = {}
    maxsize_local = maxsize

    # Default-arg binding: closure lookups become fast locals.
    def dfs(rem, depth, _get=failed.get, _eo=elem_order, _eb=elem_bit,
            _es=elem_sets, _max=maxsize_local):
        if rem == 0:
            return True
        if depth == 0:
            return False
        rem_n = rem.bit_count()
        if rem_n > depth * _max:
            return False
        fd = _get(rem)
        if fd is not None and fd >= depth:
            return False
        # Branch on the uncovered element with the fewest covering sets.
        cands = None
        for e in _eo:
            if rem & _eb[e]:
                cands = _es[e]
                break
        if depth == 1:
            # One set left: it must cover everything still uncovered, so
            # only a set holding the branch element can do it; test each
            # candidate directly instead of recursing.
            for s in cands:
                if (s & rem) == rem:
                    return True
            if fd is None or depth > fd:
                failed[rem] = depth
            return False
        if len(cands) == 1:
            if dfs(rem & ~cands[0], depth - 1):
                return True
        else:
            # Coverage-desc order; each candidate's new-coverage mask is
            # computed once and reused by the dominance check below.
            scored = sorted(
                [((m := s & rem).bit_count(), m, s) for s in cands],
                reverse=True,
            )
            # A candidate whose new coverage is contained in another
            # candidate's can be skipped: both contain the branch element,
            # and swapping in the larger one never breaks a cover of the
            # same size. Scored is coverage-desc, so a dominated candidate
            # is only dominated by an earlier one.
            tried = []
            for _, cov_mask, s in scored:
                dom = False
                for k in tried:
                    if cov_mask | k == k:
                        dom = True
                        break
                if dom:
                    continue
                tried.append(cov_mask)
                if dfs(rem & ~s, depth - 1):
                    return True
        # fd is still current: no descendant touches failed[rem].
        if fd is None or depth > fd:
            failed[rem] = depth
        return False

    for k in range(lb, ub):
        if dfs(rem, k):
            return forced + k
    return forced + ub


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
