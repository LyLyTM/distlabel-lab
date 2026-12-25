"""Exact small-scale distance labeling with a fixed decoder.

Model.  A *labeling scheme* for a family of graphs uses one fixed decoder
``D`` on unordered pairs of labels (symbols) from an alphabet of size
``M``.  For every graph ``G`` in the family each vertex ``v`` receives a
label ``f_G(v)`` in ``[M]`` such that ``D(f_G(u), f_G(v))`` equals the
graph distance ``dist_G(u, v)`` for every pair ``u, v`` -- including
``u = v``, which forces ``D(s, s) = 0`` and hence forces ``f_G`` to be
injective.  The label length in bits is ``ceil(log2 M)``.

The fixed decoder is the whole point: for a single graph, or if the
decoder may depend on the graph, ``M = n`` always works (give every
vertex its own symbol and hard-code the distance matrix into ``D``).
With one decoder shared by the whole family, ``M`` must grow beyond
``n``; the paper that inspired this lab proves ``M = 2^{O~(n^{1/3})}``
suffices for planar graphs and that this is near-optimal.  Here we
compute the exact minimum ``M`` for small families by backtracking
search with symmetry breaking and embeddability lookahead, and we
compute exact minima for the min-plus (separator path) ingredient:
1-Lipschitz distance sequences along a path, decoded by
``min_i a_i + b_i``.

Everything is exact integer arithmetic, standard library only.
"""

import heapq
import itertools
import math
import random
from collections import Counter, defaultdict

INF = 10 ** 9


# ---------------------------------------------------------------- graphs

def all_pairs_dist(n, edges):
    """All-pairs shortest paths (Floyd-Warshall) for an unweighted graph."""
    d = [[0 if i == j else INF for j in range(n)] for i in range(n)]
    for i, j in edges:
        d[i][j] = d[j][i] = 1
    for k in range(n):
        dk = d[k]
        for i in range(n):
            dik = d[i][k]
            if dik == INF:
                continue
            di = d[i]
            for j in range(n):
                nd = dik + dk[j]
                if nd < di[j]:
                    di[j] = nd
    return d


def graph_family(graphs):
    """Turn a list of ``(n, edges)`` graphs into a labeling instance.

    Returns ``(groups, pairs)``: ``groups[g]`` is the list of item ids
    (vertices of graph ``g``) and ``pairs[(i, j)]`` (``i < j``, same
    group) is the required decoder value, i.e. the graph distance.
    """
    groups = []
    pairs = {}
    base = 0
    for n, edges in graphs:
        groups.append(list(range(base, base + n)))
        d = all_pairs_dist(n, edges)
        for i in range(n):
            for j in range(i + 1, n):
                if d[i][j] >= INF:
                    raise ValueError("graph is not connected")
                pairs[(base + i, base + j)] = d[i][j]
        base += n
    return groups, pairs


def path_graph(n):
    return n, [(i, i + 1) for i in range(n - 1)]


def star_graph(n):
    return n, [(0, i) for i in range(1, n)]


def cycle_graph(n):
    return n, [(i, (i + 1) % n) for i in range(n)]


def wheel_graph(n):
    """Wheel on n vertices: hub 0 plus rim cycle 1..n-1."""
    edges = [(0, i) for i in range(1, n)]
    edges += [(i, i + 1) for i in range(1, n - 1)] + [(n - 1, 1)]
    return n, edges


def grid_graph(rows, cols):
    def vid(r, c):
        return r * cols + c

    edges = []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                edges.append((vid(r, c), vid(r, c + 1)))
            if r + 1 < rows:
                edges.append((vid(r, c), vid(r + 1, c)))
    return rows * cols, edges


def triangulated_grid(rows, cols):
    """Grid plus one diagonal per cell (a planar triangulation patch)."""
    n, edges = grid_graph(rows, cols)
    for r in range(rows - 1):
        for c in range(cols - 1):
            edges.append((r * cols + c, (r + 1) * cols + c + 1))
    return n, edges


def complete_graph(n):
    return n, [(i, j) for i in range(n) for j in range(i + 1, n)]


def complete_bipartite(a, b):
    return a + b, [(i, a + j) for i in range(a) for j in range(b)]


def _tree_canon(n, edges):
    """AHU canonical form of an unrooted tree."""
    adj = [[] for _ in range(n)]
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    deg = [len(adj[i]) for i in range(n)]
    removed = [False] * n
    leaves = [i for i in range(n) if deg[i] <= 1]
    remaining = n
    while remaining > 2:
        new = []
        for u in leaves:
            if removed[u]:
                continue
            removed[u] = True
            remaining -= 1
            for w in adj[u]:
                if not removed[w]:
                    deg[w] -= 1
                    if deg[w] == 1:
                        new.append(w)
        leaves = new
    centers = [i for i in range(n) if not removed[i]]

    def enc(u, parent):
        return "(" + "".join(sorted(enc(w, u) for w in adj[u] if w != parent)) + ")"

    if len(centers) == 1:
        return enc(centers[0], -1)
    a, b = centers
    return "".join(sorted([enc(a, b), enc(b, a)]))


def noniso_trees(n):
    """All non-isomorphic trees on n vertices, via Pruefer sequences."""
    if n == 1:
        return [(1, [])]
    seen = {}
    for seq in itertools.product(range(n), repeat=n - 2):
        deg = [1] * n
        for s in seq:
            deg[s] += 1
        leaves = [i for i in range(n) if deg[i] == 1]
        heapq.heapify(leaves)
        d2 = deg[:]
        edges = []
        for s in seq:
            leaf = heapq.heappop(leaves)
            edges.append((min(leaf, s), max(leaf, s)))
            d2[leaf] -= 1
            d2[s] -= 1
            if d2[s] == 1:
                heapq.heappush(leaves, s)
        l1 = heapq.heappop(leaves)
        l2 = heapq.heappop(leaves)
        edges.append((min(l1, l2), max(l1, l2)))
        canon = _tree_canon(n, edges)
        if canon not in seen:
            seen[canon] = (n, sorted(edges))
    return list(seen.values())


def noniso_connected(n):
    """All non-isomorphic connected graphs on n vertices (n <= 6)."""
    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    seen = {}
    for mask in range(1 << len(all_pairs)):
        edges = [all_pairs[k] for k in range(len(all_pairs)) if mask >> k & 1]
        d = all_pairs_dist(n, edges)
        if any(d[i][j] >= INF for i in range(n) for j in range(n)):
            continue
        es = set(edges)
        canon = min(
            tuple(sorted(tuple(sorted((p[i], p[j]))) for i, j in es))
            for p in itertools.permutations(range(n))
        )
        if canon not in seen:
            seen[canon] = (n, sorted(es))
    return list(seen.values())


def diameter(graph):
    n, edges = graph
    d = all_pairs_dist(n, edges)
    return max(max(row) for row in d)


# ------------------------------------------------------- exact CSP solver

def solve_labeling(groups, pairs, M, self_zero=True, injective=True,
                   fix_first=True, node_cap=10_000_000):
    """Decide whether an alphabet of size ``M`` labels the instance.

    ``groups``/``pairs`` as in :func:`graph_family` (pairs only inside a
    group).  With ``self_zero`` the decoder must satisfy ``D(s, s) = 0``
    (the standard model: the decoder also answers ``u = v`` queries).
    Without it, the decoder is only promised distinct vertices, so
    ``D(s, s)`` is a free value and labels may collide at one fixed
    distance.  ``injective`` forbids label collisions inside a group
    outright (implied by ``self_zero`` for graph families, but not for
    the min-plus sequence family, where collisions at value 0 are
    allowed).  ``fix_first`` pins the first group to symbols
    ``0..len-1`` (valid by permuting the alphabet when the first group
    is injective).

    Returns ``(status, nodes, assignment, D)`` where ``status`` is
    ``True``/``False``/``"timeout"``; on success ``assignment`` maps
    item -> symbol and ``D`` is the ``M x M`` decoder matrix with
    ``-1`` for never-queried pairs.
    """
    n_items = sum(len(g) for g in groups)
    adj = [[] for _ in range(n_items)]
    for (i, j), v in pairs.items():
        adj[i].append((j, v))
        adj[j].append((i, v))
    assign = [-1] * n_items
    D = [[-1] * M for _ in range(M)]
    if self_zero:
        for s in range(M):
            D[s][s] = 0
    nodes = [0]
    used = 0
    used_count = [0] * M
    if fix_first and groups:
        for k, i in enumerate(groups[0]):
            assign[i] = k
            used_count[k] += 1
        used = len(groups[0])
        for i in groups[0]:
            for j, v in adj[i]:
                if assign[j] >= 0 and j > i:
                    D[assign[i]][assign[j]] = v
                    D[assign[j]][assign[i]] = v

    def candidates(i, used):
        """Symbols item i may take, up to decoder-row symmetry."""
        res = []
        seen_sig = set()
        group_syms = None
        if injective:
            group_syms = {assign[j] for j, _ in adj[i] if assign[j] >= 0}
        for s in range(min(used + 1, M)):
            if group_syms is not None and s in group_syms:
                continue
            # Symmetry breaking: fresh symbols are interchangeable.
            # Used symbols are never merged: identical decoder rows do
            # not make two already-assigned symbols equivalent.
            if used_count[s] == 0:
                if 'fresh' in seen_sig:
                    continue
                seen_sig.add('fresh')
            ok = True
            new = []
            pending = {}
            match = 0
            Ds = D[s]
            for j, v in adj[i]:
                aj = assign[j]
                if aj >= 0:
                    cur = Ds[aj]
                    if cur >= 0:
                        if cur != v:
                            ok = False
                            break
                        match += 1
                    elif aj in pending:
                        if pending[aj] != v:
                            ok = False
                            break
                    else:
                        pending[aj] = v
                        new.append((aj, v))
            if ok:
                res.append((-match, s, new))
        res.sort()
        return [(s, new) for _, s, new in res]

    def embeddable(g):
        """Can group g still be assigned consistently with current D?

        Undefined decoder entries are wildcards (they may be filled in
        later), so failure here proves the whole branch infeasible.
        """
        order = sorted(g, key=lambda i: -len(adj[i]))
        local = {}
        used_syms = set()

        def bt(pos):
            if pos == len(order):
                return True
            best = None
            best_opts = None
            for i in order:
                if i in local:
                    continue
                opts = []
                for s in range(M):
                    if injective and s in used_syms:
                        continue
                    ok = True
                    for j, v in adj[i]:
                        if j in local:
                            cur = D[s][local[j]]
                            if cur >= 0 and cur != v:
                                ok = False
                                break
                    if ok:
                        opts.append(s)
                if best_opts is None or len(opts) < len(best_opts):
                    best, best_opts = i, opts
                    if len(opts) <= 1:
                        break
            i = best
            for s in best_opts:
                local[i] = s
                used_syms.add(s)
                if bt(pos + 1):
                    return True
                del local[i]
                used_syms.discard(s)
            return False

        return bt(0)

    def bt(gi, used):
        nodes[0] += 1
        if nodes[0] > node_cap:
            raise TimeoutError
        if gi == len(groups):
            return True
        g = groups[gi]
        remaining = [i for i in g if assign[i] < 0]
        if not remaining:
            for gj in range(gi + 1, len(groups)):
                if not embeddable(groups[gj]):
                    return False
            return bt(gi + 1, used)
        best = None
        best_cands = None
        for i in remaining:
            cands = candidates(i, used)
            if best_cands is None or len(cands) < len(best_cands):
                best, best_cands = i, cands
                if len(cands) <= 1:
                    break
        i = best
        for s, new in best_cands:
            assign[i] = s
            used_count[s] += 1
            for aj, v in new:
                D[s][aj] = v
                D[aj][s] = v
            ok = all(candidates(j, max(used, s + 1))
                     for j in g if assign[j] < 0)
            if ok and bt(gi, max(used, s + 1)):
                return True
            for aj, v in new:
                D[s][aj] = -1
                D[aj][s] = -1
            assign[i] = -1
            used_count[s] -= 1
        return False

    try:
        ok = bt(0, used)
    except TimeoutError:
        return "timeout", nodes[0], None, None
    if not ok:
        return False, nodes[0], None, None
    return True, nodes[0], list(assign), [row[:] for row in D]


def min_alphabet(groups, pairs, lo=1, hi=64, **kwargs):
    """Smallest feasible alphabet size in ``[lo, hi]``.

    Returns ``(M, result)``; ``M`` is ``None`` if some size timed out
    (then ``result`` is ``(M_timed_out, timeout_result)`` and every
    smaller size is proven infeasible) or no size up to ``hi`` works.
    """
    for M in range(lo, hi + 1):
        result = solve_labeling(groups, pairs, M, **kwargs)
        if result[0] is True:
            return M, result
        if result[0] == "timeout":
            return None, (M, result)
    return None, None


def verify_labeling(groups, pairs, assign, D, self_zero=True):
    """Check an assignment/decoder pair against every required pair."""
    for (i, j), v in pairs.items():
        if D[assign[i]][assign[j]] != v:
            return False
    if self_zero:
        for s in range(len(D)):
            if D[s][s] not in (0, -1):
                return False
    return True


def bits_for(M):
    """Label length in bits for an alphabet of size M."""
    return max(1, math.ceil(math.log2(M))) if M > 1 else 1


# ---------------------------------------------------------- lower bounds

def pair_color_bound(groups, pairs):
    """Counting lower bound on M from decoder pair colours.

    For each value ``v`` let ``P_v`` be the largest number of pairs at
    value ``v`` inside any single group.  The decoder needs at least
    ``P_v`` symbol pairs coloured ``v``, and symbol pairs are disjoint
    across values, so ``C(M, 2) >= sum_v P_v``.
    """
    per_group = []
    group_of = {}
    for gi, g in enumerate(groups):
        for i in g:
            group_of[i] = gi
        per_group.append(Counter())
    for (i, j), v in pairs.items():
        per_group[group_of[i]][v] += 1
    values = set()
    for c in per_group:
        values.update(c)
    need = sum(max(c[v] for c in per_group) for v in values)
    M = 1
    while M * (M - 1) // 2 < need:
        M += 1
    return M, need


def row_profile_bound(graphs):
    """Lower bound from vertex distance profiles (rows).

    A vertex whose distances to the other vertices of its graph form
    the multiset ``R`` needs a symbol whose decoder row contains ``R``
    as a sub-multiset.  In particular the number of symbols whose row
    contains at least ``k`` entries equal to ``v`` must cover, for each
    graph separately, the vertices with at least ``k`` neighbours at
    distance ``v``.  We return the strongest bound obtained from the
    single value ``v = 1`` (degree): symbols are classified by their
    number of decoder-1 entries, and each graph's degree multiset must
    be componentwise dominated after sorting.  The bound reported is
    the smallest M for which such a dominating row-count vector is not
    already ruled out by counting symbols with at least k ones, summed
    over k (i.e. total decoder-1 pairs).
    """
    # Total decoder-1 pairs needed: max edges in any graph (already in
    # pair_color_bound).  Here: vertices of degree >= k in one graph
    # need distinct symbols with >= k ones in their row; a symbol with
    # r ones contributes to all k <= r, and sum of r over symbols is
    # twice the number of decoder-1 pairs, itself at most C(M,2).
    # Hence sum over vertices of deg(v) = 2|E| <= 2 * (#1-pairs) and
    # #1-pairs <= C(M,2) - (pairs needed for other values).  This is
    # implied by pair_color_bound; kept as a documented sanity check.
    groups, pairs = graph_family(graphs)
    return pair_color_bound(groups, pairs)[0]


# ------------------------------------------------- annealing upper bounds

def conflict_count(pairs, assign):
    """Pairs whose value disagrees with the majority value of its
    symbol pair.  Zero iff the assignment is a valid labeling."""
    by = defaultdict(Counter)
    for (i, j), v in pairs.items():
        a, b = assign[i], assign[j]
        if a > b:
            a, b = b, a
        by[(a, b)][v] += 1
    return sum(sum(c.values()) - max(c.values()) for c in by.values())


def anneal_labeling(groups, pairs, M, seed=0, iters=60000):
    """Simulated annealing search for a labeling with alphabet ``M``.

    Assignments stay injective inside each group.  Returns
    ``(best_conflicts, best_assignment)``; 0 conflicts certifies that
    ``M`` suffices.  Conflict counts are maintained incrementally.
    """
    rng = random.Random(seed)
    n_items = sum(len(g) for g in groups)
    adj = [[] for _ in range(n_items)]
    for (i, j), v in pairs.items():
        adj[i].append((j, v))
        adj[j].append((i, v))
    assign = [-1] * n_items
    for g in groups:
        for i, s in zip(g, rng.sample(range(M), len(g))):
            assign[i] = s
    by = defaultdict(Counter)

    def key(a, b):
        return (a, b) if a <= b else (b, a)

    for (i, j), v in pairs.items():
        by[key(assign[i], assign[j])][v] += 1

    def cell_conflict(c):
        return sum(c.values()) - max(c.values()) if c else 0

    cur = sum(cell_conflict(c) for c in by.values())
    best = cur
    best_assign = list(assign)

    def move(i, s_new):
        """Change assign[i] to s_new; return delta of conflict count."""
        s_old = assign[i]
        if s_old == s_new:
            return 0
        delta = 0
        touched = set()
        for j, v in adj[i]:
            touched.add(key(s_old, assign[j]))
            touched.add(key(s_new, assign[j]))
        before = sum(cell_conflict(by[k]) for k in touched)
        for j, v in adj[i]:
            by[key(s_old, assign[j])][v] -= 1
            by[key(s_new, assign[j])][v] += 1
        after = sum(cell_conflict(by[k]) for k in touched)
        assign[i] = s_new
        return after - before

    for it in range(iters):
        if cur == 0:
            break
        temp = 2.0 * (1 - it / iters) + 0.01
        g = rng.choice(groups)
        i = rng.choice(g)
        used = {assign[j] for j in g}
        unused = [s for s in range(M) if s not in used]
        if unused and rng.random() < 0.7:
            s_old = assign[i]
            delta = move(i, rng.choice(unused))
            if delta <= 0 or rng.random() < math.exp(-delta / temp):
                cur += delta
            else:
                move(i, s_old)
        else:
            j = rng.choice(g)
            if i == j:
                continue
            si, sj = assign[i], assign[j]
            d1 = move(i, sj)
            d2 = move(j, si)
            delta = d1 + d2
            if delta <= 0 or rng.random() < math.exp(-delta / temp):
                cur += delta
            else:
                move(j, sj)
                move(i, si)
        if cur < best:
            best = cur
            best_assign = list(assign)
    return best, best_assign


# ------------------------------------------- min-plus / separator ingredient

def lipschitz_sequences(d):
    """All 1-Lipschitz sequences a:[d] -> N with min a = 0.

    These are exactly the possible distance sequences
    ``a_i = dist(u, p_i)`` from a vertex ``u`` to the vertices of a
    path ``p_0..p_{d-1}``, normalised by subtracting ``min a`` (the
    offset is stored separately in a real scheme; here we label the
    normalised shape).  Values are at most ``d - 1``.
    """
    seqs = []

    def rec(prefix):
        if len(prefix) == d:
            if min(prefix) == 0:
                seqs.append(tuple(prefix))
            return
        lo = 0 if not prefix else max(0, prefix[-1] - 1)
        hi = d - 1 if not prefix else min(d - 1, prefix[-1] + 1)
        for v in range(lo, hi + 1):
            rec(prefix + [v])

    rec([])
    return seqs


def minplus(a, b):
    """min_i a_i + b_i: distance via the separator path."""
    return min(x + y for x, y in zip(a, b))


def lipschitz_family(d):
    """Labeling instance for min-plus decoding of Lipschitz sequences.

    One group containing every sequence; the required decoder value
    for a pair of sequences is their min-plus.  Collisions are allowed
    exactly when the min-plus is 0 (decoder diagonal is 0).
    """
    seqs = lipschitz_sequences(d)
    pairs = {}
    for i in range(len(seqs)):
        for j in range(i + 1, len(seqs)):
            pairs[(i, j)] = minplus(seqs[i], seqs[j])
    return seqs, [list(range(len(seqs)))], pairs


def pm_sequences(d):
    """All normalised walks with steps +-1 (binary words), min = 0.

    These are the distance sequences to a path in a bipartite graph,
    where consecutive distances differ by exactly 1.  There are
    ``2^{d-1}`` of them.
    """
    seqs = []
    for diffs in itertools.product([-1, 1], repeat=d - 1):
        a = [0]
        for x in diffs:
            a.append(a[-1] + x)
        m = min(a)
        seqs.append(tuple(v - m for v in a))
    return sorted(set(seqs))


def sequence_family(seqs):
    """Min-plus labeling instance for a list of sequences."""
    pairs = {}
    for i in range(len(seqs)):
        for j in range(i + 1, len(seqs)):
            pairs[(i, j)] = minplus(seqs[i], seqs[j])
    return [list(range(len(seqs)))], pairs


def distinct_profiles(seqs):
    """Number of distinct min-plus profiles a -> (minplus(a, c))_c.

    If every profile is distinct, no two sequences can share a label
    (a shared label would force equal decoder answers against every
    third sequence), so the minimum alphabet equals ``len(seqs)``:
    zero compression.
    """
    return len({tuple(minplus(a, c) for c in seqs) for a in seqs})


def separator_sequences(n, edges, path):
    """Distance sequence from every vertex to the vertices of ``path``."""
    d = all_pairs_dist(n, edges)
    return [tuple(d[v][p] for p in path) for v in range(n)]


def random_planar_triangulation(n, seed=0):
    """Random maximal planar graph by stacking vertices into faces.

    Starts from a triangle; repeatedly picks a triangular face and
    inserts a new vertex joined to its three corners.  The result is
    a planar triangulation (3n - 6 edges).
    """
    rng = random.Random(seed)
    edges = {(0, 1), (1, 2), (0, 2)}
    faces = [(0, 1, 2)]
    v = 3
    while v < n:
        idx = rng.randrange(len(faces))
        a, b, c = faces.pop(idx)
        for x in (a, b, c):
            edges.add((min(x, v), max(x, v)))
        faces += [(a, b, v), (b, c, v), (a, c, v)]
        v += 1
    return n, sorted(edges)
