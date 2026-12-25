"""Benchmark tables for distlabel-lab.  Run: python3 -m benchmarks.bench"""

import time

from distlabel.core import (
    all_pairs_dist,
    anneal_labeling,
    bits_for,
    complete_bipartite,
    complete_graph,
    cycle_graph,
    diameter,
    distinct_profiles,
    graph_family,
    grid_graph,
    lipschitz_sequences,
    min_alphabet,
    minplus,
    noniso_connected,
    noniso_trees,
    pair_color_bound,
    path_graph,
    pm_sequences,
    random_planar_triangulation,
    separator_sequences,
    sequence_family,
    star_graph,
    triangulated_grid,
    verify_labeling,
    wheel_graph,
)


def exact(graphs, lo=None, **kw):
    graphs = sorted(graphs, key=lambda g: -diameter(g))
    groups, pairs = graph_family(graphs)
    M, res = min_alphabet(groups, pairs,
                          lo=lo or max(g[0] for g in graphs), **kw)
    if M is not None:
        assert verify_labeling(groups, pairs, res[2], res[3],
                               self_zero=kw.get("self_zero", True))
    return M, groups, pairs


def anneal_upper(graphs, M, seeds=3, iters=30000):
    groups, pairs = graph_family(graphs)
    return min(anneal_labeling(groups, pairs, M, seed=s, iters=iters)[0]
               for s in range(seeds))


def main():
    t0 = time.time()

    print("== 1. Trees: exact minimum alphabet M (bits = ceil log2 M) ==")
    for n in range(2, 7):
        M, groups, pairs = exact(noniso_trees(n))
        print(f"  n={n} trees={len(groups)} M={M} bits={bits_for(M)} "
              f"pair_bound={pair_color_bound(groups, pairs)[0]}")

    print("== 2. Connected graphs: exact n<=4, bounds n=5 ==")
    for n in range(2, 5):
        M, groups, pairs = exact(noniso_connected(n))
        print(f"  n={n} graphs={len(groups)} M={M} bits={bits_for(M)} "
              f"pair_bound={pair_color_bound(groups, pairs)[0]}")
    sub = [path_graph(5), star_graph(5), cycle_graph(5), complete_graph(5),
           wheel_graph(5), complete_bipartite(2, 3)]
    Msub, _, _ = exact(sub, lo=5)
    print(f"  n=5 subset of 6 graphs: M={Msub} (lower bound for all 21)")
    print(f"  n=5 all 21 graphs, annealing M=14: "
          f"best conflicts={anneal_upper(noniso_connected(5), 14)}")

    print("== 3. Distinct-vertex decoder variant (D(s,s) free) ==")
    kw = dict(self_zero=False, injective=False, fix_first=False)
    for n in range(3, 7):
        M, _, _ = exact(noniso_trees(n), lo=1, **kw)
        print(f"  trees n={n} M={M}")
    for n in range(3, 5):
        M, _, _ = exact(noniso_connected(n), lo=1, **kw)
        print(f"  connected n={n} M={M}")

    print("== 4. Named families across n ==")
    for name, graphs, lo in [
        ("paths 2..10", [path_graph(n) for n in range(2, 11)], 10),
        ("stars 2..10", [star_graph(n) for n in range(2, 11)], 10),
        ("paths+stars 2..8",
         [path_graph(n) for n in range(2, 9)] +
         [star_graph(n) for n in range(2, 9)], 8),
        ("cycles 3..8", [cycle_graph(n) for n in range(3, 9)], 8),
        ("wheels 4..8", [wheel_graph(n) for n in range(4, 9)], 8),
    ]:
        M, groups, pairs = exact(graphs, lo=lo)
        print(f"  {name}: M={M} bits={bits_for(M)} "
              f"pair_bound={pair_color_bound(groups, pairs)[0]}")

    print("== 5. Planar mix n=6 ==")
    fan6 = (6, [(0, i) for i in range(1, 6)] + [(i, i + 1) for i in range(1, 5)])
    mix = [path_graph(6), star_graph(6), cycle_graph(6), wheel_graph(6),
           grid_graph(2, 3), fan6, triangulated_grid(2, 3)]
    Msub, _, _ = exact([path_graph(6), star_graph(6), wheel_graph(6),
                        grid_graph(2, 3)], lo=6)
    print(f"  subset {{P6,S6,W6,grid2x3}}: M={Msub} (lower bound for mix)")
    print(f"  full mix of 7, annealing M=12: "
          f"best conflicts={anneal_upper(mix, 12)}")

    print("== 6. Min-plus Lipschitz sequences: zero compression ==")
    for d in range(2, 7):
        seqs = lipschitz_sequences(d)
        print(f"  d={d} sequences={len(seqs)} "
              f"distinct_profiles={distinct_profiles(seqs)} "
              f"so M={len(seqs)} bits={bits_for(len(seqs))}")

    print("== 7. Min-plus +-1 sequences (binary words): zero compression ==")
    for d in range(2, 8):
        seqs = pm_sequences(d)
        print(f"  d={d} sequences={len(seqs)} "
              f"distinct_profiles={distinct_profiles(seqs)} "
              f"so M={len(seqs)} bits={bits_for(len(seqs))}")

    print("== 8. Grid separator path: min-plus exact across, realised shapes ==")
    for R in (5, 7, 9, 11):
        n, edges = grid_graph(R, R)
        mid = R // 2
        path = [r * R + mid for r in range(R)]
        seqs = separator_sequences(n, edges, path)
        d = all_pairs_dist(n, edges)
        left = [r * R + c for r in range(R) for c in range(mid)]
        right = [r * R + c for r in range(R) for c in range(mid + 1, R)]
        cross_bad = sum(1 for u in left for v in right
                        if minplus(seqs[u], seqs[v]) != d[u][v])
        same = [(u, v) for i, u in enumerate(left) for v in left[i + 1:]]
        same_bad = sum(1 for u, v in same if minplus(seqs[u], seqs[v]) != d[u][v])
        norm = {tuple(x - min(s) for x in s) for s in seqs}
        print(f"  grid {R}x{R} sep_len={R} cross_bad={cross_bad} "
              f"same_side_bad={same_bad}/{len(same)} "
              f"distinct_normalised_shapes={len(norm)}")

    print("== 9. Annealing upper bounds ==")
    print(f"  trees n=7 (exact lower bound M>=11), M=14: "
          f"best conflicts={anneal_upper(noniso_trees(7), 14, iters=60000)}")
    triang8 = [random_planar_triangulation(8, seed=s) for s in range(5)]
    print(f"  5 random planar triangulations n=8, M=12: "
          f"best conflicts={anneal_upper(triang8, 12)}")

    print("== 10. Pair-colour counting bound vs exact ==")
    for name, graphs, lo in [
        ("trees n=6", noniso_trees(6), 6),
        ("connected n=4", noniso_connected(4), 4),
        ("cycles 3..8", [cycle_graph(n) for n in range(3, 9)], 8),
    ]:
        groups, pairs = graph_family(
            sorted(graphs, key=lambda g: -diameter(g)))
        bound, need = pair_color_bound(groups, pairs)
        print(f"  {name}: pair_bound M>={bound} (needs {need} coloured "
              f"symbol pairs)")

    print(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
