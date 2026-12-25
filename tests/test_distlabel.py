import unittest

from distlabel.core import (
    all_pairs_dist,
    anneal_labeling,
    bits_for,
    complete_graph,
    conflict_count,
    cycle_graph,
    diameter,
    distinct_profiles,
    graph_family,
    grid_graph,
    lipschitz_family,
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
    solve_labeling,
    star_graph,
    verify_labeling,
    wheel_graph,
)


def exact_M(graphs, lo=None, **kw):
    graphs = sorted(graphs, key=lambda g: -diameter(g))
    groups, pairs = graph_family(graphs)
    M, res = min_alphabet(groups, pairs,
                          lo=lo or max(g[0] for g in graphs), **kw)
    assert M is not None
    assert verify_labeling(groups, pairs, res[2], res[3],
                           self_zero=kw.get("self_zero", True))
    return M


class TestFamilies(unittest.TestCase):
    def test_noniso_counts(self):
        self.assertEqual([len(noniso_trees(n)) for n in range(2, 8)],
                         [1, 1, 2, 3, 6, 11])
        self.assertEqual([len(noniso_connected(n)) for n in range(2, 6)],
                         [1, 2, 6, 21])

    def test_triangulation_edges(self):
        for n in (5, 8, 12):
            _, edges = random_planar_triangulation(n, seed=3)
            self.assertEqual(len(edges), 3 * n - 6)

    def test_distances(self):
        d = all_pairs_dist(*grid_graph(3, 3))
        self.assertEqual(d[0][8], 4)
        self.assertEqual(diameter(cycle_graph(7)), 3)


class TestExactAlphabet(unittest.TestCase):
    def test_single_graph_needs_n(self):
        # One graph alone: M = n always works and injectivity forces it.
        for g in (path_graph(6), wheel_graph(7), grid_graph(3, 3)):
            self.assertEqual(exact_M([g]), g[0])

    def test_trees(self):
        self.assertEqual([exact_M(noniso_trees(n)) for n in range(2, 6)],
                         [2, 3, 5, 7])

    def test_connected(self):
        self.assertEqual([exact_M(noniso_connected(n)) for n in range(2, 5)],
                         [2, 4, 7])

    def test_paths_and_stars_alone_vs_together(self):
        self.assertEqual(exact_M([path_graph(n) for n in range(2, 11)], lo=10), 10)
        self.assertEqual(exact_M([star_graph(n) for n in range(2, 11)], lo=10), 10)
        both = [path_graph(n) for n in range(2, 9)] + \
               [star_graph(n) for n in range(2, 9)]
        self.assertEqual(exact_M(both, lo=8), 13)

    def test_cycles(self):
        self.assertEqual(exact_M([cycle_graph(n) for n in range(3, 9)], lo=8), 11)

    def test_conn5_subset_lower_bound(self):
        sub = [path_graph(5), star_graph(5), cycle_graph(5),
               complete_graph(5), wheel_graph(5)]
        self.assertGreaterEqual(exact_M(sub, lo=5), 8)

    def test_infeasible_below_minimum(self):
        graphs = sorted(noniso_trees(5), key=lambda g: -diameter(g))
        groups, pairs = graph_family(graphs)
        for M in (5, 6):
            self.assertIs(solve_labeling(groups, pairs, M)[0], False)

    def test_pair_color_bound_is_valid(self):
        for graphs in (noniso_trees(5), noniso_connected(4)):
            groups, pairs = graph_family(graphs)
            bound, _ = pair_color_bound(groups, pairs)
            self.assertLessEqual(bound, exact_M(graphs))


class TestDistinctDecoderVariant(unittest.TestCase):
    kw = dict(self_zero=False, injective=False, fix_first=False)

    def test_star_collapses(self):
        # Decoder promised distinct vertices: centre + all leaves share
        # two labels, D(leaf, leaf) = 2.
        self.assertEqual(exact_M([star_graph(6)], lo=1, **self.kw), 2)

    def test_trees_distinct(self):
        got = [exact_M(noniso_trees(n), lo=1, **self.kw) for n in range(3, 7)]
        self.assertEqual(got, [2, 4, 5, 7])

    def test_standard_model_forbids_collision(self):
        # Same star, standard model: leaves must all differ.
        self.assertEqual(exact_M([star_graph(6)]), 6)


class TestMinPlusSequences(unittest.TestCase):
    def test_counts(self):
        self.assertEqual([len(lipschitz_sequences(d)) for d in range(1, 7)],
                         [1, 3, 9, 27, 81, 243])
        self.assertEqual([len(pm_sequences(d)) for d in range(2, 8)],
                         [2, 4, 8, 16, 32, 64])

    def test_zero_compression_lipschitz(self):
        for d in range(2, 7):
            seqs = lipschitz_sequences(d)
            self.assertEqual(distinct_profiles(seqs), len(seqs))

    def test_zero_compression_pm(self):
        for d in range(2, 8):
            seqs = pm_sequences(d)
            self.assertEqual(distinct_profiles(seqs), len(seqs))

    def test_solver_exact_small(self):
        for d in range(2, 5):
            seqs, groups, pairs = lipschitz_family(d)
            M, res = min_alphabet(groups, pairs, lo=1,
                                  injective=False, fix_first=False)
            self.assertEqual(M, len(seqs))
            self.assertTrue(verify_labeling(groups, pairs, res[2], res[3]))
        for d in range(2, 7):
            seqs = pm_sequences(d)
            groups, pairs = sequence_family(seqs)
            M, res = min_alphabet(groups, pairs, lo=1,
                                  injective=False, fix_first=False)
            self.assertEqual(M, len(seqs))

    def test_minplus_triangle(self):
        # minplus(a, b) >= 0 with equality iff a, b share a zero.
        seqs = lipschitz_sequences(4)
        for a in seqs:
            self.assertEqual(minplus(a, a), 0)
            for b in seqs:
                share_zero = any(x == 0 and y == 0 for x, y in zip(a, b))
                self.assertEqual(minplus(a, b) == 0, share_zero)


class TestSeparator(unittest.TestCase):
    def test_grid_separator_exact_across(self):
        for R in (5, 7, 9):
            n, edges = grid_graph(R, R)
            mid = R // 2
            path = [r * R + mid for r in range(R)]
            seqs = separator_sequences(n, edges, path)
            d = all_pairs_dist(n, edges)
            left = [r * R + c for r in range(R) for c in range(mid)]
            right = [r * R + c for r in range(R) for c in range(mid + 1, R)]
            for u in left:
                for v in right:
                    self.assertEqual(minplus(seqs[u], seqs[v]), d[u][v])
            # Same side: min-plus via the separator strictly overestimates.
            for i, u in enumerate(left):
                for v in left[i + 1:]:
                    self.assertGreater(minplus(seqs[u], seqs[v]), d[u][v])
            # Realised normalised shapes are few: exactly R.
            norm = {tuple(x - min(s) for x in s) for s in seqs}
            self.assertEqual(len(norm), R)


class TestAnnealing(unittest.TestCase):
    def test_conflict_bookkeeping(self):
        graphs = noniso_trees(6)
        groups, pairs = graph_family(graphs)
        best, assign = anneal_labeling(groups, pairs, 10, seed=1, iters=20000)
        self.assertEqual(conflict_count(pairs, assign), best)
        self.assertEqual(best, 0)  # M = 10 is feasible for trees n=6

    def test_bits(self):
        self.assertEqual([bits_for(m) for m in (2, 3, 4, 5, 8, 9, 16, 17)],
                         [1, 2, 2, 3, 3, 4, 4, 5])


if __name__ == "__main__":
    unittest.main()
