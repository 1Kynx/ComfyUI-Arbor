"""Tree matching and ragged-grid regressions. Run with python tests/test_tree_perf.py."""

import gc
import sys
import unittest
import weakref
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arbor import expr, tree as T  # noqa: E402


class TreeTests(unittest.TestCase):
    @unittest.skipUnless(sys.implementation.name == "cpython", "requires reference counting")
    def test_expression_releases_unused_inputs(self):
        class Payload:
            pass

        enabled = gc.isenabled()
        gc.disable()
        try:
            value = Payload()
            ref = weakref.ref(value)
            self.assertEqual(expr.evaluate(expr.compile_expr("i + 1"), {"x": value, "i": 1}), 2)
            del value
            self.assertIsNone(ref())
        finally:
            if enabled:
                gc.enable()

    def test_ordered_matching_reuses_branch_index(self):
        class Rows(dict):
            scans = 0

            def values(self):
                self.scans += 1
                return super().values()

        selectors = T.DataTree({(8,): [0], (3,): [], (1,): [1]})
        selectors.branches = Rows(selectors.branches)
        grid = T.DataTree({(i,): [i, -i] for i in range(100)})
        yes, no = T.dispatch(grid, selectors)
        self.assertEqual(yes.branches[(0,)], [])
        self.assertEqual(no.branches[(0,)], [0, 0])
        self.assertEqual(yes.branches[(1,)], [1, -1])
        self.assertEqual(yes.branches[(99,)], [99, -99])
        self.assertEqual(T.list_items(grid, selectors).flat(), [0] + list(range(-2, -100, -1)))
        self.assertEqual(T.match_item(selectors, 100, 10), 1)
        self.assertLessEqual(selectors.branches.scans, 1)

    def test_slices_and_empty_rows(self):
        t = T.DataTree({(0,): [1, 2, 3], (1,): [4], (2,): [], (3,): [5, 6, 7]})
        self.assertEqual(T.list_items(t, "::-1, 2", wrap=False).branches, {
            (0,): [3, 2, 1, 3], (1,): [4, None], (2,): [None], (3,): [7, 6, 5, 7]})
        empty = T.DataTree({(0,): [], (1,): []})
        self.assertFalse(empty)
        self.assertEqual(T.list_items(empty, "invalid", wrap=True).branches, empty.branches)
        self.assertEqual(T.repeat_to(T.DataTree(), t).branches, {p: [] for p in t.paths()})

    def test_sparse_columns_and_named_selection(self):
        rows = {(9, i, 2): [i] for i in range(2000)}
        rows[(9, 0, 2)] = list(range(2000))
        tree = T.DataTree(rows, {(9,): "group", (9, 2, 2): "two", (9, 3, 2): "three"})
        cols = T.flip_matrix(tree)
        self.assertEqual(cols.branches[(9, 0, 2)], list(range(2000)))
        self.assertEqual(cols.branches[(9, 1999, 2)], [1999])
        self.assertEqual(cols.item_count, tree.item_count)
        picked = T.get_branches(tree, [(9, 2, 2), (9, 1, 2), (9, 2, 2)])
        self.assertEqual(picked.flat(), [2, 1])
        self.assertEqual(picked.names, {(9,): "group", (9, 2, 2): "two"})
        self.assertIsNot(picked.branches[(9, 2, 2)], tree.branches[(9, 2, 2)])
        with self.assertRaisesRegex(KeyError, "not in tree"):
            T.get_branches(tree, [(9, 2, 2), (7,)])


if __name__ == "__main__":
    unittest.main()
