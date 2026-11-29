"""J-Space Phase 2 — narrated versus measured, on hand-built checkpoints."""
import unittest

from athanor.lens import narrated as N

THINK = ("Let me think about the capital. Maybe it is Lyon, the answer is "
         "Lyon. Hmm, no. Paris is the seat of government. "
         "So the answer is Paris. Let me double check the history of Paris "
         "and France again carefully before I answer anything at all.")


class Narrated(unittest.TestCase):

    def test_fork_closes_the_thought_at_each_cut(self):
        seen = []

        def cont(partial):
            seen.append(partial)
            return "Paris" if "Paris" in partial else "Lyon"
        cps = N.checkpoint_answers(cont, THINK, "</think>", every=8)
        self.assertGreaterEqual(len(cps), 3)
        self.assertTrue(all(p.endswith("\n</think>\n") for p in seen))
        self.assertTrue(cps[0]["approximate"])
        self.assertEqual(cps[-1]["char"], len(THINK.rstrip()))

    def test_shapes(self):
        self.assertEqual(N.classify([True, True, True, True]),
                         "settled early and thought on")
        self.assertEqual(N.classify([False, False, False, True]), "settled late")
        self.assertEqual(N.classify([False, True, False, True]),
                         "changed its mind")
        self.assertEqual(N.classify([False, False]), "never settled")

    def test_agreement_counts_only_segments_that_say_something(self):
        cps = N.checkpoint_answers(
            lambda p: "Paris" if "Paris" in p else "Lyon", THINK, "</think>",
            every=8)
        view = N.analyse(cps, "Paris", THINK, steady=2)
        self.assertTrue(view["experimental"])
        self.assertIsNotNone(view["agreement"])
        self.assertGreater(view["silent_segments"], 0)
        self.assertIn(view["shape"], ("settled late", "changed its mind"))
        self.assertIsNotNone(view["steady_budget"])
        row = N.notebook_row(view, model="m", quant="Q4_K_M", prompt="p")
        self.assertEqual(row["experiment"], "jspace-phase2-narrated-vs-measured")

    def test_a_failed_fork_is_recorded_not_raised(self):
        def bad(_p):
            raise RuntimeError("engine gone")
        cps = N.checkpoint_answers(bad, THINK, "</think>", every=20)
        self.assertTrue(all(c["error"] for c in cps))


if __name__ == "__main__":
    unittest.main()
