"""J-Space (ATK's JSPACE_PLAN Phase 1, 2026-11-19): the struggle flags, the
report, the command line and the panel.

The flags are checked first against lens data built BY HAND, so every
answer is known: held, settled late, contested, flipped, a flip below the
midpoint that must be ignored, and the three ways a token is unread. Then
end to end on a real tapped recording of the tiny model (the lens run on it
for real), through `athanor jspace` and the Qt panel (offscreen).

Negative control: on the base (ae6b6c4) `athanor.lens.jspace` does not
exist and every test here fails.
"""

import contextlib
import io
import json
import math
import os
import unittest

import numpy as np

from athanor import cli, lens
from athanor.lens import fileformat as lf
from athanor.lens import jspace as J
from athanor.lens.reading import LensData
from athanor.lens.unembed import build
from athanor.testing import tiny_model
from athanor.waterfall import read
from fixtures import TempDir

try:
    from test_lens import make_recording
except Exception:                                            # noqa: BLE001
    make_recording = None


def hand_lens(steps, *, n_layer=10, layers=None, k=3, label="MEASURED"):
    """LensData from a list of steps. Each step: dict(fav, tops=[top id per
    layer], top_lp=[logprob of the top per layer], second=(id, logprob) at
    the top layer, flags=0)."""
    layers = list(range(n_layer)) if layers is None else list(layers)
    L = len(layers)
    dt = lf.record_dtype(L, k)
    recs = np.zeros(len(steps), dt)
    for s, st in enumerate(steps):
        r = recs[s]
        tops = st["tops"]
        r["fav"] = st["fav"]
        r["flags"] = st.get("flags", 0)
        r["ids"] = -1
        r["logprobs"] = -50.0
        for li in range(L):
            r["ids"][li][0] = tops[li]
            r["logprobs"][li][0] = st.get("top_lp", [math.log(0.9)] * L)[li]
        sid, slp = st.get("second", (999, math.log(0.05)))
        r["ids"][L - 1][1] = sid
        r["logprobs"][L - 1][1] = slp
        # depth: first layer from which fav is top all the way up
        d = -1
        for li in range(L - 1, -1, -1):
            if tops[li] == st["fav"]:
                d = li
            else:
                break
        r["depth"] = d if st.get("flags", 0) == 0 else -1
    meta = {"layers": layers, "k": k, "n_layer": n_layer, "label": label}
    return LensData(meta, recs)


class TheFlags(unittest.TestCase):

    def test_held(self):
        rd = J.read_flags(hand_lens([{"fav": 5, "tops": [5] * 10}]))
        self.assertEqual(rd.tokens[0].flags, (J.HELD,))
        self.assertEqual(rd.counts[J.HELD], 1)
        self.assertEqual(rd.counts["struggled"], 0)

    def test_settled_late(self):
        #: past the midpoint the top keeps changing (no run of 3), and the
        #: eventual token takes over only at layer 8: late, not a flip
        rd = J.read_flags(hand_lens([{"fav": 5, "tops": [1, 1, 1, 1, 1, 2, 3, 4, 5, 5]}]))
        t = rd.tokens[0]
        self.assertEqual(t.depth, 8)
        self.assertEqual(rd.late_from, 8)
        self.assertEqual(t.flags, (J.SETTLED_LATE,))

    def test_a_long_hold_then_a_late_change_is_both(self):
        rd = J.read_flags(hand_lens([{"fav": 5, "tops": [1] * 8 + [5, 5]}]))
        t = rd.tokens[0]
        self.assertIn(J.SETTLED_LATE, t.flags)
        self.assertIn(J.FLIPPED, t.flags)
        self.assertEqual(t.primary, J.FLIPPED)

    def test_contested_names_the_runner_up(self):
        rd = J.read_flags(hand_lens([{"fav": 5, "tops": [5] * 10,
                                      "top_lp": [math.log(0.5)] * 10,
                                      "second": (7, math.log(0.4))}]))
        t = rd.tokens[0]
        self.assertIn(J.CONTESTED, t.flags)
        self.assertEqual(t.primary, J.CONTESTED)
        self.assertEqual(t.runner_up, 7)
        self.assertAlmostEqual(t.runner_up_p, 0.4, places=5)

    def test_a_clear_winner_is_not_contested(self):
        rd = J.read_flags(hand_lens([{"fav": 5, "tops": [5] * 10,
                                      "top_lp": [math.log(0.8)] * 10,
                                      "second": (7, math.log(0.1))}]))
        self.assertNotIn(J.CONTESTED, rd.tokens[0].flags)

    def test_flipped_past_the_midpoint(self):
        tops = [1, 1, 1, 1, 1, 9, 9, 9, 5, 5]
        rd = J.read_flags(hand_lens([{"fav": 5, "tops": tops}]))
        t = rd.tokens[0]
        self.assertIn(J.FLIPPED, t.flags)
        self.assertEqual(t.primary, J.FLIPPED)
        self.assertEqual(t.held, 9)
        self.assertEqual(t.held_layers, (5, 7))

    def test_a_flip_below_the_midpoint_is_not_read(self):
        """The plain lens reads early layers poorly: an early 'flip' is
        ignored until a calibrated lens exists."""
        tops = [9, 9, 9, 9, 5, 5, 5, 5, 5, 5]
        rd = J.read_flags(hand_lens([{"fav": 5, "tops": tops}]))
        self.assertEqual(rd.tokens[0].flags, (J.HELD,))

    def test_a_short_wobble_is_not_a_flip(self):
        tops = [1, 1, 1, 1, 1, 9, 9, 5, 5, 5]
        rd = J.read_flags(hand_lens([{"fav": 5, "tops": tops}]))
        self.assertNotIn(J.FLIPPED, rd.tokens[0].flags)
        rd3 = J.read_flags(hand_lens([{"fav": 5, "tops": tops}]), {"flip_hold": 2})
        self.assertIn(J.FLIPPED, rd3.tokens[0].flags)

    def test_unread_steps_are_never_guessed(self):
        rd = J.read_flags(hand_lens([
            {"fav": 5, "tops": [5] * 10, "flags": lf.FLAG_NO_RESIDUAL},
            {"fav": 5, "tops": [5] * 9 + [6], "flags": lf.FLAG_TOP_DISAGREES},
            {"fav": 5, "tops": [5] * 10}]))
        self.assertEqual([t.primary for t in rd.tokens], [J.UNREAD, J.UNREAD, J.HELD])
        self.assertIn("no residual", rd.tokens[0].reason)
        self.assertEqual(rd.counts[J.UNREAD], 2)

    def test_an_unchecked_lens_reads_nothing(self):
        rd = J.read_flags(hand_lens([{"fav": 5, "tops": [1] * 9 + [5]}],
                                    label="EXPERIMENTAL"))
        self.assertEqual(rd.label, J.UNREAD)
        self.assertEqual(rd.tokens[0].primary, J.UNREAD)
        self.assertIn("unread", rd.line())

    def test_without_the_top_layer_nothing_is_read(self):
        rd = J.read_flags(hand_lens([{"fav": 5, "tops": [5] * 9}],
                                    n_layer=10, layers=range(9)))
        self.assertEqual(rd.label, J.UNREAD)
        self.assertIn("top layer", rd.note)

    def test_thresholds_are_settings_and_are_clamped(self):
        th = J.Thresholds.from_dict({"late_fraction": 3, "flip_hold": 0,
                                     "contested_ratio": "0.7", "nonsense": 1})
        self.assertEqual(th.late_fraction, 1.0)
        self.assertEqual(th.flip_hold, 1)
        self.assertAlmostEqual(th.contested_ratio, 0.7)

    def test_the_line(self):
        rd = J.read_flags(hand_lens([{"fav": 5, "tops": [1, 1, 1, 1, 1, 2, 3, 4, 5, 5]},
                                     {"fav": 5, "tops": [5] * 10}]))
        self.assertEqual(rd.line(), "J-Space · 1 settled late · 0 contested · 0 flipped")

    def test_tap_cost_reads_the_latest_probe(self):
        class NB:
            def runs(self, kind):
                assert kind == "tap-probe"
                return [{"time": "t1", "result": {"ms_per_token": {"plain": 50.0}}},
                        {"time": "t2", "result": {"ms_per_token": {"plain": 50.0,
                                                                   "residual": 62.5},
                                                  "overhead_percent": {"residual": 25.0},
                                                  "model": {"name": "m"}}}]
        c = J.tap_cost(NB())
        self.assertEqual(c["residual_ms_per_token"], 62.5)
        self.assertEqual(c["overhead_percent"], 25.0)
        self.assertIsNone(J.tap_cost(type("E", (), {"runs": lambda s, k: []})()))


@unittest.skipIf(make_recording is None, "test_lens helpers unavailable")
class EndToEnd(unittest.TestCase):
    """A real tapped recording of the tiny model, the lens run on it, then
    J-Space over that — the report, the command line, the panel."""

    def setUp(self):
        self._tmp = TempDir()
        self.dir = self._tmp.__enter__()
        self.model = tiny_model(self.dir / "tiny.gguf", n_layers=2)
        self.cache = self.dir / "lenses"
        u = build(self.model, cache_dir=self.cache)
        self.path, _H = make_recording(self.dir / "rec", self.model, u, miss=7)
        lens.run(self.path, cache_dir=self.cache)
        self.rec = read(self.path)

    def tearDown(self):
        self._tmp.__exit__(None, None, None)

    def test_flags_on_a_real_lens(self):
        rd = J.read_flags(self.rec.lens)
        self.assertEqual(rd.label, "MEASURED")
        self.assertEqual(rd.tokens[7].primary, J.UNREAD)       # no residual at 7
        # the recording decides steps 0-3 at layer 0 and the rest at layer 1
        for s in range(4):
            self.assertIn(J.HELD, rd.tokens[s].flags, s)
        for s in (4, 5, 6, 8, 9, 10, 11):
            self.assertIn(J.SETTLED_LATE, rd.tokens[s].flags, s)
        self.assertEqual(rd.counts["total"], 12)

    def test_the_report_validates_and_lies_beside_the_recording(self):
        path = J.write_report(self.rec)
        self.assertTrue(path.name.endswith(J.JSPACE_SUFFIX))
        self.assertEqual(path.parent, self.rec.meta_path.parent)
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(J.validate_report(data), [])
        self.assertEqual(data["recording_sha256"],
                         self.rec.meta["global"]["athrec:data_sha256"])
        self.assertEqual(data["words"], "the lens read")
        self.assertEqual(data["counts"]["settled_late"], 7)
        self.assertTrue(all("step" in f for f in data["flagged"]))
        self.assertNotIn("thought", data["line"])
        bad = dict(data, recording_sha256="x")
        self.assertTrue(J.validate_report(bad))

    def test_the_command_line(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["jspace", str(self.path), "--json", "--no-record"])
        self.assertEqual(code, 0, err.getvalue())
        r = json.loads(out.getvalue())
        self.assertEqual(r["kind"], "jspace")
        self.assertTrue(r["report_path"].endswith(J.JSPACE_SUFFIX))
        self.assertTrue(os.path.exists(r["report_path"]))
        out2 = io.StringIO()
        with contextlib.redirect_stdout(out2), contextlib.redirect_stderr(io.StringIO()):
            cli.main(["jspace", str(self.path), "--no-record", "--late", "0.9"])
        self.assertIn("the lens read", out2.getvalue())

    def test_a_recording_without_a_lens_is_refused_with_the_reason(self):
        other, _H = make_recording(self.dir / "plain", self.model,
                                   build(self.model, cache_dir=self.cache))
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = cli.main(["jspace", str(other), "--no-record"])
        self.assertNotEqual(code, 0)
        self.assertIn("no lens track", err.getvalue())

    def test_the_panel(self):
        try:
            from PySide6.QtWidgets import QApplication
        except Exception:                                    # noqa: BLE001
            self.skipTest("PySide6 not installed")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        from athanor.gui import JSpacePanel, JSpaceStrip
        panel = JSpacePanel(self.dir / "rec")
        self.assertEqual(panel.chooser.count(), 1)
        panel.open(self.path)
        self.assertIsNotNone(panel.reading)
        self.assertIn("settled late", panel.strip.text())
        self.assertIsNotNone(panel.view._image)
        self.assertEqual(panel.view._image.width(), 12)       # tokens across
        self.assertEqual(panel.view._image.height(), 2)       # layers down
        panel.resize(1000, 700)
        panel.show()
        app.processEvents()
        panel.view.grab()                                     # paints without error
        panel.strip.grab()
        s = panel.next_struggle(1)
        self.assertIn(s, [t.step for t in panel.reading.flagged()])
        self.assertEqual(panel.view.step, s)
        self.assertEqual(panel.column.rowCount(), 2)
        path = panel.write_report()
        self.assertTrue(path and path.endswith(J.JSPACE_SUFFIX))
        panel.view.set_zoom(40)                               # cell text mode
        panel.view.grab()
        strip = JSpaceStrip()
        strip.set_reading(None)
        strip.grab()
        panel.close()


if __name__ == "__main__":
    unittest.main()
