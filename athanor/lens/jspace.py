"""J-Space — the struggle flags and the report (ATK's JSPACE_PLAN Phase 1,
built 2026-11-19).

    from athanor.waterfall import read
    from athanor.lens import jspace
    rec = read(path)
    reading = jspace.read_flags(rec.lens)        # per token: which flags
    jspace.write_report(rec)                     # <stem>.athrec-jspace.json

"J-Space" is Bill's name for the trajectory a token takes up through the
layers before it is spoken. The lens (M1) already reads every layer; decision
depth (M30) already says where the answer settled. This module turns those
MEASURED numbers into four flags an analyst can read at a glance:

==============  ============================================================
Settled late    decision depth in the top ``late_fraction`` of the model's
                layers — "it only made up its mind at the end"
Contested       at the top layer the runner-up is at least
                ``contested_ratio`` as likely as the top (0.5: the
                Waterfall's own hesitation line) — "it nearly said
                something else"
Flipped         past the midpoint, a different token held the lens's top
                place for ``flip_hold`` layers in a row before the eventual
                one took over — "it changed its mind on the way up"
Held            the eventual token was already top from the first layer
                read (the midpoint) to the top — the quiet case
==============  ============================================================

and **UNREAD** where the lens could not read honestly: the Tap had no
residual for that step, the top layer's lens disagreed with the model's own
output, or the lens as a whole could not check itself (EXPERIMENTAL). An
UNREAD token is never guessed at.

THE MIDPOINT RULE. A plain logit lens reads early layers poorly (its own
``agreement_by_layer`` shows it), so until a calibrated (tuned) lens exists
only layers from ``from_fraction`` of the depth up are read for Flipped and
Held. Thresholds are settings, meant to be tuned on recordings, not fixed.

WORDS. Nothing here says what the model "thought". The lens reads what can
be read out of a layer; every sentence says "the lens read".

Pure numpy; no Qt, no llama.cpp, no host.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import fileformat as lf

FORMAT = "athjspace"
FORMAT_VERSION = 1
JSPACE_SUFFIX = ".athrec-jspace.json"

SETTLED_LATE = "settled_late"
CONTESTED = "contested"
FLIPPED = "flipped"
HELD = "held"
UNREAD = "unread"

#: the order a token's PRIMARY flag is chosen in (its colour)
PRIMARY_ORDER = (FLIPPED, CONTESTED, SETTLED_LATE, HELD)
#: the flags that mean "the model struggled here"
STRUGGLE = (SETTLED_LATE, CONTESTED, FLIPPED)

LABELS = {SETTLED_LATE: "settled late", CONTESTED: "contested",
          FLIPPED: "flipped", HELD: "held", UNREAD: "unread"}

#: fixed colours, the same in the grid, the strip and on the reply text
#: (ATK's palette: red, amber, violet; held a faint green; unread grey)
COLOURS = {FLIPPED: "#ef6f6c", CONTESTED: "#e6b34a", SETTLED_LATE: "#b98cf0",
           HELD: "#3e7a5e", UNREAD: "#68717f"}

HOVER = {
    SETTLED_LATE: ("Settled late — the lens read the eventual token as the "
                   "answer only in the last layers: the model's layers agreed on "
                   "it late. Worth a second look; not a sign it is wrong."),
    CONTESTED: ("Contested — at the top layer the runner-up was nearly as "
                "likely as the token chosen: the model nearly said something "
                "else. The runner-up is shown beside it."),
    FLIPPED: ("Flipped — past the midpoint the lens read a different token "
              "at the top for several layers before the eventual one took "
              "over: a change of answer on the way up."),
    HELD: ("Held — the eventual token was already the lens's top reading from "
           "the midpoint to the top. The quiet case, drawn faintly."),
    UNREAD: ("Unread — the lens could not read this token honestly (no "
             "residual recorded, or the top layer's reading disagreed with "
             "the model's own output). Never guessed at."),
}

#: printed in the J-Space panel's header (JSPACE_PLAN §1)
HONEST_LIMIT = ("J-Space is a window on one model's internal trajectory: what "
                "the lens can read out of each layer, token by token. It is not "
                "a mind and does not show what the model 'thinks' — it shows "
                "where the readable answer settled, and where it did not.")


@dataclass
class Thresholds:
    """The flags' settings (tune them on recordings)."""

    late_fraction: float = 0.20     # top share of layers that counts as "late"
    contested_ratio: float = 0.5    # runner-up p / top p at the top layer
    flip_hold: int = 3              # layers a different top must hold for
    from_fraction: float = 0.5      # read layers from this share of depth up

    @classmethod
    def from_dict(cls, d: dict | None) -> "Thresholds":
        t = cls()
        for k, v in (d or {}).items():
            if hasattr(t, k) and v is not None:
                setattr(t, k, type(getattr(t, k))(v))
        t.late_fraction = min(max(t.late_fraction, 0.0), 1.0)
        t.contested_ratio = min(max(t.contested_ratio, 0.0), 1.0)
        t.flip_hold = max(1, int(t.flip_hold))
        t.from_fraction = min(max(t.from_fraction, 0.0), 1.0)
        return t


@dataclass
class TokenFlags:
    step: int
    flags: tuple = ()
    primary: str = ""               # "" = steady (decided mid-way, no flag)
    depth: int = -1                 # decision depth as a LAYER number
    top_p: float | None = None      # the top layer's top probability
    runner_up: int | None = None    # the top layer's second token
    runner_up_p: float | None = None
    held: int | None = None         # what held the top before it flipped
    held_layers: tuple | None = None
    reason: str = ""                # why UNREAD


@dataclass
class JSpaceReading:
    tokens: list = field(default_factory=list)
    counts: dict = field(default_factory=dict)
    label: str = "MEASURED"         # MEASURED, or UNREAD for the whole lens
    lens_label: str = ""
    thresholds: Thresholds = field(default_factory=Thresholds)
    layers_read: list = field(default_factory=list)
    n_layer: int = 0
    late_from: int = 0              # first layer that counts as late
    note: str = ""

    def depths(self) -> np.ndarray:
        return np.asarray([t.depth for t in self.tokens], np.int64)

    def flagged(self) -> list:
        return [t for t in self.tokens if set(t.flags) & set(STRUGGLE)]

    def line(self) -> str:
        """"J-Space · 3 settled late · 1 contested · 0 flipped"."""
        c = self.counts
        if self.label != "MEASURED":
            return f"J-Space · unread ({self.note or 'the lens could not check itself'})"
        parts = [f"{c.get(SETTLED_LATE, 0)} settled late",
                 f"{c.get(CONTESTED, 0)} contested",
                 f"{c.get(FLIPPED, 0)} flipped"]
        if c.get(UNREAD):
            parts.append(f"{c[UNREAD]} unread")
        return "J-Space · " + " · ".join(parts)


def _runs(ids: np.ndarray):
    """(value, start, length) for each run of equal values."""
    out, start = [], 0
    for i in range(1, len(ids) + 1):
        if i == len(ids) or ids[i] != ids[start]:
            out.append((int(ids[start]), start, i - start))
            start = i
    return out


def read_flags(lens, thresholds: Thresholds | dict | None = None) -> JSpaceReading:
    """The four flags for every token of a lens track (``LensData``)."""
    th = thresholds if isinstance(thresholds, Thresholds) else Thresholds.from_dict(thresholds)
    out = JSpaceReading(thresholds=th)
    if lens is None:
        out.label, out.note = UNREAD, "no lens track"
        return out
    layers = list(lens.layers)
    L = len(layers)
    n_layer = int(lens.n_layer or (max(layers) + 1 if layers else 0))
    out.n_layer, out.lens_label = n_layer, lens.label
    late_from = n_layer - max(1, int(round(th.late_fraction * n_layer)))
    out.late_from = late_from
    first_read = th.from_fraction * max(n_layer - 1, 0)
    idx = [i for i, layer in enumerate(layers) if layer >= first_read]
    out.layers_read = [layers[i] for i in idx]
    counts = {k: 0 for k in (SETTLED_LATE, CONTESTED, FLIPPED, HELD, UNREAD)}
    counts["steady"] = 0
    whole_unread = ""
    if lens.label != "MEASURED":
        whole_unread = ("the lens could not check itself against the model's own "
                        f"output ({lens.label})")
    elif not idx:
        whole_unread = "no recorded layer lies past the midpoint"
    elif layers[-1] != n_layer - 1:
        whole_unread = "the top layer was not recorded"
    if whole_unread:
        out.label, out.note = UNREAD, whole_unread
    depth_layers = lens.depth
    recs = lens.records
    top = idx[-1] if idx else 0
    for s in range(lens.n_steps):
        r = recs[s]
        tf = TokenFlags(step=s, depth=int(depth_layers[s]))
        bad = int(r["flags"]) & (lf.FLAG_NO_RESIDUAL | lf.FLAG_TOP_DISAGREES)
        if whole_unread or bad:
            tf.flags, tf.primary = (UNREAD,), UNREAD
            tf.reason = whole_unread or lf.FLAG_MEANINGS.get(
                bad & lf.FLAG_NO_RESIDUAL or lf.FLAG_TOP_DISAGREES, "unread")
            counts[UNREAD] += 1
            out.tokens.append(tf)
            continue
        fav = int(r["fav"])
        flags = []
        # settled late
        if tf.depth >= late_from:
            flags.append(SETTLED_LATE)
        # contested — the top read layer's two best
        lp = r["logprobs"][top]
        ids = r["ids"][top]
        if math.isfinite(float(lp[0])):
            tf.top_p = math.exp(float(lp[0]))
            if len(lp) > 1 and math.isfinite(float(lp[1])) and int(ids[1]) >= 0:
                tf.runner_up = int(ids[1])
                tf.runner_up_p = math.exp(float(lp[1]))
                if tf.runner_up_p >= th.contested_ratio * tf.top_p:
                    flags.append(CONTESTED)
        # flipped — a different top held for flip_hold read layers in a row
        tops = np.asarray([int(r["ids"][i][0]) for i in idx], np.int64)
        for value, start, length in _runs(tops):
            if value != fav and value >= 0 and length >= th.flip_hold:
                flags.append(FLIPPED)
                tf.held = value
                tf.held_layers = (layers[idx[start]], layers[idx[start + length - 1]])
                break
        # held — the eventual token was top from the first read layer up
        if (tf.depth >= 0 and tf.depth <= layers[idx[0]] and FLIPPED not in flags
                and SETTLED_LATE not in flags):
            flags.append(HELD)
        tf.flags = tuple(flags)
        tf.primary = next((f for f in PRIMARY_ORDER if f in flags), "")
        for f in flags:
            counts[f] += 1
        if not tf.primary:
            counts["steady"] += 1
        out.tokens.append(tf)
    counts["total"] = lens.n_steps
    counts["struggled"] = sum(1 for t in out.tokens if set(t.flags) & set(STRUGGLE))
    out.counts = counts
    return out


def _sha256_of(rec) -> str:
    g = (rec.meta or {}).get("global") or {}
    if g.get("athrec:data_sha256"):
        return str(g["athrec:data_sha256"])
    h = hashlib.sha256()
    with open(rec.data_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def report(rec, reading: JSpaceReading | None = None,
           thresholds: Thresholds | dict | None = None) -> dict:
    """The J-Space report for a recording (``athanor.waterfall.Recording``)."""
    lens = rec.lens
    reading = reading or read_flags(lens, thresholds)
    piece = (lambda t: None if t is None else
             (lens.piece(t, rec.piece) if lens is not None else rec.piece(t)))
    flagged = []
    for t in reading.flagged():
        chosen = int(rec.steps[t.step]["chosen"]) if t.step < rec.n_steps else -1
        flagged.append({
            "step": t.step, "piece": rec.piece(chosen) if chosen >= 0 else None,
            "flags": [LABELS[f] for f in t.flags], "primary": LABELS.get(t.primary, ""),
            "depth": t.depth, "top_p": None if t.top_p is None else round(t.top_p, 4),
            "runner_up": piece(t.runner_up),
            "runner_up_p": None if t.runner_up_p is None else round(t.runner_up_p, 4),
            "held": piece(t.held), "held_layers": list(t.held_layers) if t.held_layers else None,
            "span": list(rec.span(t.step))})
    return {
        "kind": "jspace", "format": FORMAT, "format_version": FORMAT_VERSION,
        "label": reading.label, "lens_label": reading.lens_label,
        "lens_check": lens.check if lens is not None else {},
        "note": reading.note, "words": "the lens read",
        "honest_limit": HONEST_LIMIT,
        "model": rec.model, "recording": str(rec.meta_path),
        "recording_sha256": _sha256_of(rec),
        "thresholds": asdict(reading.thresholds),
        "n_layer": reading.n_layer, "late_from_layer": reading.late_from,
        "layers_read": reading.layers_read,
        "counts": reading.counts, "line": reading.line(),
        "flagged": flagged,
        "made": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def report_path(recording_path) -> Path:
    """``<stem>.athrec-jspace.json`` beside a recording named by any of its
    files."""
    from ..waterfall import fileformat as ff
    meta, _data = ff.stems(recording_path)
    stem = meta.name[: -len(ff.META_SUFFIX)]
    return meta.with_name(stem + JSPACE_SUFFIX)


def write_report(rec, thresholds: Thresholds | dict | None = None,
                 reading: JSpaceReading | None = None) -> Path:
    """Write the report beside the recording (replacing an older one —
    it is derived, recomputable). Returns its path."""
    data = report(rec, reading=reading, thresholds=thresholds)
    path = report_path(rec.meta_path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def validate_report(data: dict) -> list:
    """Problems with a report, or [] — the shape a reader may rely on."""
    problems = []
    for key, kind in (("kind", str), ("format", str), ("label", str), ("counts", dict),
                      ("flagged", list), ("recording_sha256", str), ("model", dict),
                      ("thresholds", dict)):
        if not isinstance(data.get(key), kind):
            problems.append(f"{key}: missing or not {kind.__name__}")
    if data.get("format") != FORMAT:
        problems.append(f"format is {data.get('format')!r}, not {FORMAT!r}")
    sha = data.get("recording_sha256") or ""
    if len(sha) != 64:
        problems.append("recording_sha256 is not a SHA-256")
    for f in data.get("flagged") or []:
        if not {"step", "flags", "depth"} <= set(f):
            problems.append(f"a flagged token lacks step/flags/depth: {f}")
            break
    return problems


def tap_cost(notebook=None) -> dict | None:
    """The residual tap's cost from the latest ``athanor tap probe`` in the
    notebook — MEASURED on this machine — or None if none has been run."""
    try:
        if notebook is None:
            from ..notebook import Notebook
            notebook = Notebook()
        runs = notebook.runs("tap-probe")
    except Exception:                                        # noqa: BLE001
        return None
    for run in reversed(runs):
        res = run.get("result") or {}
        ms = res.get("ms_per_token") or {}
        if "residual" in ms and "plain" in ms:
            return {"plain_ms_per_token": ms["plain"], "residual_ms_per_token": ms["residual"],
                    "overhead_percent": (res.get("overhead_percent") or {}).get("residual"),
                    "model": (res.get("model") or {}).get("name")
                    or (res.get("model") or {}).get("path"),
                    "time": run.get("time"), "label": res.get("label") or "MEASURED"}
    return None


__all__ = ["read_flags", "report", "write_report", "report_path", "validate_report",
           "tap_cost", "Thresholds", "TokenFlags", "JSpaceReading", "SETTLED_LATE",
           "CONTESTED", "FLIPPED", "HELD", "UNREAD", "LABELS", "COLOURS", "HOVER",
           "HONEST_LIMIT", "STRUGGLE", "JSPACE_SUFFIX"]
