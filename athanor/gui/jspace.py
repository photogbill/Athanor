"""J-Space — the trajectory, drawn (ATK's JSPACE_PLAN Phase 1, 2026-11-19).

The lens gives the Waterfall a third axis — depth. This draws it:

* ``TrajectoryView`` — the **trajectory grid**: layers down the screen, the
  reply's tokens across; each cell is the lens's top candidate at that layer
  for that token, coloured by its probability on the Waterfall's own ramp
  (so it reads like ATK's RF waterfall); a cell is outlined where that top
  candidate IS the token the model took. A band above the grid carries each
  token's struggle flag; the **decision-depth trace** runs under it, aligned
  token for token, with the midpoint and "late" lines drawn across.
* ``LensColumn`` — the full lens column at the cursor: every read layer's
  three likeliest tokens, the favourite's rank and the entropy.
* ``JSpaceReply`` — the reply with flagged tokens underlined in their flag's
  colour; hover says what the flag means, click moves the cursor.
* ``JSpaceStrip`` — one row for hosts: the flag counts in the flags' colours
  and a small decision-depth sparkline. ATK puts it in its Model Lab and the
  same counts under a recorded Chat reply.
* ``JSpacePanel`` — all of it, with a recording chooser, "◆ next struggle"
  and "Write report".

Everything reads a ``Recording`` and its ``LensData``; nothing needs the model
or a host. Words: "the lens read", never "the model thought".
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import (QColor, QFont, QImage, QPainter, QPen, QTextCharFormat,
                           QTextCursor)
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QHBoxLayout, QHeaderView, QLabel,
                               QPushButton, QScrollArea, QSizePolicy, QSlider, QSplitter,
                               QTableWidget, QTableWidgetItem, QTextEdit, QToolTip, QVBoxLayout,
                               QWidget)

from ..lens import jspace as J
from ..waterfall import Recording, list_recordings, read
from .waterfall import db_of, display_text, lut, utf16_offsets, visible

_LUT = lut()
BG = QColor(10, 14, 22)
TEXT = QColor(231, 236, 243)
DIM = QColor(154, 164, 178)
GRID_LINE = QColor(37, 44, 55)
#: dB range the colour ramp spans: −30 dB (0.1 %) is the floor, 0 dB certain
DB_FLOOR = -30.0


def level(logprob) -> np.ndarray:
    """0..1 brightness for a log-probability (−30 dB → 0, 0 dB → 1)."""
    db = db_of(logprob)
    with np.errstate(invalid="ignore"):
        x = 1.0 - np.clip(db, DB_FLOOR, 0.0) / DB_FLOOR
    return np.where(np.isfinite(x), x, 0.0)


def _pct(p) -> str:
    return "—" if p is None else (f"{100 * p:.0f} %" if p >= 0.1 else f"{100 * p:.1f} %")


# ================================================================ the strip
class JSpaceStrip(QWidget):
    """One row: "J-Space · 3 settled late · 1 contested · 0 flipped" in the
    flags' colours, and a decision-depth sparkline."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.reading: J.JSpaceReading | None = None
        self.setMinimumHeight(22)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self._zones: list = []
        self.setToolTip("J-Space: where the lens read the model's answer settle, token by "
                        "token. Hover a count for what it means.")

    def set_reading(self, reading: J.JSpaceReading | None) -> None:
        self.reading = reading
        self.update()

    def sizeHint(self) -> QSize:                               # noqa: N802
        return QSize(520, 22)

    def text(self) -> str:
        return self.reading.line() if self.reading is not None else "J-Space · no reading"

    def paintEvent(self, _ev):                                 # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        h = self.height()
        x = 4
        fm = p.fontMetrics()
        self._zones = []
        p.setPen(TEXT)
        f = QFont(p.font())
        f.setBold(True)
        p.setFont(f)
        p.drawText(x, 0, 80, h, Qt.AlignVCenter, "J-Space")
        x += p.fontMetrics().horizontalAdvance("J-Space") + 10
        p.setFont(self.font())
        r = self.reading
        if r is None or r.label != "MEASURED":
            p.setPen(QColor(J.COLOURS[J.UNREAD]))
            msg = "unread — " + (r.note if r is not None else "no lens track")
            p.drawText(x, 0, self.width() - x, h, Qt.AlignVCenter, msg)
            self._zones.append((QRect(x, 0, self.width() - x, h), J.HOVER[J.UNREAD]))
            return
        for flag in (J.SETTLED_LATE, J.CONTESTED, J.FLIPPED, J.HELD, J.UNREAD):
            n = int(r.counts.get(flag, 0))
            if flag == J.UNREAD and not n:
                continue
            col = QColor(J.COLOURS[flag])
            label = f"{n} {J.LABELS[flag]}"
            w = fm.horizontalAdvance(label) + 16
            p.setBrush(col)
            p.setPen(Qt.NoPen)
            p.drawEllipse(QPoint(x + 5, h // 2), 4, 4)
            p.setPen(col if (n or flag == J.HELD) else DIM)
            p.drawText(x + 12, 0, w, h, Qt.AlignVCenter, label)
            self._zones.append((QRect(x, 0, w, h), J.HOVER[flag]))
            x += w + 6
        # sparkline: decision depth per token, 0 at the bottom, the top layer
        # at the top; the late line dashed
        spark = QRect(x + 6, 3, max(40, self.width() - x - 12), h - 6)
        if spark.width() < 40 or not r.tokens or r.n_layer <= 0:
            return
        d = r.depths()
        n = len(d)
        p.setPen(QPen(GRID_LINE, 1))
        p.drawRect(spark)
        ly = spark.bottom() - spark.height() * (r.late_from / max(1, r.n_layer - 1))
        pen = QPen(QColor(J.COLOURS[J.SETTLED_LATE]), 1, Qt.DashLine)
        p.setPen(pen)
        p.drawLine(spark.left(), int(ly), spark.right(), int(ly))
        p.setPen(QPen(QColor(106, 164, 255), 1.2))
        prev = None
        for i in range(n):
            if d[i] < 0:
                prev = None
                continue
            px = spark.left() + spark.width() * (i + 0.5) / n
            py = spark.bottom() - spark.height() * (d[i] / max(1, r.n_layer - 1))
            if prev is not None:
                p.drawLine(int(prev[0]), int(prev[1]), int(px), int(py))
            prev = (px, py)
        self._zones.append((spark, "Decision depth per token: the layer from which the lens "
                                   "read the eventual answer all the way up. Above the dashed "
                                   "line is 'settled late'."))

    def mouseMoveEvent(self, ev):                              # noqa: N802
        for rect, tip in self._zones:
            if rect.contains(ev.position().toPoint()):
                QToolTip.showText(ev.globalPosition().toPoint(), tip, self)
                return
        QToolTip.hideText()


# ======================================================= the trajectory grid
class TrajectoryView(QWidget):
    """The grid (layers × tokens), the flag band above it, the depth trace
    under it. Emits ``stepChanged`` when a column is clicked."""

    stepChanged = Signal(int)

    LEFT = 52          # layer axis
    BAND = 10          # flag band
    TRACE = 64         # depth trace
    GAP = 6

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rec: Recording | None = None
        self.lens = None
        self.reading: J.JSpaceReading | None = None
        self.cw = 8                     # cell width (px), the zoom
        self.ch = 10                    # cell height (px)
        self.step = 0
        self._image: QImage | None = None
        self._top_ids: np.ndarray | None = None
        self._taken: np.ndarray | None = None
        self.setMouseTracking(True)
        self.setToolTip("")

    # -- data ------------------------------------------------------------
    def load(self, rec: Recording | None, reading: J.JSpaceReading | None) -> None:
        self.rec = rec
        self.lens = rec.lens if rec is not None else None
        self.reading = reading
        self.step = 0
        self._build()
        self.updateGeometry()
        self.adjustSize()
        self.update()

    def _build(self) -> None:
        self._image = None
        lens = self.lens
        if lens is None or not lens.n_steps or not lens.n_layers:
            return
        recs = lens.records
        top_lp = recs["logprobs"][:, :, 0]                       # [N, L]
        lv = level(top_lp)
        idx = np.clip((lv * 255).astype(np.int64), 0, 255)
        rgb = _LUT[idx]                                          # [N, L, 3]
        bad = (recs["flags"] & J.lf.FLAG_NO_RESIDUAL) != 0
        rgb[bad] = (40, 44, 52)
        img = np.ascontiguousarray(np.transpose(rgb, (1, 0, 2)))  # [L, N, 3]
        L, N = img.shape[0], img.shape[1]
        self._buf = img                                          # keep alive
        self._image = QImage(self._buf.data, N, L, 3 * N, QImage.Format_RGB888)
        self._top_ids = recs["ids"][:, :, 0]                     # [N, L]
        if self.rec is not None:
            chosen = self.rec.steps["chosen"][:N].astype(np.int64)
            self._taken = self._top_ids == chosen[:, None]
        else:
            self._taken = None

    # -- geometry --------------------------------------------------------
    def n_steps(self) -> int:
        return self.lens.n_steps if self.lens is not None else 0

    def n_layers(self) -> int:
        return self.lens.n_layers if self.lens is not None else 0

    def grid_rect(self) -> QRect:
        return QRect(self.LEFT, self.BAND + 2, self.cw * self.n_steps(),
                     self.ch * self.n_layers())

    def trace_rect(self) -> QRect:
        g = self.grid_rect()
        return QRect(g.left(), g.bottom() + self.GAP, g.width(), self.TRACE)

    def sizeHint(self) -> QSize:                               # noqa: N802
        g = self.grid_rect()
        return QSize(self.LEFT + g.width() + 8, g.bottom() + self.GAP + self.TRACE + 18)

    def minimumSizeHint(self) -> QSize:                        # noqa: N802
        return QSize(200, 120)

    def set_zoom(self, cw: int) -> None:
        self.cw = max(3, min(60, int(cw)))
        self.ch = max(8, min(18, self.cw + 2)) if self.cw >= 8 else 8
        self.updateGeometry()
        self.adjustSize()
        self.update()

    def set_step(self, step: int) -> None:
        if not self.n_steps():
            return
        self.step = max(0, min(int(step), self.n_steps() - 1))
        self.update()

    def column_x(self, step: int) -> int:
        return self.LEFT + step * self.cw

    def hit(self, pos: QPoint) -> tuple:
        """(step, layer index) under a point, or (None, None)."""
        g = self.grid_rect()
        if not self.n_steps():
            return None, None
        s = (pos.x() - g.left()) // max(1, self.cw)
        if not 0 <= s < self.n_steps():
            return None, None
        if g.top() <= pos.y() < g.bottom():
            return int(s), int((pos.y() - g.top()) // self.ch)
        return int(s), None

    # -- painting --------------------------------------------------------
    def paintEvent(self, ev):                                  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), BG)
        if self._image is None:
            p.setPen(DIM)
            p.drawText(self.rect().adjusted(10, 10, -10, -10), Qt.AlignLeft | Qt.TextWordWrap,
                       "No lens track to draw.")
            return
        g = self.grid_rect()
        clip = ev.rect()
        p.drawImage(g, self._image)
        first = max(0, (clip.left() - g.left()) // self.cw)
        last = min(self.n_steps() - 1, (clip.right() - g.left()) // self.cw + 1)
        L = self.n_layers()
        layers = self.lens.layers
        # outlines: where the layer's top candidate is the token taken
        if self._taken is not None and self.cw >= 5:
            p.setPen(QPen(QColor(255, 255, 255, 170), 1))
            p.setBrush(Qt.NoBrush)
            for s in range(first, last + 1):
                col = self._taken[s]
                for li in np.flatnonzero(col):
                    p.drawRect(g.left() + s * self.cw, g.top() + int(li) * self.ch,
                               self.cw - 1, self.ch - 1)
        # cell text when zoomed in
        if self.cw >= 34 and self.rec is not None:
            f = QFont(p.font())
            f.setPixelSize(max(8, self.ch - 3))
            p.setFont(f)
            for s in range(first, last + 1):
                for li in range(L):
                    tid = int(self._top_ids[s][li])
                    if tid < 0:
                        continue
                    txt = visible(self.lens.piece(tid, self.rec.piece))
                    cell = QRect(g.left() + s * self.cw + 2, g.top() + li * self.ch,
                                 self.cw - 4, self.ch)
                    p.setPen(QColor(10, 14, 22) if self._lvl(s, li) > 0.6 else TEXT)
                    p.drawText(cell, Qt.AlignVCenter | Qt.AlignLeft,
                               p.fontMetrics().elidedText(txt, Qt.ElideRight, cell.width()))
            p.setFont(self.font())
        # the flag band
        if self.reading is not None and self.reading.tokens:
            for s in range(first, min(last + 1, len(self.reading.tokens))):
                t = self.reading.tokens[s]
                if not t.primary:
                    continue
                c = QColor(J.COLOURS[t.primary])
                if t.primary == J.HELD:
                    c.setAlpha(110)
                p.fillRect(g.left() + s * self.cw, 1, max(1, self.cw - 1), self.BAND, c)
        # layer axis + the midpoint and late lines
        p.setPen(DIM)
        step_lbl = max(1, int(math.ceil(14 / max(1, self.ch))))
        for li in range(0, L, step_lbl):
            p.drawText(QRect(0, g.top() + li * self.ch, self.LEFT - 6, self.ch),
                       Qt.AlignRight | Qt.AlignVCenter, str(layers[li]))
        if self.reading is not None and self.reading.layers_read:
            mid = self.reading.layers_read[0]
            if mid in layers:
                y = g.top() + layers.index(mid) * self.ch
                p.setPen(QPen(QColor(106, 164, 255, 200), 1, Qt.DashLine))
                p.drawLine(g.left(), y, g.right(), y)
            late = self.reading.late_from
            li_late = next((i for i, x in enumerate(layers) if x >= late), None)
            if li_late is not None:
                y = g.top() + li_late * self.ch
                p.setPen(QPen(QColor(J.COLOURS[J.SETTLED_LATE]), 1, Qt.DashLine))
                p.drawLine(g.left(), y, g.right(), y)
        # cursor column
        cx = g.left() + self.step * self.cw
        p.setPen(QPen(QColor(255, 250, 190), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(cx, 0, self.cw - 1, self.trace_rect().bottom())
        self._paint_trace(p, first, last)

    def _lvl(self, s: int, li: int) -> float:
        lp = float(self.lens.records["logprobs"][s][li][0])
        return float(level(lp)) if math.isfinite(lp) else 0.0

    def _paint_trace(self, p: QPainter, first: int, last: int) -> None:
        t = self.trace_rect()
        p.fillRect(t, QColor(14, 18, 28))
        p.setPen(QPen(GRID_LINE, 1))
        p.drawRect(t)
        r = self.reading
        if r is None or not r.tokens or r.n_layer <= 1:
            return
        top = r.n_layer - 1

        def y_of(layer):
            return t.top() + t.height() * (layer / top)          # layer 0 at the top, as the grid

        ly = y_of(r.late_from)
        p.setPen(QPen(QColor(J.COLOURS[J.SETTLED_LATE]), 1, Qt.DashLine))
        p.drawLine(t.left(), int(ly), t.right(), int(ly))
        prev = None
        for s in range(first, min(last + 1, len(r.tokens))):
            tok = r.tokens[s]
            x = t.left() + s * self.cw + self.cw / 2
            if tok.depth < 0:
                prev = None
                continue
            y = y_of(tok.depth)
            if prev is not None:
                p.setPen(QPen(QColor(106, 164, 255), 1.4))
                p.drawLine(int(prev[0]), int(prev[1]), int(x), int(y))
            col = QColor(J.COLOURS.get(tok.primary or "", "#6ba4ff")) if tok.primary \
                else QColor(106, 164, 255)
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            rad = 2.5 if tok.primary in J.STRUGGLE else 1.5
            p.drawEllipse(QPoint(int(x), int(y)), rad, rad)
            prev = (x, y)
        p.setPen(DIM)
        p.drawText(QRect(0, t.top(), self.LEFT - 6, 14), Qt.AlignRight, "depth")

    # -- mouse -----------------------------------------------------------
    def mousePressEvent(self, ev):                             # noqa: N802
        s, _li = self.hit(ev.position().toPoint())
        if s is not None:
            self.set_step(s)
            self.stepChanged.emit(s)

    def mouseMoveEvent(self, ev):                              # noqa: N802
        s, li = self.hit(ev.position().toPoint())
        if s is None or self.rec is None:
            QToolTip.hideText()
            return
        chosen = int(self.rec.steps[s]["chosen"])
        head = f"token {s + 1} · {visible(self.rec.piece(chosen))!r}"
        tok = self.reading.tokens[s] if self.reading and s < len(self.reading.tokens) else None
        if tok is not None and tok.primary:
            head += f" · {J.LABELS[tok.primary]}"
        if li is not None and 0 <= li < self.n_layers():
            tid = int(self._top_ids[s][li])
            lp = float(self.lens.records["logprobs"][s][li][0])
            p_ = math.exp(lp) if math.isfinite(lp) else None
            what = visible(self.lens.piece(tid, self.rec.piece)) if tid >= 0 else "—"
            head += (f"\nlayer {self.lens.layers[li]}: the lens read {what!r} at "
                     f"{_pct(p_)}" + (" — the token taken" if self._taken is not None
                                      and self._taken[s][li] else ""))
        elif tok is not None:
            head += f"\ndecision depth: layer {tok.depth}" if tok.depth >= 0 else \
                "\nundecided / unread"
        QToolTip.showText(ev.globalPosition().toPoint(), head, self)


# ============================================================ the lens column
class LensColumn(QTableWidget):
    """Every read layer at the cursor: its three likeliest tokens, where the
    favourite ranks, and the entropy."""

    COLS = ["layer", "1st", "2nd", "3rd", "fav. rank", "entropy"]

    def __init__(self, parent=None):
        super().__init__(0, len(self.COLS), parent)
        self.setHorizontalHeaderLabels(self.COLS)
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.NoSelection)
        hh = self.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        for c in (1, 2, 3):
            hh.setSectionResizeMode(c, QHeaderView.Stretch)
        self.setToolTip("The full lens column at the cursor: what each layer would say if "
                        "the model stopped there, the favourite's rank at that layer, and how "
                        "spread the layer's reading is (entropy, bits). Early layers of a "
                        "plain lens read poorly; that is the lens, not the model.")

    def show_step(self, rec: Recording | None, step: int) -> None:
        self.setRowCount(0)
        lens = rec.lens if rec is not None else None
        if lens is None or not 0 <= step < lens.n_steps:
            return
        col = lens.column(step, piece=rec.piece, n=3)
        chosen = int(rec.steps[step]["chosen"])
        self.setRowCount(len(col))
        for r, row in enumerate(col):
            self.setItem(r, 0, QTableWidgetItem(str(row["layer"])))
            for c in range(3):
                cand = row["candidates"][c] if c < len(row["candidates"]) else None
                if cand is None or cand["id"] < 0:
                    self.setItem(r, 1 + c, QTableWidgetItem("—"))
                    continue
                item = QTableWidgetItem(f"{visible(cand['piece'] or '')}  {_pct(cand['p'])}")
                lv = float(level(math.log(cand["p"])) if cand["p"] > 0 else 0.0)
                rgb = _LUT[int(lv * 255)]
                item.setBackground(QColor(int(rgb[0]), int(rgb[1]), int(rgb[2])))
                item.setForeground(QColor(10, 14, 22) if lv > 0.6 else TEXT)
                if cand["id"] == chosen:
                    f = item.font()
                    f.setBold(True)
                    item.setFont(f)
                    item.setToolTip("the token the model took")
                self.setItem(r, 1 + c, item)
            self.setItem(r, 4, QTableWidgetItem(str(row["fav_rank"])))
            e = row["entropy_bits"]
            self.setItem(r, 5, QTableWidgetItem("—" if e is None else f"{e:.2f}"))


# =============================================================== the reply
class JSpaceReply(QTextEdit):
    """The reply, with flagged tokens underlined in their flag's colour."""

    stepChanged = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMouseTracking(True)
        self.rec: Recording | None = None
        self.reading: J.JSpaceReading | None = None
        self._off = None

    def load(self, rec: Recording | None, reading: J.JSpaceReading | None) -> None:
        self.rec, self.reading = rec, reading
        self.clear()
        if rec is None:
            return
        text = display_text(rec.text)
        self.setPlainText(text)
        self._off = utf16_offsets(text)
        if reading is None or reading.label != "MEASURED":
            return
        cur = QTextCursor(self.document())
        for tok in reading.tokens:
            if tok.primary not in J.STRUGGLE and tok.primary != J.UNREAD:
                continue
            a, b = rec.span(tok.step)
            if b <= a:
                continue
            fmt = QTextCharFormat()
            fmt.setUnderlineStyle(QTextCharFormat.WaveUnderline if tok.primary in J.STRUGGLE
                                  else QTextCharFormat.DotLine)
            fmt.setUnderlineColor(QColor(J.COLOURS[tok.primary]))
            cur.setPosition(int(self._off[min(a, len(self._off) - 1)]))
            cur.setPosition(int(self._off[min(b, len(self._off) - 1)]), QTextCursor.KeepAnchor)
            cur.mergeCharFormat(fmt)

    def _step_at(self, pos) -> int | None:
        if self.rec is None or self._off is None:
            return None
        qpos = self.cursorForPosition(pos).position()
        i = int(np.searchsorted(self._off, qpos, side="right") - 1)
        return self.rec.step_at_char(i)

    def mouseMoveEvent(self, ev):                              # noqa: N802
        super().mouseMoveEvent(ev)
        s = self._step_at(ev.position().toPoint())
        if s is None or self.reading is None or s >= len(self.reading.tokens):
            QToolTip.hideText()
            return
        tok = self.reading.tokens[s]
        if not tok.primary or tok.primary == J.HELD:
            QToolTip.hideText()
            return
        tip = J.HOVER[tok.primary]
        if tok.primary == J.CONTESTED and tok.runner_up is not None and self.rec.lens:
            tip += (f"\nRunner-up: {visible(self.rec.lens.piece(tok.runner_up, self.rec.piece))!r}"
                    f" at {_pct(tok.runner_up_p)} (top {_pct(tok.top_p)}).")
        if tok.primary == J.FLIPPED and tok.held is not None and self.rec.lens:
            tip += (f"\nHeld before: {visible(self.rec.lens.piece(tok.held, self.rec.piece))!r}"
                    f", layers {tok.held_layers[0]}–{tok.held_layers[1]}.")
        if tok.depth >= 0:
            tip += f"\nDecision depth: layer {tok.depth}."
        QToolTip.showText(ev.globalPosition().toPoint(), tip, self)

    def mouseReleaseEvent(self, ev):                           # noqa: N802
        super().mouseReleaseEvent(ev)
        s = self._step_at(ev.position().toPoint())
        if s is not None:
            self.stepChanged.emit(s)


# ================================================================ the panel
class JSpacePanel(QWidget):
    """The J-Space page: the honest-limit header, a recording chooser, the
    strip, the reply, the grid with its trace, and the column at the
    cursor."""

    reportWritten = Signal(str)

    def __init__(self, folder=None, thresholds: dict | None = None, parent=None):
        super().__init__(parent)
        self.folder = Path(folder) if folder else None
        self.thresholds = J.Thresholds.from_dict(thresholds)
        self.rec: Recording | None = None
        self.reading: J.JSpaceReading | None = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 6)
        lay.setSpacing(4)
        self.header = QLabel("<b>EXPERIMENTAL · J-Space.</b> " + J.HONEST_LIMIT)
        self.header.setWordWrap(True)
        self.header.setStyleSheet("padding:4px 6px;")
        lay.addWidget(self.header)
        top = QHBoxLayout()
        self.chooser = QComboBox()
        self.chooser.setMinimumContentsLength(30)
        self.chooser.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.chooser.setToolTip("Recordings in the folder that carry a lens track (recorded "
                                "with the trajectory). Newest first.")
        self.chooser.activated.connect(self._chosen)
        self.refresh_btn = QPushButton("↻")
        self.refresh_btn.setToolTip("Look in the recordings folder again")
        self.refresh_btn.clicked.connect(self.refresh)
        self.next_btn = QPushButton("◆ next struggle")
        self.next_btn.setToolTip("Move the cursor to the next token the lens read as settled "
                                 "late, contested or flipped.")
        self.next_btn.clicked.connect(lambda: self.next_struggle(1))
        self.report_btn = QPushButton("Write report")
        self.report_btn.setToolTip("Write the J-Space report beside the recording "
                                   "(<recording>.athrec-jspace.json): flag counts, every "
                                   "flagged token with its depth and runner-up, the lens's "
                                   "label, the model and the recording's SHA-256.")
        self.report_btn.clicked.connect(self.write_report)
        self.zoom = QSlider(Qt.Horizontal)
        self.zoom.setRange(3, 60)
        self.zoom.setValue(8)
        self.zoom.setMaximumWidth(140)
        self.zoom.setToolTip("Cell width. From about 34 px each cell shows the token the "
                             "lens read there.")
        self.zoom.valueChanged.connect(lambda v: self.view.set_zoom(v))
        top.addWidget(QLabel("Recording:"))
        top.addWidget(self.chooser, 1)
        top.addWidget(self.refresh_btn)
        top.addWidget(self.next_btn)
        top.addWidget(self.report_btn)
        top.addWidget(QLabel("zoom"))
        top.addWidget(self.zoom)
        lay.addLayout(top)
        self.strip = JSpaceStrip()
        lay.addWidget(self.strip)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setProperty("panelHint", True)
        lay.addWidget(self.status)
        split = QSplitter(Qt.Vertical)
        self.reply = JSpaceReply()
        self.reply.setToolTip("The reply. Wavy underlines are the struggle flags (hover one); "
                              "click a word to put the cursor on it.")
        split.addWidget(self.reply)
        lower = QSplitter(Qt.Horizontal)
        self.view = TrajectoryView()
        self.scroll = QScrollArea()
        self.scroll.setWidget(self.view)
        self.scroll.setWidgetResizable(False)
        self.scroll.setToolTip("")
        lower.addWidget(self.scroll)
        self.column = LensColumn()
        lower.addWidget(self.column)
        lower.setStretchFactor(0, 3)
        lower.setStretchFactor(1, 2)
        split.addWidget(lower)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 3)
        lay.addWidget(split, 1)
        self.view.stepChanged.connect(self.set_step)
        self.reply.stepChanged.connect(self.set_step)
        self.refresh()

    # -- recordings ------------------------------------------------------
    def refresh(self) -> None:
        self.chooser.blockSignals(True)
        self.chooser.clear()
        rows = list_recordings(self.folder) if self.folder else []
        for r in rows:
            if not r.get("lens"):
                continue
            label = f"{r.get('started') or r.get('created') or ''} · {r.get('model') or '?'}" \
                    f" · {r.get('n_steps') or 0} tokens"
            self.chooser.addItem(label, r["path"])
        if self.rec is not None:
            i = self.chooser.findData(str(self.rec.meta_path))
            if i >= 0:
                self.chooser.setCurrentIndex(i)
        self.chooser.blockSignals(False)
        if not self.chooser.count() and self.rec is None:
            self.status.setText("No recording with a lens track yet. Turn J-Space on, tick "
                                "⚗ record in Chat and send a message; or run "
                                "python -m athanor lens <recording>.")

    def _chosen(self, i: int) -> None:
        path = self.chooser.itemData(i)
        if path:
            self.open(path)

    def open(self, path) -> None:
        try:
            rec = read(path)
        except Exception as exc:                             # noqa: BLE001
            self.status.setText(f"That recording could not be read: {exc}")
            return
        self.load(rec)

    def load(self, rec: Recording | None) -> None:
        self.rec = rec
        lens = rec.lens if rec is not None else None
        self.reading = J.read_flags(lens, self.thresholds) if lens is not None else None
        self.strip.set_reading(self.reading)
        self.reply.load(rec, self.reading)
        self.view.load(rec, self.reading)
        if rec is None:
            self.status.setText("")
        elif lens is None:
            self.status.setText("This recording has no lens track — it was recorded without "
                                "the trajectory. Record with J-Space on, or run: "
                                f"python -m athanor lens \"{rec.meta_path}\"")
        else:
            r = self.reading
            th = r.thresholds
            self.status.setText(
                f"{rec.title} · {rec.n_steps} tokens · lens {lens.label} · layers read "
                f"{r.layers_read[0] if r.layers_read else '—'}–"
                f"{r.layers_read[-1] if r.layers_read else '—'} of {r.n_layer} · late from "
                f"layer {r.late_from} · contested at ≥ {th.contested_ratio:.0%} of the top · "
                f"flip held ≥ {th.flip_hold} layers. Every number here is what the lens read.")
            self.status.setToolTip("Thresholds are settings (tune them on recordings): "
                                   f"{th}")
        i = self.chooser.findData(str(rec.meta_path)) if rec is not None else -1
        if i >= 0:
            self.chooser.setCurrentIndex(i)
        self.set_step(0)

    def set_thresholds(self, d: dict | None) -> None:
        self.thresholds = J.Thresholds.from_dict(d)
        if self.rec is not None:
            self.load(self.rec)

    # -- cursor ----------------------------------------------------------
    def set_step(self, step: int) -> None:
        if self.rec is None:
            return
        self.view.set_step(step)
        self.column.show_step(self.rec, self.view.step)
        x = self.view.column_x(self.view.step)
        self.scroll.ensureVisible(x, 0, 60, 0)

    def next_struggle(self, direction: int = 1) -> int | None:
        if self.reading is None:
            return None
        flagged = [t.step for t in self.reading.flagged()]
        if not flagged:
            return None
        cur = self.view.step
        later = [s for s in flagged if (s > cur if direction > 0 else s < cur)]
        target = (later[0] if direction > 0 else later[-1]) if later else \
            (flagged[0] if direction > 0 else flagged[-1])
        self.set_step(target)
        return target

    def write_report(self) -> str | None:
        if self.rec is None or self.rec.lens is None:
            self.status.setText("Nothing to report: no recording with a lens track is open.")
            return None
        try:
            path = J.write_report(self.rec, reading=self.reading)
        except Exception as exc:                             # noqa: BLE001
            self.status.setText(f"The report could not be written: {exc}")
            return None
        self.status.setText(f"J-Space report written: {path}")
        self.reportWritten.emit(str(path))
        return str(path)


__all__ = ["JSpacePanel", "JSpaceStrip", "TrajectoryView", "LensColumn", "JSpaceReply",
           "level"]
