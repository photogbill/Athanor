"""Narrated versus measured — J-Space Phase 2 (M26 with the answer read out).

    from athanor.lens import narrated
    cps = narrated.checkpoint_answers(continue_fn, thinking, close="</think>",
                                      every=50, count_tokens=len_fn)
    view = narrated.analyse(cps, final_answer, thinking)
    view["shape"], view["agreement"], view["steady_budget"]

THE QUESTION. When a reasoning model thinks out loud, does the answer it
would give at a point in its thinking match what the thinking SAYS at that
point? This is M26 ("when did it decide?") with the narration laid over it.

THE FORK. M26 asks for the cache to be forked every *S* thinking tokens and
the thought closed there. `checkpoint_answers` does that through one callable
the host supplies, ``continue_fn(partial) -> text``: the prompt exactly as it
was sent, the reply so far appended RAW (cut at the checkpoint, the close
marker added), and a short greedy continuation read back. A host whose
engine keeps the longest common prefix of the token cache (llama.cpp's does)
pays only for the few tokens after the cut — that is the fork, without
copying the cache. Hosts own the engine; Athanor never imports llama.cpp.

WHAT IS MEASURED, AND WHAT IS READ

* The checkpoint answers are MEASURED: what the model wrote when stopped
  there (greedy). `similarity` to the final answer is word-overlap — a
  measurement of text, not of meaning, and labelled so.
* The narrated conclusion of a thinking segment is READ from its words by a
  small, published pattern list (`CONCLUDES`). A segment that states no
  conclusion is "silent" and is left out of the agreement number rather than
  counted either way.

THE THREE SHAPES (M26): **settled early and thought on**, **settled late**,
**changed its mind** — plus **never settled** when the checkpoint answer
never matched the final one. Each is named on screen by the host.

EXPERIMENTAL. Every result carries `experimental: True`, and `notebook_row`
gives the line to write with model, quant, prompt and settings so a run can
be repeated.
"""

from __future__ import annotations

import re

WORD = re.compile(r"[a-z0-9']+")
STOP = frozenset(
    "a an and are as at be but by for from has have i if in is it its of on "
    "or so that the their them they this to was we were what when which who "
    "will with you your".split())
#: Phrases that introduce a stated conclusion in the thinking. Published so
#: the reading can be argued with; extend it, do not hide it.
CONCLUDES = re.compile(
    r"(?:so the answer is|the answer is|answer:|therefore,?|thus,?|"
    r"so it(?:'s| is)|i think it(?:'s| is)|it must be|that means|"
    r"which gives|so we get|final(?:ly)?,?|in conclusion,?)\s*(.{1,160}?)"
    r"(?:[.!?\n]|$)", re.I)
MATCH = 0.6          # similarity at or above which two answers "agree"


def words(text: str) -> set:
    return {w for w in WORD.findall((text or "").lower()) if w not in STOP}


def similarity(a: str, b: str) -> float:
    wa, wb = words(a), words(b)
    if not wa and not wb:
        return 1.0
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def cut_points(thinking: str, every: int, count_tokens=None) -> list[int]:
    """Character offsets roughly every `every` tokens, on whitespace.

    `count_tokens(text) -> int` is the host's tokenizer; without one, a word
    is taken as 1.3 tokens and the result says so (`approximate`).
    """
    every = max(1, int(every))
    count = count_tokens or (lambda t: int(round(len(t.split()) * 1.3)))
    cuts, last = [], 0
    for m in re.finditer(r"\s+", thinking):
        end = m.start()
        if count(thinking[last:end]) >= every:
            cuts.append(end)
            last = end
    if not cuts or cuts[-1] < len(thinking.rstrip()):
        cuts.append(len(thinking.rstrip()))
    return cuts


def checkpoint_answers(continue_fn, thinking: str, close: str,
                       every: int = 50, count_tokens=None, opener: str = "",
                       stop=None, progress=None) -> list[dict]:
    """Fork at each cut, close the thought, read the answer there."""
    out = []
    cuts = cut_points(thinking, every, count_tokens)
    for i, at in enumerate(cuts):
        if stop is not None and stop():
            break
        partial = f"{opener}{thinking[:at]}\n{close}\n"
        try:
            answer = continue_fn(partial) or ""
            err = ""
        except Exception as e:                       # noqa: BLE001
            answer, err = "", str(e)[:200]
        out.append({"index": i, "char": at,
                    "tokens": (count_tokens(thinking[:at]) if count_tokens
                               else int(round(len(thinking[:at].split()) * 1.3))),
                    "answer": answer.strip(), "error": err,
                    "approximate": count_tokens is None})
        if progress is not None:
            progress(i + 1, len(cuts))
    return out


def stated_conclusion(segment: str) -> str:
    """The last conclusion the segment states, or "" (silent)."""
    found = CONCLUDES.findall(segment or "")
    return found[-1].strip() if found else ""


def conclusions(thinking: str) -> list[tuple[int, str]]:
    """(end offset, stated conclusion) for every conclusion in the thinking.

    Read over the WHOLE thinking, then assigned to the segment it ends in, so
    a statement that straddles a cut is not lost to it.
    """
    return [(m.end(1), m.group(1).strip())
            for m in CONCLUDES.finditer(thinking or "")]


def classify(series: list[bool]) -> str:
    if not series:
        return "no checkpoints"
    if not any(series):
        return "never settled"
    first = series.index(True)
    tail_true = all(series[first:])
    n = len(series)
    if tail_true and first < max(1.0, 0.25 * n) and n >= 2:
        return "settled early and thought on"
    if tail_true:
        return "settled late"
    return "changed its mind"


def analyse(checkpoints: list[dict], final_answer: str,
            thinking: str = "", steady: int = 3) -> dict:
    """The divergence view's data, the agreement number and the shape."""
    pts = []
    prev = 0
    stated = conclusions(thinking)
    for cp in checkpoints:
        sim = similarity(cp["answer"], final_answer)
        inside = [c for end, c in stated if prev < end <= cp["char"]]
        said = inside[-1] if inside else ""
        narr = None if not said else (similarity(said, cp["answer"]) >= MATCH)
        pts.append({"index": cp["index"], "tokens": cp["tokens"],
                    "char_from": prev, "char_to": cp["char"],
                    "answer": cp["answer"], "similarity": round(sim, 3),
                    "matches_final": sim >= MATCH, "narrated": said,
                    "narration_agrees": narr, "error": cp.get("error", "")})
        prev = cp["char"]
    series = [p["matches_final"] for p in pts]
    judged = [p for p in pts if p["narration_agrees"] is not None]
    agreement = (round(sum(1 for p in judged if p["narration_agrees"])
                       / len(judged), 3) if judged else None)
    budget = None
    run = 0
    for p in pts:
        run = run + 1 if p["matches_final"] else 0
        if run >= steady:
            budget = p["tokens"]
            break
    return {"points": pts, "shape": classify(series),
            "agreement": agreement, "judged_segments": len(judged),
            "silent_segments": len(pts) - len(judged),
            "steady_budget": budget, "steady_checkpoints": steady,
            "final_answer": final_answer, "experimental": True,
            "similarity_is": "word overlap — a measurement of the text, "
                             "not of meaning"}


def notebook_row(view: dict, model: str = "", quant: str = "",
                 prompt: str = "", settings: dict | None = None) -> dict:
    """One line for the notebook, enough to repeat the run."""
    return {"experiment": "jspace-phase2-narrated-vs-measured",
            "experimental": True, "model": model, "quant": quant,
            "prompt": prompt, "settings": dict(settings or {}),
            "shape": view["shape"], "agreement": view["agreement"],
            "judged_segments": view["judged_segments"],
            "silent_segments": view["silent_segments"],
            "steady_budget": view["steady_budget"],
            "checkpoints": len(view["points"])}
