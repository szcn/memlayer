"""Retrieval profiles: Lite, Standard (the default) and Advanced.

    lite      word search (FTS5 unicode61) + part search (trigram), fused by rank (RRF).
              No embedding model, no reranker, no automatic semantic recall.
    standard  lite + meaning search with the embedding model, all three fused by rank;
              automatic semantic recall with its confidence filters.
    advanced  standard + the top candidates re-ordered by a real cross-encoder
              (BAAI/bge-reranker-v2-m3, ``reranker.py``).

Three things are kept apart and shown apart: the profile the person *prefers* (their setting,
never changed by a failure), the profile that is *active* for this call, and the *reason* when
the two differ. Advanced without a working reranker runs as Standard; Standard without a working
embedding runs as Lite; when health comes back the preferred profile is used again (the health
marks expire by themselves, so the retry is delayed, not immediate). A person's Lite, their
"embedding off" and their own model names are theirs: nothing here overrides them.

The profile changes how search ranks. It does not turn a project feature on or off.
"""

from __future__ import annotations

import time

from . import common, profile

LITE, STANDARD, ADVANCED = "lite", "standard", "advanced"
PROFILES = (LITE, STANDARD, ADVANCED)
DEFAULT = STANDARD
RERANK_TOP = 15  # RRF's first candidates the cross-encoder sees
RERANK_BUDGET_S = 3.0  # an explicit search waits this long for scores, then keeps RRF order
RECALL_RERANK_BUDGET_S = 1.0  # automatic recall runs inside a hook: a tighter budget
SEARCH_WAIT_S = 8.0  # a person's own search waits this long for a reranker that is starting
ALWAYS, UNCERTAIN = "always", "uncertain"
RERANK_MODES = (ALWAYS, UNCERTAIN)
# "uncertain": rerank only when RRF's top two are this close (relative gap of their scores)
UNCERTAIN_GAP = 0.10
_EMBED_OFF = ("off",)

# what the last ranking call did, for the caller to show (never guessed afterwards)
last: dict = {}
last_recall: dict = {}  # the same for automatic recall's ordering (empty: not asked)


# ---------------------------------------------------------------- what the person prefers
def preferred() -> tuple[str, str]:
    """(profile, where it comes from): the environment's word, the project's profile file, or
    the default. A value that names no profile is not a choice."""
    v = profile.setting("RETRIEVAL_PROFILE").strip().lower()
    if v in PROFILES:
        return v, "environment"
    v = str(profile.chosen().get("retrieval_profile") or "").strip().lower()
    if v in PROFILES:
        return v, "profile"
    return DEFAULT, "default"


def rerank_mode() -> str:
    v = profile.setting("RERANK_MODE").strip().lower()
    return v if v in RERANK_MODES else ALWAYS


# ---------------------------------------------------------------- what can run right now
def embedding_state() -> tuple[bool, str]:
    """(usable, why not). Reads the health marks the embedding calls leave (they expire, which is
    the delayed retry); asks no model."""
    if profile.setting("EMBED").strip().lower() in _EMBED_OFF:
        return False, "embedding is turned off by the person's setting (MEMLAYER_EMBED)"
    from . import memory  # late: memory imports this module

    model = memory.embed_model(memory.MAIN)
    marks = (
        ("embed_down", memory.OLLAMA_DOWN_SECONDS, "the embedding runtime is not answering"),
        ("embed_slow", memory.OLLAMA_SLOW_SECONDS, "the embedding runtime timed out"),
    )
    for key, window, why in marks:
        try:
            age = time.time() - common.data_file(key).stat().st_mtime
        except OSError:
            continue
        if age < window:
            return False, f"{why} (tried again in {max(1, int(window - age))} s)"
    if model in memory.missing_models():
        return False, f"embedding model {model} is not installed (ollama pull {model})"
    return True, ""


def runtime_models(timeout: float = 1.0) -> list[str] | None:
    """The model names the local embedding runtime lists; None when it does not answer. A look
    only: no model is asked, nothing is written."""
    import json

    from . import memory

    url = memory.OLLAMA_URL.rsplit("/api/", 1)[0] + "/api/tags"
    try:
        with common.open_local(url, timeout) as r:
            data = json.load(r)
    except Exception:  # noqa: BLE001 — not answering is the result
        return None
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        return []
    return [str(m.get("name") or m.get("model") or "") for m in models if isinstance(m, dict)]


def embedding_view() -> tuple[bool, str]:
    """(usable, why not) for a status view. ``embedding_state`` alone says "nothing failed
    lately", which is also true when nothing was ever tried: a view must not call that ready.
    So the runtime's model list is looked at (no model is asked)."""
    ok, why = embedding_state()
    if not ok:
        return ok, why
    from . import memory

    names = runtime_models()
    if names is None:
        return False, "the embedding runtime is not answering"
    model = memory.embed_model(memory.MAIN)
    if not any(n == model or n.split(":")[0] == model.split(":")[0] for n in names):
        return False, f"embedding model {model} is not installed (ollama pull {model})"
    return True, ""


def reranker_state(readonly: bool = False) -> tuple[bool, str]:
    from . import reranker

    s, _ = reranker.state(readonly)
    if s == reranker.READY:
        return True, ""
    return False, s  # WARMING / STOPPED: installed, usable soon, not now


def active(
    start: bool = False, readonly: bool = False, emb: tuple[bool, str] | None = None
) -> tuple[str, str]:
    """(the profile this call runs with, why it is not the preferred one — "" when it is).
    ``start``: an Advanced call may start the reranker helper (a search does; a status view
    does not). ``emb``: the embedding state already in hand (a view passes what it looked up)."""
    want, _ = preferred()
    if want == LITE:
        return LITE, ""
    ok, why = emb if emb is not None else embedding_state()
    if not ok:
        return LITE, why
    if want == STANDARD:
        return STANDARD, ""
    ok, why = reranker_state(readonly)
    if ok:
        return ADVANCED, ""
    if start and not readonly:
        from . import reranker

        if why in (reranker.STOPPED, reranker.WARMING):
            reranker.ensure(0.0)  # starts the helper; this call still ranks by RRF
    return STANDARD, f"reranker not ready: {why}"


def meaning_on() -> bool:
    """Meaning search may run in this call (Standard or Advanced, embedding not turned off).
    A health mark does not stop the try here: the embedding call reads the marks itself."""
    if preferred()[0] == LITE:
        return False
    return profile.setting("EMBED").strip().lower() not in _EMBED_OFF


def status(readonly: bool = False) -> dict:
    """What a person is shown. ``readonly`` (doctor): nothing is computed into a file, no folder
    is made; a model file never verified is then "not checked", never "ready"."""
    want, source = preferred()
    emb_ok, emb_why = embedding_view() if want != LITE else (False, "")
    act, why = active(readonly=readonly, emb=(emb_ok, emb_why))
    from . import memory, reranker

    rep = {"state": "not used by this profile"}
    if want == ADVANCED:
        rep = reranker.report(readonly)
    return {
        "preferred": want,
        "preferred_source": source,
        "active": act,
        "fallback_reason": why,
        "embedding": {
            "used": want != LITE,
            "ok": emb_ok if want != LITE else None,
            "reason": emb_why if want != LITE else "not used by the Lite profile",
            "model": memory.embed_model(memory.MAIN),
            "documents_model": memory.embed_model(memory.DOCS),
        },
        "automatic_recall": act != LITE,
        "reranker": rep,
        "rerank_mode": rerank_mode() if want == ADVANCED else None,
    }


# ---------------------------------------------------------------- reranking
def _text(r: dict) -> str:
    return f"{r.get('title') or ''}\n{r.get('text') or ''}".strip()


def _uncertain(candidates: list[dict]) -> bool:
    """RRF's first two are close: the order is worth a second opinion."""
    if len(candidates) < 2:
        return False
    a, b = float(candidates[0].get("score") or 0), float(candidates[1].get("score") or 0)
    return a <= 0 or (a - b) / a <= UNCERTAIN_GAP


def rerank(
    query: str, candidates: list[dict], budget_s: float | None = None, wait_s: float = 0.0
) -> tuple[list[dict], dict]:
    """``candidates`` (RRF order, already filtered) re-ordered by the cross-encoder when the
    Advanced profile is active and the scores arrive in time; otherwise exactly as given.

    Only the first RERANK_TOP are scored and only they change places; nothing is added, and a
    record a filter took out before is not in ``candidates`` to come back. Returns the list and
    what was done: ``{"ranked_by": "cross-encoder" | "rrf", "reason": …, "ms": …, "fallback":
    True when Advanced was wanted and the cross-encoder could not be used}``."""
    want, _ = preferred()
    info: dict = {"ranked_by": "rrf", "reason": "", "ms": 0, "candidates": 0, "fallback": False}
    if want != ADVANCED:
        return candidates, info
    from . import reranker

    budget_s = RERANK_BUDGET_S if budget_s is None else budget_s
    ok, why = embedding_state()
    if not ok:  # no meaning search → Lite: nothing to rerank on top of
        info.update(reason=why, fallback=True)
        return candidates, info
    ok, why = reranker_state()
    if not ok and why not in (reranker.STOPPED, reranker.WARMING):
        info.update(reason=f"reranker not ready: {why}", fallback=True)
        return candidates, info
    head = candidates[:RERANK_TOP]
    if len(head) < 2:
        info["reason"] = "fewer than two candidates"
        return candidates, info
    if rerank_mode() == UNCERTAIN and not _uncertain(head):
        info["reason"] = "RRF order was clear (rerank mode: uncertain)"
        return candidates, info
    t0 = time.monotonic()  # ``score`` starts a helper that is not running, and waits ``wait_s``
    scores, why = reranker.score(query, [_text(r) for r in head], budget_s, wait_s)
    info["ms"] = int((time.monotonic() - t0) * 1000)
    info["candidates"] = len(head)
    if scores is None:
        info.update(reason=why, fallback=True)
        return candidates, info
    order = sorted(range(len(head)), key=lambda i: (-scores[i], i))  # ties keep RRF order
    out = []
    for i in order:
        r = dict(head[i])
        r["rerank_score"] = round(scores[i], 4)
        out.append(r)
    info["ranked_by"] = "cross-encoder"
    return out + candidates[RERANK_TOP:], info


def recall_order(query: str, recs: list[dict]) -> dict[int, float] | None:
    """Cross-encoder scores of automatic recall's candidates (record id → score), or None when
    the Advanced profile is not active or the scores did not come inside the hook's budget.

    The caller uses them only where it used the rank-fusion score: after "decisions first" and
    "newest first". Which record is newer is never decided by a relevance score, and a record
    the guards took out is not in ``recs`` to come back."""
    last_recall.clear()
    if preferred()[0] != ADVANCED or len(recs) < 2:
        return None  # not asked of the cross-encoder at all: no trace
    act, why = active(start=True)
    if act != ADVANCED:
        last_recall.update(ranked_by="rrf", reason=why)
        return None
    from . import reranker

    head = recs[:RERANK_TOP]
    scores, why = reranker.score(query, [_text(r) for r in head], RECALL_RERANK_BUDGET_S, 0.0)
    if scores is None:
        last_recall.update(ranked_by="rrf", reason=why)
        return None
    last_recall.update(ranked_by="cross-encoder", reason="")
    out = {r["id"]: s for r, s in zip(head, scores)}
    floor = min(scores) - 1.0  # the ones not scored stay behind the scored ones, in their order
    for k, r in enumerate(recs[RERANK_TOP:]):
        out[r["id"]] = floor - k
    return out
