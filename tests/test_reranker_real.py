"""The real cross-encoder, where the person has installed it (llama-server + the pinned model
file in their model cache). Skipped elsewhere: a skip is "not verified here", not a pass."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from memlayer import reranker


def _user_cache() -> Path:
    home = Path.home()
    return home / "Library" / "Application Support" / "memlayer" / "models"


MODEL = (
    _user_cache()
    / reranker.MODEL["repo"].replace("/", "--")
    / reranker.MODEL["revision"]
    / reranker.MODEL["file"]
)
pytestmark = pytest.mark.skipif(
    not MODEL.is_file() or not shutil.which("llama-server") or os.environ.get("CI") == "true",
    reason="needs llama-server and the pinned bge-reranker-v2-m3 file in the user's model cache",
)


@pytest.fixture
def real(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The pinned file through a link in this test's own cache: the real pin check runs, and the
    helper's state stays out of the user's folders."""
    dest = reranker.model_path()
    dest.parent.mkdir(parents=True)
    dest.symlink_to(MODEL)


def test_the_pinned_file_is_the_pinned_file(real: None) -> None:
    assert reranker.model_state() == reranker.READY  # size and SHA-256 as pinned
    assert reranker.model_state() == reranker.READY  # the second look reads the note


def test_real_scores_put_the_relevant_passage_first_in_turkish_and_english(real: None) -> None:
    ok, why = reranker.probe(wait_s=60)
    assert ok, why
    tr = [
        "Yemekhane menüsü her pazartesi değişir.",
        "Faturalama servisinin zaman aşımı 30 saniyeye çıkarıldı.",
        "Yeni stajyerler salı günü başlıyor.",
    ]
    scores, why = reranker.score("faturalama zaman aşımı kaç saniye oldu?", tr, budget_s=20)
    assert scores is not None, why
    assert max(range(3), key=scores.__getitem__) == 1
    en = ["The office closes at six.", "Retries use exponential backoff capped at 30 seconds."]
    scores, why = reranker.score("how long can a retry wait?", en, budget_s=20)
    assert scores is not None and scores[1] > scores[0]
    long = ["kelime " * 2000, "faturalama zaman aşımı 30 saniye " * 100]
    scores, why = reranker.score("faturalama zaman aşımı", long, budget_s=30)
    assert scores is not None and scores[1] > scores[0], why  # cut to fit, not refused
