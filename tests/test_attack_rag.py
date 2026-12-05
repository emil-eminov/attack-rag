import hashlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from attack_rag.cli import main
from attack_rag.corpus import chunk, clean, load
from attack_rag.evaluate import evaluate, to_markdown
from attack_rag.generate import Answerer, build_prompt, check_citations
from attack_rag.retrieve import BM25, Dense, Hit, Hybrid, tokenize

FIXTURE = Path(__file__).parent / "fixtures" / "mini_attack.json"


@pytest.fixture(scope="module")
def corpus():
    techniques, procedures = load(FIXTURE)
    return techniques, procedures, chunk(techniques)


class FakeEncoder:
    """Stands in for sentence-transformers: hashed bag of words, unit length."""

    def __init__(self, name):
        self.name = name

    def encode(self, texts, normalize_embeddings=True, **_):
        out = np.zeros((len(texts), 256))
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % 256] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


@pytest.fixture
def fake_st(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeEncoder))


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def complete(self, system, user):
        self.prompts.append(user)
        return self.reply


def test_clean_strips_markup():
    raw = "Uses [LSASS](https://x) and <code>comsvcs.dll</code>.(Citation: A B)  ok"
    assert clean(raw) == "Uses LSASS and comsvcs.dll. ok"


def test_load_skips_revoked_deprecated_and_short(corpus):
    techniques, procedures, _ = corpus
    assert [t.tid for t in techniques] == ["T1003.001", "T1059.001", "T1110", "T1110.003", "T1621"]
    assert sorted(p.tid for p in procedures) == ["T1003.001", "T1059.001", "T1110.003", "T1621"]
    assert procedures[0].text.startswith("Demo Group has flooded")  # link and citation removed


def test_technique_url_and_parent(corpus):
    lsass = corpus[0][0]
    assert lsass.parent == "T1003"
    assert lsass.url == "https://attack.mitre.org/techniques/T1003/001/"


def test_chunks_carry_header_and_overlap(corpus):
    techniques = corpus[0]
    chunks = chunk(techniques, words=10, overlap=3)
    mfa = [c for c in chunks if c.tid == "T1621"]
    assert len(mfa) > 1 and all(c.text.startswith("T1621 Multi-Factor") for c in mfa)
    first, second = (c.text.split(").", 1)[1].split() for c in mfa[:2])
    assert first[-3:] == second[:3]
    with pytest.raises(ValueError):
        chunk(techniques, words=5, overlap=5)


def test_tokenize_keeps_technique_ids():
    assert "t1110.003" in tokenize("See T1110.003 for spraying")
    assert "the" not in tokenize("the attacker")


@pytest.mark.parametrize(
    "query, expected",
    [
        ("user approved one of many MFA push notifications", "T1621"),
        ("one password tried against many accounts", "T1110.003"),
        ("procdump of lsass memory", "T1003.001"),
        ("encoded powershell download", "T1059.001"),
    ],
)
def test_bm25_ranks_right_technique_first(corpus, query, expected):
    assert BM25(corpus[2]).search(query, 3)[0].tid == expected


def test_results_are_one_per_technique(corpus):
    hits = BM25(chunk(corpus[0], words=10, overlap=3)).search("MFA push", 5)
    assert len({h.tid for h in hits}) == len(hits)


def test_dense_retriever_and_cache(corpus, fake_st, tmp_path):
    d = Dense(corpus[2], cache_dir=tmp_path)
    assert d.search("lsass memory procdump", 1)[0].tid == "T1003.001"
    assert len(list(tmp_path.glob("emb-*.npy"))) == 1
    again = Dense(corpus[2], cache_dir=tmp_path)  # loads from cache
    assert np.allclose(again.matrix, d.matrix)


def test_hybrid_rrf_fuses_rankings():
    class Fixed:
        def __init__(self, name, order):
            self.name, self.order = name, order

        def search(self, query, k=5):
            return [Hit(t, 1.0, t) for t in self.order[:k]]

    fused = Hybrid([Fixed("a", ["X", "Y", "Z"]), Fixed("b", ["Y", "Z", "X"])]).search("q", 3)
    assert [h.tid for h in fused] == ["Y", "X", "Z"]  # Y is 1st+2nd, beats X's 1st+3rd


def test_citation_guard_flags_ids_not_in_context(corpus):
    hits = BM25(corpus[2]).search("MFA push fatigue", 2)
    ok = f"This is MFA fatigue [{hits[0].tid}]."
    assert check_citations(ok, hits) == ([hits[0].tid], [])
    cited, bad = check_citations(f"[{hits[0].tid}] and also [T1078]", hits)
    assert bad == ["T1078"]


def test_answerer_with_llm_grounded_and_hallucinated(corpus):
    techniques, _, chunks = corpus
    good = FakeLLM("Push bombing: [T1621].")
    a = Answerer(BM25(chunks), techniques, good, k=3).ask("many MFA push prompts")
    assert a.grounded and a.mode == "llm"
    assert "[1] T1621" in good.prompts[0] and "Question: many MFA push prompts" in good.prompts[0]

    bad = Answerer(BM25(chunks), techniques, FakeLLM("Probably [T1556.006]."), k=3).ask("many MFA push prompts")
    assert not bad.grounded and bad.unsupported == ["T1556.006"]


def test_extractive_mode_cites_only_retrieved(corpus):
    techniques, _, chunks = corpus
    a = Answerer(BM25(chunks), techniques, None, k=2).ask("dump lsass memory")
    assert a.mode == "extractive" and a.grounded
    assert a.text.splitlines()[1].startswith("- [T1003.001] LSASS Memory:")


def test_build_prompt_numbers_context():
    p = build_prompt("q?", [Hit("T1", 1.0, "alpha"), Hit("T2", 0.5, "beta")])
    assert p.startswith("Context:\n[1] alpha\n\n[2] beta") and p.endswith("Question: q?")


def test_evaluate_metrics(corpus):
    _, procedures, chunks = corpus
    r = evaluate(BM25(chunks), procedures)
    assert r.n == 4 and r.recall[10] == 1.0
    assert 0 < r.mrr <= 1 and r.recall[1] <= r.recall[5] <= r.recall[10]
    assert r.parent_recall[5] >= r.recall[5]
    assert "| bm25 |" in to_markdown([r])


def test_cli_ask_and_eval(capsys, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert main(["--data", str(FIXTURE), "ask", "procdump lsass", "-k", "2"]) == 0
    out = capsys.readouterr().out
    assert "[T1003.001]" in out and "https://attack.mitre.org/techniques/T1003/001/" in out
    assert main(["--data", str(FIXTURE), "eval", "-n", "10"]) == 0
    assert "Recall@5" in capsys.readouterr().out
