"""The Unicode tokenizer, and BM25, highlights and routing on non-English text."""

from __future__ import annotations

import pytest

from neuralsearch import settings as cfg
from neuralsearch.api.results import highlight, query_terms
from neuralsearch.dense.encoder import SPECS
from neuralsearch.hybrid.router import query_features
from neuralsearch.lexical.bm25 import BM25Config, BM25Index, tokenize
from neuralsearch.lexical.tokenizer import normalize, word_spans
from neuralsearch.models import PINNED_REVISIONS


@pytest.mark.parametrize(
    "text",
    [
        "Heart-Attack, ASPIRIN! aspirin_50mg",
        "The 2 patients took 500 mg of drug-X; results: p<0.05.",
        "Refunds within 30 days (see section 4.2)",
    ],
)
def test_both_modes_agree_on_english(text):
    assert tokenize(text, mode="unicode") == tokenize(text, mode="ascii")


def test_accents_case_and_width_fold():
    assert tokenize("Café naïve STRASSE Straße \uff21\uff22\uff23 ﬁle") == [
        "cafe",
        "naive",
        "strasse",
        "strasse",
        "abc",
        "file",
    ]
    assert normalize("Ångström") == "angstrom"


def test_ascii_mode_keeps_the_old_behaviour():
    assert tokenize("café naïve", mode="ascii") == ["caf", "na", "ve"]
    assert tokenize("नमस्ते", mode="ascii") == []


def test_other_scripts_stay_whole():
    # Devanagari vowel signs and the virama are part of the word.
    assert tokenize("नमस्ते संसार") == ["नमस्ते", "संसार"]
    assert tokenize("Поиск ДОКУМЕНТОВ") == ["поиск", "документов"]
    assert tokenize("البحث عن المستندات") == ["البحث", "عن", "المستندات"]


def test_cjk_is_cut_into_pairs():
    assert tokenize("搜索引擎") == ["搜索", "索引", "引擎"]
    assert tokenize("字") == ["字"]
    # Latin inside Chinese text stays a word of its own.
    assert tokenize("使用GraphRAG搜索") == ["使用", "graphrag", "搜索"]


def test_min_len_and_unknown_mode():
    assert tokenize("a bb ccc", min_len=2) == ["bb", "ccc"]
    with pytest.raises(ValueError, match="unknown tokenizer"):
        tokenize("x", mode="klingon")  # type: ignore[arg-type]


def test_word_spans_point_into_the_original_text():
    text = "Le Café, नमस्ते!"
    spans = list(word_spans(text))
    assert [text[a:b] for a, b, _ in spans] == ["Le", "Café", "नमस्ते"]
    assert spans[1][2] == ["cafe"]


def test_bm25_finds_nepali_and_chinese_documents():
    ids = ["np", "zh", "en"]
    texts = ["नेपालको राजधानी काठमाडौं हो", "搜索引擎使用倒排索引", "The capital of Nepal"]
    unicode_index = BM25Index().build(ids, texts)
    assert unicode_index.search("काठमाडौं", top_k=1)[0][0] == "np"
    assert unicode_index.search("倒排索引", top_k=1)[0][0] == "zh"
    assert unicode_index.search("Nepal capital", top_k=1)[0][0] == "en"

    ascii_index = BM25Index(BM25Config(tokenizer="ascii")).build(ids, texts)
    assert ascii_index.search("काठमाडौं", top_k=1) == []


def test_bm25_matches_accented_and_plain_spellings():
    index = BM25Index().build(["a", "b"], ["un café au lait", "tea"])
    assert index.search("cafe", top_k=1)[0][0] == "a"


def test_highlights_work_outside_english():
    hits = highlight("Le café est ouvert. Le thé aussi.", "cafe")
    assert hits and {hits[0]["text"][a:b] for a, b in hits[0]["spans"]} == {"café"}

    text = "काठमाडौं नेपालको राजधानी हो"
    hits = highlight(text, "राजधानी")
    assert {hits[0]["text"][a:b] for a, b in hits[0]["spans"]} == {"राजधानी"}

    assert query_terms("搜索引擎") == {"搜索", "索引", "引擎"}
    long_text = "前言" * 200 + "搜索引擎" + "结论" * 200
    snippet = highlight(long_text, "搜索引擎", width=40)[0]
    assert "搜索引擎" in snippet["text"]
    assert len(snippet["text"]) <= 40 + 2 * 24
    assert [snippet["text"][a:b] for a, b in snippet["spans"]] == ["搜索引擎"]


def test_router_counts_words_in_any_script():
    assert query_features("नेपालको राजधानी के हो?", [])["tokens"] == 4
    assert query_features("who founded Acme", [])["question_word"] == "who"


def test_tokenizer_setting_and_multilingual_model():
    assert cfg.value("NEURALSEARCH_TOKENIZER", {}) == "unicode"
    assert cfg.value("NEURALSEARCH_TOKENIZER", {"NEURALSEARCH_TOKENIZER": "ASCII"}) == "ascii"
    with pytest.raises(ValueError):
        cfg.value("NEURALSEARCH_TOKENIZER", {"NEURALSEARCH_TOKENIZER": "nope"})

    spec = SPECS["multilingual-e5-small"]
    assert spec.hf_name == "intfloat/multilingual-e5-small"
    assert spec.query_prefix == "query: " and spec.passage_prefix == "passage: "
    assert spec.hf_name in PINNED_REVISIONS
