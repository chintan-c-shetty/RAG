"""Retrieval building blocks without services: RRF, multi-query parsing, follow-up rewriting."""

import pytest

from rag_workbench.core import build
from rag_workbench.retrieval import Hit
from rag_workbench.services.memory import Turn
from rag_workbench.services.retrieval import condense_question, generate_answer


def hit(chunk_id, score, **meta):
    return Hit(chunk_id=chunk_id, text=f"text {chunk_id}", score=score, metadata=meta)


class ScriptedLLM:
    def __init__(self, reply="", fail=False):
        self.reply, self.fail, self.prompts = reply, fail, []

    def generate(self, prompt, system=None):
        self.prompts.append((prompt, system))
        if self.fail:
            raise RuntimeError("llm down")
        return self.reply


# ---------- RRF ----------


def test_rrf_prefers_chunks_found_by_more_queries_and_ranked_higher():
    results = [
        [hit("A", 0.80), hit("B", 0.70), hit("C", 0.60)],   # query 0
        [hit("B", 0.75), hit("A", 0.65)],                    # query 1
        [hit("A", 0.50), hit("D", 0.90)],                    # query 2
    ]
    ranked = build("reranker", "rrf").rerank("q", results, top_n=3)
    assert [h.chunk_id for h in ranked] == ["A", "B", "D"]
    a = ranked[0]
    assert a.found_by == [0, 1, 2]
    assert a.score == 0.80  # confidence = best similarity over the queries
    assert a.rank_score == pytest.approx(1 / 61 + 1 / 62 + 1 / 61)


def test_rrf_keeps_one_copy_per_chunk():
    results = [[hit("A", 0.5)], [hit("A", 0.9)], [hit("A", 0.7)]]
    [only] = build("reranker", "rrf").rerank("q", results, top_n=5)
    assert (only.chunk_id, only.score, only.found_by) == ("A", 0.9, [0, 1, 2])


# ---------- multi-query ----------


def test_multi_query_keeps_question_first_and_cleans_lines():
    llm = ScriptedLLM('1. annual leave days\n2) "vacation allowance"\n- How many leave days?\n\n* holidays per year\nextra')
    queries = build("query_transform", "multi_query", llm=llm).transform("How many leave days?", 3)
    # numbering/quotes stripped, duplicate of the question dropped, capped at 3 extra
    assert queries == ["How many leave days?", "annual leave days", "vacation allowance", "holidays per year"]


def test_multi_query_falls_back_to_the_question_when_the_llm_fails():
    assert build("query_transform", "multi_query", llm=ScriptedLLM(fail=True)).transform("q?", 3) == ["q?"]
    assert build("query_transform", "none").transform("q?", 3) == ["q?"]


# ---------- follow-ups ----------


def test_condense_uses_history_and_is_skipped_without_it():
    llm = ScriptedLLM("What is the sick leave policy?")
    turns = [Turn("How many leave days?", "Twenty [1].")]
    assert condense_question("and sick leave?", turns, llm=llm) == "What is the sick leave policy?"
    assert "User: How many leave days?" in llm.prompts[0][0]

    silent = ScriptedLLM("unused")
    assert condense_question("first question", [], llm=silent) == "first question"
    assert silent.prompts == []  # no LLM call without history


@pytest.mark.parametrize("reply", ["", "x" * 1000])
def test_condense_ignores_empty_or_rambling_rewrites(reply):
    assert condense_question("and sick leave?", [Turn("q", "a")], llm=ScriptedLLM(reply)) == "and sick leave?"


# ---------- answer ----------


def test_answer_numbers_sources_and_skips_llm_when_nothing_found():
    llm = ScriptedLLM("Twenty days [1].")
    hits = [hit("A", 0.8, filename="hr.pdf", page_number=3), hit("B", 0.6, filename="hr.pdf", page_number=4)]
    assert generate_answer("leave?", hits, llm=llm) == "Twenty days [1]."
    prompt, system = llm.prompts[0]
    assert "[1] (hr.pdf, page 3)\ntext A" in prompt and "[2] (hr.pdf, page 4)" in prompt
    assert "ONLY the numbered sources" in system

    silent = ScriptedLLM("unused")
    assert generate_answer("leave?", [], llm=silent) == "I couldn't find this in the documents."
    assert silent.prompts == []
