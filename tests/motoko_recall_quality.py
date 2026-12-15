"""Adversarial recall evaluation through production retrieval/prompt assembly."""

import copy
import json
import os
from unittest import mock

from motoko_core.recall_eval import score_retrieval_observation


def test_recall_measurements_distinguish_failures(m):
    fixture = m.retrieval_eval_fixtures()[-3]
    good = [{"kind": "chunk", "path": "/synthetic/sample-notes/decisions.org"}]
    evidence = "CASE-719 LANTERN-4826"
    observed = score_retrieval_observation(fixture, evidence, good)
    assert observed["evidence_status"] == "pass"
    assert observed["answer_correctness"]["status"] == "not-evaluated"
    assert observed["prompt_packing"]["status"] == "not-evaluated"
    wrong_answer = score_retrieval_observation(fixture, evidence, good, packed_text=evidence, answer="LANTERN-4286")
    assert wrong_answer["status"] == "fail" and "answer-use" in wrong_answer["failure_classes"]
    dropped = score_retrieval_observation(fixture, evidence, good, packed_text="unrelated context")
    assert "prompt-packing" in dropped["failure_classes"]
    ranked = score_retrieval_observation(fixture, evidence, [{"kind": "chunk", "path": "archive.org"}] + good)
    assert ranked["reciprocal_rank"] == 0.5 and "ranking" in ranked["failure_classes"]
    forbidden = score_retrieval_observation(fixture, evidence + " LANTERN-4286", good)
    assert "forbidden-evidence" in forbidden["failure_classes"]
    counterfeit = score_retrieval_observation(fixture, evidence, [{"kind": "chunk", "path": "old-decisions.org"}])
    assert "evidence-recall" in counterfeit["failure_classes"]


def test_recall_eval_is_deterministic_and_exceeds_budgets(m):
    def no_model(*args, **kwargs):
        raise AssertionError("deterministic evaluation called a model")

    with mock.patch.multiple(m, call_model=no_model, quiet_model=no_model,
                             embed_texts_for_retrieval=no_model, rerank_documents_for_retrieval=no_model), \
            mock.patch.dict(os.environ, {"MOTOKO_VECTOR_RERANK": "1", "MOTOKO_SPAN_MODEL_MAX_CHUNKS": "12"}):
        before = dict(os.environ)
        result = m.run_retrieval_eval()
        assert dict(os.environ) == before, "evaluation mutated foreground model settings"
    assert result["status"] == "pass", result
    for fixture, row in zip(m.retrieval_eval_fixtures(), result["fixtures"]):
        if "among-distractors" in fixture["id"]:
            files, chunks, _chars = m.retrieval_limits(fixture["query"])
            assert len(fixture["files"]) > max(files, chunks)
            assert row["reciprocal_rank"] == 1.0
            assert row["chunk_source_count"] < row["corpus_file_count"]
        assert row["answer_correctness"]["status"] == "not-evaluated"


def test_recall_final_prompt_and_scope(m):
    from motoko_eval import isolated_state, write_current_index_fixture

    with isolated_state() as tmp:
        root = tmp / "allowed"
        root.mkdir()
        other = tmp / "other"
        other.mkdir()
        fixture = copy.deepcopy(m.retrieval_eval_fixtures()[-3])
        # Materialize deliberately supplied fixture bytes under the approved
        # source root, then use ordinary index loading and prompt construction.
        for row in fixture["files"]:
            row["path"] = str(root / row["path"].rsplit("/", 1)[-1])
            (root / row["path"].rsplit("/", 1)[-1]).write_text(row["content"])
        index = m.synthetic_retrieval_eval_index(fixture)
        index["root"] = str(root)
        index["id"] = "recall-quality-current"
        write_current_index_fixture(m, index)
        m.add_allowed_dir(str(root))
        m.add_allowed_dir(str(other))
        conv = m.new_conversation("Evidence evaluation")
        # This is the retained legacy prompt-assembly baseline. The general
        # engine runs these same adversarial corpora in conversation_evidence_test.
        conv["context_profile"] = "legacy"
        conv["context_items"] = [m.context_item_from_index(index)]
        scope = {"roots": [str(root)]}
        # Force ordinary assembly to use deterministic retrieval while retaining
        # real source loading, scope selection, context lanes, and prompt text.
        with mock.patch.dict(os.environ, {"MOTOKO_VECTOR_RETRIEVAL": "0", "MOTOKO_VECTOR_RERANK": "0",
                                         "MOTOKO_SPAN_EMBEDDING": "0", "MOTOKO_SPAN_RERANK": "0"}):
            messages, sources = m.build_messages(conv, fixture["query"], project_scope=scope)
            packed = "\n".join(row["content"] for row in messages)
            observation = score_retrieval_observation(fixture, packed, sources, packed_text=packed)
            assert observation["status"] == "pass", observation
            narrowed, scoped_sources = m.build_messages(conv, fixture["query"], project_scope={"roots": [str(other)]})
            assert "LANTERN-4826" not in "\n".join(row["content"] for row in narrowed)
            assert not any(row.get("kind") == "chunk" for row in scoped_sources)
            # A removed index must not survive in the already-attached context.
            m.index_path(index["id"]).unlink()
            missing, missing_sources = m.build_messages(conv, fixture["query"], project_scope=scope)
            assert "LANTERN-4826" not in "\n".join(row["content"] for row in missing)
            assert not any(row.get("kind") == "chunk" for row in missing_sources)


def test_recall_corrections_and_feedback_are_not_truth(m):
    from motoko_eval import isolated_state

    with isolated_state():
        conv = m.new_conversation("Review room")
        conv["context_profile"] = "legacy"
        m.add_memory("The room for review is Birch-12.", source="synthetic", importance=5)
        memory = m.load_memories()[0]
        prompt, _ = m.build_system_prompt_and_sources(conv, "room for review")
        assert "Birch-12" in prompt
        m.edit_memory_text(memory["id"], "The room for review is Cedar-37.")
        prompt, _ = m.build_system_prompt_and_sources(conv, "room for review")
        assert "Cedar-37" in prompt and "Birch-12" not in prompt
        m.forget_memory_text(memory["id"])
        prompt, _ = m.build_system_prompt_and_sources(conv, "room for review")
        assert "Cedar-37" not in prompt and "Birch-12" not in prompt
        feedback = {"id": "seed", "rating": "up", "user_prompt": "room for review",
                    "assistant_reply": "wrong answer", "sources": []}
        with mock.patch.object(m, "read_response_feedback_rows", return_value=[feedback]):
            row = m.feedback_retrieval_eval_rows()[0]
        assert row["ground_truth_status"] == "unreviewed-seed"
        assert row["answer_correctness"] == "not-evaluated"
