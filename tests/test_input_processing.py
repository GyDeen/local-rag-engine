"""Verify the typed filter contract between input parsing and retrieval."""

from unittest.mock import Mock

import pytest

from rag_engine.engine.parse_input.input_processing import (
    PreparedQuery,
    prepare_retrieval,
)
from rag_engine.engine.retrieve import retrieve_evidence
from rag_storage.models import SearchFilters


def test_free_form_preparation_needs_only_question_text():
    question = "How do I restart the worker?\n"
    prepared = prepare_retrieval(question)
    assert prepared == PreparedQuery(question)

    filters = SearchFilters({"product": "North"})
    assert prepare_retrieval(question, filters=filters).metadata_filter is filters

    with pytest.raises(ValueError, match="Question must contain nonempty text"):
        prepare_retrieval(" \n")


def test_preparation_requires_question_text():
    with pytest.raises(ValueError, match="Question must contain nonempty text"):
        prepare_retrieval({"code": "alarm"})


def test_custom_values_create_explicit_database_filters():
    from rag_storage.chroma import ChromaDatabaseAdapter

    filters = SearchFilters({"product": "kettle", "retired": False})
    assert ChromaDatabaseAdapter._extract_filters(filters) == {
        "$and": [
            {
                "$or": [
                    {"attr_product": {"$eq": "kettle"}},
                    {"attr_product": {"$contains": "kettle"}},
                ]
            },
            {
                "$or": [
                    {"attr_retired": {"$eq": False}},
                    {"attr_retired": {"$contains": False}},
                ]
            },
        ]
    }


def test_retrieval_passes_prepared_filters_directly_to_database():
    filters = SearchFilters({"machine_type": "MX7", "see_also": "G01"})
    embedder = Mock()
    embedder.encode.return_value.tolist.return_value = [1.0, 0.0]
    database = Mock(spec=["search"])
    database.search.return_value = []

    result = retrieve_evidence(
        query_text="Worker fault",
        embedder=embedder,
        database=database,
        reranker="none",
        filters=filters,
    )
    assert result.evidence == []
    assert database.search.call_args.kwargs["filters"] is filters
