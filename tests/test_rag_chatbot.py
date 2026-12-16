from types import SimpleNamespace
from unittest.mock import patch

import pytest

import scripts.rag_chatbot as rag


def make_document(title="Concert à Tours"):
    return SimpleNamespace(
        metadata={
            "title": title,
            "date_begin": "2027-01-15",
            "city": "Tours",
            "address": "Place Plumereau"
        },
        page_content="Un événement musical ouvert au public."
    )


def test_build_context():
    document = make_document()

    context = rag.build_context([document])

    assert "Concert à Tours" in context
    assert "2027-01-15" in context
    assert "Tours" in context
    assert "Place Plumereau" in context
    assert "événement musical" in context


def test_build_context_empty():
    assert rag.build_context([]) == ""


def test_ask_chatbot():
    document = make_document()

    class FakeVectorstore:
        def similarity_search(self, question, k):
            assert question == "Je cherche un concert à Tours"
            assert k == 50
            return [document]

    class FakeLLM:
        def invoke(self, prompt):
            assert "Concert à Tours" in prompt
            assert "Je cherche un concert à Tours" in prompt
            return SimpleNamespace(
                content="Un concert est proposé à Tours le 15 décembre 2026."
            )

    answer, documents = rag.ask_chatbot(
        "Je cherche un concert à Tours",
        FakeVectorstore(),
        FakeLLM()
    )

    assert "concert" in answer.lower()
    assert documents == [document]


def test_ask_chatbot_without_documents():
    class FakeVectorstore:
        def similarity_search(self, question, k):
            return []

    class FakeLLM:
        def invoke(self, prompt):
            pytest.fail("Le LLM ne doit pas être appelé sans document.")

    answer, documents = rag.ask_chatbot(
        "Que me proposes-tu ?",
        FakeVectorstore(),
        FakeLLM()
    )

    assert answer == (
        "Je n'ai trouvé aucun événement correspondant "
        "aux critères demandés dans les données disponibles."
    )
    assert documents == []


def test_ask_chatbot_ollama_error():
    document = make_document()

    class FakeVectorstore:
        def similarity_search(self, question, k):
            return [document]

    class FakeLLM:
        def invoke(self, prompt):
            raise RuntimeError("Erreur de connexion à Ollama")

    with pytest.raises(RuntimeError, match="Erreur de connexion à Ollama"):
        rag.ask_chatbot(
            "Concert à Tours",
            FakeVectorstore(),
            FakeLLM()
        )


def test_create_llm():
    with patch.object(rag, "ChatNVIDIA") as mock_llm:
        rag.create_llm()

        mock_llm.assert_called_once_with(
            model="nvidia/nemotron-3.5-lightning-30b-a3b",
            temperature=0,
            max_completion_tokens=8192
        )



def test_load_vectorstore():
    fake_embeddings = object()
    fake_vectorstore = object()

    with patch.object(
        rag,
        "HuggingFaceEmbeddings",
        return_value=fake_embeddings
    ) as mock_embeddings, patch.object(
        rag.FAISS,
        "load_local",
        return_value=fake_vectorstore
    ) as mock_load:

        result = rag.load_vectorstore()

    mock_embeddings.assert_called_once_with(
        model_name=rag.EMBEDDING_MODEL
    )
    mock_load.assert_called_once_with(
        str(rag.VECTORSTORE_DIR),
        fake_embeddings,
        allow_dangerous_deserialization=True
    )
    assert result is fake_vectorstore


def test_is_exposition_independent_of_event_date():
    document = SimpleNamespace(
        metadata={
            "uid": "12832092",
            "title": "Exposition - Stanley Greene, le parti de la révolte",
            "date_begin": "2026-12-04 13:00:00+00:00",
            "category": "",
            "keywords": ""
        },
        page_content="Présentation du travail photographique de Stanley Greene."
    )

    assert rag.is_exposition(document) is True
