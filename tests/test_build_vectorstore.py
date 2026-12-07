import pandas as pd
from langchain_core.documents import Document
from unittest.mock import MagicMock

from scripts import build_vectorstore as build


def test_create_documents():
    df = pd.DataFrame([{
        "uid": "123",
        "title": "Concert de jazz",
        "description": "Un concert en plein air",
        "long_description": "Une soirée musicale",
        "conditions": "Entrée libre",
        "keywords": "jazz, musique",
        "city": "Tours",
        "department": "Indre-et-Loire",
        "address": "Place Plumereau",
        "date_begin": "2026-12-10",
        "date_end": "2026-12-10",
        "category": "Musique"
    }])

    documents = build.create_documents(df)

    assert len(documents) == 1
    assert isinstance(documents[0], Document)
    assert documents[0].metadata["uid"] == "123"
    assert documents[0].metadata["title"] == "Concert de jazz"
    assert documents[0].metadata["city"] == "Tours"
    assert "jazz, musique" in documents[0].page_content


def test_split_documents():
    document = Document(
        page_content=("Un événement culturel à Tours. " * 100),
        metadata={"uid": "123", "title": "Concert"}
    )

    chunks = build.split_documents([document])

    assert len(chunks) > 1
    assert all(isinstance(chunk, Document) for chunk in chunks)
    assert all(chunk.metadata["uid"] == "123" for chunk in chunks)


def test_build_vectorstore(monkeypatch, tmp_path):
    chunks = [
        Document(
            page_content="Concert de jazz à Tours",
            metadata={"uid": "123"}
        )
    ]

    fake_vectorstore = MagicMock()
    fake_embeddings = MagicMock()

    monkeypatch.setattr(
        build,
        "HuggingFaceEmbeddings",
        lambda **kwargs: fake_embeddings
    )

    monkeypatch.setattr(
        build,
        "FAISS",
        MagicMock(from_documents=lambda **kwargs: fake_vectorstore)
    )

    monkeypatch.setattr(build, "VECTORSTORE_DIR", tmp_path / "faiss_test")

    result = build.build_vectorstore(chunks)

    assert result is fake_vectorstore
    fake_vectorstore.save_local.assert_called_once_with(
        str(tmp_path / "faiss_test")
    )
    assert (tmp_path / "faiss_test").is_dir()
