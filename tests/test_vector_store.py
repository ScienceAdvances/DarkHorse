from langchain_core.embeddings import Embeddings

from rag.vector_store import VectorStoreService, chroma_conf


class DeterministicEmbeddings(Embeddings):
    @staticmethod
    def _vector(text: str) -> list[float]:
        return [float(len(text)), float(text.count("机器人")), 1.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def test_indexing_and_md5_deduplication(tmp_path, monkeypatch):
    data_path = tmp_path / "data"
    data_path.mkdir()
    (data_path / "knowledge.txt").write_text("扫地机器人需要定期清理主刷。", encoding="utf-8")

    monkeypatch.setitem(chroma_conf, "collection_name", "test-agent")
    monkeypatch.setitem(chroma_conf, "persist_directory", str(tmp_path / "chroma"))
    monkeypatch.setitem(chroma_conf, "md5_hex_store", str(tmp_path / "indexed_md5.txt"))
    monkeypatch.setitem(chroma_conf, "data_path", str(data_path))
    monkeypatch.setitem(chroma_conf, "allow_knowledge_file_type", [".txt"])

    service = VectorStoreService(embedding_model=DeterministicEmbeddings())

    assert service.load_document() == {"loaded": 1, "skipped": 0, "failed": 0}
    assert service.load_document() == {"loaded": 0, "skipped": 1, "failed": 0}
    assert service.get_retriever().invoke("机器人")
