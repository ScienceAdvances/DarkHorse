from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from model.factory import get_embedding_model
from utils.config_handler import chroma_conf
from utils.file_handler import (
    get_file_md5_hex,
    listdir_with_allowed_type,
    pdf_loader,
    txt_loader,
)
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


class VectorStoreService:
    def __init__(self, embedding_model: Embeddings | None = None):
        persist_directory = Path(get_abs_path(chroma_conf["persist_directory"]))
        persist_directory.mkdir(parents=True, exist_ok=True)

        self.vector_store = Chroma(
            collection_name=chroma_conf["collection_name"],
            embedding_function=embedding_model or get_embedding_model(),
            persist_directory=str(persist_directory),
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_conf["chunk_size"],
            chunk_overlap=chroma_conf["chunk_overlap"],
            separators=chroma_conf["separators"],
            length_function=len,
        )

    def get_retriever(self):
        return self.vector_store.as_retriever(search_kwargs={"k": chroma_conf["k"]})

    @staticmethod
    def _get_file_documents(path: str) -> list[Document]:
        suffix = Path(path).suffix.lower()
        if suffix == ".txt":
            return txt_loader(path)
        if suffix == ".pdf":
            return pdf_loader(path)
        return []

    def load_document(self) -> dict[str, int]:
        """读取知识文件、切片并写入向量库，返回本次处理统计。"""
        md5_store = Path(get_abs_path(chroma_conf["md5_hex_store"]))
        md5_store.parent.mkdir(parents=True, exist_ok=True)
        processed_hashes = (
            {line.strip() for line in md5_store.read_text(encoding="utf-8").splitlines() if line.strip()}
            if md5_store.exists()
            else set()
        )
        stats = {"loaded": 0, "skipped": 0, "failed": 0}

        allowed_files = listdir_with_allowed_type(
            get_abs_path(chroma_conf["data_path"]),
            tuple(chroma_conf["allow_knowledge_file_type"]),
        )

        for path in allowed_files:
            md5_hex = get_file_md5_hex(path)
            if not md5_hex:
                stats["failed"] += 1
                continue
            if md5_hex in processed_hashes:
                logger.info("[加载知识库]%s内容已经存在知识库内，跳过", path)
                stats["skipped"] += 1
                continue

            try:
                documents = self._get_file_documents(path)
                split_documents = self.splitter.split_documents(documents) if documents else []
                if not split_documents:
                    logger.warning("[加载知识库]%s内没有有效文本内容，跳过", path)
                    stats["skipped"] += 1
                    continue

                self.vector_store.add_documents(split_documents)
                with md5_store.open("a", encoding="utf-8") as file_obj:
                    file_obj.write(md5_hex + "\n")
                processed_hashes.add(md5_hex)
                stats["loaded"] += 1
                logger.info("[加载知识库]%s内容加载成功", path)
            except Exception:
                stats["failed"] += 1
                logger.exception("[加载知识库]%s加载失败", path)

        return stats


if __name__ == "__main__":
    service = VectorStoreService()
    print(service.load_document())
