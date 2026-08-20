import hashlib
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

from utils.logger_handler import logger


def get_file_md5_hex(filepath: str) -> str | None:
    path = Path(filepath)
    if not path.is_file():
        logger.error("[md5计算]路径%s不是有效文件", path)
        return None

    md5_obj = hashlib.md5()
    try:
        with path.open("rb") as file_obj:
            while chunk := file_obj.read(4096):
                md5_obj.update(chunk)
        return md5_obj.hexdigest()
    except OSError:
        logger.exception("计算文件%s的md5失败", path)
        return None


def listdir_with_allowed_type(path: str, allowed_types: tuple[str, ...]) -> tuple[str, ...]:
    directory = Path(path)
    if not directory.is_dir():
        logger.error("[listdir_with_allowed_type]%s不是文件夹", directory)
        return ()

    normalized_types = tuple(
        suffix.lower() if suffix.startswith(".") else f".{suffix.lower()}"
        for suffix in allowed_types
    )
    return tuple(
        str(item)
        for item in sorted(directory.iterdir())
        if item.is_file() and item.suffix.lower() in normalized_types
    )


def pdf_loader(filepath: str, passwd: str | bytes | None = None) -> list[Document]:
    reader = PdfReader(filepath, password=passwd)
    documents = []
    for page_number, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": str(Path(filepath).resolve()), "page": page_number},
                )
            )
    return documents


def txt_loader(filepath: str) -> list[Document]:
    path = Path(filepath)
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return []
    return [Document(page_content=text, metadata={"source": str(path.resolve())})]
