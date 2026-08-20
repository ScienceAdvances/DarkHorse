from rag.vector_store import VectorStoreService


def main() -> None:
    stats = VectorStoreService().load_document()
    print(
        "知识库处理完成："
        f"新增 {stats['loaded']} 个文件，"
        f"跳过 {stats['skipped']} 个文件，"
        f"失败 {stats['failed']} 个文件。"
    )


if __name__ == "__main__":
    main()
