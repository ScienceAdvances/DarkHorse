from pathlib import Path

from utils.file_handler import listdir_with_allowed_type, pdf_loader, txt_loader


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_text_and_pdf_loaders_return_documents():
    text_documents = txt_loader(str(PROJECT_ROOT / "data" / "维护保养.txt"))
    pdf_documents = pdf_loader(str(PROJECT_ROOT / "data" / "扫地机器人100问.pdf"))

    assert text_documents and text_documents[0].page_content.strip()
    assert pdf_documents and pdf_documents[0].page_content.strip()
    assert pdf_documents[0].metadata["page"] == 0


def test_allowed_file_filter_is_case_insensitive(tmp_path):
    (tmp_path / "demo.TXT").write_text("demo", encoding="utf-8")
    (tmp_path / "ignore.csv").write_text("demo", encoding="utf-8")

    result = listdir_with_allowed_type(str(tmp_path), (".txt", ".pdf"))

    assert result == (str(tmp_path / "demo.TXT"),)
    assert listdir_with_allowed_type(str(tmp_path / "missing"), (".txt",)) == ()
