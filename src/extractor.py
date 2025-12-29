# src/extractor.py
from pathlib import Path
from typing import Optional
from bs4 import BeautifulSoup

class DocumentExtractor:
    def extract(self, path: str) -> str:
        path = Path(path)
        suffix = path.suffix.lower()

        if suffix == ".pdf":
            return self._extract_pdf(path)
        if suffix == ".docx":
            return self._extract_docx(path)
        if suffix in {".html", ".htm"}:
            return self._extract_html(path)
        if suffix == ".txt":
            return path.read_text(encoding="utf-8", errors="ignore")

        raise ValueError(f"Unsupported format: {suffix}")

    def _extract_pdf(self, path: Path) -> str:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\n".join(p.extract_text() or "" for p in reader.pages)

    def _extract_docx(self, path: Path) -> str:
        import docx
        doc = docx.Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs)

    def _extract_html(self, path: Path) -> str:
        html = path.read_text(encoding="utf-8", errors="ignore")
        soup = BeautifulSoup(html, "html.parser")
        return soup.get_text(separator="\n")
