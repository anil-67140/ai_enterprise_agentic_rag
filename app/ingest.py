import sys
from pathlib import Path

from app.store import build


def read(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".txt" or ext == ".md":
        return path.read_text(encoding="utf-8", errors="ignore")
    if ext in (".html", ".htm"):
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(path.read_bytes(), "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return soup.get_text("\n", strip=True)
    if ext == ".pdf":
        from pypdf import PdfReader

        return "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
    if ext == ".docx":
        from docx import Document

        doc = Document(path)
        rows = [" | ".join(c.text for c in r.cells) for t in doc.tables for r in t.rows]
        return "\n".join([p.text for p in doc.paragraphs] + rows)
    if ext == ".pptx":
        from pptx import Presentation

        return "\n".join(s.text_frame.text for sl in Presentation(path).slides for s in sl.shapes if s.has_text_frame)
    return ""


def chunk(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    """Never exceeds size; prefers to cut at a line break; neighbours overlap."""
    text, out, start = text.strip(), [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind("\n", start + size // 2, end)
            end = cut if cut != -1 else end
        out.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
    return [c for c in out if c]


def main(folder: str = "data") -> None:
    chunks = [
        {"source": f.name, "text": c}
        for f in sorted(Path(folder).rglob("*")) if f.is_file()
        for c in chunk(read(f))
    ]
    if not chunks:
        sys.exit(f"No readable documents in {folder}/")
    build(chunks)
    print(f"Indexed {len(chunks)} chunks from {len({c['source'] for c in chunks})} files")


if __name__ == "__main__":
    main(*sys.argv[1:2])
