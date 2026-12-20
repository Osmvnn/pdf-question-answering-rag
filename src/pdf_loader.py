from pypdf import PdfReader
from pathlib import Path


def ocr_page(pdf, number):
    """Read a scanned page with Tesseract; "" when OCR is not installed (system package tesseract-ocr)."""
    try:
        import pypdfium2
        import pytesseract

        image = pypdfium2.PdfDocument(pdf)[number - 1].render(scale=2).to_pil()  # ~144 dpi
        return pytesseract.image_to_string(image, lang="eng+deu").strip()
    except Exception:  # Missing package or binary, or an unreadable page: treat the page as blank.
        return ""


def extract_pages_from_pdf(pdf, filename=None, max_pages=None):
    """Keep physical PDF page numbers (1-based), including gaps for blank pages.

    Pages without a text layer (scans) are read with OCR when it is available.
    """
    name = filename or (str(pdf) if isinstance(pdf, (str, Path)) else getattr(pdf, "name", "document.pdf"))
    reader = PdfReader(pdf)
    if max_pages and len(reader.pages) > max_pages:
        raise ValueError(f"The PDF has {len(reader.pages)} pages; the limit is {max_pages}.")
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip() or ocr_page(pdf, number)
        if text:
            pages.append({"text": text, "filename": Path(name).name, "page": number})
    return pages
