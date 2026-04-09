import re
import warnings
from pathlib import Path

import ebooklib
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from ebooklib import epub

from chapter_seeker.models import Chapter

# Suppress BeautifulSoup warning about parsing XML documents with the HTML parser
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

MIN_CHAPTER_TEXT_CHARS = 150

# epub:type values that indicate structural/non-content items
_SKIP_EPUB_TYPES = {"toc", "cover", "nav", "landmarks", "lot", "loi", "loa", "lov"}


def parse_epub(path: Path) -> tuple[list[Chapter], str]:
    """Parse an EPUB file and return (chapters, full_text).

    Iterates the EPUB spine in reading order. Each spine item becomes a Chapter
    with char_offset/char_end pointing into the concatenated full_text string.
    Items with fewer than MIN_CHAPTER_TEXT_CHARS characters of text are included
    but marked with empty text so downstream code can flag them as 'skipped'.

    Chapter titles are resolved from the NCX table of contents when available,
    falling back to H1/H2 tags, then filename stem.
    """
    book = epub.read_epub(str(path), options={"ignore_ncx": False})

    id_to_item: dict[str, ebooklib.epub.EpubItem] = {
        item.id: item for item in book.get_items()
    }

    # Build filename → title map from NCX (most reliable source for chapter names)
    ncx_titles = _parse_ncx_titles(book)

    chapters: list[Chapter] = []
    full_text_parts: list[str] = []
    char_cursor = 0
    chapter_index = 0

    for idref, _linear in book.spine:
        item = id_to_item.get(idref)
        if item is None:
            continue
        if item.media_type not in ("application/xhtml+xml", "text/html"):
            continue
        if _is_structural_item(item):
            continue

        text = _extract_text_from_item(item)

        # Resolve title: NCX > H1/H2 tag > filename stem
        filename = Path(item.file_name).name if item.file_name else ""
        title = (
            ncx_titles.get(filename)
            or _infer_title_from_html(item)
            or Path(item.file_name).stem
            or f"Chapter {chapter_index + 1}"
        )

        if len(text) < MIN_CHAPTER_TEXT_CHARS:
            text = ""  # stub — will be flagged as 'skipped' downstream

        char_start = char_cursor
        char_end = char_cursor + len(text)

        chapters.append(Chapter(
            index=chapter_index,
            title=title,
            text=text,
            char_offset=char_start,
            char_end=char_end,
        ))
        full_text_parts.append(text)
        char_cursor = char_end
        chapter_index += 1

    full_text = "".join(full_text_parts)
    return chapters, full_text


def _parse_ncx_titles(book: epub.EpubBook) -> dict[str, str]:
    """Extract filename → title mapping from the NCX table of contents."""
    titles: dict[str, str] = {}
    for item in book.get_items():
        if item.media_type != "application/x-dtbncx+xml":
            continue
        try:
            soup = BeautifulSoup(item.get_content(), "lxml-xml")
            for nav_point in soup.find_all("navPoint"):
                label = nav_point.find("navLabel")
                content = nav_point.find("content")
                if label and content:
                    text = label.get_text(strip=True)
                    src = content.get("src", "")
                    # src may include fragment (#anchor) — strip it
                    filename = Path(src.split("#")[0]).name
                    if filename and text:
                        titles[filename] = text
        except Exception:
            pass
    return titles


def _is_structural_item(item: ebooklib.epub.EpubItem) -> bool:
    """Return True if the item is a navigation/structural page to be skipped."""
    try:
        content = item.get_content().decode("utf-8", errors="replace")
    except Exception:
        return False

    soup = BeautifulSoup(content, "lxml")

    for tag in soup.find_all(True):
        epub_type = tag.get("epub:type", "") or tag.get("epub_type", "")
        if any(t in _SKIP_EPUB_TYPES for t in epub_type.split()):
            return True

    name = (item.file_name or "").lower()
    if any(nav in name for nav in ("nav.", "toc.", "ncx")):
        if soup.find("nav") is not None:
            return True

    return False


def _extract_text_from_item(item: ebooklib.epub.EpubItem) -> str:
    """Extract plain text from an EPUB HTML item."""
    try:
        content = item.get_content().decode("utf-8", errors="replace")
    except Exception:
        return ""

    soup = BeautifulSoup(content, "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()

    text = soup.get_text(separator=" ")
    return re.sub(r"\s+", " ", text).strip()


def _infer_title_from_html(item: ebooklib.epub.EpubItem) -> str | None:
    """Try to extract a chapter title from H1/H2/H3 tags in the HTML."""
    try:
        content = item.get_content().decode("utf-8", errors="replace")
        soup = BeautifulSoup(content, "lxml")
        for tag_name in ("h1", "h2", "h3"):
            heading = soup.find(tag_name)
            if heading:
                title = heading.get_text(separator=" ").strip()
                if title:
                    return title
    except Exception:
        pass
    return None
