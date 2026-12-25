"""
Standalone PDF redactor for Vercel serverless functions.
Adds watermark and footer to every page. No content removal.
Extracted from ai_enhanced_redactor.py — no Streamlit dependency.
"""

from __future__ import annotations

import io
import os
import sys
import gc
import logging
import time
import requests
from pathlib import Path
from typing import List, Tuple, Optional

from PIL import Image, ImageOps

logger = logging.getLogger("redactor")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


class _LazyFitz:
    """Load PyMuPDF only when a stamp actually runs in this process.

    The request handler launches a child for stamping. If this process has
    already loaded MuPDF, forking that child can corrupt the heap and abort
    the request after a successful stamp (seen as "free(): corrupted unsorted chunks").
    """

    _mod = None

    def __getattr__(self, name: str):
        mod = object.__getattribute__(self, "_mod")
        if mod is None:
            import fitz as mod
            object.__setattr__(self, "_mod", mod)
        return getattr(mod, name)


fitz = _LazyFitz()

# ---------------------------------------------------------------------------
# Branding configuration
# ---------------------------------------------------------------------------
DEFAULT_WATERMARK_TEXT = "Precon Factory\n(647) 956-4063"
DEFAULT_FOOTER_IMAGE_URL = "https://cfzuypbljirmibmxpabi.supabase.co/storage/v1/object/public/email-images/footer/footer%20precon%20factory.png"

FAHAD_WATERMARK_TEXT = "Fahad Javed\n(289) 536-9724"
FAHAD_FOOTER_IMAGE_URL = "https://images.preconfactory.com/storage/v1/object/public/rental-documents/1790030570491_0_new_footer_fj.png"
FAHAD_FOOTER_LOCAL_PATH = Path(__file__).resolve().parent.parent.parent / "assets" / "fahad_javed_footer.png"

GTA_LOWRISE_WATERMARK_TEXT = "GTA Lowrise\n(289) 536-9724"
GTA_LOWRISE_FOOTER_IMAGE_URL = "https://images.preconfactory.com/storage/v1/object/public/rental-documents/1794798498507_0_gta_lowrise_footer.png"
GTA_LOWRISE_FOOTER_LOCAL_PATH = Path(__file__).resolve().parent.parent.parent / "assets" / "gta_lowrise_footer.png"

JAY_TAANK_WATERMARK_TEXT = "Jay Taank Real Estate\n(289) 536-9724"
JAY_TAANK_FOOTER_IMAGE_URL = "https://images.preconfactory.com/storage/v1/object/public/rental-documents/1798218503062_0_Jay_Taank_footer.png"
JAY_TAANK_FOOTER_LOCAL_PATH = Path(__file__).resolve().parent.parent.parent / "assets" / "jay_taank_footer.png"

WATERMARK_OPACITY = 0.30
WATERMARK_ANGLE_DEGREES = 35
WATERMARK_FONT_FRACTION_OF_MIN_SIDE = 0.14


# ---------------------------------------------------------------------------
# Branding routing
# ---------------------------------------------------------------------------
def _normalize(text: str) -> str:
    return "".join(ch.lower() for ch in (text or "") if ch.isalnum())


def _is_fahad(path: str) -> bool:
    name = (path or "").split("/")[0]
    lower = name.lower()
    compact = _normalize(name)
    return "fahad" in lower or compact.startswith("fj")


def _is_jay_taank(path: str) -> bool:
    name = (path or "").split("/")[0]
    return "taank" in _normalize(name)


def _get_branding_config(project_folder_path: str):
    folder_path_lower = project_folder_path.lower()
    if "gta" in folder_path_lower and "lowrise" in folder_path_lower:
        return GTA_LOWRISE_WATERMARK_TEXT, GTA_LOWRISE_FOOTER_IMAGE_URL
    if _is_fahad(project_folder_path):
        return FAHAD_WATERMARK_TEXT, FAHAD_FOOTER_IMAGE_URL
    if _is_jay_taank(project_folder_path):
        return JAY_TAANK_WATERMARK_TEXT, JAY_TAANK_FOOTER_IMAGE_URL
    return DEFAULT_WATERMARK_TEXT, DEFAULT_FOOTER_IMAGE_URL


# ---------------------------------------------------------------------------
# Footer / watermark helpers
# ---------------------------------------------------------------------------
def _download_image_bytes(url: str) -> Optional[bytes]:
    try:
        resp = requests.get(
            url, timeout=20,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; PDFProcessor/1.0)",
                "Accept": "image/png,image/*,*/*;q=0.8",
                "Cache-Control": "no-cache",
            },
        )
        resp.raise_for_status()
        return resp.content
    except Exception as e:
        logger.error("Failed to download image from %s: %s", url, e)
        return None


_FOOTER_CACHE: dict = {}


def _load_footer_bytes(watermark_text: str, footer_image_url: str) -> Optional[bytes]:
    key = (watermark_text, footer_image_url)
    if key not in _FOOTER_CACHE:
        data = _read_footer_bytes(watermark_text, footer_image_url)
        if not data:
            return None
        _FOOTER_CACHE[key] = data
    return _FOOTER_CACHE[key]


def _read_footer_bytes(watermark_text: str, footer_image_url: str) -> Optional[bytes]:
    if watermark_text == FAHAD_WATERMARK_TEXT and FAHAD_FOOTER_LOCAL_PATH.exists():
        return FAHAD_FOOTER_LOCAL_PATH.read_bytes()
    if watermark_text == GTA_LOWRISE_WATERMARK_TEXT and GTA_LOWRISE_FOOTER_LOCAL_PATH.exists():
        return GTA_LOWRISE_FOOTER_LOCAL_PATH.read_bytes()
    if watermark_text == JAY_TAANK_WATERMARK_TEXT and JAY_TAANK_FOOTER_LOCAL_PATH.exists():
        return JAY_TAANK_FOOTER_LOCAL_PATH.read_bytes()
    return _download_image_bytes(footer_image_url)


def _font_candidates() -> List[str]:
    base = Path(__file__).resolve().parent
    candidates = [
        str(base / "fonts" / "DejaVuSans-Bold.ttf"),
        str(base / "fonts" / "DejaVuSans.ttf"),
    ]
    candidates.extend([
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ])
    return candidates


_FONT = None


def _load_font():
    global _FONT
    if _FONT is None:
        _FONT = _find_font()
    return _FONT


def _find_font():
    for path in _font_candidates():
        if not path or not os.path.isfile(path):
            continue
        try:
            return fitz.Font(fontfile=path)
        except Exception:
            try:
                with open(path, "rb") as fp:
                    return fitz.Font(fontbuffer=fp.read())
            except Exception:
                continue
    return fitz.Font("hebo")


def _watermark_lines(text: str) -> List[str]:
    return [ln.strip() for ln in text.replace("\r\n", "\n").split("\n") if ln.strip()]


def _apply_watermark(page, text: str, opacity: float, angle_deg: float):
    lines = _watermark_lines(text)
    if not lines:
        return
    font = _load_font()
    rect = page.rect
    w, h = rect.width, rect.height
    cx, cy = w / 2.0, h / 2.0
    fontsize = max(24.0, min(w, h) * float(WATERMARK_FONT_FRACTION_OF_MIN_SIDE))
    # A long brand name must stay on the page. Shrink only when the line is wider
    # than the shorter side; the existing shorter names are unchanged.
    longest = max((font.text_length(line, fontsize) for line in lines), default=0.0)
    limit = min(w, h) * 0.90
    if longest > limit > 0:
        fontsize = max(16.0, fontsize * (limit / longest))
    asc, desc = font.ascender, font.descender
    line_height = fontsize * (asc - desc) if (asc > desc and (asc - desc) > 0.01) else fontsize * 1.2
    span = (len(lines) - 1) * line_height
    y_first = cy - span / 2.0
    tw = fitz.TextWriter(rect)
    for i, line in enumerate(lines):
        lw = font.text_length(line, fontsize)
        tw.append(fitz.Point(cx - lw / 2.0, y_first + i * line_height), line, font=font, fontsize=fontsize)
    morph = (fitz.Point(cx, cy), fitz.Matrix(angle_deg))
    tw.write_text(page, color=(0, 0, 0), opacity=max(0.0, min(1.0, float(opacity))), overlay=True, morph=morph)


_FOOTER_SIZE: dict = {}


def _footer_pixel_size(footer_png: bytes) -> Tuple[int, int]:
    key = (len(footer_png), footer_png[:24])
    size = _FOOTER_SIZE.get(key)
    if size is None:
        with Image.open(io.BytesIO(footer_png)) as im:
            size = im.size
        _FOOTER_SIZE[key] = size
    return size


def _insert_footer(page, footer_png: Optional[bytes]):
    if not footer_png:
        return
    try:
        pw, ph = page.rect.width, page.rect.height
        iw, ih = _footer_pixel_size(footer_png)
        scale = pw / float(iw)
        th = ih * scale
        rect = fitz.Rect(0, ph - th, pw, ph)
        page.draw_rect(rect, color=(1, 1, 1), fill=(1, 1, 1), overlay=True)
        page.insert_image(rect, stream=footer_png, keep_proportion=True, overlay=True)
    except Exception as e:
        logger.warning("Failed to insert footer: %s", e)


# ---------------------------------------------------------------------------
# Broken-PDF repair
# ---------------------------------------------------------------------------
def _needs_repair(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "xref",
            "cannot find object",
            "code=7",
            "format error",
            "cannot open",
            "source object number out of range",
        )
    )


def _probe_pdf(data: bytes) -> bool:
    """True when MuPDF can open every page."""
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception:
        return False
    try:
        if doc.page_count < 1:
            return False
        # Reading page.rect is enough. get_contents() decompresses every
        # stream, which runs a large floorplan package out of memory.
        for i in range(doc.page_count):
            page = doc[i]
            if page.rect.width <= 0 or page.rect.height <= 0:
                return False
        return True
    except Exception:
        return False
    finally:
        doc.close()


def _repair_with_pikepdf(data: bytes) -> Optional[bytes]:
    import pikepdf

    out = io.BytesIO()
    with pikepdf.open(io.BytesIO(data), attempt_recovery=True) as pdf:
        pdf.save(out)
    fixed = out.getvalue()
    return fixed if len(fixed) > 100 and _probe_pdf(fixed) else None


def _repair_with_pypdf(data: bytes) -> Optional[bytes]:
    from pypdf import PdfReader, PdfWriter

    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
    except TypeError:
        reader = PdfReader(io.BytesIO(data))
    writer = PdfWriter()
    kept = 0
    for i, page in enumerate(reader.pages):
        try:
            writer.add_page(page)
            kept += 1
        except Exception as exc:
            logger.warning("Dropping unreadable page %s: %s", i + 1, exc)
    if kept < 1:
        return None
    out = io.BytesIO()
    writer.write(out)
    fixed = out.getvalue()
    return fixed if len(fixed) > 100 and _probe_pdf(fixed) else None


def _repair_by_raster(data: bytes) -> Optional[bytes]:
    """Last resort: redraw each readable page as an image."""
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        logger.warning("Raster open failed: %s", exc)
        return None
    out = fitz.open()
    kept = 0
    try:
        for i in range(doc.page_count):
            try:
                page = doc[i]
                longest = max(page.rect.width, page.rect.height) or 1
                zoom = min(2.0, 2400.0 / longest)
                zoom = max(0.6, zoom)
                pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
                new_page = out.new_page(width=page.rect.width, height=page.rect.height)
                new_page.insert_image(new_page.rect, stream=pix.tobytes("jpeg", jpg_quality=82))
                kept += 1
            except Exception as exc:
                logger.warning("Raster page %s failed: %s", i + 1, exc)
        if kept < 1:
            return None
        fixed = out.tobytes(garbage=1, deflate=True)
        return fixed if _probe_pdf(fixed) else None
    finally:
        out.close()
        doc.close()


def _repair_pdf(data: bytes) -> bytes:
    errors = []
    for name, fn in (
        ("pikepdf", _repair_with_pikepdf),
        ("pypdf", _repair_with_pypdf),
        ("raster", _repair_by_raster),
    ):
        try:
            fixed = fn(data)
            if fixed:
                logger.info("Repaired PDF with %s", name)
                return fixed
            errors.append(f"{name}: output still unreadable")
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            logger.warning("%s repair failed: %s", name, exc)
    raise RuntimeError("Could not repair PDF (" + "; ".join(errors) + ")")


# ---------------------------------------------------------------------------
# Manual white-out
# ---------------------------------------------------------------------------
MAX_WHITEOUTS = 1000


def parse_whiteouts(raw) -> List[dict]:
    """Validate boxes sent by the browser.

    Each box is {page, x0, y0, x1, y1}: a 0-based page index and corners as
    fractions (0..1) of the page as displayed, origin top-left.
    """
    if not raw:
        return []
    if isinstance(raw, str):
        import json
        raw = json.loads(raw)
    if not isinstance(raw, list):
        raise ValueError("whiteouts must be a list")
    boxes = []
    for item in raw[:MAX_WHITEOUTS]:
        try:
            page = int(item["page"])
            xs = sorted(min(1.0, max(0.0, float(item[k]))) for k in ("x0", "x1"))
            ys = sorted(min(1.0, max(0.0, float(item[k]))) for k in ("y0", "y1"))
        except (KeyError, TypeError, ValueError):
            continue
        if page < 0 or xs[1] - xs[0] < 0.002 or ys[1] - ys[0] < 0.002:
            continue
        boxes.append({"page": page, "x0": xs[0], "y0": ys[0], "x1": xs[1], "y1": ys[1]})
    return boxes


def parse_delete_pages(raw) -> List[int]:
    """0-based page numbers to drop, as shown in the browser."""
    if not raw:
        return []
    if isinstance(raw, str):
        import json
        raw = json.loads(raw)
    if not isinstance(raw, list):
        raise ValueError("delete_pages must be a list")
    pages = set()
    for item in raw[:5000]:
        try:
            page = int(item)
        except (TypeError, ValueError):
            continue
        if page >= 0:
            pages.add(page)
    return sorted(pages)


def _delete_pages(doc, pages: List[int]) -> int:
    drop = {p for p in pages if p < doc.page_count}
    if not drop:
        return 0
    keep = [p for p in range(doc.page_count) if p not in drop]
    if not keep:
        raise ValueError("You can't remove every page of a PDF")
    doc.select(keep)
    return len(drop)


def _sanitize_pdf(data: bytes) -> bytes:
    """Rewrite through pikepdf so MuPDF gets a clean file. Pricing packages from
    Excel/marketing tools often crash MuPDF on close without this."""
    try:
        import pikepdf

        out = io.BytesIO()
        with pikepdf.open(io.BytesIO(data), attempt_recovery=True) as pdf:
            pdf.save(out, recompress_flate=False)
        cleaned = out.getvalue()
        if len(cleaned) > 100 and cleaned[:5] == b"%PDF-":
            return cleaned
    except Exception as exc:
        logger.warning("PDF sanitize skipped: %s", exc)
    return data


def _apply_whiteouts(doc, whiteouts: List[dict]) -> int:
    by_page = {}
    for box in whiteouts:
        by_page.setdefault(box["page"], []).append(box)

    applied = 0
    for pno, boxes in by_page.items():
        if pno >= doc.page_count:
            continue
        page = doc[pno]
        visible = page.rect
        rects = []
        for b in boxes:
            shown = fitz.Rect(
                visible.x0 + b["x0"] * visible.width,
                visible.y0 + b["y0"] * visible.height,
                visible.x0 + b["x1"] * visible.width,
                visible.y0 + b["y1"] * visible.height,
            )
            rects.append(shown * page.derotation_matrix)
        # Rewriting images and line art is what crashes the PDF engine and
        # blows past the memory cap. Remove text, then paint white on top.
        if os.environ.get("PDF_SAFE_WHITEOUT") != "1":
            try:
                for rect in rects:
                    page.add_redact_annot(rect, fill=(1, 1, 1))
                page.apply_redactions(
                    images=fitz.PDF_REDACT_IMAGE_NONE,
                    graphics=fitz.PDF_REDACT_LINE_ART_NONE,
                )
            except Exception as exc:
                logger.warning("Redaction failed on page %s, covering instead: %s", pno + 1, exc)
                for annot in list(page.annots(types=[fitz.PDF_ANNOT_REDACT]) or []):
                    page.delete_annot(annot)
        # A white box on top guarantees the area is blank even if the
        # underlying content could not be removed.
        for rect in rects:
            page.draw_rect(rect, color=None, fill=(1, 1, 1), overlay=True)
        applied += len(rects)
    return applied


def _stamp_pdf(
    data: bytes,
    watermark_text: str,
    footer_png: Optional[bytes],
    include_footer: bool,
    whiteouts: Optional[List[dict]] = None,
    delete_pages: Optional[List[int]] = None,
) -> bytes:
    """Everything happens in memory; the server's temporary disk is too small for site plans."""
    source = _sanitize_pdf(data)
    doc = fitz.open(stream=source, filetype="pdf")
    try:
        # Box page numbers refer to the original pages, so white out before deleting.
        if whiteouts:
            count = _apply_whiteouts(doc, whiteouts)
            logger.info("Applied %s white-out area(s)", count)
        removed = _delete_pages(doc, delete_pages or [])
        if removed:
            logger.info("Removed %s page(s)", removed)
        for page_num, page in enumerate(doc):
            _apply_watermark(page, watermark_text, WATERMARK_OPACITY, WATERMARK_ANGLE_DEGREES)
            if include_footer:
                _insert_footer(page, footer_png)
            # Trim the decoded-image cache occasionally. Clearing it on every
            # page forces the footer to be decoded again for the next page.
            if (page_num + 1) % 25 == 0:
                fitz.TOOLS.store_shrink(50)
                gc.collect()
        # Recompressing a large package is what blows the memory cap. Modest
        # files can be compressed; content streams only, images stay as they are.
        rewrite = bool(whiteouts or removed)
        deflate = (not rewrite) and len(source) <= 25_000_000
        return doc.tobytes(
            garbage=1 if rewrite else 0,
            deflate=deflate,
            deflate_images=False,
            deflate_fonts=False,
        )
    finally:
        # close() aborts on some marketing PDFs after a good tobytes(). Never
        # let teardown hide a successful stamp; the worker also os._exit(0).
        try:
            doc.close()
        except Exception:
            pass
        del doc


# ---------------------------------------------------------------------------
# Images → one PDF, so white-out / watermark / footer stay on one path
# ---------------------------------------------------------------------------
MAX_IMAGE_EDGE = 4096
MAX_IMAGE_PAGES = 100

_IMAGE_EXTS = {
    ".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".apng", ".gif", ".webp",
    ".bmp", ".dib", ".tif", ".tiff", ".heic", ".heif", ".avif", ".svg",
    ".ico", ".cur", ".jxl",
}
_HEIF_BRANDS = {b"heic", b"heix", b"heif", b"hevc", b"mif1", b"msf1", b"avif", b"avis"}
_heif_ready = False


def _enable_heif() -> None:
    """Turn on HEIC/AVIF in Pillow when the optional decoder is installed."""
    global _heif_ready
    if _heif_ready:
        return
    _heif_ready = True
    try:
        from pillow_heif import register_heif_opener
        register_heif_opener()
    except Exception:
        logger.info("HEIC/AVIF decoder is not installed; those files are converted in the browser")


def _looks_like_svg(data: bytes) -> bool:
    sample = data[:4000].lstrip().lower()
    if sample.startswith(b"<svg"):
        return True
    if sample.startswith((b"<?xml", b"<!doctype")) and b"<svg" in sample:
        return True
    return False


def file_kind(data: bytes, name: str = "") -> str:
    """'pdf', 'image', or 'unknown' from the file header, then the extension."""
    if not data:
        return "unknown"
    if data[:5] == b"%PDF-":
        return "pdf"
    if data[:3] == b"\xff\xd8\xff":
        return "image"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image"
    if data[:2] == b"BM":
        return "image"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "image"
    if data[:4] == b"\x00\x00\x01\x00":
        return "image"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image"
    if len(data) >= 12 and data[4:8] == b"ftyp" and data[8:12].lower() in _HEIF_BRANDS:
        return "image"
    if _looks_like_svg(data):
        return "image"
    ext = os.path.splitext(name or "")[1].lower()
    if ext in _IMAGE_EXTS:
        return "image"
    return "unknown"


def _flatten_image(im: Image.Image) -> Image.Image:
    """Apply the camera orientation and paint any transparency onto white."""
    im = ImageOps.exif_transpose(im)
    if im.mode == "RGB":
        return im
    rgba = im.convert("RGBA")
    bg = Image.new("RGB", rgba.size, (255, 255, 255))
    bg.paste(rgba, mask=rgba.getchannel("A"))
    return bg


def image_bytes_to_pdf(data: bytes) -> bytes:
    """Wrap an image in a PDF page per frame. The picture fills each page.

    White-out boxes are fractions of the page, so they land on the same place
    the browser showed. TIFF keeps every page; everything else uses the first
    frame, which is the frame the browser previews.
    """
    if not data:
        raise ValueError("Image was empty")
    _enable_heif()

    if _looks_like_svg(data):
        try:
            import cairosvg
            data = cairosvg.svg2png(bytestring=data, output_width=MAX_IMAGE_EDGE)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Could not read this SVG ({exc})") from exc

    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception as exc:
        raise ValueError(
            "Could not read this image. JPG, PNG, WEBP, GIF, BMP, TIFF, HEIC, AVIF and SVG work."
        ) from exc

    is_tiff = (im.format or "").upper() == "TIFF"
    try:
        count = im.n_frames if is_tiff else 1
    except Exception:
        count = 1
    if count > MAX_IMAGE_PAGES:
        im.close()
        raise ValueError(f"This image has too many pages (limit is {MAX_IMAGE_PAGES})")

    doc = fitz.open()
    try:
        for index in range(count):
            im.seek(index)
            flat = _flatten_image(im.copy())
            if max(flat.size) > MAX_IMAGE_EDGE:
                flat.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE), Image.Resampling.LANCZOS)
            if flat.width < 1 or flat.height < 1:
                raise ValueError(f"Image page {index + 1} has no size")
            buf = io.BytesIO()
            flat.save(buf, format="JPEG", quality=92, optimize=True)
            page = doc.new_page(width=flat.width, height=flat.height)
            page.insert_image(page.rect, stream=buf.getvalue())
        if doc.page_count < 1:
            raise ValueError("Image had no pages")
        logger.info("Converted image to a %s-page PDF", doc.page_count)
        return doc.tobytes(deflate=True, garbage=4)
    finally:
        doc.close()
        im.close()


# ---------------------------------------------------------------------------
# Backup stamper. Used when MuPDF aborts on a file. No MuPDF in this path.
# ---------------------------------------------------------------------------
def _overlay_pdf(width: float, height: float, lines: List[str], boxes: List[dict], footer_png: Optional[bytes]) -> bytes:
    from reportlab.pdfgen import canvas
    from reportlab.lib.colors import Color, white
    from reportlab.lib.utils import ImageReader

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(width, height))
    c.setFillColor(white)
    for box in boxes:
        x = box["x0"] * width
        y = (1.0 - box["y1"]) * height
        c.rect(
            x,
            y,
            max(0.0, box["x1"] - box["x0"]) * width,
            max(0.0, box["y1"] - box["y0"]) * height,
            fill=1,
            stroke=0,
        )
    if footer_png:
        try:
            iw, ih = _footer_pixel_size(footer_png)
            th = ih * (width / float(iw)) if iw else 0
            if th > 0:
                c.rect(0, 0, width, th, fill=1, stroke=0)
                c.drawImage(
                    ImageReader(io.BytesIO(footer_png)),
                    0,
                    0,
                    width=width,
                    height=th,
                    preserveAspectRatio=True,
                    mask="auto",
                    anchor="s",
                )
        except Exception as exc:
            logger.warning("Backup footer skipped: %s", exc)
    if lines:
        fontsize = max(24.0, min(width, height) * float(WATERMARK_FONT_FRACTION_OF_MIN_SIDE))
        longest = max((c.stringWidth(line, "Helvetica-Bold", fontsize) for line in lines), default=0.0)
        limit = min(width, height) * 0.90
        if longest > limit > 0:
            fontsize = max(16.0, fontsize * (limit / longest))
        c.saveState()
        c.setFillColor(Color(0, 0, 0, alpha=WATERMARK_OPACITY))
        c.translate(width / 2.0, height / 2.0)
        c.rotate(WATERMARK_ANGLE_DEGREES)
        c.setFont("Helvetica-Bold", fontsize)
        line_height = fontsize * 1.2
        y = ((len(lines) - 1) * line_height) / 2.0
        for line in lines:
            c.drawCentredString(0, y, line)
            y -= line_height
        c.restoreState()
    c.save()
    return buf.getvalue()


def _stamp_without_mupdf(
    data: bytes,
    project_folder_path: str,
    include_footer: bool,
    whiteouts: Optional[List[dict]],
    delete_pages: Optional[List[int]],
) -> bytes:
    """Watermark, footer, white boxes and page deletes without MuPDF."""
    from pypdf import PdfReader, PdfWriter

    watermark_text, footer_url = _get_branding_config(project_folder_path)
    footer_png = _load_footer_bytes(watermark_text, footer_url) if include_footer else None
    lines = _watermark_lines(watermark_text)
    drop = set(delete_pages or [])
    boxes_by_page: dict = {}
    for box in whiteouts or []:
        boxes_by_page.setdefault(int(box["page"]), []).append(box)

    reader = PdfReader(io.BytesIO(data), strict=False)
    if not reader.pages:
        raise ValueError("Uploaded file was empty")
    keep = [i for i in range(len(reader.pages)) if i not in drop]
    if not keep:
        raise ValueError("You can't remove every page of a PDF")

    writer = PdfWriter()
    for index in keep:
        page = reader.pages[index]
        try:
            page.transfer_rotation_to_content()
        except Exception:
            pass
        width = float(page.mediabox.width)
        height = float(page.mediabox.height)
        if width <= 1 or height <= 1:
            writer.add_page(page)
            continue
        overlay = PdfReader(
            io.BytesIO(_overlay_pdf(width, height, lines, boxes_by_page.get(index, []), footer_png))
        )
        page.merge_page(overlay.pages[0])
        writer.add_page(page)
    out = io.BytesIO()
    writer.write(out)
    stamped = out.getvalue()
    logger.info(
        "Stamped %.1f MB without MuPDF (%s white-out, %s page(s) removed)",
        len(data) / 1e6,
        len(whiteouts or []),
        len(drop & set(range(len(reader.pages)))),
    )
    return stamped


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def _pdf_file_ok(path: str) -> bool:
    try:
        if not os.path.isfile(path) or os.path.getsize(path) < 100:
            return False
        with open(path, "rb") as handle:
            return handle.read(5) == b"%PDF-"
    except Exception:
        return False


def _run_stamp_child(data: bytes, job: dict, safe: bool) -> bytes:
    """Stamp in a child process. A native crash then fails this file, not the server."""
    import json
    import subprocess
    import tempfile

    api_dir = str(Path(__file__).resolve().parent.parent)
    worker = str(Path(__file__).resolve().parent / "stamp_worker.py")
    with tempfile.TemporaryDirectory(prefix="stamp-") as folder:
        src = os.path.join(folder, "in.pdf")
        dst = os.path.join(folder, "out.pdf")
        with open(src, "wb") as handle:
            handle.write(data)
        payload = dict(job)
        payload.update({"src": src, "dst": dst, "api_dir": api_dir, "safe": safe})
        env = os.environ.copy()
        env["PDF_STAMP_WORKER"] = "1"
        if safe:
            env["PDF_SAFE_WHITEOUT"] = "1"
        proc = subprocess.run(
            [sys.executable, worker, json.dumps(payload)],
            capture_output=True,
            timeout=300,
            env=env,
            start_new_session=True,
        )
        # MuPDF often aborts while exiting AFTER writing a good file. Keep it.
        if _pdf_file_ok(dst):
            if proc.returncode not in (0, None):
                err = (proc.stderr or b"").decode("utf-8", "replace").strip()
                logger.warning(
                    "Stamp worker exited %s after writing a PDF (%s); keeping the file",
                    proc.returncode,
                    err[-120:] if err else "no stderr",
                )
            with open(dst, "rb") as handle:
                return handle.read()
        err = (proc.stderr or b"").decode("utf-8", "replace").strip()
        logger.warning("Stamp worker exited %s: %s", proc.returncode, (err or "no stderr")[-300:])
        if err.startswith("ValueError:"):
            raise ValueError(err.split(":", 1)[1].strip())
        # Exit 1 is also how an abort is reported after the worker catches SIGABRT.
        raise MemoryError(err[-300] or "native crash")


def _stamp_isolated(
    data: bytes,
    project_folder_path: str,
    include_footer: bool,
    whiteouts: Optional[List[dict]],
    delete_pages: Optional[List[int]],
) -> bytes:
    job = {
        "path": project_folder_path,
        "footer": include_footer,
        "whiteouts": whiteouts or [],
        "delete_pages": delete_pages or [],
    }
    try:
        return _run_stamp_child(data, job, safe=False)
    except MemoryError:
        logger.warning("PDF engine crashed; retrying with cover-only white-out")
        try:
            return _run_stamp_child(data, job, safe=True)
        except MemoryError:
            logger.warning("MuPDF aborted on this PDF; stamping with the backup tool")
            return _stamp_without_mupdf(
                data, project_folder_path, include_footer, whiteouts, delete_pages
            )


def process_pdf_bytes(
    data: bytes,
    project_folder_path: str = "",
    include_footer: bool = True,
    whiteouts: Optional[List[dict]] = None,
    delete_pages: Optional[List[int]] = None,
) -> bytes:
    """White out requested areas, drop deleted pages, then add watermark (and optional footer) to every page."""
    # Files this size fit in a child process. A crash there comes back as an
    # error instead of killing the server, which the page was calling "out of memory".
    if os.environ.get("PDF_STAMP_WORKER") != "1" and len(data) <= 32_000_000:
        try:
            stamped = _stamp_isolated(data, project_folder_path, include_footer, whiteouts, delete_pages)
            logger.info("Processed %.1f MB in a separate step", len(data) / 1e6)
            return stamped
        except Exception as exc:
            if "No space left" in str(exc) or isinstance(exc, OSError):
                logger.warning("Child stamp unavailable (%s); stamping in-process", exc)
            else:
                raise

    start = time.time()
    if not data:
        raise ValueError("Uploaded file was empty")

    watermark_text, footer_url = _get_branding_config(project_folder_path)
    footer_png = _load_footer_bytes(watermark_text, footer_url) if include_footer else None
    if include_footer and not footer_png:
        logger.error("Footer image could not be loaded")

    # Open the file once. A separate readability scan was a second full read
    # of packages that are hundreds of megabytes.
    try:
        result = _stamp_pdf(data, watermark_text, footer_png, include_footer, whiteouts, delete_pages)
    except Exception as exc:
        if not _needs_repair(exc):
            raise
        logger.warning("Stamp failed (%s), repairing and retrying", exc)
        repaired = _repair_pdf(data)
        result = _stamp_pdf(repaired, watermark_text, footer_png, include_footer, whiteouts, delete_pages)
    finally:
        footer_png = None
        gc.collect()

    logger.info("Processed %.1f MB in %.2fs", len(data) / 1e6, time.time() - start)
    return result
