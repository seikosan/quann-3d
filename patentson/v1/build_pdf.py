#!/usr/bin/env python3
"""Build the 'patentson' patent PDF from the markdown source.

Reads patentson/patent_v1.md, renders a filing-style DOCX (A4, Times New
Roman 12pt, justified body, centered equations, bordered tables, page
numbers in the footer), then converts it to PDF via LibreOffice headless.

Usage:  python3 patentson/build_pdf.py
"""
from __future__ import annotations

import os
import re
import subprocess
from typing import List, Tuple

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "patent_v1.md")
DOCX = os.path.join(HERE, "patent_v1.docx")
PDF = os.path.join(HERE, "patent_v1.pdf")
SOFFICE = "/opt/homebrew/bin/soffice"

FONT = "Times New Roman"
BODY_PT = 12

# Inline tokens: **bold** and `code` only. Single-asterisk math symbols
# (k*, w*, A_{c*,w*}) are NOT emphasis in this document, so plain '*' is
# left literal to avoid mangling them.
INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+?`)")


# ---------------------------------------------------------------------------
# markdown block parsing
# ---------------------------------------------------------------------------
def is_equation(s: str) -> bool:
    """Heuristic: short math line (no paragraph number, not a sentence)."""
    if len(s) > 110:
        return False
    if s.startswith(("[", "(", ">", "|", "**")) or s[0].isdigit():
        return False
    if s.endswith(":") or s.endswith("."):
        return False
    return any(ch in s for ch in ("=", "\u2190", "\u2208", "\u2282", "<"))


def parse_blocks(md: str) -> List[Tuple[str, object]]:
    """Split markdown into blocks: h1/h2/h3, p, eq, list, table, hr."""
    lines = md.split("\n")
    blocks: List[Tuple[str, object]] = []
    i, n = 0, len(lines)
    while i < n:
        raw = lines[i]
        s = raw.strip()
        if not s:
            i += 1
            continue
        if s.startswith("```"):
            j = i + 1
            while j < n and not lines[j].strip().startswith("```"):
                j += 1
            i = j + 1
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", s)
        if m:
            blocks.append((f"h{len(m.group(1))}", m.group(2).strip()))
            i += 1
            continue
        if re.match(r"^-{3,}$", s):
            blocks.append(("hr", None))
            i += 1
            continue
        if s.startswith("|"):
            buf: List[str] = []
            while i < n and lines[i].strip().startswith("|"):
                buf.append(lines[i].strip())
                i += 1
            blocks.append(("table", buf))
            continue
        if re.match(r"^\s*[-*]\s+", raw):
            items: List[Tuple[int, str]] = []
            while i < n and re.match(r"^\s*[-*]\s+", lines[i]):
                indent = len(lines[i]) - len(lines[i].lstrip(" "))
                level = 1 if indent >= 2 else 0
                text = re.sub(r"^[-*]\s+", "", lines[i].strip())
                items.append((level, text))
                i += 1
            blocks.append(("list", items))
            continue
        # paragraph (single logical line in this source; gather just in case)
        buf = [s]
        i += 1
        while (
            i < n
            and lines[i].strip()
            and not re.match(r"^(#{1,6}\s|\||-{3,}$)", lines[i].strip())
            and not re.match(r"^\s*[-*]\s+", lines[i])
        ):
            buf.append(lines[i].strip())
            i += 1
        text = " ".join(buf)
        blocks.append(("eq" if is_equation(text) else "p", text))
    return blocks


# ---------------------------------------------------------------------------
# docx rendering helpers
# ---------------------------------------------------------------------------
def add_runs(par, text: str, base_bold: bool = False, base_italic: bool = False,
             size: float = BODY_PT, color: RGBColor | None = None) -> None:
    """Add runs to a paragraph, honoring **bold** and `code` tokens."""
    for tok in INLINE.split(text):
        if not tok:
            continue
        bold, italic, code = base_bold, base_italic, False
        t = tok
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            bold, t = True, tok[2:-2]
        elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            code, t = True, tok[1:-1]
        r = par.add_run(t)
        r.font.name = "Courier New" if code else FONT
        r.font.size = Pt(size)
        r.bold = bold
        r.italic = italic
        if color:
            r.font.color.rgb = color


def whole_line_italic(text: str) -> Tuple[str, bool]:
    """A line that is exactly *...* (two asterisks) is fully italic."""
    if text.startswith("*") and text.endswith("*") and text.count("*") == 2:
        return text[1:-1], True
    return text, False


def add_title(doc: Document, text: str) -> None:
    par = doc.add_paragraph()
    pf = par.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.space_before = Pt(0)
    pf.space_after = Pt(8)
    pf.line_spacing = 1.15
    add_runs(par, text, base_bold=True, size=14)


def add_subtitle(doc: Document, text: str) -> None:
    par = doc.add_paragraph()
    pf = par.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.space_after = Pt(4)
    add_runs(par, text, size=12)


def add_note(doc: Document, text: str) -> None:
    par = doc.add_paragraph()
    pf = par.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.space_after = Pt(10)
    add_runs(par, text, size=11, color=RGBColor(0x40, 0x40, 0x40))


def add_heading(doc: Document, text: str, level: int) -> None:
    par = doc.add_paragraph()
    pf = par.paragraph_format
    pf.keep_with_next = True
    if level == 2:
        pf.space_before = Pt(18)
        pf.space_after = Pt(8)
    else:
        pf.space_before = Pt(12)
        pf.space_after = Pt(6)
    pf.line_spacing = 1.15
    add_runs(par, text, base_bold=True, size=BODY_PT)


def add_body(doc: Document, text: str, center: bool = False) -> None:
    text, ital = whole_line_italic(text)
    par = doc.add_paragraph()
    pf = par.paragraph_format
    pf.space_after = Pt(6)
    pf.line_spacing = 1.15
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.JUSTIFY
    add_runs(par, text, base_italic=ital)


def add_equation(doc: Document, text: str) -> None:
    par = doc.add_paragraph()
    pf = par.paragraph_format
    pf.space_before = Pt(4)
    pf.space_after = Pt(8)
    pf.line_spacing = 1.15
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_runs(par, text)


def add_list(doc: Document, items: List[Tuple[int, str]]) -> None:
    for level, text in items:
        par = doc.add_paragraph()
        pf = par.paragraph_format
        pf.left_indent = Cm(0.75 + 0.75 * level)
        pf.first_line_indent = Cm(-0.4)
        pf.space_after = Pt(2)
        pf.line_spacing = 1.15
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        bullet = "\u2022  " if level == 0 else "\u2013  "
        add_runs(par, bullet + text)


def add_table(doc: Document, rows: List[str]) -> None:
    parsed: List[List[str]] = []
    for r in rows:
        cells = [c.strip() for c in r.strip("|").split("|")]
        if all(re.match(r"^:?-{2,}:?$", c) for c in cells):
            continue
        parsed.append(cells)
    if not parsed:
        return
    ncols = max(len(r) for r in parsed)
    table = doc.add_table(rows=len(parsed), cols=ncols)
    table.style = "Table Grid"
    for ri, row in enumerate(parsed):
        for ci in range(ncols):
            cell = table.cell(ri, ci)
            cell.text = ""
            par = cell.paragraphs[0]
            par.paragraph_format.space_after = Pt(2)
            par.paragraph_format.line_spacing = 1.1
            txt = row[ci] if ci < len(row) else ""
            add_runs(par, txt, base_bold=(ri == 0), size=10.5)
    # small spacer after the table
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(2)


def add_hr(doc: Document) -> None:
    par = doc.add_paragraph()
    pf = par.paragraph_format
    pf.space_before = Pt(4)
    pf.space_after = Pt(12)
    pPr = par._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "000000")
    pBdr.append(bottom)
    pPr.append(pBdr)


def add_footer_page_number(doc: Document) -> None:
    par = doc.sections[0].footer.paragraphs[0]
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = par.add_run()
    run.font.name = FONT
    run.font.size = Pt(10)
    fld1 = OxmlElement("w:fldChar")
    fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld2 = OxmlElement("w:fldChar")
    fld2.set(qn("w:fldCharType"), "end")
    run._r.append(fld1)
    run._r.append(instr)
    run._r.append(fld2)


# ---------------------------------------------------------------------------
# document assembly
# ---------------------------------------------------------------------------
def build_docx(blocks: List[Tuple[str, object]]) -> Document:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.5)
    sec.bottom_margin = Cm(2.5)
    sec.left_margin = Cm(2.5)
    sec.right_margin = Cm(2.5)

    st = doc.styles["Normal"]
    st.font.name = FONT
    st.font.size = Pt(BODY_PT)

    add_footer_page_number(doc)

    in_title = False
    first_hr_done = False
    for kind, payload in blocks:
        if kind == "h1":
            in_title = True
            add_title(doc, str(payload))
        elif kind == "h2":
            in_title = False
            add_heading(doc, str(payload), 2)
        elif kind in ("h3", "h4", "h5", "h6"):
            in_title = False
            add_heading(doc, str(payload), 3)
        elif kind == "hr":
            in_title = False
            if not first_hr_done:
                add_hr(doc)
                first_hr_done = True
        elif kind == "p":
            add_body(doc, str(payload), center=in_title)
        elif kind == "eq":
            add_equation(doc, str(payload))
        elif kind == "list":
            add_list(doc, payload)
        elif kind == "table":
            add_table(doc, payload)

    cp = doc.core_properties
    cp.title = "System and Method for Producing Task Outputs and Explanation Data from a Geometric Point Cloud (v1)"
    cp.subject = "Patent Application Specification"
    return doc


def to_pdf(docx_path: str, outdir: str) -> None:
    subprocess.run(
        [SOFFICE, "--headless", "--convert-to", "pdf", "--outdir", outdir, docx_path],
        check=True,
        capture_output=True,
        timeout=300,
    )


def main() -> None:
    with open(SRC, "r", encoding="utf-8") as f:
        md = f.read()
    blocks = parse_blocks(md)
    doc = build_docx(blocks)
    doc.save(DOCX)
    print(f"DOCX yazildi: {DOCX} ({len(blocks)} blok)")
    to_pdf(DOCX, HERE)
    print(f"PDF  yazildi: {PDF}")


if __name__ == "__main__":
    main()
