"""Build a small spec-like PDF for parser tests."""
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle

FOOTER = "© ISO/IEC 2022 – All rights reserved"


def _footer(canvas, _doc) -> None:
    canvas.setFont("Helvetica", 8)
    canvas.drawCentredString(A4[0] / 2, 30, FOOTER)


def make_spec_pdf(path: Path) -> None:
    styles = getSampleStyleSheet()
    h, body = styles["Heading2"], styles["BodyText"]
    table = Table(
        [
            ["Field", "Type", "Semantics"],
            ["version", "uint(8)", "Box version, 0 or 1"],
            ["flags", "uint(24)", "Reserved, set to 0"],
        ],
        colWidths=[110, 110, 220],
        rowHeights=24,
    )
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.8, colors.black),
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story = [
        Paragraph("Foreword", h),
        Paragraph("This document specifies the file format for timed media. " * 3, body),
        PageBreak(),
        Paragraph("8.8.12 Track fragment decode time box", h),
        Paragraph("The tfdt box carries the baseMediaDecodeTime of the first sample "
                  "in the track fragment, expressed in the media timescale.", body),
        table,
        PageBreak(),
        Paragraph("8.8.12.1 Syntax", h),
        Paragraph("The syntax of the box is given by the following structure. " * 3, body),
    ]
    raw = path.with_suffix(".raw.pdf")
    SimpleDocTemplate(str(raw), pagesize=A4).build(
        story, onFirstPage=_footer, onLaterPages=_footer
    )

    writer = PdfWriter(clone_from=PdfReader(raw))
    writer.set_page_label(0, 0, style="/r")
    writer.set_page_label(1, 2, style="/D", start=1)
    writer.write(path)
    raw.unlink()


def make_pdf(path: Path, paragraphs: list[str]) -> None:
    """One-page PDF holding `paragraphs` as body text."""
    body = getSampleStyleSheet()["BodyText"]
    SimpleDocTemplate(str(path), pagesize=A4).build([Paragraph(p, body) for p in paragraphs])
