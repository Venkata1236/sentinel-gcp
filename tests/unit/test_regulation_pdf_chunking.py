"""Regulation-PDF chunking: body text is captured, the table of contents,
running headers and page numbers are not, and wrapped cross-references are
not mistaken for headings. Builds a small PDF on the fly — no network."""
import re

import pymupdf
import pytest

from ingestion.chunk_and_embed import _extract_numbered_sections_from_pdf, chunk_pdf_regulation

HEADER = "Guideline for good clinical practice (GCP) E6(R3)"


def _page(doc, lines, page_no, total):
    page = doc.new_page()
    y = 50
    for text in [HEADER, "EMA/CHMP/ICH/135/1995", f"Page {page_no}/{total}", *lines]:
        page.insert_text((50, y), text, fontsize=9)
        y += 14


@pytest.fixture
def reg_pdf(tmp_path):
    doc = pymupdf.open()
    total = 6
    _page(doc, ["Cover page of the guideline", "Step 5"], 1, total)
    _page(doc, ["Table of contents",
                "3.13 Safety assessment and reporting ........................ 40",
                "3.13.1 Safety assessment ........................ 40",
                "3.13.2 Safety reporting ........................ 41"], 2, total)
    _page(doc, ["3.13 Safety assessment and reporting",
                "The sponsor is responsible for the ongoing safety evaluation of the",
                "investigational product(s) throughout the trial."], 3, total)
    _page(doc, ["3.13.1 Safety assessment",
                "The sponsor should promptly notify all concerned investigators of find-",
                "ings that could adversely affect the safety of participants, see sections",
                "1.2.3 and 1.4.9), and the regulatory authorities as required."], 4, total)
    _page(doc, ["3.13.2 Safety reporting",
                "(a) The sponsor should submit to the regulatory authority(ies) safety",
                "updates and periodic reports as required by applicable requirements."], 5, total)
    _page(doc, ["10.", "Roles and responsibilities in clinical trials should be clear and",
                "documented appropriately in the trial records."], 6, total)
    path = tmp_path / "reg.pdf"
    doc.save(path)
    return path


def test_sections_captured_with_body_text(reg_pdf):
    sections = dict(_extract_numbered_sections_from_pdf(reg_pdf))
    assert list(sections) == ["3.13", "3.13.1", "3.13.2", "10"]
    assert "submit to the regulatory authority(ies) safety updates" in sections["3.13.2"]
    assert "findings that could adversely affect" in sections["3.13.1"]  # hyphenation re-joined


def test_toc_headers_and_page_numbers_excluded(reg_pdf):
    text = " ".join(t for _, t in _extract_numbered_sections_from_pdf(reg_pdf))
    assert not re.search(r"\.{6,}", text)
    assert HEADER not in text and "EMA/CHMP" not in text
    assert not re.search(r"Page \d+/\d+", text)
    assert "Cover page" not in text


def test_wrapped_cross_reference_is_not_a_heading(reg_pdf):
    refs = [r for r, _ in _extract_numbered_sections_from_pdf(reg_pdf)]
    assert "1.2.3" not in refs


def test_chunks_carry_citation_and_jurisdiction(reg_pdf):
    chunks = chunk_pdf_regulation(reg_pdf, "ICH E6(R3) GCP", "ICH")
    assert chunks and all(c.regulation_source == "ICH E6(R3) GCP" and c.jurisdiction == "ICH" for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
