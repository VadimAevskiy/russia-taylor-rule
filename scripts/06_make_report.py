#!/usr/bin/env python
"""Script 06. Generate a LaTeX report and compile it to PDF.

Usage
-----
    python scripts/06_make_report.py

The script assembles a LaTeX source file that mirrors the structure of
Chapter 2 of the thesis. Every numerical value is read from the
estimation pickle, the tables under `results/tables/`, and the
forecast log under `results/logs/`. The source is written to
`results/report/chapter_2.tex`. If a LaTeX toolchain (`latexmk` or
`pdflatex`) is available the PDF is compiled to
`results/report/chapter_2.pdf`.
"""
from __future__ import annotations

from pathlib import Path

from taylor_rule_ru.reporting.latex_report import build_tex, compile_pdf
from taylor_rule_ru.utils.logging import get_logger

logger = get_logger(__name__, log_file="results/logs/06_report.log")


def main() -> None:
    tex_path = build_tex()
    logger.info("Wrote LaTeX source to %s", tex_path)
    pdf_path = compile_pdf(tex_path)
    if pdf_path is None:
        logger.warning(
            "LaTeX toolchain not found or compilation failed. The source is at %s. "
            "Install texlive-latex-recommended and texlive-latex-extra to build the PDF.",
            tex_path,
        )
    else:
        logger.info("Compiled PDF to %s", pdf_path)


if __name__ == "__main__":
    main()
