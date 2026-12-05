"""Assemble the GitHub Pages site in docs/.

docs/index.html (the blog post) is written by hand. This script copies in the
things generated elsewhere so the site never drifts from the results:
  - paper figures, rendered from their vector PDFs at 2x for screens
  - the paper PDF
  - the interactive results explorer (frontend/)

Run after `python paper/make_figures.py`, `python frontend/build_data.py`
and building the paper.
"""
import shutil
from pathlib import Path

import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "docs"
FIGS = ["fig_tails", "fig_hardness", "fig_resume_sift1m", "fig_resume_glove100", "fig_conformal", "fig_certificate", "fig_churn"]


def main():
    out = SITE / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for name in FIGS:
        pdf = pdfium.PdfDocument(str(ROOT / "paper" / "figures" / f"{name}.pdf"))
        pdf[0].render(scale=200 / 72).to_pil().save(out / f"{name}.png", optimize=True)
        print("figure", name)

    shutil.copy2(ROOT / "paper" / "main.pdf", SITE / "vectorproof.pdf")

    exp = SITE / "explorer"
    if exp.exists():
        shutil.rmtree(exp)
    shutil.copytree(ROOT / "frontend", exp, ignore=shutil.ignore_patterns("build_data.py", "__pycache__"))

    (SITE / ".nojekyll").touch()
    print("site ready in", SITE)


if __name__ == "__main__":
    main()
