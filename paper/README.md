# Manuscript (Stages 7–8)

**Does GARCH-Based Volatility Improve Forecasts of the VIX Beyond Its Own Past?**

`VIX_GARCH_Manuscript.docx` is the article. Everything in it is generated from the result
files of Stages 2–6; no new model was estimated.

| File | What it is |
|---|---|
| `VIX_GARCH_Manuscript.docx` | The manuscript: abstract, keywords, Sections 1–6, references, Appendix A |
| `manuscript.md` | The text (Markdown with LaTeX equations); tables, references and appendix are inserted by `build.py` |
| `tables.py` → `tables.json` | Tables 1–5 and A1–A4, built from `../stage2`, `../stage3`, `../stage5`, `../stage6` result files |
| `figs.py` → `figures/` | Figures 1–3 |
| `refs.py` → `refs.md`, `references.ris`, `references.bib` | The 49 references; every entry checked against its Crossref record (Kingma & Ba is an arXiv/ICLR paper) |
| `build.py`, `normalize_lib.py` | pandoc + python-docx build of the Word file |
| `wc.py` | Word count by section |

Rebuild from this folder:

    python tables.py && python figs.py && python refs.py && python build.py

Requires pandoc, python-docx, lxml, pandas, matplotlib.

`tables.py` needs the final Stage 6 result files (the version that includes
`stage6_4_parsimonious.csv`). If `../stage6` is an older copy, set `SOP_STAGE6` to the final
`stage6` folder before running, e.g. the one inside `Stage6_Final_Submission/code_and_data/`.

## References and Mendeley

The citations in the Word file are typed text in author–year style, and the reference list is typed.
To move them into Mendeley: create a collection for this project, import `references.ris`
(File → Import), then in Word replace each in-text citation with Mendeley Cite and insert the
bibliography in place of the typed list.
