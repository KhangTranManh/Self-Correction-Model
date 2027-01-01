# Paper 2 — Task-Conditional Evidence Arbitration in Language Models

**Title:** *Task-Conditional Evidence Arbitration in Language Models: A Sensor–Actuator–Query Circuit and Its Empirical Boundaries*  
**Author:** Manh Khang Tran (Independent researcher)  
**Status:** Preprint (December 2026) — backed by 25 SHA-256 verified experimental archives (`phase29`–`phase31`) and `90/90` passing unit tests (`23 + 23 + 44`).

## Files
- `main.tex` — Camera-ready LaTeX source (`11pt article`, `booktabs`, `plainnat`, ready for Overleaf / arXiv / Zenodo).
- `refs.bib` — 16 formatted BibTeX citations.
- `main.html` — Exact HTML/CSS print twin of `main.tex` for zero-TeX PDF builds.
- `main.pdf` — Compiled preprint PDF (9 figures, 7 tables, Appendix A SHA-256 manifest).
- `figures/` — All 9 publication figures copied from `phase30/figures/` and `phase31/figures/`.

## Rebuilding the PDF

### Option A: Standard LaTeX (Overleaf / TeX Live / MiKTeX)
```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

### Option B: Chrome Headless from `main.html` (Windows PowerShell)
```powershell
Start-Process -FilePath "C:\Program Files\Google\Chrome\Application\chrome.exe" `
  -ArgumentList '--headless=new','--disable-gpu','--no-pdf-header-footer',`
  '--print-to-pdf=D:\AGI\paper\paper2\main.pdf','file:///D:/AGI/paper/paper2/main.html' -Wait
```
