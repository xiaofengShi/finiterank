# Signed preprint derivation (2026-11-04)

This directory is a derived, signed version of the frozen paper in
`../r18_consolidated_20261030_v1/`. The frozen directory is unchanged and remains the
anonymous version for later double-blind submission; this one is what the arXiv preprint
and the public code release use.

## What differs from the frozen manuscript

`manuscript.tex` differs in exactly two places; every other file here is byte-identical to
its counterpart in the frozen directory.

| Location | Frozen | Signed |
| --- | --- | --- |
| Author block | `\author{Anonymous Authors}` | `Xiaofeng Shi` (corresponding, `xfshi@baai.ac.cn`) and `Hua Zhou`, Beijing Academy of Artificial Intelligence (BAAI) |
| Appendix K, availability | "The anonymised supplement holds the code, ..." | "The code supplement published as ancillary files with this preprint holds the code, ..." |

Everything in the body, appendices, tables and figures is unchanged, including all 31
claims and the 43 evidence files they rest on. Appendix K now cites the published
evidence archive: DOI `10.5281/zenodo.23943525` (version 1.0.0, record 23943525; concept DOI
`10.5281/zenodo.23943524`).

## Identity

| File | SHA-256 |
| --- | --- |
| frozen `manuscript.tex` | `de40b17ec8f5b5f555317ad56b05f7995863de34ff81fd343e3f6c6b7c8c51bf` |
| signed `manuscript.tex` | `4110064c14579af3d4c9c67b1cca4ad81bc20b983359c124802dd371564ff6bd` |
| `manuscript.pdf` (22 pages) | `d954a78830cb5bb5925b8e4f7ff3da070dfb422f6a81c37f82f3bce2fd7dc71b` |
| `manuscript.bbl` | `6bd6fc94d58279606bc6184e62cf203c5698c1ca34e126bf78dce3537c383890` |
| `supplement_quakerank_v1.zip` | `7bc884f2c02aef85fcdb445071311feb074fee9ee5b5d72ecb166a25ee66cc20` |
| `arxiv_20261104_v1/arxiv_source.zip` | `98beda3aee2ac1ff4a6fd1e957b922a8425d9ef147a8ea8f08e3354087204944` |

Source commit: `4be8a66` (`feat(paper): turn the manuscript into a preprint with four new figures`).

## Builds

```bash
# PDF (Tectonic 0.16.9; the binary is not on the default PATH)
/usr/local/codex-bin/tectonic -X compile --keep-intermediates --outdir . manuscript.tex

# Code supplement for the arXiv ancillary files
.venv/bin/python scripts/build_anonymous_supplement.py \
  --output paper/r18_preprint_20261104_v1/supplement_quakerank_v1.zip \
  --signed --manuscript paper/r18_preprint_20261104_v1/manuscript.tex

# arXiv source archive and metadata
.venv/bin/python scripts/build_arxiv_package.py
```

The supplement is the same import closure, configs, data snapshots and claim registry as
`supplement_anonymous_v6.zip`, with the signed manuscript substituted at the bundled paper
path. Because claims C03 and C08 cite the manuscript itself, the bundled
`evidence_manifest.json` records the signed manuscript hash for that one entry; every other
entry, and `claims_sha256`, is unchanged. The build record next to the zip lists the
substitution.

`arxiv_20261104_v1/` holds `manuscript.pdf`, `arxiv_source.zip` (24 build inputs,
including `manuscript.bbl`), `supplement_quakerank_v1.zip` (the ancillary file),
`abstract.txt`, `metadata.json` / `metadata.md` and the submission steps in `README.md`.
The abstract is condensed to 1,899 characters for arXiv's 1,920-character field; every
number and claim is unchanged, and the PDF keeps the full abstract. The source archive was
extracted into an empty directory and recompiled with Tectonic to 22 pages with the signed
author block before being accepted.
