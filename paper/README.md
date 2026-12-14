# Paper Materials

| Path | Contents |
| --- | --- |
| [`preprint/`](preprint/) | Signed V33 preprint of *Auditing Rank-Based Evaluation with Finite Reference Banks* (Xiaofeng Shi, Qian Kou, and Hua Zhou, BAAI): compiled [`manuscript.pdf`](preprint/manuscript.pdf) (57 pages: 9-page main text, References pp. 10–12, Appendices A–M pp. 13–57), LaTeX sources, all 11 vector/raster figures (`figures/*.{pdf,png}`), 36 semantic tables (`tables/tab_*.tex`), claim registry (`claims.csv`), [`PROVENANCE.md`](preprint/PROVENANCE.md), [`REPRODUCE.md`](preprint/REPRODUCE.md), and environment lockfiles (`requirements-*.txt`). |
| [`video/`](video/) | Bilingual 1080p video summaries (~6.1 min, 14 scenes / 29 cues) synced 100% with the final V33 / `v0.3.0` preprint: English ([`finiterank_summary.mp4`](video/finiterank_summary.mp4), 369.2 s) and Chinese ([`finiterank_summary_zh.mp4`](video/finiterank_summary_zh.mp4), 367.4 s) narrated walkthroughs (`1920x1080`, 30 fps H.264 + AAC, synthesized with Alibaba Bailian `qwen-audio-3.0-tts-plus` voice `longanzhi` at 48 kHz and mastered to `-16 LUFS`), synchronized subtitles (`.srt`), narration scripts (`narration_script*.md`), posters (`poster*.jpg`), and silent README teasers (`teaser_*.gif`). |

## Preprint Provenance

`preprint/` corresponds directly to the archived anonymous NeurIPS E&D V33 submission (anonymous PDF SHA-256 `1fad6345fc2b2a0f9d184323e2a5d5f48de02fd7ec6fb98efc795604a32b0ce3`). Only the preprint package option (`[eandd,preprint]`), signed author block with repository/homepage links, 11 pt float spacing preserving the strict 9-page main body, removal of the conference submission checklist (and checklist/anonymous labels in three table captions and Appendix M), and public repository/Zenodo references differ from the archived anonymous source; all scientific claims, proofs, figures, tables, receipts, and numerical results are unchanged. See [`preprint/PROVENANCE.md`](preprint/PROVENANCE.md) for SHA-256 digests.
