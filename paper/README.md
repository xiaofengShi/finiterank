# Paper Materials

| Path | Contents |
| --- | --- |
| [`preprint/`](preprint/) | Signed arXiv preprint ([arXiv:2612.21959](https://arxiv.org/abs/2612.21959), [PDF](https://arxiv.org/pdf/2612.21959), `cs.LG`, submitted 14 Dec 2026) of *Auditing Rank-Based Evaluation with Finite Reference Banks* (Xiaofeng Shi, Qian Kou, and Hua Zhou, BAAI): compiled [`manuscript.pdf`](preprint/manuscript.pdf) (57 pages: 9-page main text, References pp. 10–12, Appendices A–M pp. 13–57), LaTeX sources, all 11 vector/raster figures (`figures/*.{pdf,png}`), 36 semantic tables (`tables/tab_*.tex`), claim registry (`claims.csv`), [`PROVENANCE.md`](preprint/PROVENANCE.md), [`REPRODUCE.md`](preprint/REPRODUCE.md), and environment lockfiles (`requirements-*.txt`). |
| [`video/`](video/) | Bilingual 1080p video summaries (~6.1 min, 14 scenes / 29 cues) synced 100% with the `v0.3.0` preprint: English ([`finiterank_summary.mp4`](video/finiterank_summary.mp4), 369.2 s) and Chinese ([`finiterank_summary_zh.mp4`](video/finiterank_summary_zh.mp4), 367.4 s) narrated walkthroughs (`1920x1080`, 30 fps H.264 + AAC, synthesized with Alibaba Bailian `qwen-audio-3.0-tts-plus` voice `longanzhi` at 48 kHz and mastered to `-16 LUFS`), synchronized subtitles (`.srt`), narration scripts (`narration_script*.md`), posters (`poster*.jpg`), and silent README teasers (`teaser_*.gif`). |

## Preprint Provenance

`preprint/` is the signed public arXiv preprint ([arXiv:2612.21959](https://arxiv.org/abs/2612.21959)) accompanying `finiterank` `v0.3.0` (57 pages: 9-page main text, References pp. 10–12, Appendices A–M pp. 13–57). Figure 2 (`figures/method_and_decision.{pdf,png}`) is rendered directly in native TikZ at exact `\linewidth` scale; all 11 vector figures, 36 semantic tables, claim records, and SHA-256 checksums are documented in [`preprint/PROVENANCE.md`](preprint/PROVENANCE.md).
