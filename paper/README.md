# Paper materials

| Path | Contents |
|---|---|
| `r18_preprint_20261104_v1/` | Signed preprint: `manuscript.pdf` and its full source |
| `r18_consolidated_20261030_v1/` | Frozen anonymous manuscript, claim registry and evidence manifest |
| `video/` | Video summaries in English and Chinese, about three minutes each, with subtitles, narration scripts, posters and the silent teasers shown in the READMEs |

The preprint's `manuscript.tex` differs from the frozen `manuscript.tex` in two places:
the author block and the sentence describing the code supplement. The frozen manuscript
stays as the byte identity that the claim registry binds, so do not edit that folder.

The video was made from the frozen manuscript's text and tables and carries no author
names. Its narration is synthetic: both versions use the Serena voice of Qwen3-TTS-Flash. Its
charts show values from the paper; the reuse, removal and tie panels are schematic.

The video was revised on 2026-11-27 and differs from the preprint on two points, following
later post hoc analyses. Against displaced forecasts it compares the repairs with a native
test whose threshold is tuned to the same 5% size, and with the repairs' non-randomised rank
(b+e+1)/(m+1); at that matched size most of their edge there comes from random tie-breaking,
while against over-concentrated forecasts they still reject two to three times as often. It
drops the 1.4-2.6x ratio and the statement that over-diffuse forecasts escaped every test.
