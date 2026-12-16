# Extended Audits, Archived Superseded Tables, and Receipt Digest Registry

To eliminate superseded revision sediment, raw SHA-256 hex dumps, and cross-section float drift while keeping the manuscript and Appendices A–G 100% self-contained for blind peer review, 8 secondary/superseded tables, 5 duplicate appendix figures, and the historical per-trial discretized SBC proof/panel are archived verbatim below (all machine-verified by `python3 scripts/verify_submission.py` against `artifact-index.json` and `claims.csv`).

- **Archived LaTeX tables (8)**: `tab_california_nominal.tex`, `tab_e2e_sample.tex`, `tab_long_window_banks.tex`, `tab_paired_rules.tex`, `tab_posthoc_tails.tex`, `tab_real_days.tex`, `tab_receipts.tex`, `tab_sbc_exact_and_unified.tex`
- **Archived duplicate figures (5)**: `benchmark_cancellation.pdf`, `clustered_rule_audit.pdf`, `generative_kde_bias.pdf`, `real_forecast_evidence.pdf`, `same_panel.pdf`

## Archived Proof & Prose: Per-Trial Discretized SBC (Rules A–D & Pool-Tiling Lemma)
```tex
\paragraph{Pool-tiling lemma for exact-exchangeable discretized SBC edges (\cref{sec:threshold}, \cref{tab:v23-sbc-unified}).} Let $z_1,\dots,z_{2K},z^*$ be jointly exchangeable scalar projections (e.g.\ first coordinate $\theta_1$). Under \emph{symmetric pooled-inclusive edges}, the $B{-}1$ bin edges are empirical quantiles of the unordered $(2K{+}1)$-element pool $\{z_1,\dots,z_{2K},z^*\}$, making the bin partition permutation-invariant. Conditional on the pooled multiset, the $B$ bins have sizes $n_1,\dots,n_B$ summing to $2K{+}1$; with $C_j=\sum_{r=1}^j n_r$ ($C_0=0$), placing $z^*$ uniformly over the $2K{+}1$ pooled positions assigns bin $j$ probability $n_j/(2K{+}1)$ and rank interval $[C_{j-1}/(2K{+}1),\,C_j/(2K{+}1)]$ of equal width $n_j/(2K{+}1)$. Sampling $U\sim\mathrm{Unif}(0,1)$ yields $p=(b+U(e+1))/(2K+1)\sim\mathrm{Unif}(0,1)$ unconditionally, giving \textbf{exact $2a=1/20=5.0000\%$} rejection for every $(2K,B)$. Under \emph{independent fit-only split edges}, edges are fixed on $z_1,\dots,z_K$, leaving $(z_{K+1},\dots,z_{2K},z^*)$ exchangeable conditional on the edges and yielding the identical exact tiling over $K{+}1$ positions. By contrast, \emph{reference-only empirical edges} break symmetry between $z^*$ and $z_1,\dots,z_{2K}$. For continuous i.i.d.\ $\mathrm{Uniform}(0,1)$ draws with type-7 empirical quantile edges at 1-based positions $h_k=(m-1)k/B+1$ ($k=1,\dots,B{-}1$; $h_0=0,h_B=m+1$) on $m$ reference values and right-closed bin assignment $x\le\text{edge}$ (\texttt{searchsorted(..., side='left')}, so an exact integer $h_k$ assigns the $h_k$-th order statistic to bin $k{-}1$), the $m$ reference bin counts $c_j=\#\{r\in\{1,\dots,m\}:\#\{k:h_k<r\}=j\}$ are deterministic. With cumulative counts $S_j=\sum_{r<j}c_r$, placing $z^*$ in bin $j$ yields randomized rank interval $I_j=[S_j/(m+1),(S_j+c_j+1)/(m+1)]$ of length $(c_j+1)/(m+1)$, while the expected population observation mass falling in bin $j$ is $q_j=(h_{j+1}-h_j)/(m+1)$ (by linearity of expectation over adjacent type-7 interpolated order statistics, whose means equal $h_k/(m+1)$). Hence the exact finite-$m$ two-sided Rule~C null rate is
\[
\sum_{j=0}^{B-1} q_j \,\frac{\bigl|I_j \cap ([0,a]\cup[1-a,1])\bigr|}{|I_j|},
\qquad q_j = \frac{h_{j+1}-h_j}{m+1}, \quad h_k = (m-1)\frac{k}{B}+1.
\]
For $m=64$, $B=3$ and $a=0.025$, the interior positions are 22 and 43. The three counts are $(22,21,21)$ and both extreme bins have expected mass $22/65$. The level is $0.025(22/23+1)=4.8913\%$. For $B=10$ the uniform-law level is $4.5625\%$.

\emph{Scope of the reference-only calculation.} For general continuous i.i.d.\ draws with CDF $F$, the mass of a bin with random endpoints $E_j,E_{j+1}$ is $F(E_{j+1})-F(E_j)$. Use its expectation for $q_j$. Interpolation on the measurement scale need not commute with $F$. For $X=U^2$ and adjacent uniform order statistics $u<v$, an edge with interpolation weight $0<w<1$ maps to $\sqrt{(1-w)u^2+wv^2}>(1-w)u+wv$. The uniform formula therefore need not apply to a neural posterior with interpolated edges. It remains distribution-free at integer order-statistic positions under continuous i.i.d.\ sampling. The pooled and independent-fit arguments above require only exchangeability. $\square$

\subsection{GPU-trained PyTorch NPE, exact-exchangeable four-rule SBC, and population SBC}\label{app:sbi}

\Cref{tab:sbidecoupled} reports five-seed LOO KDE, dispersion diagnostics, strict-rank SBC, and per-task contrasts across MDN and Conditional RQ-NSF, while the summary below and archived receipts also report paired Split-KDE and single-draw classifier ranks. For a fixed $x^*$ the classifier distinguishes posterior draws from prior draws with random Fourier features (RFF) and ridge regression. We rank one draw by its score. The bandwidth uses the fitting half. L-C2ST~\citep{linhart2023} trains on joint pairs and uses a local squared-error statistic. Our results concern the RFF rank alone. Under the matched neural null, KDE reuse rejected \NpeKdeReuseRange{} and RFF reuse rejected \NpeLcstReuseRange{}. At $2K=64$, the deterministic split has minimum rank $1/33$.

\paragraph{Input coordinates.}\label{app:coordinates}
The shifted network was trained on shifted parameters with 30\% of the step budget. The historical evaluation also supplied its inputs in coordinates standardized by the unshifted network. We call that combination the \emph{compound} arm throughout the SBC tables. It does not isolate the effect of a training shift. We replayed all four tasks and three bank sizes using each network's own training mean and standard deviation. The two arms share fitted weights, simulated observations, random draws and tie uniforms. The posterior null and unshifted holdout controls were identical between arms. We recovered all 540 historical counts for the paired diagnostics and discretized SBC rules.

\paragraph{How much rejection comes from the transform?}
Across 12{,}000 trials, LOO KDE rejected 6{,}790 with the compound input and 826 with the model-specific transform. Counts fell from 2{,}889 to 191 on Two Moons, 982 to 188 on SLCP, 1{,}294 to 285 on Linear Gaussian and 1{,}625 to 162 on BernGLM (3{,}000 trials each). The split RFF rank changed from 7{,}531 to 893. With symmetric ten-bin edges, randomized SBC changed from 2{,}312 to 871. The corrected results thus give little support for broad power claims. \Cref{tab:sbidecoupled} uses model-specific inputs. \Cref{tab:v23-sbc-unified} reports both transformations. The historical population SBC analysis in \cref{tab:v23-sbc-unified} retains the compound fault.

\paragraph{Per-trial quantile rules.} \Cref{tab:v23-sbc-unified} compares four decisions on the same binned draws within each trial. Rule~A rejects every target in the highest occupied reference bin. Rule~B cannot reject if every bin contains more than $am$ references. Rule~C randomizes within the target bin. Under exchangeability and independent $U$, pooled or independently fitted edges give level $1/20$. Reference-only edges can break this symmetry (\cref{tab:v23-sbc-unified}). Rule~D abstains when the interval includes both outcomes.

\paragraph{Historical randomized population ranks.} \Cref{tab:v23-sbc-unified} Panel~E instead bins one continuous first-coordinate rank $(b+U(e+1))/(m+1)$ per simulated pair into ten equal intervals~\citep{talts2018}. The stream keys the seed by task, budget value and 7, and samples 4{,}096 extra draws for a separate binning control. Pooling 12{,}000 ranks per arm gives $\chi^2_9=4.70$ ($p=0.86$) under the matched neural null and $\SbiHistChi$ ($p=\SbiHistP$, SLCP $\SbiHistSLCPChi$) for nominal simulator holdouts. These counts remain separate from the strict ranks below.


\input{tables/tab_sbc_exact_and_unified.tex}
```

## Archived Table: `tab_california_nominal.tex`
```tex
\begin{table}[!htbp]
\centering\scriptsize
\setlength{\tabcolsep}{3.6pt}
\caption{Frozen 280-day clustered California ETAS audit: nominal three-valued deployment (top, all 20 conditions) and independent-calibration matched 5\% randomized count-tilt controls (bottom; shift contrasts with integrated rank randomness and calendar-year CIs appear in \cref{tab:v15family}, with archived fixed-draw day-bootstrap shift rows in the supplement). Calibration uses 940 nonempty tests (100 days), evaluation 1{,}675 tests/condition (180 days), with 3{,}000 day-clustered draws.}
\label{tab:clustered}
\begin{tabular}{@{}lrrrrr@{}}
\toprule
\multicolumn{6}{@{}l}{\textbf{Panel A: Nominal three-valued deployment (reject/abstain \%, inclusive endpoints)}} \\
Condition & Native & Pooled & Exact & $\Delta$ reject & $\Delta$ abstain \\
\midrule
\multicolumn{6}{@{}l}{\emph{$0.5^\circ$ blocks, one-sided 5\%}} \\
Correct model & 5.4/0.9 & 5.3/0.1 & 3.3/4.8 & \(-2.0\;[-2.8,-1.2]\) & \(+4.8\;[+3.8,+5.8]\) \\
Count up & 7.7/0.8 & 6.3/0.1 & 4.0/3.3 & \(-2.3\;[-3.2,-1.3]\) & \(+3.2\;[+2.3,+4.2]\) \\
Count down & 2.9/1.9 & 3.6/0.5 & 2.5/13.0 & \(-1.1\;[-2.0,-0.3]\) & \(+12.5\;[+10.8,+14.3]\) \\
$0.35^\circ$ shift & 36.4/6.3 & 39.9/1.3 & 29.3/16.8 & \(-10.6\;[-12.7,-8.6]\) & \(+15.5\;[+13.5,+17.4]\) \\
$0.50^\circ$ shift & 49.6/9.4 & 58.3/1.0 & 43.3/20.5 & \(-15.0\;[-17.3,-12.8]\) & \(+19.5\;[+17.5,+21.4]\) \\
\multicolumn{6}{@{}l}{\emph{Quadtree, one-sided 5\%}} \\
Correct model & 2.5/6.4 & 2.7/2.7 & 1.9/9.6 & \(-0.8\;[-1.9,+0.2]\) & \(+6.9\;[+5.6,+8.1]\) \\
Count up & 6.9/5.1 & 7.2/0.3 & 2.1/7.6 & \(-5.1\;[-6.2,-4.0]\) & \(+7.3\;[+6.0,+8.7]\) \\
Count down & 0.3/10.3 & 0.5/5.6 & 0.7/20.5 & \(+0.1\;[-0.4,+0.6]\) & \(+14.9\;[+13.1,+16.8]\) \\
$0.35^\circ$ shift & 26.3/46.8 & 53.8/7.9 & 46.1/34.2 & \(-7.7\;[-11.4,-3.8]\) & \(+26.3\;[+23.9,+28.8]\) \\
$0.50^\circ$ shift & 27.5/52.4 & 66.5/5.2 & 52.8/34.6 & \(-13.7\;[-17.2,-10.1]\) & \(+29.4\;[+26.9,+31.9]\) \\
\multicolumn{6}{@{}l}{\emph{$0.5^\circ$ blocks, two-sided 2.5\%/tail}} \\
Correct model & 4.5/0.9 & 5.0/1.4 & 2.0/9.7 & \(-2.9\;[-3.9,-1.9]\) & \(+8.3\;[+6.8,+9.8]\) \\
Count up & 8.0/0.8 & 7.3/0.7 & 2.5/8.5 & \(-4.8\;[-6.0,-3.8]\) & \(+7.8\;[+6.4,+9.2]\) \\
Count down & 1.3/1.9 & 1.0/2.7 & 1.4/20.4 & \(+0.5\;[-0.2,+1.2]\) & \(+17.6\;[+15.7,+19.5]\) \\
$0.35^\circ$ shift & 24.3/6.3 & 25.1/1.5 & 12.5/23.2 & \(-12.5\;[-15.3,-10.0]\) & \(+21.7\;[+19.4,+24.2]\) \\
$0.50^\circ$ shift & 34.1/9.4 & 40.1/2.7 & 21.1/30.2 & \(-19.0\;[-22.6,-15.9]\) & \(+27.5\;[+24.7,+30.6]\) \\
\multicolumn{6}{@{}l}{\emph{Quadtree, two-sided 2.5\%/tail}} \\
Correct model & 4.6/6.4 & 2.9/3.9 & 1.8/13.1 & \(-1.1\;[-2.0,-0.4]\) & \(+9.1\;[+7.8,+10.6]\) \\
Count up & 9.7/5.1 & 7.5/1.6 & 1.9/10.7 & \(-5.6\;[-6.9,-4.3]\) & \(+9.1\;[+7.7,+10.6]\) \\
Count down & 1.4/10.3 & 0.8/6.3 & 1.1/27.0 & \(+0.4\;[-0.2,+1.0]\) & \(+20.7\;[+18.6,+22.7]\) \\
$0.35^\circ$ shift & 16.3/46.8 & 23.2/12.5 & 19.9/54.9 & \(-3.3\;[-7.7,+0.8]\) & \(+42.4\;[+39.2,+45.6]\) \\
$0.50^\circ$ shift & 17.1/52.4 & 33.2/12.1 & 25.6/55.4 & \(-7.6\;[-12.7,-2.5]\) & \(+43.3\;[+40.3,+46.4]\) \\
\midrule
\multicolumn{6}{@{}l}{\textbf{Panel B: Matched 5\% randomized count-tilt controls (fixed-draw day-bootstrap, \%)}} \\
Condition & Native & Pooled & Exact & $\Delta$ reject (eval) & Joint CI \\
\midrule
\multicolumn{6}{@{}l}{\emph{$0.5^\circ$ blocks, one-sided 5\%}} \\
Correct model & 3.7 & 4.4 & 4.1 & \(-0.4\;[-1.1,+0.4]\) & \([-1.9,+0.7]\) \\
Count up & 5.7 & 5.1 & 4.7 & \(-0.4\;[-1.4,+0.5]\) & \([-2.3,+0.8]\) \\
Count down & 1.7 & 3.1 & 4.0 & \(+0.9\;[+0.1,+1.7]\) & \([-0.7,+2.3]\) \\
\multicolumn{6}{@{}l}{\emph{Quadtree, one-sided 5\%}} \\
Correct model & 5.4 & 3.0 & 3.5 & \(+0.4\;[-0.7,+1.5]\) & \([-2.1,+2.9]\) \\
Count up & 10.2 & 5.6 & 3.6 & \(-2.0\;[-3.0,-1.0]\) & \([-4.5,+0.1]\) \\
Count down & 0.6 & 1.6 & 3.1 & \(+1.6\;[+0.7,+2.4]\) & \([0.0,+3.3]\) \\
\multicolumn{6}{@{}l}{\emph{$0.5^\circ$ blocks, two-sided 2.5\%/tail}} \\
Correct model & 4.5 & 5.6 & 4.6 & \(-1.0\;[-2.0,0.0]\) & \([-3.3,+1.1]\) \\
Count up & 7.7 & 7.5 & 4.4 & \(-3.2\;[-4.3,-2.0]\) & \([-5.3,-0.7]\) \\
Count down & 1.3 & 2.3 & 4.2 & \(+1.9\;[+0.9,+3.0]\) & \([+0.1,+3.5]\) \\
\multicolumn{6}{@{}l}{\emph{Quadtree, two-sided 2.5\%/tail}} \\
Correct model & 6.4 & 3.5 & 4.1 & \(+0.6\;[-0.4,+1.5]\) & \([-1.1,+2.4]\) \\
Count up & 13.5 & 7.5 & 3.8 & \(-3.7\;[-5.0,-2.5]\) & \([-5.7,-1.0]\) \\
Count down & 1.1 & 1.5 & 3.9 & \(+2.4\;[+1.4,+3.5]\) & \([+0.9,+4.4]\) \\
\bottomrule
\end{tabular}
\end{table}

```

## Archived Table: `tab_e2e_sample.tex`
```tex
\begin{table}[!htbp]
\centering\scriptsize
\setlength{\tabcolsep}{3pt}
\caption{Raw-catalog verification of 10 distributable ETAS/ComCat days (4 valid, 4 undersampled, 2 not-valid on RELM). The supplement command in \cref{app:data} rebuilds these verdicts. Each entry reports the lower 5\% and the two 2.5\% tails in that order. Repairs show three-valued/randomized verdicts. R, P and A denote reject, pass and abstain. Removed events refer to the native pyCSEP test.}
\label{tab:e2esample}
\begin{tabular}{@{}llrrlcccc@{}}
\toprule
Date (UTC) & Grid & Events & Removed & Status & Native & Split & Pooled & Exact-count \\
\midrule
\multicolumn{9}{@{}l}{\emph{512 ETAS catalogs per day}} \\
2007-01-08 & RELM & 2 & 0 & valid & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $P/P\mid P/P$ \\
 & $0.5^\circ$ & 2 & 0 & valid & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $P/P\mid P/P$ \\
 & Quadtree & 2 & 0 & valid & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $P/P\mid P/P$ \\
\addlinespace
2007-01-22 & RELM & 2 & 2 & not-valid & $A\mid A$ & $A/P\mid A/P$ & $A/P\mid P/P$ & $A/R\mid A/P$ \\
 & $0.5^\circ$ & 2 & 0 & valid & $R\mid R$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $P/P\mid P/P$ \\
 & Quadtree & 2 & 0 & valid & $R\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $P/P\mid P/P$ \\
\addlinespace
2007-02-26 & RELM & 8 & 7 & undersampled & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $A/R\mid A/P$ \\
 & $0.5^\circ$ & 8 & 0 & valid & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $P/P\mid P/P$ \\
 & Quadtree & 8 & 7 & undersampled & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $A/R\mid A/P$ \\
\addlinespace
2010-04-08 & RELM & 184 & 1 & undersampled & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $A/A\mid A/A$ \\
 & $0.5^\circ$ & 184 & 1 & undersampled & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $A/A\mid A/A$ \\
 & Quadtree & 184 & 1 & undersampled & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $A/A\mid A/A$ \\
\addlinespace
2016-04-04 & RELM & 1 & 0 & valid & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $P/P\mid P/P$ \\
 & $0.5^\circ$ & 1 & 0 & valid & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $P/P\mid P/P$ \\
 & Quadtree & 1 & 0 & valid & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $P/P\mid P/P$ \\
\addlinespace
2018-01-22 & RELM & 2 & 2 & not-valid & $A\mid A$ & $A/P\mid A/P$ & $P/P\mid P/P$ & $A/R\mid A/R$ \\
 & $0.5^\circ$ & 2 & 0 & valid & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $P/P\mid P/P$ \\
 & Quadtree & 2 & 2 & not-valid & $A\mid A$ & $A/P\mid A/P$ & $P/P\mid P/P$ & $A/P\mid A/P$ \\
\addlinespace
2019-07-05 & RELM & 112 & 1 & undersampled & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $A/A\mid A/A$ \\
 & $0.5^\circ$ & 112 & 0 & valid & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $A/A\mid A/A$ \\
 & Quadtree & 112 & 1 & undersampled & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $A/A\mid A/A$ \\
\addlinespace
2019-07-09 & RELM & 77 & 0 & valid & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $P/P\mid P/P$ \\
 & $0.5^\circ$ & 77 & 0 & valid & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $P/P\mid P/P$ \\
 & Quadtree & 77 & 0 & valid & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $P/P\mid P/P$ \\
\addlinespace
\multicolumn{9}{@{}l}{\emph{10,000 ETAS catalogs per day}} \\
2008-01-28 & RELM & 2 & 0 & valid & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $P/P\mid P/P$ \\
 & $0.5^\circ$ & 2 & 0 & valid & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $P/P\mid P/P$ \\
 & Quadtree & 2 & 0 & valid & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $P/P\mid P/P$ \\
\addlinespace
2018-10-22 & RELM & 3 & 1 & undersampled & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $P/P\mid P/P$ \\
 & $0.5^\circ$ & 3 & 0 & valid & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $P/P\mid P/P$ \\
 & Quadtree & 3 & 0 & valid & $P\mid P$ & $P/P\mid P/P$ & $P/P\mid P/P$ & $P/P\mid P/P$ \\
\addlinespace
\bottomrule
\end{tabular}
\end{table}

```

## Archived Table: `tab_long_window_banks.tex`
```tex
\begin{table}[!htbp]
\centering\scriptsize
\setlength{\tabcolsep}{3.0pt}
\renewcommand{\arraystretch}{0.96}
\caption{Clustered real-model ETAS and SMASH evaluation at $\alpha=0.05$. \textbf{Panel A (top):} Pre-registered long windows (256 catalogs/bank; CA: 681 weekly + 28 aftershock days = 705 unique; IT: 679 weekly + 42 aftershock days = 715 unique; 95\% day-bootstrap CIs; native invalid \% in parentheses; real days are descriptive). \textbf{Panel B (middle):} Single-day clustered pseudo-observations (1~Jan 2007; 932 nonempty ETAS / 997 SMASH conditional on one bank pair $A,B$) plus 100 independent ETAS bank pairs (95\% bank-pair bootstrap CIs). \textbf{Panel C (bottom):} Fourteen real forecast days (13 applicable, 256 catalogs/bank; rejections/valid days, native invalid days in parentheses).}
\label{tab:long}
\begin{tabular}{@{}lrrrr@{}}
\toprule
 & \multicolumn{2}{c}{Correct-model pseudo-observations} & \multicolumn{2}{c}{Real observations (descriptive)} \\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
Arm (Panel A) & All days & Aftershock windows & All days & Most active third \\
\midrule
\multicolumn{5}{@{}l}{\emph{California, 705 days, 2007--2020 (6{,}570 / 280 / 644 / 225 applicable tests)}} \\
Native (invalid) & 1.2 {\footnotesize[0.9, 1.5]} (8.7) & 1.1 {\footnotesize[0.0, 2.5]} (0.0) & 1.9 {\footnotesize[0.9, 3.1]} (12.0) & 4.7 {\footnotesize[1.9, 7.8]} (6.2) \\
Reuse $A\cup B$ & 54.2 {\footnotesize[52.9, 55.7]} & 23.2 {\footnotesize[20.0, 26.4]} & 55.3 {\footnotesize[51.4, 59.0]} & 40.9 {\footnotesize[34.2, 47.1]} \\
Split & 4.9 {\footnotesize[4.3, 5.4]} & 2.9 {\footnotesize[1.1, 4.6]} & 7.5 {\footnotesize[5.5, 9.5]} & 8.0 {\footnotesize[4.5, 11.7]} \\
Symmetric & 5.1 {\footnotesize[4.6, 5.7]} & 4.3 {\footnotesize[2.1, 6.8]} & 6.8 {\footnotesize[4.9, 8.8]} & 10.2 {\footnotesize[6.3, 14.3]} \\
\midrule
\multicolumn{5}{@{}l}{\emph{Italy, 715 days, 2012--2024 (5{,}794 / 420 / 560 / 211 applicable tests)}} \\
Native (invalid) & 0.3 {\footnotesize[0.2, 0.5]} (25.4) & 1.0 {\footnotesize[0.2, 1.9]} (0.0) & 0.0 {\footnotesize[0.0, 0.0]} (27.5) & 0.0 {\footnotesize[0.0, 0.0]} (15.2) \\
Reuse $A\cup B$ & 62.0 {\footnotesize[60.4, 63.6]} & 26.4 {\footnotesize[22.6, 30.5]} & 59.1 {\footnotesize[55.2, 63.0]} & 43.6 {\footnotesize[36.9, 49.8]} \\
Split & 4.8 {\footnotesize[4.3, 5.4]} & 4.0 {\footnotesize[2.4, 5.7]} & 4.1 {\footnotesize[2.5, 5.8]} & 2.4 {\footnotesize[0.5, 4.7]} \\
Symmetric & 5.5 {\footnotesize[4.9, 6.0]} & 4.3 {\footnotesize[2.9, 6.0]} & 5.0 {\footnotesize[3.2, 6.9]} & 6.2 {\footnotesize[3.0, 9.8]} \\
\bottomrule
\end{tabular}
\par\medskip
\begin{tabular}{@{}llrrrr@{}}
\toprule
Model (Panel B) & Catalogs & Native (inv.) & Reuse $A\cup B$ & Split & Symmetric \\
\midrule
ETAS (1~Jan 2007) & 128 & 0.0 (21.4) & 79.7 & 4.1 & 2.9 \\
ETAS (1~Jan 2007) & 512 & 0.0 (9.1) & 58.8 & 4.6 & 3.1 \\
ETAS (1~Jan 2007) & 2{,}048 & 3.6 (3.6) & 34.8 & 3.9 & 4.3 \\
SMASH (1~Jan 2007) & 128 & 0.0 (82.6) & 99.1 & 5.7 & 4.7 \\
SMASH (1~Jan 2007) & 512 & 0.0 (47.4) & 96.0 & 6.7 & 5.2 \\
SMASH (1~Jan 2007) & 2{,}048 & 0.0 (11.7) & 76.7 & 4.5 & 4.9 \\
ETAS, 100 indep.\ pairs & 512 & 0.0 (10.4) & 60.1 {\footnotesize[57.1, 62.9]} & 3.2 {\footnotesize[2.0, 4.5]} & 4.8 {\footnotesize[3.4, 6.4]} \\
\bottomrule
\end{tabular}
\par\medskip
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Model (Panel C: 13 real days) & Native (inv.) & Reuse $A$ & Reuse $A\cup B$ & Split & Symmetric \\
\midrule
ETAS & 0/11 (2) & 11/13 & 8/13 & 1/13 & 1/13 \\
SMASH & 0/6 (7) & 13/13 & 12/13 & 0/13 & 0/13 \\
\bottomrule
\end{tabular}
\end{table}

```

## Archived Table: `tab_paired_rules.tex`
```tex
\begin{table}[!htbp]
\centering\scriptsize
\setlength{\tabcolsep}{1.5pt}
\renewcommand{\arraystretch}{0.96}
\caption{Paired ETAS three-valued deployment, tail directions, hybrid strata ($n{\le}2$ exact, $n{\ge}3$ $m_{\min}{=}100$), and exploratory studentized ranks on the 512-catalog long-window banks (6{,}570 CA / 5{,}794 IT tests; 644 / 560 real days; strict three-valued rule; native invalid counted as abstention). \textbf{Panel A1 (top):} One-sided 5\% rules, reporting strictly reject / abstain (\%) across every row plus real-day decided share (\%). \textbf{Panel A2 (middle):} Tail-cutoff sensitivity comparing rejection rates (\%) under the two listed cutoffs (left / right value matches the listed cutoff pair). \textbf{Panel B (bottom):} Paired Exact-minus-Pooled $\Delta$ reject/decide [95\% day-clustered CI] and $\Delta$ abstain (pp, 3{,}000 draws).}
\label{tab:twosided}
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
 & \multicolumn{4}{c}{California (6{,}570 tests / 644 real)} & \multicolumn{4}{c}{Italy (5{,}794 tests / 560 real)} \\
\cmidrule(lr){2-5}\cmidrule(l){6-9}
\textbf{Panel A1: One-sided 5\% (Rej.\ / Abst.\ \%)} & Correct & Sharp & Shift & Real dec. & Correct & Sharp & Shift & Real dec. \\
\midrule
Native, native grid & 1.1 / 8.7 & 26.4 / 53.7 & 16.5 / 59.3 & 88.0 & 0.2 / 25.4 & 9.3 / 79.6 & 9.4 / 67.2 & 72.5 \\
Native, $0.5^\circ$ grid & 6.0 / 2.0 & 31.2 / 30.8 & 51.5 / 29.5 & 98.8 & 4.7 / 4.6 & 23.8 / 26.8 & 25.5 / 27.1 & 97.5 \\
Sym.\ pooled, native grid & 2.5 / 4.0 & 95.6 / 0.2 & 26.9 / 12.6 & 95.7 & 0.7 / 13.6 & 93.6 / 1.3 & 13.1 / 23.4 & 84.6 \\
Exact, quadtree & 2.1 / 9.6 & 74.9 / 19.9 & 49.0 / 33.9 & 84.9 & 2.4 / 6.6 & 61.4 / 21.5 & 27.7 / 24.1 & 90.2 \\
$R_{\mathrm{pool}}$ (quadtree pooled) & 3.1 / 2.9 & 95.1 / 0.2 & 63.7 / 5.4 & 96.7 & 4.0 / 1.5 & 80.9 / 1.1 & 40.4 / 3.5 & 97.7 \\
$R_{\mathrm{cond}}$ ($0.5^\circ$ exact) & 3.6 / 4.5 & 49.0 / 17.2 & 45.9 / 19.8 & 94.7 & 2.4 / 6.1 & 37.8 / 18.6 & 20.2 / 19.1 & 92.9 \\
\bottomrule
\end{tabular}
\par\medskip
\begin{tabular}{@{}llrrrrrrrr@{}}
\toprule
 & & \multicolumn{4}{c}{California (Rej.\ \%; Real dec.\ \%)} & \multicolumn{4}{c}{Italy (Rej.\ \%; Real dec.\ \%)} \\
\cmidrule(lr){3-6}\cmidrule(l){7-10}
\textbf{Panel A2: Cutoff comparison} & Cutoff pair & Correct & Sharp & Shift & Real dec. & Correct & Sharp & Shift & Real dec. \\
\midrule
Exact, quadtree & 2.5\% / 5\% & 1.3 / 5.2 & 49.8 / -- & 22.2 / -- & 80.3 / 80.1 & 1.5 / 5.1 & 32.1 / -- & 11.1 / -- & 85.4 / 82.3 \\
$R_{\mathrm{pool}}$ (QT pooled) & 2.5\% / 5\% & 2.4 / 7.4 & 89.9 / 95.3 & 30.2 / 63.8 & 93.8 / 96.6 & 2.0 / 8.1 & 62.6 / 81.0 & 19.5 / 41.0 & 93.6 / 96.6 \\
$R_{\mathrm{cond}}$ ($0.5^\circ$ exact) & 2.5\% / 5\% & 2.2 / 6.2 & 27.4 / 49.7 & 22.2 / 45.9 & 89.0 / 88.8 & 1.1 / 4.5 & 15.8 / 38.0 & 6.3 / 20.3 & 85.7 / 82.9 \\
Hybrid, $0.5^\circ$ & 1-sd / 2.5\% & 4.6 / 3.5 & 62.7 / 48.1 & 60.0 / 42.0 & 98.3 / 94.1 & 3.3 / 2.2 & 47.5 / 29.2 & 27.1 / 16.9 & 96.8 / 92.0 \\
Hybrid, quadtree & 1-sd / 2.5\% & 3.2 / 2.7 & 88.6 / 78.0 & 64.3 / 50.1 & 89.9 / 87.7 & 3.1 / 2.6 & 73.0 / 52.8 & 36.0 / 24.3 & 94.5 / 90.0 \\
Studentized, QT & 1-sd / 2.5\% & 4.9 / 4.6 & 94.4 / 86.1 & 69.7 / 56.5 & 99.7 / 99.4 & 4.2 / 4.5 & 80.8 / 61.7 & 39.2 / 31.2 & 97.1 / 99.1 \\
\bottomrule
\end{tabular}
\par\medskip
\begin{tabular}{@{}llrrrr@{}}
\toprule
Grid \& tail (\textbf{Panel B}) & Outcome & CA $\Delta$ rej.\ [95\% CI] & CA $\Delta$ abst. & IT $\Delta$ rej.\ [95\% CI] & IT $\Delta$ abst. \\
\midrule
$0.5^\circ$, 1t (5\%) & Correct / Real & $-1.6$ / $-4.5$ & $+4.2$ / $+4.5$ & $-2.3$ / $-5.7$ & $+5.4$ / $+5.7$ \\
$0.5^\circ$, 1t (5\%) & $0.5^\circ$ Shift & $-16.1\,[-17.5,-14.7]$ & $+18.4$ & $-10.4\,[-11.8,-9.1]$ & $+17.0$ \\
$0.5^\circ$, 1t (5\%) & Sharp (past) & $-15.7\,[-17.2,-14.3]$ & $+16.1$ & $-14.5\,[-15.8,-13.3]$ & $+16.9$ \\
$0.5^\circ$, 2t (2.5\%) & $0.5^\circ$ Shift & $-23.3\,[-25.3,-21.5]$ & $+31.6$ & $-9.0\,[-11.0,-7.0]$ & $+19.8$ \\
QT, 1t (5\%) & $0.5^\circ$ Shift & $-14.7\,[-16.8,-12.7]$ & $+28.5$ & $-12.7\,[-14.3,-11.1]$ & $+20.6$ \\
QT, 1t (5\%) & Sharp (past) & $-20.1\,[-21.5,-18.8]$ & $+19.7$ & $-19.5\,[-20.9,-18.1]$ & $+20.4$ \\
QT, 2t (2.5\%) & $0.5^\circ$ Shift & $-8.1\,[-10.8,-5.4]$ & $+43.1$ & $-8.3\,[-10.5,-6.3]$ & $+24.7$ \\
QT, 2t (2.5\%) & Sharp (past) & $-40.1\,[-41.9,-38.2]$ & $+41.0$ & $-30.5\,[-32.7,-28.3]$ & $+37.1$ \\
\bottomrule
\end{tabular}
\end{table}

```

## Archived Table: `tab_posthoc_tails.tex`
```tex
\begin{table}[!htbp]
\centering\scriptsize
\setlength{\tabcolsep}{2.6pt}
\caption{Post hoc tail directions and tie-breaking attribution on the 512-catalog known-wrong forecasts (\cref{app:wrong}). \textbf{Panel A:} Lower ($p<\alpha$), upper ($1-p<\alpha$), and two-sided ($\min(p,1-p)<\alpha/2$) randomized rejection rates (\%) at $\alpha=0.05$. \textbf{Panel B:} Share of tests whose $\alpha=0.05$ verdict depends on $U$ (\emph{By $U$}, $b/(m+1)<\alpha<(b+e+1)/(m+1)$, 30{,}954 cases total), randomized rejection (\emph{Rand.}), and non-randomized conservative rejection $(b+e+1)/(m+1)$ (\emph{Cons.}), verified exact on all 124{,}960 recomputed rows.}
\label{tab:tails}
\begin{tabular}{@{}llrrrrrrrrr@{}}
\toprule
\multicolumn{11}{@{}l}{\textbf{Panel A: Lower, upper, and two-sided randomized rejection rates (\%, $\alpha=0.05$)}} \\
 & & \multicolumn{3}{c}{Split} & \multicolumn{3}{c}{Symmetric} & \multicolumn{3}{c}{Sym.~$0.5^\circ$} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}
 & Forecast & Low & Up & Two & Low & Up & Two & Low & Up & Two \\
\midrule
California & ETAS (correct) & 5.0 & 4.5 & 4.8 & 5.1 & 4.6 & 4.7 & 5.3 & 4.9 & 5.1 \\
 & Shifted $0.2^\circ$ & 37.3 & 0.1 & 24.4 & 30.7 & 0.0 & 18.7 & 18.1 & 2.1 & 12.0 \\
 & Shifted $0.5^\circ$ & 42.2 & 0.0 & 28.7 & 34.6 & 0.1 & 21.7 & 62.6 & 0.1 & 46.9 \\
 & Over-sharp & 85.8 & 0.9 & 74.3 & 89.5 & 1.0 & 84.0 & 53.2 & 2.5 & 43.4 \\
\cmidrule(l){2-11}
 & Scattered $0.2^\circ$ & 4.4 & 8.5 & 7.1 & 4.5 & 8.6 & 7.3 & 4.0 & 9.5 & 8.4 \\
 & Scattered $0.5^\circ$ & 4.8 & 8.2 & 7.4 & 4.4 & 9.0 & 8.1 & 3.6 & 13.4 & 10.7 \\
 & Uniform & 5.9 & 7.9 & 8.2 & 5.2 & 8.6 & 7.5 & 4.0 & 10.7 & 8.8 \\
\addlinespace
Italy & ETAS (correct) & 5.2 & 5.0 & 5.1 & 5.1 & 5.0 & 5.0 & 5.2 & 5.2 & 5.3 \\
 & Shifted $0.2^\circ$ & 21.6 & 0.3 & 15.2 & 17.2 & 0.2 & 11.8 & 11.1 & 3.0 & 8.1 \\
 & Shifted $0.5^\circ$ & 24.8 & 0.3 & 18.6 & 21.2 & 0.2 & 15.5 & 31.9 & 0.6 & 19.7 \\
 & Over-sharp & 72.5 & 1.1 & 49.6 & 84.8 & 1.1 & 61.1 & 46.6 & 2.7 & 33.9 \\
\cmidrule(l){2-11}
 & Scattered $0.2^\circ$ & 4.9 & 9.5 & 8.5 & 4.6 & 10.0 & 9.1 & 4.7 & 9.0 & 7.7 \\
 & Scattered $0.5^\circ$ & 5.1 & 8.4 & 7.5 & 4.7 & 8.7 & 7.6 & 4.3 & 13.6 & 11.3 \\
 & Uniform & 5.9 & 7.7 & 7.6 & 6.0 & 7.7 & 7.2 & 5.3 & 9.2 & 8.6 \\
\midrule
\multicolumn{11}{@{}l}{\textbf{Panel B: Tie-break share (By $U$), randomized (Rand.), and conservative (Cons.) rejection (\%)}} \\
 & Forecast & By $U$ & Rand. & Cons. & By $U$ & Rand. & Cons. & By $U$ & Rand. & Cons. \\
\midrule
California & ETAS (correct) & 11.8 & 5.0 & 1.2 & 4.0 & 5.1 & 2.5 & 0.3 & 5.3 & 5.2 \\
 & Shifted $0.2^\circ$ & 48.8 & 37.3 & 19.6 & 11.9 & 30.7 & 23.5 & 0.7 & 18.1 & 17.7 \\
 & Shifted $0.5^\circ$ & 53.1 & 42.2 & 22.2 & 12.5 & 34.6 & 26.9 & 1.4 & 62.6 & 62.0 \\
 & Over-sharp & 1.2 & 85.8 & 85.1 & 0.2 & 89.5 & 89.3 & 0.7 & 53.2 & 52.8 \\
 & Uniform & 37.9 & 5.9 & 1.5 & 10.9 & 5.2 & 1.0 & 0.5 & 4.0 & 3.8 \\
\addlinespace
Italy & ETAS (correct) & 28.6 & 5.2 & 0.9 & 13.6 & 5.1 & 0.7 & 0.7 & 5.2 & 4.7 \\
 & Shifted $0.2^\circ$ & 56.9 & 21.6 & 12.2 & 22.1 & 17.2 & 10.5 & 1.0 & 11.1 & 10.5 \\
 & Shifted $0.5^\circ$ & 61.9 & 24.8 & 14.3 & 23.4 & 21.2 & 13.1 & 2.0 & 31.9 & 30.6 \\
 & Over-sharp & 18.8 & 72.5 & 58.5 & 1.4 & 84.8 & 83.9 & 1.3 & 46.6 & 45.8 \\
 & Uniform & 54.3 & 5.9 & 1.7 & 25.1 & 6.0 & 1.6 & 1.0 & 5.3 & 4.7 \\
\bottomrule
\end{tabular}
\end{table}

```

## Archived Table: `tab_real_days.tex`
```tex
\begin{table}[!htbp]
\centering\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{All arms on the real days of the long windows (512 catalogs): share of days with events that get a verdict, three-valued rejections (randomized in parentheses), abstentions on single-event days, verdict changes from the native test (abstain$\to$verdict, verdict$\to$abstain, pass$\to$reject / reject$\to$pass), and descriptive Kolmogorov--Smirnov distance of real-day p-values from uniform with independent-uniform (repaired) or date-matched pseudo-observation (native) 95\% reference quantiles in brackets (dependent days; descriptive only). Fresh tie draws explain small differences from \cref{tab:long}.}
\label{tab:realdays}
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
Arm & Decided & Reject (rand.) & Abst.\ $n_o{=}1$ & A$\to$V & V$\to$A & P$\to$R / R$\to$P & KS [ref.] \\
\midrule
\multicolumn{8}{@{}l}{\emph{California, 644 days}} \\
Native & 88.0 & 1.7 (1.7) & 33.8 & -- & -- & -- & 0.188 [0.228] \\
Native $0.5^\circ$ & 98.8 & 7.3 (7.3) & 4.6 & 69 & 0 & 22 / 3 & 0.060 [0.055] \\
Native QT & 89.8 & 3.3 (3.3) & 31.5 & 11 & 0 & 9 / 0 & 0.153 [0.175] \\
Pooled LOO & 95.7 & 5.0 (7.6) & 16.9 & 50 & 1 & 5 / 7 & 0.041 [0.053] \\
Exact-count LOO & 83.1 & 1.2 (6.5) & 34.6 & 0 & 32 & 6 / 5 & -- \\
Size-binned LOO & 91.8 & 3.6 (6.8) & 32.3 & 27 & 3 & 11 / 7 & -- \\
Pooled LOO $0.5^\circ$ & 99.2 & 5.4 (6.1) & 2.3 & 74 & 2 & 18 / 6 & 0.030 [0.053] \\
Exact-count LOO $0.5^\circ$ & 94.7 & 3.4 (4.8) & 6.9 & 68 & 25 & 13 / 7 & 0.048 [0.054] \\
Pooled LOO QT & 96.7 & 6.1 (8.5) & 12.3 & 57 & 1 & 6 / 7 & 0.065 [0.053] \\
Exact-count LOO QT & 84.9 & 1.9 (5.9) & 32.3 & 13 & 33 & 8 / 7 & 0.097 [0.054] \\
\midrule
\multicolumn{8}{@{}l}{\emph{Italy, 560 days}} \\
Native & 72.5 & 0.0 (0.0) & 48.6 & -- & -- & -- & 0.253 [0.284] \\
Native $0.5^\circ$ & 97.5 & 4.8 (4.8) & 6.6 & 140 & 0 & 9 / 0 & 0.094 [0.074] \\
Native QT & 95.2 & 7.3 (7.3) & 12.6 & 127 & 0 & 22 / 0 & 0.086 [0.069] \\
Pooled LOO & 84.6 & 0.7 (5.2) & 47.0 & 68 & 0 & 0 / 0 & 0.044 [0.057] \\
Exact-count LOO & 68.2 & 0.0 (5.4) & 48.6 & 0 & 24 & 0 / 0 & -- \\
Size-binned LOO & 75.0 & 0.7 (5.7) & 48.6 & 14 & 0 & 2 / 0 & -- \\
Pooled LOO $0.5^\circ$ & 98.6 & 2.7 (3.9) & 2.7 & 146 & 0 & 2 / 0 & 0.055 [0.057] \\
Exact-count LOO $0.5^\circ$ & 92.9 & 1.4 (3.2) & 7.7 & 137 & 23 & 1 / 0 & 0.030 [0.058] \\
Pooled LOO QT & 97.7 & 4.3 (5.7) & 6.0 & 143 & 2 & 3 / 0 & 0.063 [0.057] \\
Exact-count LOO QT & 90.2 & 2.9 (5.4) & 12.0 & 120 & 21 & 8 / 0 & 0.059 [0.058] \\
\bottomrule
\end{tabular}
\end{table}

```

## Archived Table: `tab_receipts.tex`
```tex
\begin{table}[!htbp]
\centering\scriptsize
\setlength{\tabcolsep}{1.8pt}
\renewcommand{\arraystretch}{0.96}
\caption{Frozen protocol and audit receipt SHA-256 digests. Every bundled row prints the exact delivered public SHA-256 matching \texttt{artifact-index.json} 100\% verbatim (all twenty-nine cross-domain and extended audit receipts in the bottom nine blocks also match \texttt{evidence\_manifest.json} verbatim); \texttt{anonymized-digest-map.json} additionally binds pre-sanitization internal digests (such as Row~1's source \texttt{396db166...}) to their delivered public targets (verified by \texttt{python3 scripts/verify\_submission.py} inside the extracted verification archive and \texttt{scripts/verify\_artifact.py -{}-index-only} in the source tree). Unlicensed third-party upstream artifacts are marked \emph{(external, not bundled)}.}
\label{tab:receipts}
\begin{tabular}{@{}ll@{}}
\toprule
Artifact & SHA-256 \\
\midrule
Clustered audit protocol (deliv.; src \texttt{396db166}) & \texttt{\ShaClusteredAuditProtoPublic{}} \\
Paired benchmark protocol (delivered) & \texttt{\ShaPairedBenchProtoPublic{}} \\
Raw-catalog sample protocol & \texttt{5e85add6719326904f352f0d6b8dd2c63e431d04b7829f0704b6c8d744b2ee1e} \\
Clustered audit receipt (\texttt{run.json}, delivered) & \texttt{\ShaClusteredAuditReceiptPublic{}} \\
Benchmark paired receipt & \texttt{480661d746d3d7e54c3c040dc381c976c1ca2eeafc0d59ff5f4993c1cfeb90ac} \\
Sample output receipt & \texttt{b67ba1a6cef4f577f886baf99e0fe8a6e7f85315744669c2a06792c3c1c18dd8} \\
ComCat replay data & \texttt{5380f71c826e0026634f4e044e18fcbc3e755dd041a031fbc72853e29a748c98} \\
EarthquakeNPP runtime receipt \emph{(external)} & \texttt{5824ae974d0f425f985920ffa6a7dae705cfabd16d10dd04233d982a5cea53b4} \\
SMASH application \emph{(external)} & \texttt{53b7eea804db0a57e13edf6837e43c56a602cffa9d82b6a2df95680c38516d96} \\
SMASH checkpoint \emph{(external)} & \texttt{23c2f7afc674386cf378c04b32a8d5d37e254fab9aad0af4846bcc39cc14c9d3} \\
\midrule
Clustered theory \& feasibility-hybrid audit & \texttt{\ShaTheoryAudit{}} \\
Open MIT Chronological Neural STPP ($0.5^\circ$, 10k/d) & \texttt{\ShaNeuralStpp{}} \\
12-detector PyOD + dual ECOD/COPOD audit & \texttt{\ShaPyodTwelve{}} \\
4-task GPU-trained PyTorch NPE SBI audit & \texttt{\ShaNeuralSbi{}} \\
\midrule
Thm.\ 2 CIs \& Prop.\ 6 partition & \texttt{\ShaTheoryVTwoThree{}} \\
Unified 4-rule SBC \& mis.\ NPE & \texttt{\ShaSbcUnifiedVTwoThree{}} \\
Open STPP spec \& 27d bootstrap & \texttt{\ShaStppDetailsVTwoThree{}} \\
PyOD \texttt{DIF} bug \& Wine rand. & \texttt{\ShaDifDiagnosisVTwoThree{}} \\
\midrule
Contiguous Prop.\ 6 \& STPP CI (prior) & \texttt{\ShaContiguousHybridVTwoFour{}} \\
Exact-exchangeable vs.\ ref.-only SBC edges & \texttt{\ShaSbcExactVTwoFour{}} \\
Two-bug \texttt{DIF} mixed-batch ablation & \texttt{\ShaDifMixedAblationVTwoFour{}} \\
\midrule
Nearest-border gap-split Contiguous Prop.\ 6 & \texttt{\ShaContiguousHybridVTwoFive{}} \\
Dual-grid ($0.5^\circ$ + $0.1^\circ$) Open MIT Neural STPP & \texttt{\ShaStppFineGridVTwoFive{}} \\
Full-test matched \texttt{DIF} \& Breast \texttt{tanh} & \texttt{\ShaDifFullTestVTwoFive{}} \\
\midrule
Exact-ratio \texttt{loo\_scores}, \texttt{p\_exact} \& \texttt{bool} API parity & \texttt{\ShaApiParityVTwoSix{}} \\
Controlled 5-arm \texttt{DIF} activation/scale intervention & \texttt{\ShaDifInterventionVTwoSix{}} \\
\midrule
Exact-ratio API parity \& tie diagnosis (accepted) & \texttt{\ShaApiParityVTwoSeven{}} \\
Dual-grid STPP parity \& Thm.\ 2 zero-padding & \texttt{\ShaStppParityZeropadVTwoSeven{}} \\
\midrule
PyOD 3.6.9 2-cohort release check & \texttt{7a09c0976ec8132d5c73cedb6c5d093cca73cfa0b1a05cae0d1f0339b779f564} \\
STPP archived/normalized refit \& cond.\ alloc. & \texttt{b88e1a45d3585d196bb87ddeda15fa592cb152f00c195c0fd88799748848719b} \\
NPE own-coordinate replay (540 counts) & \texttt{4e8d9aa1e04c4ea531010b10a8270950539e578a7d7b81643a07c635bcdf7ef5} \\
PyOD 3.6.9 mixed batches (4{,}450 anomalies) & \texttt{1e14fbd83fcadb2b7b130a97dd079d9c24b17304334b5f7c05b779c930d78b31} \\
72k decoupled neural SBI \& discrete-null SBC & \texttt{65821b5dadcb671429f3ce8718ba061d55a1c6a562fb26d9ef449b559302f3be} \\
\midrule
PyOD 3.6.9 equal batches (4{,}350 anomalies) & \texttt{27ca5500afb28a548673af15133f0f92ec21a6f4c5f31505f89afff4af631ab3} \\
5-seed decoupled neural SBI \& discrete SBC (360k) & \texttt{f3fbbeefc68c78cb5685789380031dfa7285cf4ce2a92ba2a5dc693487bf34c3} \\
5-seed SBI per-trial binary \& rank archive (\texttt{.npz}) & \texttt{cee4b42cd6d3ab0c6e7b5780f3d3e48979267c4c8317f802a4c549a572c171c1} \\
\midrule
PyOD 3.6.9 equal-batch \& exact $2\times$-dup.\ controls & \texttt{9e548e8f50ee5095fd50c7a514bd233a63f4edc6e9895a1053303e95fb3533cc} \\
Multi-arch (MDN+RQ-NSF) 5-seed SBI \& mechanism & \texttt{1720da43c465af2feff1b5e0fadb8e845bd3fcf614b76f189279828f0ca2fad4} \\
Multi-arch SBI per-trial binary \& rank archive (\texttt{.npz}) & \texttt{30090a8bc83c562221ed5e9dd387d9e5b1dd9d2c112a396f6120c018c4670665} \\
Post hoc exact-count selection \& masked-power audit & \texttt{c4c7cbd15fe0743c8847ce4badc89ce9ccb16a9e1f95f836abf334016996e972} \\
\bottomrule
\end{tabular}
\end{table}

```

## Archived Table: `tab_sbc_exact_and_unified.tex`
```tex
\begin{table}[!htbp]
\centering\scriptsize
\setlength{\tabcolsep}{2.0pt}
\renewcommand{\arraystretch}{0.83}
\caption{Unified single-draw discretized SBC comparison and exact-exchangeable vs.\ reference-only edge ablation (nominal 5\%, per-tail level $a=1/40=0.025$). Rule~A is the asymmetric single-EDF rule ($p^-=(b+e)/m$, reject if $p^-<a$ or $p^->1-a$), Rule~B symmetric inclusive ($\min(p^-,p^+)<a$), Rule~C randomized rank, Rule~D exact rational three-valued. \textbf{Panel A:} Analytic 4D mixture and 10D Gaussian ($2K{=}256$, 2{,}000 trials/cell). \textbf{Panels B--D:} Exact-exchangeable (symmetric pooled and fit-only split, exact 5.0000\% null) vs.\ reference-only quantile edges (type-7 expected masses $(h_{j+1}-h_j)/(m+1)$ for uniform draws; \cref{app:proofs}) and input-transform sensitivity across four \texttt{sbibm} tasks. \textbf{Panel E:} Historical randomized population-level Talts SBC rank uniformity ($\chi^2_9$ and KS over $R$ held-out draws, separate from the strict-rank stream in \cref{tab:sbidecoupled} Panel~C).}
\label{tab:v23-sbc-unified}
\textbf{Panel A: analytic benchmark at $2K=256$, 2{,}000 trials per cell.}
\begin{tabular}{llrrrrrr}
\toprule
Posterior & Bins & Rule A & Pred.\ A & Rule B & Rule C & 3v rej. & 3v abs.\\
\midrule
Mixture 4D & 3, fixed $[-0.75,0.75]$ & 41.8 & 42.1 & 0.0 & 4.3 & 0.0 & 84.8 \\
 & 3, fixed pop. & 33.7 & 33.3 & 0.0 & 4.1 & 0.0 & 69.3 \\
 & 3, reference-only & 33.9 & 33.3 & 0.0 & 4.4 & 0.0 & 69.3 \\
 & 10, fixed pop. & 10.1 & 10.0 & 0.0 & 5.4 & 0.0 & 20.2 \\
 & 10, reference-only & 10.2 & 10.0 & 0.0 & 5.1 & 0.0 & 20.5 \\
Gaussian 10D & 3, fixed $[-0.75,0.75]$ & 22.0 & 22.7 & 0.0 & 5.4 & 0.0 & 43.9 \\
 & 3, fixed pop. & 32.6 & 33.3 & 0.0 & 5.7 & 0.0 & 66.2 \\
 & 3, reference-only & 33.0 & 33.3 & 0.0 & 5.8 & 0.0 & 66.7 \\
 & 10, fixed pop. & 10.2 & 10.0 & 0.0 & 4.7 & 0.0 & 20.1 \\
 & 10, reference-only & 10.3 & 10.0 & 0.0 & 5.1 & 0.0 & 20.2 \\
\bottomrule
\end{tabular}
\par\vspace{1pt}\scriptsize Exact exchangeable null. Under fixed edges with population bin probabilities $(p_1,\dots,p_B)$ and cumulative masses $F_k=\sum_{j=1}^k p_j$, $p^-(k)\to F_k$ as $m\to\infty$, so under independent sampling Rule~A has asymptotic rejection rate $\sum_{k: F_k<a\text{ or }F_k>1-a} p_k + \tfrac{1}{2}\sum_{k: F_k=a\text{ or }F_k=1-a} p_k$ (exact boundary masses $F_k\in\{a,1-a\}$ reject with limiting probability $1/2$ by the CLT); this reduces to the top-bin mass $p_B$ precisely when $F_1>a$ and $F_{B-1}<1-a$ (strictly satisfied in all Panel~A rows: $42.13\%$ Mixture, $22.66\%$ Gaussian, whereas a bottom bin with $p_1<a$ adds $p_1$), and is $\approx 1/B$ under reference-only edges; Rule~B cannot reject whenever every reference bin contains at least $\lfloor a m\rfloor+1$ draws. Rule~C achieves exact $5.0000\%$ level under symmetric/fit-only edges (\cref{tab:v23-sbc-unified}) and near-nominal approximate level under reference-only edges; Rule~D abstains on ties ($\approx 2/B$ under the null) with $0.0\%$ certain rejection.

\par\smallskip
\par\vspace{2pt}
\textbf{Panel B: Analytic $\mathrm{Uniform}(0,1)$ Rule~C (2{,}000 trials/cell, 12{,}000 total) \& exact null levels (\%).}
\begin{tabular}{@{}rrrrrrr@{}}
\toprule
Bins $B$ & $2K$ & Symmetric & Fit-only & Ref.-only & Ref.-only exact & Sym./Fit exact \\
\midrule
3 & 64 & 5.00 & 4.95 & 4.95 & 4.8913 & \textbf{5.0000} \\
3 & 256 & 4.25 & 4.20 & 4.20 & 4.9713 & \textbf{5.0000} \\
3 & 1024 & 4.35 & 4.40 & 4.35 & 4.9927 & \textbf{5.0000} \\
10 & 64 & 5.30 & 4.95 & 4.85 & 4.5625 & \textbf{5.0000} \\
10 & 256 & 5.20 & 4.85 & 5.20 & 4.9074 & \textbf{5.0000} \\
10 & 1024 & 5.55 & 5.80 & 5.50 & 4.9663 & \textbf{5.0000} \\
\bottomrule
\end{tabular}
\par\vspace{2pt}
\textbf{Panel C: Input-transform sensitivity, four tasks at $2K=256$ (4{,}000 trials/row), all four rules (\%).}
\begin{tabular}{@{}llrrrrrrrr@{}}
\toprule
Edge construction & Arm & A3 & A10 & B3 & B10 & C3 & C10 & D3 abs. & D10 abs. \\
\midrule
Symmetric pooled & exact neural null & 34.4 & 10.6 & 0.0 & 0.0 & 5.5 & 5.2 & 67.5 & 20.7 \\
 & well-trained holdout & 31.3 & 9.0 & 0.0 & 0.0 & 4.8 & 4.6 & 65.5 & 18.4 \\
 & compound arm & 0.8 & 0.1 & 0.0 & 0.0 & 6.8 & 19.6 & 86.9 & 77.4 \\
 & own transform & 18.4 & 4.3 & 0.0 & 0.0 & 5.5 & 7.4 & 72.2 & 29.6 \\
\midrule
Fit-only split & exact neural null & 34.5 & 11.2 & 0.0 & 0.2 & 5.4 & 5.2 & 67.8 & 21.7 \\
 & well-trained holdout & 31.6 & 9.4 & 0.0 & 0.0 & 4.6 & 4.6 & 65.6 & 19.4 \\
 & compound arm & 0.8 & 0.4 & 0.0 & 0.3 & 6.9 & 19.8 & 86.9 & 77.6 \\
 & own transform & 18.4 & 4.5 & 0.0 & 0.1 & 5.3 & 7.2 & 72.5 & 30.6 \\
\midrule
Reference-only & exact neural null & 34.4 & 10.8 & 0.0 & 0.0 & 5.5 & 5.2 & 67.5 & 21.2 \\
 & well-trained holdout & 31.3 & 9.2 & 0.0 & 0.0 & 4.8 & 4.6 & 65.5 & 18.8 \\
 & compound arm & 0.8 & 0.1 & 0.0 & 0.0 & 6.7 & 18.9 & 86.9 & 77.6 \\
 & own transform & 18.4 & 4.4 & 0.0 & 0.0 & 5.5 & 7.3 & 72.2 & 30.0 \\
\bottomrule
\end{tabular}
\par\vspace{2pt}
\textbf{Panel D: Neural null, Rule~C. Measured rates and exchangeability guarantees (\%, 4{,}000 trials per cell).}
\begin{tabular}{@{}llrrrrrr@{}}
\toprule
Edge construction & Bins & $2K{=}64$ & $2K{=}256$ & $2K{=}1024$ & Exact 64 & Exact 256 & Exact 1024 \\
\midrule
Symmetric pooled & 3 / 10 & 5.2 / 6.0 & 5.5 / 5.2 & 5.3 / 4.9 & \textbf{5.0000} / \textbf{5.0000} & \textbf{5.0000} / \textbf{5.0000} & \textbf{5.0000} / \textbf{5.0000} \\
Fit-only split & 3 / 10 & 5.5 / 5.9 & 5.4 / 5.2 & 5.4 / 5.2 & \textbf{5.0000} / \textbf{5.0000} & \textbf{5.0000} / \textbf{5.0000} & \textbf{5.0000} / \textbf{5.0000} \\
Reference-only & 3 / 10 & 5.2 / 5.5 & 5.5 / 5.2 & 5.3 / 4.9 & --- & --- & --- \\
\bottomrule
\end{tabular}
\par\vspace{2pt}
\textbf{Panel E: Historical randomized population-level SBC rank uniformity (Talts et al.\ 2018; separate from strict ranks).}\\
\begin{tabular}{@{}llrrrr@{}}
\toprule
Task & Arm & $R$ & $\chi^2_{9}$ & $\chi^2$ $p$ & KS $p$\\
\midrule
Two Moons & null / holdout / compound & 3{,}000 & 7.4 / 6.4 / 9{,}066.1 & 0.60 / 0.70 / 0 & 0.58 / 0.54 / 0 \\
SLCP & null / holdout / compound & 3{,}000 & 5.1 / 35.4 / 11{,}564.5 & 0.83 / $5{\times}10^{-5}$ / 0 & 0.81 / 0.10 / 0 \\
Lin.\ Gauss.\ 10D & null / holdout / compound & 3{,}000 & 5.5 / 2.7 / 18{,}290.0 & 0.79 / 0.97 / 0 & 0.95 / 0.43 / 0 \\
BernGLM 10D & null / holdout / compound & 3{,}000 & 16.2 / 5.9 / 25{,}973.1 & 0.064 / 0.75 / 0 & 0.19 / 0.56 / 0 \\
\midrule
\textbf{Pooled (4 tasks)} & null / holdout / compound & 12{,}000 & 4.70 / 19.38 / 60{,}360.3 & 0.86 / 0.022 / 0 & 0.62 / 0.14 / 0 \\
\bottomrule
\end{tabular}
\par\vspace{1pt}{\scriptsize Panel~E uses historical randomized continuous ranks $(b+U(e+1))/(m+1)$ across trials (seed-0 strict-rank stream separately gives 26.11 equal vs.\ 10.20, $p{=}0.335$ discrete; five-seed strict-rank SBC for MDN and RQ-NSF appears in \cref{tab:sbidecoupled} Panel~C).}
\end{table}

```
