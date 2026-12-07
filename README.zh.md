# FiniteRank

面向有限模拟目录库与共形异常阈值的有限样本校准秩检验工具包。

[English](README.md) · **简体中文**

[![代码许可：MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![论文许可：CC BY 4.0](https://img.shields.io/badge/paper-CC%20BY%204.0-lightgrey)](LICENSE-paper)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![纯标准库核心](https://img.shields.io/badge/core-pure%20stdlib-teal)](src/finiterank/spatial_rank.py)
[![Zenodo 概念 DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.23943524-blue)](https://doi.org/10.5281/zenodo.23943524)

**[项目主页](https://xiaofengshi.github.io/finiterank/zh/)** ·
**[论文（英文 PDF）](paper/preprint/manuscript.pdf)** ·
**[视频简介](#视频简介)** ·
**[运行示例](examples/README.md)** ·
**[复现指南（英文）](docs/reproducing.md)** ·
**[English](README.md)**

*How Reference Reuse and Event Removal Shape Earthquake Forecast Evaluation.* Xiaofeng Shi、Qian Kou、Hua Zhou，北京智源人工智能研究院。

## 视频简介

[![FiniteRank 论文视频简介无声预览，点击打开带解说的完整视频](paper/video/teaser_zh.gif)](paper/video/finiterank_summary_zh.mp4)

约 3.6 分钟 1080p 核心发现视频导览的无声预览。打开带声音的完整视频：
**[中文 MP4](paper/video/finiterank_summary_zh.mp4)** ·
**[English MP4](paper/video/finiterank_summary.mp4)** ·
[中文字幕 SRT](paper/video/finiterank_summary_zh.srt) ·
[中文解说稿](paper/video/narration_script_zh.md) ·
[全部视频文件](paper/video/)

## 快速开始

需要 Python 3.10+。`finiterank.spatial_rank` 中的精确有理数秩区间与三值判定规则**仅依赖 Python 标准库**；数值数组打分惰性导入 NumPy，同时支持稠密二维数组与 SciPy 稀疏矩阵。

```bash
pip install -e .                  # 零第三方依赖的纯标准库核心
pip install -e ".[array]"         # 安装 NumPy 与 SciPy 用于 LOO/split 数值打分
pip install -e ".[test]"          # 安装 pytest 测试依赖
python -m pytest -q
```

验证精确有理数核心零第三方导入：

```bash
PYTHONPATH=src python3 -S -c "import sys, finiterank, finiterank.spatial_rank; assert 'numpy' not in sys.modules; print('STDLIB_OK')"
```

目录空间一致性评估与异常检测阈值校准的最小示例：

```python
import numpy as np
import finiterank as fr

# 将模拟参考目录（前 2K 行）与观测目录（最后一行）堆叠为网格计数矩阵
catalogs = np.array([[2, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 2]], dtype=int)

# 1) 置换等变 O(nnz) 留一目录得分：平滑对数（tau=1）或有界 Brier（tau=0）
log_scores, sizes = fr.loo_scores(catalogs, tau=1.0)
brier_scores, _ = fr.loo_brier_scores(catalogs)

# 2) 分层随机秩：
#    m_min=None（汇总）、m_min=1（精确计数）、m_min=100（Mondrian 规模分箱）、
#    hybrid_exact_max=2 & m_min=100（n<=2 精确计数，n>=3 规模分箱）
rank = fr.stratified_rank(log_scores, sizes, uniform=0.37, m_min=1)

# 3) 精确有理数三值判定与弃权归因（标准库 fractions.Fraction）
verdict = fr.classify_three_valued(rank, cutoff=0.025, two_sided=True, inclusive=True)
cause = fr.classify_abstention_cause(rank, cutoff=0.025, two_sided=True, inclusive=True)
# -> verdict='abstain', cause='underpowered_stratum' (min_stratum_for_rejection(0.025, two_sided=True) == 39)

# 4) 归纳式异常检测器有限样本共形校准（直推式 ECOD 需对校准点与测试点逐点单样本打分）
cal_out = fr.split_rank(cal_scores=[0.1, 0.4, 0.9], test_scores=[1.2, 0.2], alpha=0.05)
```

针对 pyCSEP `CatalogForecast` 对象，可先将每份目录转为网格空间计数行（`c.spatial_counts()`），再将模拟参考与观测堆叠（`np.vstack([ref_rows, obs_row])` 或 `scipy.sparse.vstack`）。安装 NumPy 与 SciPy 后，双库辅助接口 `from finiterank import spatial_ensemble_audit` 也可惰性导入使用。

克隆本仓库后可直接运行全部三个自包含示例（`examples/`）：

```bash
python examples/spatial_rank_demo.py
python examples/budget_sweep_demo.py
python examples/anomaly_cutoff_demo.py
```

## 解决的问题

基于有限模拟目录库或训练样本库的检验，往往在汇总指标上看似校准，实则在机制层面失效。对 pyCSEP 目录空间一致性检验（S-test）与连续固定 $\alpha$ 异常阈值（`PyOD 2.0.5`）的系统审计分离出四类机制：

1. **样本内参考重用：** 模拟参考目录使用包含自身的经验密度打分，系统性抬高参考得分（`Proposition 1` 及确定性 KL/$\chi^2$ 偏移界）。
2. **静默事件删除：** 落在未采样网格（$F_j = 0$）中的观测事件被静默剔除，去掉 $-\infty$ 项并反向拉高观测得分（`Eq. 1`）。
3. **未随机化并列：** 在稀疏的日尺度发生率下，目录集中落在单次访问底分 $\log(1/M)$ 上，包含式与严格并列规则压垮或撑满尾部拒绝率（`Proposition 2`）。
4. **直推批次泄漏（连续异常阈值）：** 在固定 $\alpha$ 异常检测中，KDE 因自核重用而崩塌；直推式 `ECOD`（`yzhao062/pyod#426`）在拼接训练集与混合测试批时，把测试异常泄漏进经验分布阈值。

在条件独立落点与有界集中假设下，**Theorem 1** 建立了网格数 $J$ 与模拟预算 $2K \to \infty$、平均汇总计数 $\bar\mu = 2K\lambda/J$ 固定时的比例极限，不含任何拟合常数即可统一刻画重用、删除与并列，在同面板基准全部 32 项精确并列零假设指标上误差不超过 `1.1 个百分点`。

![预算扫描图：原始 pyCSEP S 检验在正确模型下的拒绝率随模拟预算在 0-69% 间剧烈波动，而校准参考始终贴近 5% 名义线](paper/preprint/figures/budget_sweep.png)

将观测目录与模拟参考置入完全对称的置换等变框架并保留全部观测事件，即可在任意模拟预算下获得有限样本有效校准（`Propositions 3–4`）。根据 **Proposition 5**，汇总（pooled）LOO Brier 在零重叠稀疏目录上存在反向规模梯度（随事件数 $n_d$ 严格递减），因此在可能存在计数失配时应配合精确计数分层（`m_min=1`）。

![方法对比与决策几何：非对称原始 S 检验对比置换等变对称 LOO 打分及精确有理数三值判定几何](paper/preprint/figures/method_and_decision.png)

## 论文核心结果

下表全部数值均与随附论文（[`paper/preprint/manuscript.pdf`](paper/preprint/manuscript.pdf)）严格一致：

| 基准 / 审计场景 | 原始 / 基线表现 | 修复 / 分层结果 |
|---|---|---|
| **合成 92,000 面板校准实验**（8 个零假设单元，$2K \in \{512, 10{,}000\}$，5% 下尾） | 有效拒绝率跨越 `0.0%–68.8%`（均匀 $\lambda=20$、10k 目录下为 `22.2%`；$\lambda=2$、512 目录下无效率高达 `74.0%`） | 独立划分（`4.75%–5.18%`）与对称 LOO（`4.72%–5.20%`）全部通过 16 单元 Bonferroni 校准门控，零无效结果 |
| **合成 $2K=512$ Brier 与纯计数偏移对照**（每单元 2,000 面板，均匀 $\lambda=2\to 4$） | 汇总 LOO Brier（$\tau=0$）在零重叠 $\lambda=2$ 零假设 $n_o \ge 5$ 时拒绝率达 `100.0%`，纯计数偏移下产生 **`21.45%` 随机 / `17.85%` 三值** 误报 | 精确计数 LOO 消除反向规模梯度：纯计数偏移下恢复至 **`5.25%` 随机 / `0.00%` 三值**（稀疏热点偏移下精确计数 Brier 与 log 一致为 `14.60% / 1.30%`） |
| **10k 加州 ETAS EarthquakeNPP 基准**（105 天，`980` 次非空检验） | 5% 下尾：原始 pyCSEP 拒绝 `42/969`（`4.3%`，`11` 次无效）；保留未采样事件会新增 **`84`** 次拒绝（平滑重用达 `126/980`），全部位于 `130` 次事件删除子集。双尾规则（$0.05\le p\le 0.95$）：原始通过 `874` 次 | 对称 LOO log（$\tau=1$）通过 `876` 次，却与原始结论发生 **`64` 次反向翻转**（净变化 `+31 / -29`）；跨越 $\tau \in \{1, 100, J=7{,}682\}$ 与 LOO Brier，翻转数为 **`30–64`**（$\tau=J$ 降至 `30`；Brier 为 `51`，其中 `44` 次子集内抵消）。全部 `64/30/57` 次 log/split 翻转均发生在 **`98` 个常规日期**（7 个 Ridgecrest 余震日为 `0/70`）。同网格 $0.5^\circ$ 真实加州日变化为单尾 `0/90`、双尾 `1/90` |
| **预注册意大利留出集**（196 天四叉树 `896` 次；168 天 $0.5^\circ$ `1,724` 次） | 196 天四叉树（$0.35^\circ$ 双尾）：汇总 LOO 在 $n_o=1$ 零假设上过度拒绝（`12.96%`），却漏检活跃日（$n_o \ge 3$）偏移（`0.33%`） | 匹配阈值下精确计数减汇总为 **`-2.64 pp`（`95% CI [-7.54, +2.76]`）**，排除 `+5.0 pp` 预注册界值（名义阈值 `+1.81 pp [-0.67, +4.40]`）；同时将活跃日（$n_o \ge 3$）检出率从 `0.33%` 恢复至 **`11.99%`**，代价是三值偏移弃权率翻倍（`27.90%` 对比 `13.73%`；90 个真实日通过/拒绝/弃权：原始 `82/0/8`、汇总 `81/1/8`、精确计数 `74/0/16`）。168 天单尾留出对比为 **`+3.13 pp`（`[-0.80, +9.84] pp`，无定论）** |
| **7 检测器 PyOD 与 30 划分 Landsat 36D / Shuttle ECOD 审计**（名义 5%） | 严重自核崩塌仅集中在 KDE：Landsat（默认 `bw=1.0`）**`+49.44 ± 3.67 pp`**（`54.69% -> 5.25%`），Shuttle（`bw=0.10`）**`88.28% -> 5.36%`**（GMM `+2.87 ± 2.23 pp`；OCSVM/IForest/LOF/KNN 仅 `+0.10–+0.72 pp`）。混合批次 `ECOD` 误报率崩塌至 **`0.00% / 1.55%`**（原始）与 **`0.00% / 1.44%`**（`split_rank`） | 单点归纳打分将 Landsat / Shuttle 上的 `ECOD` 误报率恢复至 **`5.26% / 4.70%`**（原始）与 **`4.78% / 4.96%`**（`split_rank`），并将异常检出率由 `11.82% / 28.32%` 提升至 **`51.60% / 62.52%`** |

在 Bayliss 等（2022）外部五年加州 inlabru 存档（`18` 个模型-时间窗单元，5% 下尾）上，汇总 LOO 仅改变 `1/18` 个结论（`SRMSNK` 2011–2016 由拒绝转为通过），精确计数分层给出 12 通过、3 拒绝与 3 弃权。

![10k 加州 ETAS 按删除子集拆解的拒绝率抵消现象，以及 Landsat 36D 与 Shuttle 上的 7 检测器 PyOD / ECOD 审计结果](paper/preprint/figures/benchmark_cancellation.png)

**适用边界与说明。** 校准保证在正确预报满足可交换性时成立。汇总 LOO Brier 缓解了 $\tau=1$ 的对数悬崖，但在稀疏场景下要求计数模型准确或改用精确计数分层；精确计数 LOO 以稀疏日更高的三值弃权率换取按计数条件的精确校准。本文所有结论均针对统计检验方法本身，不对具体地震预报模型作优劣评判。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `src/finiterank/` | 公开 `finiterank` 包（`spatial_rank.py` 纯标准库核心、`calibration.py`、`ensemble_audit.py`） |
| `examples/` | [三个轻量自包含可运行示例](examples/README.md)（`spatial_rank_demo.py`、`budget_sweep_demo.py`、`anomaly_cutoff_demo.py`） |
| `tests/` | 覆盖纯标准库隔离、精确有理数边界、LOO/Brier/Mondrian/混合秩、`split_rank` 与校准工具的单元测试 |
| `data/attributed/` | 原始 UCI Statlog Landsat 与 Shuttle 数据压缩包及第三方数据致谢文档（`ISIDE.md`、`LANDSAT.md`、`SHUTTLE.md`） |
| `paper/` | [署名预印本（`paper/preprint/`）、LaTeX 源码、9 张图、表格及中英双语 1080p 简介视频（`paper/video/`）](paper/README.md) |
| `docs/` | [复现指南（英文）](docs/reproducing.md)，区分本仓库直接运行项与完整 Zenodo 证据包离线重放 |
| `site/` | 中英双语 GitHub Pages 主页源码（运行 `sh site/build.sh` 生成至 `_site/`） |
| `.github/workflows/` | 自动化单元测试与示例冒烟检查（`tests.yml`）及 GitHub Pages 部署（`pages.yml`） |

## 引用

```bibtex
@misc{shi2026reuse,
  title={How Reference Reuse and Event Removal Shape Earthquake Forecast Evaluation},
  author={Shi, Xiaofeng and Kou, Qian and Zhou, Hua},
  year={2026},
  note={Preprint; FiniteRank code, protocols, and paper at https://github.com/xiaofengShi/finiterank}
}
```

## 许可

代码（`src/`、`examples/`、`tests/`）：MIT 许可（`LICENSE`）。论文、图片与表格（`paper/`）：CC BY 4.0 许可（`LICENSE-paper`）。第三方数据致谢、上游软件许可及明确不重新分发 SMASH 原始目录的说明见 [`NOTICE`](NOTICE)。
