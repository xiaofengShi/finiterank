# FiniteRank

有限参考库秩检验的系统审计工具包：面向有限模拟目录库、可交换支持度诊断与逐点共形异常阈值的有限样本校准方法。

[English](README.md) · **简体中文**

[![arXiv](https://img.shields.io/badge/arXiv-2612.21959-b31b1b)](https://arxiv.org/abs/2612.21959)
[![Hugging Face Papers](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Paper-ffd21e)](https://huggingface.co/papers/2612.21959)
[![中文深读图谱](https://img.shields.io/badge/Deep%20Reading-%E4%B8%AD%E6%96%87%E6%B7%B1%E8%AF%BB%E5%9B%BE%E8%B0%B1-2563eb)](https://xiaofengshi.github.io/paper-reading-skill/finiterank-deep-read.html)
[![代码许可：MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![论文许可：CC BY 4.0](https://img.shields.io/badge/paper-CC%20BY%204.0-lightgrey)](LICENSE-paper)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![纯标准库核心](https://img.shields.io/badge/core-pure%20stdlib-teal)](src/finiterank/spatial_rank.py)
[![Zenodo 概念 DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.23943524-blue)](https://doi.org/10.5281/zenodo.23943524)

**[arXiv:2612.21959](https://arxiv.org/abs/2612.21959)** ·
**[Hugging Face](https://huggingface.co/papers/2612.21959)** ·
**[论文（PDF）](https://arxiv.org/pdf/2612.21959)** ·
**[项目主页](https://xiaofengshi.github.io/finiterank/zh/)** ·
**[中文深读图谱](https://xiaofengshi.github.io/paper-reading-skill/finiterank-deep-read.html)** ·
**[视频简介（6.1 分钟）](#视频简介)** ·
**[运行示例](examples/README.md)** ·
**[复现指南（英文）](docs/reproducing.md)** ·
**[English](README.md)**

*Auditing Rank-Based Evaluation with Finite Reference Banks.* Xiaofeng Shi、Qian Kou、Hua Zhou，北京智源人工智能研究院（BAAI）。[arXiv:2612.21959](https://arxiv.org/abs/2612.21959)（`cs.LG`，2026 年 12 月）· [PDF](https://arxiv.org/pdf/2612.21959)。

> **命名说明：** 论文中提到的零依赖核心模块 `spatial_rank` 在本包中以 `finiterank.spatial_rank` 提供，并已全部重导出至顶层（`import finiterank as fr`）。

## 视频简介

[![FiniteRank v0.3.0 论文视频简介无声预览，点击打开带解说的完整视频](paper/video/teaser_zh.gif)](paper/video/finiterank_summary_zh.mp4)

约 6.1 分钟 1080p 全篇核心发现视频导览的无声预览（涵盖秩对称模式 I–IIIb、定理 1–2、命题 6、10k 加州 ETAS、细网格神经 STPP、掩码 ETAS 功效、PyOD 3.6.9 精确 $2\times$ 复制对照与 160 模型 MDN/RQ-NSF 神经 SBI；采用 `qwen-audio-3.0-tts-plus` / `longanzhi` 48 kHz 语音合成）。打开带声音的完整视频：

**[中文 MP4](paper/video/finiterank_summary_zh.mp4)** ·
**[English MP4](paper/video/finiterank_summary.mp4)** ·
[中文字幕 SRT](paper/video/finiterank_summary_zh.srt) ·
[中文解说稿](paper/video/narration_script_zh.md) ·
[全部视频文件](paper/video/)

## 快速开始

需要 Python 3.10+。`finiterank.spatial_rank` 中的精确有理数秩区间、三值判定规则与 Proposition 6 可行性分箱**仅依赖 Python 标准库**；数值数组打分惰性导入 NumPy，同时支持稠密二维数组与 SciPy 稀疏矩阵/数组。

```bash
pip install -e .                  # 零第三方依赖的纯标准库核心
pip install -e ".[array]"         # 安装 NumPy 与 SciPy 用于 LOO/split/逐点打分
pip install -e ".[test]"          # 安装 pytest 测试依赖
python -m pytest -q
```

验证精确有理数核心零第三方导入：

```bash
PYTHONPATH=src python3 -S -c "import sys, finiterank, finiterank.spatial_rank; assert 'numpy' not in sys.modules and 'scipy' not in sys.modules; print('STDLIB_OK')"
```

目录空间一致性审计、支持度诊断与逐点共形异常校准的最小示例：

```python
import numpy as np
import finiterank as fr

# 将模拟参考目录（前 2K 行）与观测目录（最后一行）堆叠为网格计数矩阵
catalogs = np.array([[2, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 2]], dtype=int)

# 1) 置换等变 O(nnz) 留一目录得分：平滑对数（tau=1）或有界 Brier（tau=0）
log_scores, sizes = fr.loo_scores(catalogs, tau=1.0)
brier_scores, _ = fr.loo_brier_scores(catalogs)  # return_exact=True 返回精确 Fraction

# 2) Theorem 2 可交换参考库单例支持度诊断（无需额外模拟）
diag = fr.catalog_singleton_diagnostics(catalogs)

# 3) 分层随机秩与 Proposition 6 连续可行性混合分箱：
#    m_min=None（汇总）、m_min=1（精确计数）、m_min=100（Mondrian 规模分箱）、
#    feasibility_hybrid_bins(sizes, cutoff=0.05)（零小层弃权）
rank = fr.stratified_rank(log_scores, sizes, uniform=0.37, m_min=1)

# 4) 精确有理数三值判定与弃权归因（标准库 fractions.Fraction）
verdict = fr.classify_three_valued(rank, cutoff=0.025, two_sided=True, inclusive=True)
cause = fr.classify_abstention_cause(rank, cutoff=0.025, two_sided=True, inclusive=True)
# -> verdict='abstain', cause='underpowered_stratum' (min_stratum_for_rejection(0.025, two_sided=True) == 39)

# 5) 查询批不变的逐点 ECOD / COPOD 打分 + 有限样本共形阈值校准
fit_x = np.random.default_rng(0).normal(size=(80, 4))
cal_x = np.random.default_rng(1).normal(size=(40, 4))
test_x = np.random.default_rng(2).normal(size=(10, 4))
cal_s = fr.ecod_single_point_scores(fit_x, cal_x)       # 或 fr.copod_single_point_scores
test_s = fr.ecod_single_point_scores(fit_x, test_x)
cal_out = fr.split_rank(cal_scores=cal_s, test_scores=test_s, alpha=0.05)
```

针对 pyCSEP `CatalogForecast` 对象，可先将每份目录转为网格空间计数行（`c.spatial_counts()`），再将模拟参考与观测堆叠（`np.vstack([ref_rows, obs_row])` 或 `scipy.sparse.vstack`）。安装 NumPy 与 SciPy 后，双库辅助接口 `from finiterank import spatial_ensemble_audit` 也可惰性导入使用。

克隆本仓库后可直接运行全部三个自包含示例（`examples/`）：

```bash
python examples/spatial_rank_demo.py
python examples/budget_sweep_demo.py
python examples/anomaly_cutoff_demo.py
```

## 核心问题：秩对称性准则

当空间支持稀疏、或同一个有限参考库既用于拟合评分函数又用于构建比较分布时，秩检验往往在汇总指标上看似校准，实则在机制层面系统性失灵。我们将地震预测检验（`pyCSEP`）、异常检测（`PyOD 3.6.9` / `2.0.5`）与神经基于模拟的推断（SBI）中的失效统一归结为同一**秩对称性准则**（*目标样本与参考样本互换位置时，两者评分是否保持不变*）：

1. **Mode I — 拟合角色非对称（$O(1/M)$）：** 参考样本使用包含自身的经验密度打分，系统性抬高参考得分（`Proposition 1`、KL/$\chi^2$ 偏移界及 KDE 自核崩塌）。
2. **Mode II — 支持过滤与并列（稀疏比例极限）：** 静默删除落在参考支持外的观测事件，恰恰剔除校准检验应当拒绝的异常样本（`Theorem 1` 比例极限在全部 32 项精确并列零假设指标上误差 $\le 1.1\text{ pp}$；`Theorem 2` 可交换目录单例缺失质量与无效率定律；`Proposition 2` 并列主导律）。
3. **Mode IIIa — 查询批耦合（$O(1)$ 持久失效）：** 直推式批量打分破坏校准/查询标签互换与同伴组成不变性（`DIF` 批内标准化、`ECOD`/`COPOD` 拼接训练与查询行的经验 CDF）。
4. **Mode IIIb — 输入标准化失配（$O(1)$ 持久失效）：** 模拟器与后验样本间不匹配的标准化映射在双神经网络家族上均占主导，且随参考预算增大而加剧。

## 主要实证结果

以下全部数值与 [`paper/preprint/manuscript.pdf`](paper/preprint/manuscript.pdf)（47 页：9 页正文、参考文献 pp. 10–12、附录 A–G pp. 13–47；6 张图、30 张编号表，8 张次级历史表完整归档于 [`EXTENDED_AUDITS.md`](paper/preprint/EXTENDED_AUDITS.md)）严格一致：

| 基准 / 审计场景 | 原始 / 基线表现 | 修复 / 分层结果 |
|---|---|---|
| **合成 92,000 面板零假设**（8 单元，`2K ∈ {512, 10k}`，5% 下尾） | 原始有效拒绝率跨度 `0.0%–68.8%`（均匀 $\lambda=20$、10k 为 `22.2%`；无效率最高 `74.0%`；`Theorem 1` 误差 $\le 1.1\text{ pp}$） | 独立划分（`4.75%–5.18%`）与对称 LOO（`4.72%–5.20%`）零无效、全单元恢复校准 |
| **10k 加州 ETAS EarthquakeNPP**（105 天，`980` 次非空检验） | 双尾（$0.05\le p\le 0.95$）：原始通过 `874`（`11/980` 无效）。5% 下尾 `42/969`，保留未采样事件在 `130` 次删除子集内新增 `84` 次拒绝 | 对称 LOO（$\tau=1$）通过 `876` 却与原始反向翻转 **`64` 次**（跨 $\tau\in\{1,100,J\}$ 与 Brier 翻转 `30–64` 次；全部 `64/30/57` 次 log/split 翻转在 98 个常规日，7 个 Ridgecrest 日为 `0/70`） |
| **细网格意大利神经 STPP**（`3,988` 次目标，$0.1^\circ$ vs. $0.5^\circ$ 网格） | 细化网格使原始无效数从 `1/3,988` 飙升至 **`250/3,988`**；这 250 次占零假设下池化 LOO 拒绝数的 **`207/216`（原始 `95.5%` / 归一化 `94.8%`）** | 精确计数 LOO 消除池化单例偏差后，原生无效仍剔除 **`58.7% / 56.5%`** 的预期拒绝（$n_o=1$ 为 `100%`，$n_o=2$ 为 `69.8%/67.0%`）；纯库证书 $(s-n)/(b+1)>\alpha$ 在 `25/25` 触发日对 $n\le 2$ 检出池化 LOO 失效 |
| **已知错误 ETAS 与意大利四叉树留出集**（512 目录/天） | 事后对精确计数 LOO 施加原生有效掩码并重匹配 `5.0%` 零假设，在 **15/16** 加州/意大利错配单元擦除 **`-3.6` 至 `-65.6 pp`** 功效。预注册 196 天意大利四叉树精确减汇总为 **`-2.64 pp` `[-7.54, +2.76]`**（未达 `+5.0 pp` 目标） | 连续可行性混合分层（`Proposition 6`）将小层弃权降至 `0.00%`，意大利零假设 `4.92%`（活跃日偏移 `14.10%`），并给出事后等实得零假设曲线（`5.0%` 处 `+2.86 [+0.47, +5.22] pp`） |
| **PyOD 3.6.9 150 拟合 6 上下文审计**（5 队列 × 10 划分 × 3 检测器，`4,450` 正常 / `4,350` 异常锚点） | 等批同伴组成替换翻转 **`17.40%` `DIF`**、**`3.98%` `ECOD`**、**`7.40%` `COPOD`** 异常判定。精确 $2\times$ 查询复制干净拆解机制：**`DIF` `0/4,350`（`0.00%`）**，而 **`ECOD` `173/4,350`（`3.98%`）** 与 **`COPOD` `254/4,350`（`5.84%`）** 因训练+查询混合权重而漂移 | 内置逐点包装在全部 6 种上下文实现 **`0/4,450` 正常与 `0/4,350` 异常翻转**（DIF $\max|\Delta|\le 3.33\times 10^{-16}$；ECOD/COPOD 为 `0`），5% 检出率稳定于 `42.34%` / `35.03%` / `37.36%` |
| **5-Seed 多架构神经 SBI 与 SBC**（4 个 `sbibm` 任务，**160 模型 / 840,000 配对评测**：80 MDN + 80 RQ-NSF） | 跨标准化失配在双家族均占主导（MDN **`+40.14/+49.80 pp`**，RQ-NSF **`+43.24/+44.78 pp`**）；朴素等箱 SBC 虚高零假设 $\chi^2_{27}$（MDN `129.75` / RQ-NSF `191.44`） | 5-seed 匹配神经零假设精确回归 **`5.05 ± 0.13%`**（MDN，离散零假设 SBC $\chi^2_{27}=15.64, p=0.959$）与 **`5.09 ± 0.09%`**（RQ-NSF，$\chi^2_{27}=37.37, p=0.088$）；RQ-NSF 将留出 LOO KDE 由 `3.92%` 升至 `4.67%`，缓解后验方差收缩（`0.958 -> 0.979`） |

![机器学习生态审计：PyOD 3.6.9 六上下文批不变性与 160 模型 5-seed MDN/RQ-NSF 神经 SBI 与 SBC](paper/preprint/figures/ml_ecosystem_pyod_and_neural_sbi.png)

![加州与意大利 ETAS 目录库上的聚集缺失质量诊断与三值可行性前沿](paper/preprint/figures/clustered_missing_mass_and_pareto.png)

**适用边界与说明。** 精确校准保证在正确模型满足可交换性时成立；`Theorem 1` 假设条件独立落点与有界集中，`Theorem 2(i)` 需要可交换性，真实地震日结果保持回溯描述性质。事后审计（掩码 ETAS 功效损失、意大利等实得零假设曲线、归一化 STPP 重拟合）均显式标注为 post hoc，并与预注册 `-2.64 pp` 未达目标并列报告。本文所有结论均针对统计评测检验方法，不对具体地震预测模型作优劣排名。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `src/finiterank/` | 公开 `finiterank` v0.3.0 包（`spatial_rank.py` 纯标准库核心 + `ecod_single_point_scores`、`copod_single_point_scores`、`catalog_singleton_diagnostics`、`feasibility_hybrid_bins`；`calibration.py`；`ensemble_audit.py`） |
| `examples/` | [三个轻量自包含可运行示例](examples/README.md)（`spatial_rank_demo.py`、`budget_sweep_demo.py`、`anomaly_cutoff_demo.py`） |
| `tests/` | 单元测试（77 项常规单测 + 3 项可选原生 pyCSEP 单测），覆盖纯标准库 `-S` 隔离、精确有理数边界、LOO/Brier/Mondrian/可行性混合秩、单例诊断、逐点 ECOD/COPOD 批不变性与 `split_rank` |
| `data/attributed/` | 原始 UCI Statlog Landsat 与 Shuttle 数据压缩包及第三方数据致谢文档（`ISIDE.md`、`LANDSAT.md`、`SHUTTLE.md`） |
| `paper/` | [署名预印本（`paper/preprint/`：47 页 PDF、LaTeX 源码、6 张图、30 张编号表、`EXTENDED_AUDITS.md`、`claims.csv`、`PROVENANCE.md`、`REPRODUCE.md`）及双语 1080p 简介视频（`paper/video/`）](paper/README.md) |
| `docs/` | [复现指南（英文）](docs/reproducing.md)，区分本仓库直接运行项、统一离线验真脚本（`verify_submission.py`）与完整 Zenodo 证据包重放 |
| `site/` | 中英双语 GitHub Pages 主页源码（运行 `sh site/build.sh` 生成至 `_site/`） |
| `.github/workflows/` | 自动化单元测试与示例冒烟检查（`tests.yml`）及 GitHub Pages 部署（`pages.yml`） |

## 引用

Xiaofeng Shi、Qian Kou、Hua Zhou。*Auditing Rank-Based Evaluation with Finite Reference Banks*，[arXiv:2612.21959](https://arxiv.org/abs/2612.21959)，2026。（[PDF](https://arxiv.org/pdf/2612.21959) · [CITATION.cff](CITATION.cff)）

```bibtex
@misc{shi2026auditing,
  title         = {Auditing Rank-Based Evaluation with Finite Reference Banks},
  author        = {Shi, Xiaofeng and Kou, Qian and Zhou, Hua},
  year          = {2026},
  eprint        = {2612.21959},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.21959}
}
```

## 许可

代码（`src/`、`examples/`、`tests/`）：MIT 许可（`LICENSE`）。论文、图片与表格（`paper/`）：CC BY 4.0 许可（`LICENSE-paper`）。第三方数据致谢、上游软件许可及明确不重新分发 SMASH 原始目录的说明见 [`NOTICE`](NOTICE)。
