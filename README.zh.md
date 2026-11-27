# QuakeRank

地震预报的校准空间一致性检验：可直接替换 pyCSEP 目录 S 检验的秩修复方法。

[English](README.md) · **简体中文**

[![证据存档 DOI](https://img.shields.io/badge/evidence-10.5281%2Fzenodo.23943525-blue)](https://doi.org/10.5281/zenodo.23943525)
[![代码许可：MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![论文许可：CC BY 4.0](https://img.shields.io/badge/paper-CC%20BY%204.0-lightgrey)](LICENSE-paper)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)

**[项目主页](https://xiaofengshi.github.io/quakerank/zh/)** ·
**[论文 PDF（英文）](paper/r18_preprint_20261104_v1/manuscript.pdf)** ·
**[复现指南（英文）](docs/reproducing.md)**

*A Correct Forecast Can Fail Its Own Test: Diagnosing and Repairing Finite-Simulation
Spatial Consistency Tests for Earthquake Forecasts.* Xiaofeng Shi、Hua Zhou，北京智源人工智能研究院。

## 视频简介

[![视频简介的无声预览，点击打开带声音的完整视频](paper/video/teaser_zh.gif)](paper/video/correct_forecast_paper_video_zh.mp4)

这是无声预览。打开带声音的完整视频（约三分钟）：
**[中文](paper/video/correct_forecast_paper_video_zh.mp4)** ·
**[English](paper/video/correct_forecast_paper_video.mp4)** ·
[字幕和文稿](paper/video/)

## 问题

评估生成式地震预报时，通常先模拟有限份地震目录，再判断真实目录是否像其中之一。在这种情形下，
pyCSEP 的目录空间检验控制不住误拒率，即使预报就是生成数据的真实分布。原因有三个：

- **重用：**模拟目录用自身拟合的密度打分。
- **删除：**落在未被采样网格中的观测事件被悄悄删掉。
- **并列：**在日尺度发生率下，大多数结果由包含式的并列规则决定。

一条含这三项、没有拟合常数的渐近定律，预测了冻结实验中每个零假设拒绝率和无效率，误差不超过
1.1 个百分点（并列按精确算术计数）。

修复思路是把观测当成又一份模拟目录。独立划分和对称的留一目录秩，在可交换性下都严格有效，
对任何模拟预算都成立。

## 主要结果

名义水平 5% 下的拒绝率，除另有说明外均在有效结果中计算。

| 场景 | 原始 pyCSEP | 修复方法 |
|---|---|---|
| 正确的均匀预报，10,000 份目录 | 22% | 已校准 |
| 92,000 面板实验的全部 8 个零假设单元（16 个修复比率） | 0.0–68.8% | 4.72–5.20% |
| ETAS 伪观测，加州，6,570 次检验 | 1.2%，8.7% 无定义 | 独立划分 4.9%，对称 5.1% |
| ETAS 伪观测，意大利，5,794 次检验 | 0.3%，25.4% 无定义 | 独立划分 4.8%，对称 5.5% |

面对位置偏移的预报，在相同检验水平下做的事后比较（原始检验的阈值在正确模型上调到 5%；
加州，512 份目录）表明，修复方法的优势大部分来自随机打破并列：偏移 0.5 度时，原始检验
拒绝 25.9%，对称修复 34.6%，不做随机抽取的对称修复 26.9%。面对过度集中的预报，修复方法
的拒绝率仍是原始检验的二到三倍（89.5% 和 89.3%，对比 31.6%）。意大利的结果相近。预印本
中按通过计入原始检验无定义结果得到的 1.4 到 2.6 倍比值已撤回。

有效性保证只在预报正确时成立。部分功效来自随机打破并列，因此应在随机秩之外同时报告保守秩
(b+e+1)/(m+1)。在日尺度发生率下，即使校准过的检验也很少能发现大幅偏移。这些结论针对评估
方法，不针对任何预报模型。

## 快速开始

需要 Python 3.10 或更高版本：

```bash
pip install -e ".[test]"
python -m pytest
```

输入是网格化的计数矩阵，每行一份目录。下面的代码同时运行两种修复：

```python
import numpy as np
from quakerank import spatial_ensemble_audit

rng = np.random.default_rng(0)
cells, rate = 7682, 20 / 7682
a = rng.poisson(rate, size=(256, cells))    # 模拟目录，前一半
b = rng.poisson(rate, size=(256, cells))    # 模拟目录，后一半
observed = rng.poisson(rate, size=(1, cells))

result = spatial_ensemble_audit(a, b, observed, uniforms=rng.random(4))
print(result['symmetric']['p'], result['independent']['p'])
```

`symmetric` 和 `independent` 是两种修复。`reuse` 和 `reuse_pooled` 是样本内对照，没有校准。
当 `p` 低于你设定的水平时拒绝。检验不适用时（例如观测为空）`p` 为 `None`，原因写在 `reason` 中。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `src/quakerank/` | 修复方法的公开导入入口 |
| `src/wellworld/` | 具体实现，包名沿用冻结运行脚本导入的名称 |
| `scripts/` | 实验运行、评分、表格和图，[按阶段索引](scripts/README.md) |
| `configs/` | 冻结的实验协议 |
| `data/` | 意大利目录快照和历史种子记录 |
| `paper/` | [预印本、冻结稿件、结论登记表和视频](paper/README.md) |
| `docs/` | [复现指南](docs/reproducing.md)和协议说明 |
| `site/` | 项目主页源码，运行 `sh site/build.sh` 后生成到 `_site/` |
| `tests/` | 单元测试，不需要 pyCSEP 和证据存档 |
| `.github/workflows/` | 单元测试和主页部署 |

文件路径（包括扁平的 `scripts/` 目录）是证据链的一部分：清单、种子记录和适配器都引用了这些路径，
其中一些还用哈希固定，所以不要移动。

## 复现结果

[docs/reproducing.md](docs/reproducing.md) 列出了论文中每张表和图对应的脚本与配置，也说明了
pyCSEP 0.6.3、真实预报所需的依赖，以及如何校验证据存档。存档发布于
[10.5281/zenodo.23943525](https://doi.org/10.5281/zenodo.23943525)。

## 引用

```bibtex
@misc{shi2026correct,
  title={A Correct Forecast Can Fail Its Own Test: Diagnosing and Repairing
         Finite-Simulation Spatial Consistency Tests for Earthquake Forecasts},
  author={Shi, Xiaofeng and Zhou, Hua},
  year={2026},
  note={Preprint; code, protocols and evidence manifest in this repository}
}
```

## 许可

代码采用 MIT 许可（`LICENSE`）。论文、表格和图采用 CC BY 4.0 许可（`LICENSE-paper`）。
第三方数据的致谢和上游来源见 `NOTICE`。
