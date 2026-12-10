# DigitizationEcoML

本项目研究中国 A 股上市公司数字化水平与就业规模、学历结构和岗位结构的关系。正式数据按企业和财年组织，覆盖 2015–2023 年。保留历史退市公司的合资格年度，提供金融行业和 ST/PT 标记。

## 本地数据和构建

准备 Python 3.11 或 3.12，将原始工作簿和压缩包放在 `Data/raw`。默认读取 `E:/QuantData` 的已发布清单及规范 Parquet，并复用 `E:/quant` 的读取机制。三条路径均可用构建脚本的 `--raw-dir`、`--quant-root`、`--quant-project` 调整。冻结数据版本和供应方字段映射见 [数据源配置](Data/config/sources.yaml)。

```powershell
python -m pip install -e ".[test,collect]"
python -B scripts/backfill_panel.py --plan
python -B scripts/backfill_panel.py
python -B scripts/build_panel.py
python -B scripts/validate_panel.py
python -B -m pytest -q -p no:cacheprovider
```

已有补采文件时直接运行构建。补采按实际缺失年度提交单股请求，复用 `E:/quant` 的现有限速和凭据，进度与有效结果保存到 `Data/supplement/tushare_annual.jsonl`。再次运行会继续尚未完成的请求。QuantData 以只读方式复用。覆盖率比较基线是仓库中的 `9776f90`，构建通过 Git 读取当时的汇总覆盖率。

复用现有 Quant 环境时，可将它的依赖目录加入当前 PowerShell 会话的 `PYTHONPATH`，并使用装有 openpyxl 的 Python 3.11。构建对压缩包成员直接读取，在项目目录完成验收后发布 Parquet 和统计报告。

## 交付物

| 本地文件或报告 | 内容 |
| --- | --- |
| `Data/final/firm_year_panel.parquet` | 2015–2023 年企业年度面板，110 个字段 |
| `Data/final/digital_composite.parquet` | 当前研究的三维原值、维度分、综合分、相邻年度滞后与差分 |
| `Data/processed/digital.parquet` | 三套数字化口径的并集，含行业排名与辅助历史 |
| `Data/processed/employment.parquet` | 就业人数、份额和质量状态，含辅助历史 |
| `Data/processed/controls.parquet` | 年度上市资格、财务、第一大股东及所选报表的公告日期 |
| [Data/final/data_dictionary.csv](Data/final/data_dictionary.csv) | 与正式表一一对应的数据字典 |
| [Data/reports/data_quality.md](Data/reports/data_quality.md) | 实际质量结果、覆盖缺口、分研究任务样本量 |
| [Data/reports/coverage.csv](Data/reports/coverage.csv) | 年度与行业样本、逐字段覆盖、数字化交集与研究样本 |
| [Data/reports/field_statistics.csv](Data/reports/field_statistics.csv) | 字段分布与缺失统计 |
| [Data/reports/merge_report.md](Data/reports/merge_report.md) | 合并顺序、上市资格和数据源匹配统计 |
| [Data/reports/backfill_report.md](Data/reports/backfill_report.md) | 单股补采、异常值处理、覆盖率和共同样本前后比较 |
| [Data/reports/modeling_readiness.md](Data/reports/modeling_readiness.md) | 冻结面板的原始口径覆盖和预处理验收 |

## 建模入口

[研究设计](research_design.md) 规定四个核心问题、十五个子问题、变量和估计规范。就业响应画像、年中预测和服务资源配置的任务见 [Q4 补充研究设计](research_design_q4.md)。

样本、变量选择、时期和模型预处理由 [modeling.yaml](Data/config/modeling.yaml) 管理。构造输入后以实际训练样本拟合变换，验证和测试沿用同一组参数。

```python
from digitization_ecoml.common import ROOT
from digitization_ecoml.modeling import (
    build_design, chronological_split, modeling_config, modeling_inputs, preprocessor,
)

config = modeling_config()
panel, history = modeling_inputs(ROOT / "Data")
design = build_design(
    panel, history, config, outcome="y_technical_share", measure="text",
    relation="lagged", purpose="prediction", estimator="lasso",
)
train, validation, test = chronological_split(design.keys, config)
x = design.features()
transform = preprocessor(x, config, "lasso", treatment=design.treatment.name)
x_train = transform.fit_transform(x.iloc[train])
x_validation = transform.transform(x.iloc[validation])
x_test = transform.transform(x.iloc[test])
```

双向固定效应使用企业、年份键。对后双重选择、DML 和因果森林，`design.treatment`、`design.controls` 和 `design.outcome` 分开调用。`company_folds` 按公司分折，`forward_folds` 保持训练期资料先于检验期。预测入口使用上一年数字化数据，并按实际披露日检查截至结果财年末的可得性。因果设计中，协变量财年早于处理财年，具体处理日以研究设计及相关公告为准。

示例读取保留六位股票代码与财年。按实际任务选择有效因变量、解释变量和控制变量。

```python
import pandas as pd
from digitization_ecoml.composite import add_composite

panel = add_composite(pd.read_parquet("Data/final/firm_year_panel.parquet"))
columns = ["stock_code", "year", "x_digital_composite", "y_technical_share", "z_size_lag1"]
sample = panel[columns].dropna()
```

## 描述性分析与建模可行性

在本地正式面板和已有处理文件齐备时，从仓库根目录运行以下命令。图表使用系统安装的中文字体，例如思源黑体。

```powershell
python -m pip install -e ".[descriptive]"
python -X utf8 -B research/descriptive/run_descriptive.py
```

脚本重算 D1–D5，生成 33 张汇总表、15 张高分辨率图，并更新本地 `Data/final/digital_composite.parquet`。使用 `--tables-only` 可跳过绘图。项目提供 [描述性分析报告](results/descriptive/report.md)、[12 个子问题的建模准备报告](results/descriptive/modeling_readiness.md)、[文献核查](results/descriptive/literature.md)、[统计表目录](results/descriptive/tables) 和 [图表目录](results/descriptive/figures)。描述性样本保留金融和 ST/PT 企业，以问题所需字段的有效性筛选。

## 正式实证研究

[研究报告和十五题证据索引](results/empirical/report.md) 汇总主要结果。[实施规格](research/empirical/specifications.md) 对应估计、时间偏移、样本与输出。[汇总表](results/empirical/tables) 和 [图表](results/empirical/figures) 由冻结面板和已处理历史表生成。

```powershell
python -m pip install -e ".[empirical]"
Rscript -e 'install.packages("grf", repos="https://cloud.r-project.org")'
python -X utf8 -B -m research.empirical.run_empirical
```

从仓库根目录运行。Q3.3 的诚实森林和 Q3.5 的渠道预测使用 R `grf`。如 `Rscript` 未加入 PATH，可用 `DIGITIZATION_RSCRIPT` 指向可执行文件。复用 Windows 上另装的 R 库须设置 `R_LIBS_USER`，中文目录可使用 `LC_ALL='Chinese (Simplified)_China.utf8'`。

```powershell
python -X utf8 -B -m research.empirical.run_empirical --part q33_profiles --part q35_discovery --part q35_mediation
```

该命令重算第四轮企业画像、候选机制筛选和非线性中介估计。中介入口使用候选机制筛选生成的训练排序。[第四轮运行清单](results/empirical/q3_fourth_manifest.json) 记录冻结数据、代码版本和验证口径。

```powershell
python -X utf8 -B -m research.empirical.run_empirical --part q33 --part q34 --part q35
python -X utf8 -B -m research.empirical.run_empirical --part q3_baseline
```

第一条重算三题的深化结果，可以单独传入任一部分。Q3.3 的企业年龄读取 `Data/config/sources.yaml` 指定的冻结 QuantData 快照中的公司成立日期和北交所代码映射。第二条复跑三个问题的原交互、森林、期限和渠道规格，原表名与图名保持一致。`--part q1`、`--part q2`、`--part q3`、`--part nonlinearity` 和 `--part forest` 延续原入口。实证入口从完整面板重建固定参考分布，再筛选各问题样本。[深化运行清单](results/empirical/q3_deep_manifest.json) 与[基准运行清单](results/empirical/run_manifest.json) 记录样本、代码、种子及依赖版本。

### Q4 经济决策与应用

```powershell
python -X utf8 -B -m research.empirical.run_empirical --part q41 --part q42 --part q43
```

三个入口可独立运行。`q41` 应用或生成响应森林的本地结果，`q42` 训练年中预测并保存测试预测，`q43` 读取两项前置结果并计算服务策略。`Data/auxiliary/q4/` 保存企业级结果。[Q4 研究报告及六项措施](results/empirical/q4_report.md) · [运行清单](results/empirical/q4_manifest.json)

## 年度口径与质量状态

面板以年末合资格并具有有效就业结果的公司年度为基础，要求三套数字化测量中至少一套有效。各时序特征以真实相邻财年为准，历史期可独立于正式样本的数字化匹配。

- 技术采用广度为六类指示之和。年报文本用源表已标准化的四维比例，熵值综合指数保留供应方原值。行业百分位从合资格文本样本计算。数字无形资产的人民币元金额与比例独立保留。
- 就业分类人数的分母为员工总数。保留显式零值，原比例舍入唯一对应整数或已披露分类可靠闭合时恢复缺失人数。`recovered` 标记有据恢复，`other_conflict` 标记其他类与总数冲突，`partial` 标记部分分类覆盖。员工对数增长和技术人员对数人数变化均使用真实上一财年。
- 财务取年度合并报表，使用实际报告期与披露日期，并按配置选择源内一致的披露版本。第一大股东使用单一公告批次中的最大持股数。同批包含全体和无限售两份名单时核对总股本口径。
- 研发投入合计与利润表研发费用分别保存。2017 年的费用可由之后披露的比较栏恢复，滞后费用率按实际公布日期检查。增长率和收入分母使用 `z_operating_revenue`。金融企业用合并营业总收入，原始 `z_revenue` 留作追溯。
- 2013–2014 年只用于期初值和滞后项。年份、历史资料涵盖范围、首年动态字段及核心控制共同样本见 [质量报告](Data/reports/data_quality.md)。

在因果任务中明确数字化的处理时点，区分核心控制、潜在中介和结果。预测任务按研究设计划分训练和验证年份，退市日期用于资格核对。各时期的公告可用日期与财务年度是两个时间概念。

## 数据来源与再使用

本研究使用知行数据分析数据库的企业数字化文本数据及 DataSeed 数据库的数字化无形资产研究数据。熵值法以赵宸宇、王文春、李雪松（2021，《财贸经济》）为参考，资产口径以张永珅、李小波、邢铭强（2021，《审计研究》）为参考。财务与证券数据来自本机 QuantData 的 TuShare 归档。供应方文件与含授权数据的结果由本机保存。
