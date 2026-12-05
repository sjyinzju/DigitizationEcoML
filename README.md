# DigitizationEcoML

本项目研究中国 A 股上市公司数字化水平与就业规模、学历结构和岗位结构的关系。正式数据按企业和财年组织，覆盖 2015–2023 年。保留历史退市公司的合资格年度，提供金融行业和 ST/PT 标记。

## 本地数据和构建

准备 Python 3.11 或 3.12，将原始工作簿和压缩包放在 `Data/raw`。默认读取 `E:/QuantData` 的已发布清单及规范 Parquet，并复用 `E:/quant` 的读取机制。三条路径均可用构建脚本的 `--raw-dir`、`--quant-root`、`--quant-project` 调整。冻结数据版本和供应方字段映射见 [数据源配置](Data/config/sources.yaml)。

```powershell
python -m pip install -e ".[test]"
python -B scripts/build_panel.py
python -B scripts/validate_panel.py
python -B -m pytest -q -p no:cacheprovider
```

复用现有 Quant 环境时，可将它的依赖目录加入当前 PowerShell 会话的 `PYTHONPATH`，并使用装有 openpyxl 的 Python 3.11。构建对压缩包成员直接读取，在项目目录完成验收后发布 Parquet 和统计报告。

## 交付物

| 本地文件或报告 | 内容 |
| --- | --- |
| `Data/final/firm_year_panel.parquet` | 2015–2023 年企业年度面板，103 个字段 |
| `Data/processed/digital.parquet` | 三套数字化口径的并集，含行业排名与辅助历史 |
| `Data/processed/employment.parquet` | 就业人数、份额和质量状态，含辅助历史 |
| `Data/processed/controls.parquet` | 年度上市资格、财务、第一大股东及所选报表的公告日期 |
| [Data/final/data_dictionary.csv](Data/final/data_dictionary.csv) | 与正式表一一对应的数据字典 |
| [Data/reports/data_quality.md](Data/reports/data_quality.md) | 实际质量结果、覆盖缺口、分研究任务样本量 |
| [Data/reports/coverage.csv](Data/reports/coverage.csv) | 年度与行业样本、逐字段覆盖、数字化交集与研究样本 |
| [Data/reports/field_statistics.csv](Data/reports/field_statistics.csv) | 字段分布与缺失统计 |
| [Data/reports/merge_report.md](Data/reports/merge_report.md) | 合并顺序、上市资格和数据源匹配统计 |

示例读取保留六位股票代码与财年。按实际任务选择有效因变量、解释变量和控制变量。

```python
import pandas as pd

panel = pd.read_parquet("Data/final/firm_year_panel.parquet")
columns = ["stock_code", "year", "x_text_intensity", "y_technical_share", "z_size_lag1"]
sample = panel[columns].dropna()
```

## 年度口径与质量状态

面板以年末合资格并具有有效就业结果的公司年度为基础，要求三套数字化测量中至少一套有效。各时序特征以真实相邻财年为准，历史期可独立于正式样本的数字化匹配。

- 技术采用广度为六类指示之和。年报文本用源表已标准化的四维比例，熵值综合指数保留供应方原值。行业百分位从合资格文本样本计算。数字无形资产的人民币元金额与比例独立保留。
- 就业分类人数的分母为员工总数。检查人数与原比例，保留有依据的有效分项和显式零值。学历或岗位状态有 `ok`、`recalculated`、`partial`、`other_conflict`、`conflict`、`unavailable`。`other_conflict` 表示其他类与总数冲突，保留经核对的细分项。`partial` 表示观测分类未覆盖全体员工。
- 财务取年度合并报表，使用实际报告期与披露日期，并按配置选择源内一致的披露版本。第一大股东取年度公告单一有效批次，按最大持股数对应的总股本占比计算。
- 2013–2014 年只用于期初值和滞后项。年份、历史资料涵盖范围、首年动态字段及核心控制共同样本见 [质量报告](Data/reports/data_quality.md)。

在因果任务中明确数字化的处理时点，区分核心控制、潜在中介和结果。预测任务按研究设计划分训练和验证年份，退市日期用于资格核对。各时期的公告可用日期与财务年度是两个时间概念。

## 数据来源与再使用

本研究使用知行数据分析数据库的企业数字化文本数据及 DataSeed 数据库的数字化无形资产研究数据。熵值法以赵宸宇、王文春、李雪松（2021，《财贸经济》）为参考，资产口径以张永珅、李小波、邢铭强（2021，《审计研究》）为参考。财务与证券数据来自本机 QuantData 的 TuShare 归档。供应方文件与含授权数据的结果由本机保存。
