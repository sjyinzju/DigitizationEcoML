from itertools import combinations

import pandas as pd


OUTCOMES = {
    "本科及以上员工占比": ["y_bachelor_plus_share"],
    "技术人员占比": ["y_technical_share"],
    "生产人员占比": ["y_production_share"],
    "员工人数增长率": ["y_employees_growth"],
    "本科及以上占比变化": ["y_bachelor_plus_share_change"],
    "技术人员占比变化": ["y_technical_share_change"],
    "生产人员占比变化": ["y_production_share_change"],
    "三项结构变化至少一项": [
        "y_bachelor_plus_share_change", "y_technical_share_change", "y_production_share_change",
    ],
}


def markdown_table(header, rows):
    def row(values):
        return "| " + " | ".join(str(value) for value in values) + " |"

    return "\n".join([row(header), row(["---"] * len(header)), *(row(values) for values in rows)])


def metrics_table(items):
    return markdown_table(("检查项", "数量"), [(label, f"{count:,}") for label, count in items.items()])


def coverage_row(scope, metric, n, denominator, year=None, industry=None, measure=None, subset=None):
    return {
        "scope": scope, "year": year, "industry": industry, "metric": metric, "measure": measure,
        "subset": subset, "n": n, "denominator": denominator, "rate": n / denominator if denominator else None,
    }


def measure_counts(flags):
    pairs = {f"{a}＋{b}": (flags[a] & flags[b]).sum() for a, b in combinations(flags.columns, 2)}
    return {
        **flags.sum().to_dict(), **pairs,
        "任一口径": flags.any(axis=1).sum(), "三口径共同匹配": flags.all(axis=1).sum(),
    }


def write_reports(data, panel, fields, sources, processing, audit, measurement, checks, version):
    report = data / "reports"
    finance = processing["financial"]
    measures = processing["digital"]["research_measures"]
    source_labels = list(measures)
    in_panel = measurement.loc[measurement[source_labels].any(axis=1)]
    coverage = []
    for scope, counts in (("all", panel), *[("year", subset) for _, subset in panel.groupby("year")]):
        year = None if scope == "all" else int(counts.year.iat[0])
        coverage.append(coverage_row(scope, "_unique_firms", counts.stock_code.nunique(), len(counts), year))
        for field, n in counts.notna().sum().items():
            coverage.append(coverage_row(scope, field, n, len(counts), year))
    year_totals = panel.year.value_counts()
    for (year, industry), n in panel.fillna({"z_industry": "未分类"}).groupby(["year", "z_industry"]).size().items():
        coverage.append(coverage_row("industry_year", "_firm_year_rows", n, year_totals.loc[year], year, industry))
    for scope, flags in (("employment_base", measurement), ("panel", in_panel)):
        for subset in (flags, *[subset for _, subset in flags.groupby("year")]):
            year = None if subset is flags else int(subset.year.iat[0])
            for metric, n in measure_counts(subset[source_labels]).items():
                coverage.append(coverage_row("source_overlap", metric, n, len(subset), year, subset=scope))

    control_masks = {
        "可用X与Y": pd.Series(True, index=panel.index),
        "核心同期控制齐全": panel[finance["core_controls"]].notna().all(axis=1),
        "核心滞后控制齐全": panel[finance["lagged_core_controls"]].notna().all(axis=1),
    }
    outcome_masks = {name: panel[columns].notna().any(axis=1) for name, columns in OUTCOMES.items()}
    change = OUTCOMES["三项结构变化至少一项"]
    outcome_masks["三项结构变化均可用"] = panel[change].notna().all(axis=1)
    outcome_masks["四类主要结果至少一项"] = panel[[
        "y_bachelor_plus_share", "y_technical_share", "y_production_share", "y_employees_growth",
    ]].notna().any(axis=1)
    research_rows = {label: [] for label in outcome_masks}
    for measure, x in measures.items():
        x_valid = panel[x].notna()
        for outcome, y_valid in outcome_masks.items():
            for subset, controls in control_masks.items():
                mask = x_valid & y_valid & controls
                n = int(mask.sum())
                research_rows[outcome].append(f"{n:,}")
                coverage.append(coverage_row("research", outcome, n, len(panel), measure=measure, subset=subset))
                for year, count in mask.groupby(panel.year).sum().items():
                    coverage.append(coverage_row("research_year", outcome, count, year_totals.loc[year], year, measure=measure, subset=subset))
    coverage_table = pd.DataFrame(coverage)
    coverage_table["year"] = coverage_table.year.astype("Int16")
    coverage_table.to_csv(report / "coverage.csv", index=False, encoding="utf-8-sig")
    stats = []
    for item in fields.itertuples():
        series = panel[item.field]
        row = {"field": item.field, "group": item.group, "type": item.type, "unit": item.unit,
               "non_null": series.count(), "missing": series.isna().sum(), "coverage": series.notna().mean(),
               "unique_non_null": series.nunique()}
        if item.type.startswith(("int", "float")):
            quantiles = series.quantile([0.01, 0.25, 0.5, 0.75, 0.99]).tolist()
            row.update(dict(zip(["p01", "p25", "p50", "p75", "p99"], quantiles)))
            row.update(mean=series.mean(), std=series.std(), zero=series.eq(0).sum())
        stats.append(row)
    pd.DataFrame(stats).to_csv(report / "field_statistics.csv", index=False, encoding="utf-8-sig")

    source_counts = measure_counts(measurement[source_labels])
    n_base, n_panel = len(measurement), len(panel)
    match = markdown_table(
        ["数字化口径", "匹配企业年", "占有效就业样本", "占正式面板"],
        [(name, f"{n:,}", f"{n / n_base:.2%}", f"{n / n_panel:.2%}") for name, n in source_counts.items()],
    )
    years = panel.groupby("year").size()
    yearly = markdown_table(
        ["财年", "有效就业底样本", *source_labels, "三口径同时匹配", "最终面板"],
        [(year, len(flags), *(int(flags[name].sum()) for name in source_labels),
          int(flags[source_labels].all(axis=1).sum()), int(years.loc[year]))
         for year, flags in measurement.groupby("year")],
    )
    raw_labels = [*source_labels, "就业", "年度基础信息"]
    raw_counts = markdown_table(
        ["本地来源", "正式期原始行", "非六位身份", "完全重复行", "财年末合资格", "清洗后有效"],
        [(label, *(f"{audit[label][key]:,}" for key in ("期间源行", "期间非六位身份", "期间完全重复行", "期间合资格行")),
          f"{audit[label].get('期间清洗后有效测量行', audit[label].get('期间有效员工总数', audit[label]['期间合资格行'])):,}")
         for label in raw_labels],
    )
    observations = [
        "## 合并顺序与样本数量", raw_counts, metrics_table(audit["面板合并"]), yearly, match,
        "独立与共同覆盖使用同一上市合资格就业全集作分母。面板匹配率使用最终面板作分母。"
        "行业百分位先在有效文本全集按年和同行业计算，再合并就业与财务。",
        "每个来源先统一六位代码及财年，再进行一对一合并。北交所使用报告期适用的历史证券代码。"
        "年末上市、退市日期与合并键共同决定样本范围。",
        "### 证券识别", metrics_table(audit["证券主表"]), metrics_table(audit["年度身份核对"]),
    ]
    if "上市前排除行" in audit["就业"]:
        reasons = {key: audit["就业"][key] for key in ("主表未识别行", "上市前排除行", "退市后排除行")}
        observations.extend(["### 就业来源资格筛选", metrics_table(reasons)])
    (report / "merge_report.md").write_text(
        "# 数据源匹配与样本合并\n\n" + "\n\n".join(observations) + "\n", encoding="utf-8",
    )

    by_group = fields.groupby("group", sort=False).size()
    later_delisted = panel.loc[panel.delist_date.notna(), "stock_code"].nunique()
    financial_outputs = list(sources["quant"]["financial"]) + ["top10_holders"]
    quant_year = markdown_table(
        ["报告期年度", *(f"{endpoint} 原记录／有效企业年" for endpoint in financial_outputs)],
        [(year, *[f"{audit[endpoint]['按报告期年度记录'].get(str(year), 0):,}／"
                  f"{audit[endpoint]['合资格企业及窗口内有效版本'].get(year, 0):,}" for endpoint in financial_outputs])
         for year in range(processing["sample"]["first_history_year"], processing["sample"]["last_year"] + 1)],
    )
    references = sources["quant"]["references"]
    quant_files = markdown_table(["QuantData 来源", "冻结快照文件数"], [
        (f"[{endpoint}]({references[endpoint]})", audit[endpoint]["版本文件数"]) for endpoint in financial_outputs
    ])
    selection = markdown_table(
        ["解释口径", "代表性变量"], list(measures.items()),
    )
    research = markdown_table(
        ["结果与共同样本", *[f"{label} · {subset}" for label in measures for subset in ("基础", "同期", "滞后")]],
        [(outcome, *values) for outcome, values in research_rows.items()],
    )
    links = "、".join(f"[{endpoint}]({references[endpoint]})" for endpoint in ("namechange", "stock_basic", "bse_mapping", "index_member_all", "fina_indicator", "stock_company"))
    quality_counts = [(col, state, f"{n:,}", f"{n / n_panel:.2%}")
                      for col in fields.loc[fields.group.eq("Quality"), "field"] for state, n in panel[col].value_counts().items()]
    core_coverage = markdown_table(
        ["核心控制", "有效企业年", "面板覆盖率"],
        [(col, f"{panel[col].count():,}", f"{panel[col].notna().mean():.2%}") for col in finance["core_controls"]],
    )
    year_2015 = panel.loc[panel.year.eq(2015)]
    history_counts = {key: int(year_2015[key].count()) for key in ("z_roa_lag1", "z_growth_lag1", "z_top1_share_lag1")}
    zero_texts = audit["年报文本"]["正式期有效文本零词频"]
    qa = [
        "## 正式面板",
        f"正式期为 2015–2023 年。包含 **{n_panel:,} 条企业年度记录、{checks['firms']:,} 家公司、"
        f"{checks['fields']} 个字段**。字段组分别为 " + "、".join(f"{name} {n}" for name, n in by_group.items()) +
        f"。其中 {fields.role.eq('动态').sum()} 项为年度动态特征。样本中有 {later_delisted:,} 家公司在证券主表内登记了退市日期。",
        "年度样本量、行业分布、口径交集及逐字段逐年覆盖率见 [coverage.csv](coverage.csv)。"
        "字段分布及总体缺失率见 [field_statistics.csv](field_statistics.csv)。"
        "资格筛选和匹配明细见 [merge_report.md](merge_report.md)。",
        "## 数字化、就业与财务质量",
        f"技术源全部 {audit['DigiTech']['全源可比较行']:,} 条可比较记录的 DigiTech 均等价于六项中任一采用。"
        f"有效文本全集中 {zero_texts:,} 条正式期记录四项词频为零。四维比例已经按照年报中文字符数计算，"
        "综合指数沿用未缩尾原值和供应方逐年赋权。零词频记录的文本强度为零、分布多样性为空。",
        metrics_table({k: v for k, v in audit["年报文本"].items() if "词频" in k or "过短" in k}),
        metrics_table({k: v for k, v in audit["数字无形资产"].items() if "金额" in k or "比例" in k or "重算" in k}),
        "就业源的空白分类保留缺失。兼容的分类人数用员工总数重算份额。其他类冲突且细分项有依据时保留细分，"
        "其余分类冲突以状态和缺失表示。下列清洗前后比较使用已合资格的就业行。",
    ]
    for label, display in (("education", "学历"), ("occupation", "岗位")):
        before_after = dict(audit[label]["清洗前后各份额"])
        if label == "education":
            before_after["y_bachelor_plus_share"] = audit[label]["本科及以上占比清洗前后"]
        qa += [
            f"### {display}结构",
            metrics_table({k: value for k, value in audit[label].items() if isinstance(value, int)}),
            markdown_table(["字段", "原比例有效", "清洗后有效"], [(k, f"{v[0]:,}", f"{v[1]:,}") for k, v in before_after.items()]),
        ]
    qa += [
        "### 面板质量状态",
        markdown_table(["字段", "状态", "记录数", "面板覆盖率"], quality_counts),
        "### 核心控制覆盖", core_coverage,
        "## QuantData 复用与历史覆盖",
        f"冻结清单版本为 `{version}`。财务表对实际 `end_date` 的 12 月 31 日记录计数。"
        "原记录包含供应方重复批次及修订版本，有效企业年为按资格、公布日期和版本规则筛选后的记录。",
        quant_files, quant_year, metrics_table(audit["合并财务质量"]), metrics_table(audit["财务辅助参考"]),
        metrics_table({key: audit["top10_holders"][key] for key in ("原年度公告批次", "可独立使用的批次", "最终份额不可消歧")}),
        "财务控制变量直接由选定的年度合并报表计算。年报类型按 TuShare 定义识别。第一大股东份额从单一年度公告的"
        "单一有效批次选择，公告内存在无法消歧的名单时保留缺失。"
        "股票基础快照与历史简称用于核对证券。公司基础快照和财务指标表用于核对数据范围。历史行业和地区以年度原始记录为准。"
        f"详细来源为 {links}。",
        f"{sources['quant']['history_status']}本次补采并入数据量为零。",
        "### 2015 年关键历史控制的实际覆盖",
        metrics_table(history_counts),
        "## 后续研究可用样本",
        selection,
        "基础列要求当期数字化度量与对应就业结果有效。同期列再要求十项核心控制齐全。滞后列要求七项有约定滞后的"
        "核心数值控制齐全，并要求当期上市年限、行业和地区可用。各年份的同口径统计也写入 coverage.csv。",
        research,
        "## 验收与使用条件",
        f"pandas 和 DuckDB 读取的企业数、记录数、年份一致。字段名、顺序和类型与数据字典逐项对应。"
        f"实际用 scikit-learn 提取了 {checks['sklearn_rows']:,} 条样本的 {checks['sklearn_features']} 项数值特征。",
        "验收覆盖了唯一主键、上市区间、字段范围、就业人数与份额、分母有效性、同业排名参照、年度财报披露窗口和"
        "全部 25 项动态特征的真实相邻年度。通过验收的面板可用于描述性研究、机器学习与计量建模的样本构建。",
        "时点预测应按可得公告时间另行切分。报告年度标记反映财政期间，当前数据快照可能包含同一披露日后来接收的修订。"
        "同一年度的数字化文本、就业结果和同期财报通常在次年披露。退市日期只参与样本资格核对。",
        "同期研发、资本支出和劳动成本属于潜在中介。人均资本和人均劳动支出的分母直接包含就业结果，"
        "用作同一就业结果的预测特征会泄漏目标信息。对有监督任务按研究设计区分财年和企业，"
        "在训练样本内估计缺失值处理、缩尾和尺度变换。",
        "宽口径及技术术语按源表解释。报告使用的注册地是供应商年表的年度归属，地址变更机制研究可结合上市公司原始公告核验。",
        "本报告的数字化文本使用知行数据分析数据库。企业数字化无形资产使用 DataSeed 数据库。",
    ]
    (report / "data_quality.md").write_text("# 面板数据质量验收\n\n" + "\n\n".join(qa) + "\n", encoding="utf-8")
