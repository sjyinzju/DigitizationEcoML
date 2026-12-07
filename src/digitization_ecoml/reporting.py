from collections import Counter
from io import BytesIO
from itertools import combinations
import subprocess

import pandas as pd


OUTCOMES = {
    "本科及以上员工占比": ["y_bachelor_plus_share"],
    "技术人员占比": ["y_technical_share"],
    "生产人员占比": ["y_production_share"],
    "员工人数增长率": ["y_employees_growth"],
    "员工人数对数变化": ["y_employees_log_growth"],
    "技术人员对数人数变化": ["y_technical_log_change"],
    "本科及以上占比变化": ["y_bachelor_plus_share_change"],
    "技术人员占比变化": ["y_technical_share_change"],
    "生产人员占比变化": ["y_production_share_change"],
    "三项结构变化至少一项": [
        "y_bachelor_plus_share_change", "y_technical_share_change", "y_production_share_change",
    ],
}
JOIN_METRICS = ("_joint_current_controls", "_joint_lagged_controls")
TAIL_FIELDS = ("z_growth", "y_employees_growth", "y_technical_growth", "z_leverage",
               "z_rd_intensity", "z_rd_investment_intensity", "z_labor_cost_ratio")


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


def baseline_coverage(root, comparison):
    result = subprocess.run(
        ["git", "show", f"{comparison['baseline_revision']}:Data/reports/coverage.csv"],
        cwd=root, capture_output=True, check=True,
    )
    coverage = pd.read_csv(BytesIO(result.stdout))
    yearly = coverage.loc[(coverage.scope == "year") & (coverage.metric == "_unique_firms")].set_index("year")
    records = []
    for col, metric in enumerate(JOIN_METRICS):
        yearly_counts = comparison["baseline_joint"]
        records.append(coverage_row("all", metric, sum(counts[col] for counts in yearly_counts.values()), yearly.denominator.sum()))
        records.extend(coverage_row("year", metric, counts[col], yearly.loc[year, "denominator"], year)
                       for year, counts in yearly_counts.items())
    return pd.concat([coverage, pd.DataFrame(records)], ignore_index=True)


def compare_coverage(coverage, baseline):
    keys = ["scope", "year", "industry", "metric", "measure", "subset"]
    baseline = baseline[[*keys, "n", "denominator", "rate"]].rename(columns={
        "n": "before_n", "denominator": "before_denominator", "rate": "before_rate",
    })
    for frame in (coverage, baseline):
        frame["year"] = frame.year.astype("Int16")
    compared = coverage.merge(baseline, on=keys, how="left", validate="one_to_one")
    compared["n_change"] = (compared.n - compared.before_n).astype("Int64")
    compared["rate_pp_change"] = 100 * (compared.rate - compared.before_rate)
    compared[["before_n", "before_denominator"]] = compared[["before_n", "before_denominator"]].astype("Int64")
    return compared


def write_reports(data, panel, fields, sources, processing, audit, measurement, checks, version, baseline, supplement):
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
    for metric, mask in zip(JOIN_METRICS, list(control_masks.values())[1:]):
        coverage.append(coverage_row("all", metric, int(mask.sum()), len(panel)))
        for year, count in mask.groupby(panel.year).sum().items():
            coverage.append(coverage_row("year", metric, count, year_totals.loc[year], year))
    selected_fields = {
        "有数字无形资产占比": panel.x_digital_asset_share.notna(),
        "有研发投入合计": panel.z_rd_investment.notna(),
        "有生产人员占比": panel.y_production_share.notna(),
        "有本科及以上员工占比": panel.y_bachelor_plus_share.notna(),
        "核心同期控制齐全": control_masks["核心同期控制齐全"],
        "核心滞后控制齐全": control_masks["核心滞后控制齐全"],
    }
    # 按年划分规模组，只用于描述本次样本覆盖。
    rank = panel.groupby("year").z_size.rank(pct=True)
    bins = pd.cut(rank, [0, .2, .4, .6, .8, 1], labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    slices = {
        "industry_coverage": panel.z_industry.fillna("未分类"),
        "size_coverage": bins.astype("string").fillna("缺少总资产"),
    }
    for scope, group in slices.items():
        for level, indices in group.groupby(group).groups.items():
            for metric, mask in selected_fields.items():
                coverage.append(coverage_row(scope, metric, int(mask.loc[indices].sum()), len(indices), industry=level))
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
    coverage_table = compare_coverage(pd.DataFrame(coverage), baseline)
    coverage_table.to_csv(report / "coverage.csv", index=False, encoding="utf-8-sig")
    stats = []
    prior_fields = baseline.loc[baseline.scope.eq("all")].set_index("metric")
    for item in fields.itertuples():
        series = panel[item.field]
        row = {"field": item.field, "group": item.group, "type": item.type, "unit": item.unit,
               "non_null": series.count(), "missing": series.isna().sum(), "coverage": series.notna().mean(),
               "unique_non_null": series.nunique()}
        if item.field in prior_fields.index:
            prior = prior_fields.loc[item.field]
            row.update(before_non_null=int(prior.n), before_coverage=prior.rate,
                       count_change=series.count() - prior.n, rate_pp_change=100 * (series.notna().mean() - prior.rate))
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
        "赵宸宇文本熵值指数沿用未缩尾原值和供应方逐年赋权。零词频记录的文本强度为零、分布多样性为空。",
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
        metrics_table({key: audit["top10_holders"][key] for key in (
            "原年度公告批次", "可独立使用的批次", "通过共同总股本核对的双名单企业年", "最终份额不可消歧",
        )}),
        "财务控制变量直接由选定的年度合并报表计算。年报类型按 TuShare 定义识别。第一大股东份额从单一年度公告的"
        "单一有效批次选择，公告内存在无法消歧的名单时保留缺失。"
        "股票基础快照与历史简称用于核对证券。公司基础快照和财务指标表用于核对数据范围。历史行业和地区以年度原始记录为准。"
        f"详细来源为 {links}。",
        metrics_table(audit["资产明细核对"]),
        "定向补采使用缺失证券和报告期的单股接口。研发投入合计来自财务指标表，研发费用来自合并利润表。"
        "研发投入与研发费用分别保持独立来源和日期。[研发投入合计](https://tushare.pro/document/2?doc_id=79) · [利润表研发费用](https://tushare.pro/document/2?doc_id=33)",
        "端点补采、变量覆盖前后变化和尾部检查见 [backfill_report.md](backfill_report.md)。",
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
        f"全部 {fields.role.eq('动态').sum()} 项动态特征的真实相邻年度。统一建模入口和实际训练折预处理结果见 "
        "[modeling_readiness.md](modeling_readiness.md)。",
        "时点预测应按可得公告时间另行切分。报告年度标记反映财政期间，当前数据快照可能包含同一披露日后来接收的修订。"
        "同一年度的数字化文本、就业结果和同期财报通常在次年披露。退市日期只参与样本资格核对。",
        "同期研发、资本支出和劳动成本属于潜在中介。人均资本和人均劳动支出的分母直接包含就业结果，"
        "用作同一就业结果的预测特征会泄漏目标信息。对有监督任务按研究设计区分财年和企业，"
        "在训练样本内估计缺失值处理、缩尾和尺度变换。",
        "宽口径及技术术语按源表解释。报告使用的注册地是供应商年表的年度归属，地址变更机制研究可结合上市公司原始公告核验。",
        "本报告的数字化文本使用知行数据分析数据库。企业数字化无形资产使用 DataSeed 数据库。",
    ]
    (report / "data_quality.md").write_text("# 面板数据质量验收\n\n" + "\n\n".join(qa) + "\n", encoding="utf-8")
    write_improvement(report, panel, sources, processing, audit, checks, coverage_table, supplement)


def change_rows(frame, label):
    for row in frame.itertuples():
        count = "—" if pd.isna(row.before_n) else f"{int(row.before_n):,}"
        old_rate = "—" if pd.isna(row.before_rate) else f"{row.before_rate:.2%}"
        difference = "—" if pd.isna(row.n_change) else f"{int(row.n_change):+,}"
        yield (label(row), count, f"{row.n:,}", difference, old_rate, f"{row.rate:.2%}")


def write_improvement(report, panel, sources, processing, audit, checks, coverage, supplement):
    endpoints = [*sources["quant"]["financial"], "income_comparative_rd", "top10_holders", "fina_indicator"]
    counts = Counter((item["endpoint"], item["status"]) for item in supplement)
    jobs = {(item["endpoint"], item["ts_code"], tuple(item["years"])): item for item in supplement}
    endpoint_rows = []
    for endpoint in endpoints:
        attempts = [job for job in jobs.values() if job["endpoint"] == endpoint]
        annual_rows = sum(len(job["rows"]) for job in attempts if job["status"] == "ok")
        succeeded = sum(job["status"] == "ok" for job in attempts)
        empty = sum(job["status"] == "empty" for job in attempts)
        if endpoint == "fina_indicator":
            selected = audit["财务辅助参考"]["研发投入来自补采的企业年"]
        elif endpoint == "income_comparative_rd":
            selected = audit["财务辅助参考"]["研发费用来自后期年度比较栏的企业年"]
        else:
            selected = audit[endpoint]["采用单股补采版本企业年"]
        endpoint_rows.append((endpoint, len(attempts), succeeded, empty, len(attempts) - succeeded - empty, annual_rows, selected))
    original_fields = [
        "z_size", "z_roa", "z_growth", "z_top1_share", "z_operating_revenue", "z_rd_expense", "z_rd_investment",
        "z_rd_investment_intensity", "z_rd_investment_lag1", "z_rd_investment_intensity_lag1",
        "z_roa_lag1", "z_growth_lag1", "z_top1_share_lag1", "y_production_share", "y_postgraduate_share",
        "y_bachelor_share", "y_highschool_below_share", "x_digital_asset_share",
    ]
    headline = coverage.loc[coverage.scope.eq("all") & coverage.metric.isin([*original_fields, *JOIN_METRICS])]
    yearly = coverage.loc[coverage.scope.eq("year") & coverage.metric.isin(JOIN_METRICS)]
    rd_year = coverage.loc[coverage.scope.eq("year") & coverage.metric.isin(
        ["z_rd_expense", "z_rd_investment", "z_roa_lag1", "z_growth_lag1", "z_top1_share_lag1"]
    )]
    header = ["字段或组合", "上一版有效数", "本版有效数", "变化", "上一版覆盖率", "本版覆盖率"]
    qa = [
        "## 采集范围与版本规则",
        "采集先复用 QuantData 冻结的标准数据，再向 TuShare 单股接口请求缺失的报告期。"
        "保存年报期末为 12 月 31 日的必要字段，单股结果供本地复现。",
        markdown_table(
            ["接口", "单股查询任务", "返回年报记录的任务", "无目标期记录", "失败", "返回年度原始行", "采纳的补采企业年"],
            endpoint_rows,
        ),
        markdown_table(["端点", "请求结果", "次数"], [(a, b, n) for (a, b), n in sorted(counts.items())]),
        "核心财报保留原合并版本，原版本字段不足时以窗口内核心字段更完整的单个有效版本替换。"
        "研发费用允许使用同一报告期内更早或其他有值的合并报表版本，保存该独立字段的披露日期。"
        "股东比例由一个年度公告的一批名单计算。同批出现全体股东与无限售股东两榜时，"
        "先核对各行持股量和比例所隐含的总股本区间，再选取最大持股量对应比例。"
        "2013–2014 年的历史值用于相邻年度计算。[年报两榜示例](https://static.cninfo.com.cn/finalpage/2015-04-25/1200908525.PDF#page=45)",
        "早期单独列报的研发费用较少，研发投入合计用独立指标反映费用化和资本化投入。"
        "2017 年可从随后年报的比较列恢复研发费用，保留比较报表的真实公告日期。"
        "费用滞后值通过结果财年末的可得时点检查。"
        "[财政部财务报表格式](https://www.mof.gov.cn/gkml/caizhengwengao/wg2018/wg201806/201809/t20180910_3013382.htm)。",
        "## 原始数据核对",
        markdown_table(["字段", "恢复人数的企业年", "其中恢复为零"], [
            (field, n, zero) for group in ("education", "occupation")
            for field, (n, zero) in audit[group]["恢复人数"].items()
        ]),
        "就业恢复要求原始占比的舍入区间唯一对应整数，或已披露互斥类别和份额能核实合计恰好等于员工总数。"
        "当上年已披露某类且本年其他类的份额增幅足以容纳该类时，空白留作分类待定。"
        "其余空白仍为空。带 `recovered` 状态的记录可用于稳健性筛选。",
        metrics_table(audit["资产明细核对"]),
        "D102 明细核对按同一证券和报告年度进行。缺少汇总或分母的企业年按明细证据处理，"
        "跨源金额冲突的总资产占比留空，单源内部可核实的资产占比继续保留。",
        "## 前后覆盖率",
        markdown_table(header, change_rows(headline, lambda row: row.metric)),
        "### 逐年核心控制共同样本",
        markdown_table(header, change_rows(yearly, lambda row: f"{row.year} · {row.metric}")),
        "### 逐年研发与早期滞后项",
        markdown_table(header, change_rows(rd_year, lambda row: f"{row.year} · {row.metric}")),
    ]
    tail = []
    for field in TAIL_FIELDS:
        column = panel[field].dropna()
        q = column.quantile([.001, .01, .99, .999])
        tail.append((field, len(column), *(f"{v:.4g}" for v in q), int(column.abs().gt(10).sum())))
    qa += [
        "## 极端值与分母检查",
        metrics_table(audit["统一营业收入口径"]),
        "银行、保险、证券、多元金融或年度金融行业公司，按合并报表的营业总收入计算同比、研发和劳动成本率。"
        "一般企业优先使用合并营业收入。保留原始收入列供追溯。"
        "典型案例的合并收入项目已核对公开年报。[TuShare 字段说明](https://tushare.pro/document/2?doc_id=33) · "
        "[合并年报示例](https://static.cninfo.com.cn/finalpage/2023-04-07/1216346428.PDF#page=12)",
        markdown_table(["指标", "有效数", "P0.1", "P1", "P99", "P99.9", "绝对值大于 10"], tail),
        f"营业收入增长率要求上年正营业收入。面板有 {int(panel.z_growth.lt(-1).sum()):,} 条增长率低于 −100% 的记录。"
        "本年负收入、上年接近零的正收入、财务重组以及极小的原员工基数会产生真实长尾。"
        "非正分母禁用比率，原值的经济长尾保留。模型缩尾点和尺度在训练样本或训练折内拟合。",
        "样本各财年、行业和规模分组的缺失分布见 [coverage.csv](coverage.csv)。",
    ]
    first_year = processing["sample"]["first_year"]
    first = panel.loc[panel.year.eq(first_year)]
    early_rd = panel.loc[panel.year.between(first_year, first_year + 1)]
    prev_listings = pd.to_datetime(first.list_date).dt.year.le(first_year - 1)
    core_current = headline.loc[headline.metric.eq("_joint_current_controls"), "n"].iat[0]
    core_lag = headline.loc[headline.metric.eq("_joint_lagged_controls"), "n"].iat[0]
    qa += [
        "## 仍存在的缺口",
        f"{first_year} 年有 {int((~prev_listings).sum()):,} 条记录在本财年首次上市。滞后项需要合资格的相邻上市年度，"
        "滞后 ROA 和滞后营收增长还需要更早一期的资产或收入。完整性筛选会减少可用样本，逐年数量见上表。",
        f"{first_year}–{first_year + 1} 年研发费用原列有效 {early_rd.z_rd_expense.count():,} 条，"
        f"独立研发投入合计有效 {early_rd.z_rd_investment.count():,} 条。可按研究需要使用投入合计口径。",
        f"数字无形资产占比仍缺 {int(panel.x_digital_asset_share.isna().sum()):,} 条。分母为零或缺少可核实源记录时留空。",
        f"全期应用同期核心控制完整性筛选会减少 {len(panel) - core_current:,} 条。"
        f"应用滞后核心控制完整性筛选会减少 {len(panel) - core_lag:,} 条。"
        "按目标、数字化口径和控制组合计算的交集见建模报告。",
    ]
    (report / "backfill_report.md").write_text("# 定向补采与清洗\n\n" + "\n\n".join(qa) + "\n", encoding="utf-8")

    smoke = checks["modeling"]
    study = coverage.loc[coverage.scope.eq("research") & coverage.metric.isin([
        "本科及以上员工占比", "技术人员占比", "生产人员占比", "员工人数增长率", "三项结构变化至少一项",
    ])]
    selection = coverage.loc[
        coverage.scope.isin(["industry_coverage", "size_coverage"])
        & coverage.metric.isin(["有数字无形资产占比", "有研发投入合计", "有生产人员占比", "核心滞后控制齐全"])
        & coverage.denominator.ge(30)
    ]
    min_max = selection.groupby(["scope", "metric"]).rate.agg(["min", "max"])
    readiness = [
        "## 实际读取与预处理",
        f"年度预测示例按配置分出训练 {smoke['train']:,} 条、验证 {smoke['validation']:,} 条和测试 "
        f"{smoke['test']:,} 条。仅训练集拟合数值预处理和类别词表，得到 {smoke['encoded_features']} 个编码列。",
        f"后续 DML 示例有 {smoke['dml_rows']:,} 条记录，按公司交叉拟合有 {smoke['company_folds']} 折。"
        f"年度预测还可构造 {smoke['forward_folds']} 个前向验证折。验收实际执行了训练折拟合和其保留折变换。",
        "同期关联、滞后和动态变化共用字段契约。预测入口使用上一财年数字化信号，以实际年报披露日核对财年末截止条件。"
        "因果入口把处理和协变量分别交付，"
        "协变量的财年早于处理财年。年报可能在下一年发布，严格的处理日设计需结合真实公告时间确认先后。",
        "研发、资本支出和劳动成本默认通过机制配置调用。带当期员工数的派生量、退市日期与处理变量的确定性组成项"
        "按配置排除。双向固定效应保留企业和年份键供估计器吸收。",
        "## 主要研究的可用样本前后变化",
        markdown_table(
            header, change_rows(study, lambda row: f"{row.measure} · {row.metric} · {row.subset}"),
        ),
        "## 样本选择与覆盖",
        markdown_table(["分组", "指标", "最低覆盖率", "最高覆盖率"], [
            ("行业" if scope == "industry_coverage" else "同年总资产规模五组", metric, f"{row['min']:.2%}", f"{row['max']:.2%}")
            for (scope, metric), row in min_max.iterrows()
        ]),
        "覆盖率区间使用至少 30 条记录的分组。同年规模组以总资产自然对数的年度相对位置划分。"
        "按行业、规模和年份核对实证使用样本，尤其关注数字资产、研发披露和生产岗位缺失的分布。",
        "样本定义、估计器选项和折规则见 [modeling.yaml](../config/modeling.yaml)。逐年及逐研究任务的变化见 [coverage.csv](coverage.csv)。",
    ]
    (report / "modeling_readiness.md").write_text("# 冻结面板预处理验收\n\n" + "\n\n".join(readiness) + "\n", encoding="utf-8")
