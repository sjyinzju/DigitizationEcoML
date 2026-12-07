import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter
import numpy as np

from digitization_ecoml.composite import COMPOSITE
from analysis import CORE_Y, DIGITAL, EDUCATION, OCCUPATION, TEXT


INK = "#183244"
MUTED = "#536570"
GRID = "#DCE5E9"
TEAL = "#007F86"
ORANGE = "#B2552F"
PALETTE = [TEAL, "#38649A", ORANGE, "#735392", "#65904C", "#977014"]
TECH_LABELS = ["大数据", "人工智能", "移动互联", "云计算", "物联网", "区块链"]
MEASURES = ["文本数字化强度", "技术广度", "数字无形资产占比", "熵值综合指数"]
OUTCOME_LABELS = {
    "y_employees": "员工人数", "y_log_employees": "员工人数对数",
    CORE_Y[0]: "员工对数增长", CORE_Y[1]: "本科及以上占比",
    CORE_Y[2]: "技术人员占比", CORE_Y[3]: "生产人员占比",
}
CATEGORY_LABELS = dict(zip(
    [*EDUCATION, *OCCUPATION, "y_bachelor_plus"],
    ["研究生及以上", "本科", "专科", "高中及以下", "其他学历", "技术", "生产", "财务", "销售", "其他岗位", "本科及以上"],
))
PERCENT = FuncFormatter(lambda value, _: f"{value:.0f}%")


def set_style():
    candidates = ["Noto Sans SC", "Microsoft YaHei", "SimHei", "PingFang SC", "WenQuanYi Micro Hei", "Noto Sans CJK SC"]
    installed = {font.name for font in font_manager.fontManager.ttflist}
    font = next((name for name in candidates if name in installed), None)
    if font is None:
        raise RuntimeError("请安装思源黑体中文字体 Noto Sans SC，或使用系统自带的中文字体")
    plt.rcParams.update({
        "font.family": font, "font.size": 10, "axes.labelcolor": MUTED, "axes.titlesize": 12,
        "axes.titleweight": "medium", "axes.edgecolor": GRID, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.unicode_minus": False, "text.color": INK, "grid.color": GRID,
        "grid.linewidth": .65, "axes.axisbelow": True, "legend.frameon": False,
        "legend.fontsize": 9, "lines.linewidth": 2, "figure.facecolor": "white",
        "savefig.facecolor": "white", "axes.formatter.useoffset": False,
    })


def canvas(title, note, rows=1, cols=2, size=(11.5, 5.2), bottom=.18, top=.79):
    fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False)
    fig.subplots_adjust(left=.09, right=.965, bottom=bottom, top=top, wspace=.34, hspace=.52)
    fig.suptitle(title, x=.09, y=.963, ha="left", fontsize=22, fontweight="bold")
    fig.text(.09, .875, "中国 A 股上市公司  |  2015–2023 财年", color=MUTED, fontsize=10)
    fig.text(.09, .047, note, color=MUTED, fontsize=8.5, ha="left", va="bottom", linespacing=1.4)
    return fig, axes.flatten()


def year_axis(ax, years):
    ax.set_xticks(years)
    ax.set_xticklabels([str(y)[2:] for y in years])
    ax.set_xlabel("财年")
    ax.grid(axis="y")


def plot_line(ax, data, values, *, x="year", color=TEAL, label=None, style="-"):
    ax.plot(data[x], values, linestyle=style, color=color, label=label, marker="o",
            markersize=3.8, markeredgewidth=0, solid_capstyle="round")


def draw_sample(tables):
    d = tables["annual_sample"]
    fig, (ax, flow) = canvas("上市公司样本逐年扩大",
                             "新增纳入与离开均相对上一年面板。首年为期初存量。已上市新增含首次被纳入及重新出现的公司。")
    plot_line(ax, d, d.n, label="面板企业数")
    ax.set_title("期末样本", loc="left")
    ax.set_ylabel("企业数（家）")
    ax.set_ylim(0, d.n.max() * 1.11)
    for y in [d.year.min(), d.year.max()]:
        v = d.loc[d.year.eq(y), "n"].iat[0]
        ax.annotate(f"{v:,}", (y, v), xytext=(0, 11), textcoords="offset points", ha="center", fontsize=10)
    changes = d.dropna(subset=["enter"])
    listed = changes.listed_in_year_and_observed
    flow.bar(changes.year, listed, width=.7, color=TEAL, label="当年上市并纳入")
    flow.bar(changes.year, changes.enter - listed, bottom=listed, width=.7, color="#75AAA7", label="已上市后纳入")
    flow.bar(changes.year, -changes.exit, width=.7, color=ORANGE, label="离开面板")
    flow.axhline(0, color=INK, linewidth=.75)
    flow.set_title("相邻年度样本流动", loc="left")
    flow.set_ylabel("企业数（家）")
    flow.legend(loc="upper left", ncol=2, fontsize=8)
    flow.set_ylim(-changes.exit.max() * 1.45, changes.enter.max() * 1.34)
    for panel in (ax, flow):
        year_axis(panel, d.year)
    flow.set_xlim(d.year.min() - .35, d.year.max() + .48)
    return fig


def draw_distributions(p):
    fig, axes = canvas("企业规模和数字化文本强度呈长尾",
                       "每根柱表示企业年度样本占比。横轴使用对数尺度。文本右图只汇总强度为正的有效记录。")
    for ax, s, title, unit, color in [
        (axes[0], p.y_employees, "年末员工人数", "人", TEAL),
        (axes[1], p[TEXT] * 1e4, "年报数字化文本强度", "次/万字", "#38649A"),
    ]:
        use = s[s.gt(0)].dropna()
        ax.hist(use, bins=np.geomspace(use.min(), use.max() * 1.000001, 36), weights=np.full(len(use), 100 / len(use)),
                color=color, edgecolor="white", linewidth=.6)
        ax.set_xscale("log")
        ax.set_title(title, loc="left")
        ax.set_xlabel(unit)
        ax.set_ylabel("观测占比（%）")
        ax.yaxis.set_major_formatter(PERCENT)
        ax.grid(axis="y")
        median = use.median()
        ax.axvline(median, linestyle="--", color=ORANGE, linewidth=1.4, label=f"中位数 {median:,.2f}" if unit != "人" else f"中位数 {median:,.0f}")
        zero = s.eq(0).sum()
        if zero:
            ax.text(.026, .94, f"文本为零 {zero:,} 条", transform=ax.transAxes, fontsize=9, color=MUTED, va="top")
        ax.legend(loc="upper right")
    return fig


def draw_digital(tables):
    d = tables["digital_trends"]
    fig, axes = canvas("不同口径的数字化程度", "实线为当年全体有效企业。虚线为同一指标九年均有效的固定企业。"
                       "\n熵值指数采用逐年标准化与赋权，跨年位置反映年度口径的变化。",
                       rows=2, cols=2, size=(11.5, 7.6))
    for ax, field, title, unit, scale in zip(axes, DIGITAL, MEASURES, ["次/万字", "类", "%", "指数"], [1e4, 1, 100, 1]):
        for cohort, color, label, style in [("all", TEAL, "全样本", "-"), ("fixed", ORANGE, "固定企业", "--")]:
            s = d.loc[d.field.eq(field) & d.cohort.eq(cohort)]
            plot_line(ax, s, s["mean"] * scale, color=color, label=label, style=style)
        if unit == "%":
            ax.yaxis.set_major_formatter(PERCENT)
        ax.set_ylabel(unit)
        ax.set_title(title, loc="left")
        year_axis(ax, s.year)
    axes[0].legend(loc="upper left")
    return fig


def draw_technologies(tables, tech):
    d = tables["digital_trends"]
    fig, axes = canvas("六类数字技术在年报样本中的识别比例",
                       "比例以技术标记有效企业数为分母。固定企业为九年技术标记均有效的共同企业。",
                       size=(11.5, 5.8), top=.75)
    for ax, cohort, title in zip(axes, ["all", "fixed"], ["年度全样本", "九年共同企业"]):
        for field, label, color in zip(tech, TECH_LABELS, PALETTE):
            s = d.loc[d.field.eq(field) & d.cohort.eq(cohort)]
            plot_line(ax, s, 100 * s["mean"], color=color, label=label)
        ax.set_title(title, loc="left", pad=3)
        ax.set_ylabel("标记为 1 的比例")
        ax.set_ylim(0, 102)
        ax.yaxis.set_major_formatter(PERCENT)
        year_axis(ax, s.year)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.085, .845), ncol=6)
    return fig


def draw_employment(tables):
    d = tables["employment_trends"]
    a = tables["employment_adjacent"]
    fig, (totals, avg, growth) = canvas("就业总量上升，单家企业规模走势随样本而异",
                                          "固定企业为九年均在面板中的公司。相邻共同企业每年重新匹配。"
                                          "\n就业总量同比以同一批企业上年人数为分母。平均对数增长为企业等权。",
                                          cols=3, size=(13.8, 5.55))
    for cohort, color, label, style in [("all", TEAL, "全样本", "-"), ("fixed", ORANGE, "固定企业", "--")]:
        s = d.loc[d.cohort.eq(cohort)]
        plot_line(totals, s, s.total / 1e6, color=color, label=label, style=style)
        plot_line(avg, s, s["mean"] / 1e3, color=color, label=label, style=style)
    plot_line(growth, a, a.common_total_growth * 100, label="合计同比")
    plot_line(growth, a, a.common_mean_log_growth * 100, color=ORANGE, label="平均对数增长", style="--")
    for ax, title, unit in zip((totals, avg, growth), ["年末员工总量", "企业平均员工人数", "相邻共同企业就业增长"],
                               ["百万人", "千人/家", "% 或对数×100"]):
        ax.set_title(title, loc="left")
        ax.set_ylabel(unit)
        year_axis(ax, a.year if ax is growth else s.year)
    totals.legend(loc="upper left")
    growth.legend(loc="upper right", fontsize=8)
    return fig


def draw_category_trends(tables, family):
    d = tables["structure_trends"]
    fields, title = ((["y_bachelor_plus", *EDUCATION[:-1]], "学历结构")
                     if family == "education" else (OCCUPATION[:-1], "岗位结构"))
    fig, axes = canvas(f"{title}的公司等权均值与员工加权比例",
                       "每条线以该类别人数和员工总数均有效的企业年度为共同分母样本。"
                       "\n同一类别的两种加权使用同一批公司，各类别的有效公司可有差异。",
                       size=(11.5, 5.8), top=.755)
    d = d.loc[d.cohort.eq("all") & d.family.eq(family)]
    upper = max(d.loc[d.field.isin(fields), ["mean_firm_share", "employee_weighted_share"]].max()) * 105
    for ax, column, mode in zip(axes, ["mean_firm_share", "employee_weighted_share"], ["企业等权平均", "员工人数加权"]):
        for field, color in zip(fields, PALETTE):
            s = d.loc[d.field.eq(field)]
            plot_line(ax, s, 100 * s[column], color=color, label=CATEGORY_LABELS[field])
        ax.set_ylim(0, upper)
        ax.yaxis.set_major_formatter(PERCENT)
        ax.set_title(mode, loc="left", pad=3)
        year_axis(ax, s.year)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.088, .845), ncol=len(fields))
    return fig


def draw_closed(tables):
    d = tables["closed_structure"]
    d = d.loc[d.cohort.eq("all")]
    fig, axes = canvas("完整分类企业的就业构成",
                       "按员工人数加权。学历和岗位分别要求五个互斥类别的人数之和等于员工总数。"
                       "\n两套分类的企业样本各自确定，学历含有依据恢复的记录。",
                       size=(11.5, 6.05), bottom=.30)
    for ax, family, categories, title in zip(axes, ["education", "occupation"], [EDUCATION, OCCUPATION], ["学历", "岗位"]):
        s = d.loc[d.family.eq(family)].pivot(index="year", columns="field", values="employee_weighted_share")
        ax.stackplot(s.index, 100 * s[categories].to_numpy().T, colors=PALETTE[:len(categories)],
                     labels=[CATEGORY_LABELS[f] for f in categories], alpha=.9)
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 100)
        ax.set_xlim(s.index.min(), s.index.max())
        ax.yaxis.set_major_formatter(PERCENT)
        year_axis(ax, s.index)
        ax.legend(loc="upper left", bbox_to_anchor=(-.025, -.25), ncol=3, fontsize=8)
    return fig


def draw_groups(tables):
    d = tables["digital_groups"]
    d = d.loc[d.year.eq("all") & d.measure.eq(COMPOSITE)]
    fig, axes = canvas("按当年综合数字化程度分组的就业差异",
                       "每年按综合指数五分位分组，并列值留在同一组，Q1 至 Q5 由低到高。"
                       "\n同组汇总各年企业年，按该项就业结果计算有效样本。",
                       rows=2, cols=2, size=(11.5, 7.5), bottom=.19)
    groups = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    for ax, y in zip(axes, ["y_employees", *CORE_Y[1:]]):
        s = d.loc[d.outcome.eq(y)].set_index("group").reindex(groups)
        scale = 1 if y == "y_employees" else 100
        v = s["median" if scale == 1 else "mean"] * scale
        ax.scatter(np.arange(5), v, color=TEAL, s=40, zorder=3)
        ax.plot(np.arange(5), v, color=TEAL, linewidth=1.55)
        ax.set_title(OUTCOME_LABELS[y], loc="left")
        ax.set_ylabel("公司中位数（人）" if scale == 1 else "公司均值（%）")
        ax.set_xticks(range(5), groups)
        ax.grid(axis="y")
        if scale != 1:
            ax.yaxis.set_major_formatter(PERCENT)
    return fig


def draw_correlations(tables):
    fields = [*DIGITAL, "y_log_employees", *CORE_Y, "z_size", "z_capital_intensity"]
    labels = ["年报文本", "技术广度", "数字资产", "熵值指数", "综合指数", "就业对数", "就业对数增长",
              "本科及以上", "技术占比", "生产占比", "资产规模", "资本密集度"]
    d = tables["correlations"].query("context == 'levels'").set_index(["left", "right"])
    matrix = np.full((len(fields), len(fields)), np.nan)
    for i, f in enumerate(fields):
        for j, g in enumerate(fields[i + 1:], i + 1):
            matrix[i, j] = d.loc[(f, g), "pearson"]
            matrix[j, i] = d.loc[(f, g), "spearman"]
    fig, (ax,) = canvas("主要经济变量的两两相关",
                         "右上三角为 Pearson，左下三角为 Spearman。每个系数采用该变量对的共同有效样本。",
                         cols=1, size=(10.8, 8.0), bottom=.22)
    mesh = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu", aspect="auto")
    fig.subplots_adjust(left=.21, right=.92)
    ax.set_xticks(range(len(labels)), labels, rotation=36, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (i, j), value in np.ndenumerate(matrix):
        if np.isfinite(value):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(value) > .59 else INK)
    fig.colorbar(mesh, ax=ax, shrink=.78, pad=.035, ticks=[-1, -.5, 0, .5, 1])
    return fig


def draw_changes(tables):
    d = tables["binned_changes"]
    d = d.loc[d.measure.eq(COMPOSITE)]
    fig, axes = canvas("同一企业的相邻年度变化",
                       "按综合指数变化的正负各分四组，零变化单列。横轴为组内变化中位数。"
                       "\n纵轴为相同有效样本的就业变化均值。企业年度等权。",
                       rows=2, cols=2, size=(11.5, 7.7), bottom=.20)
    for ax, y in zip(axes, CORE_Y):
        s = d.loc[d.outcome.eq(y)]
        zero = s.group.eq("0")
        ax.axvline(0, color=GRID, linewidth=.85)
        ax.axhline(0, color=INK, linewidth=.65)
        ax.scatter(s.median_digital_change, 100 * s.mean_outcome_change,
                   color=np.where(zero, ORANGE, TEAL), s=38, zorder=3)
        ax.set_title(OUTCOME_LABELS[y], loc="left")
        ax.set_ylabel("对数差×100" if y == CORE_Y[0] else "年度变化（百分点）")
        ax.set_xlabel("综合指数年度变化（指数点）")
        ax.grid(axis="y")
    return fig


def draw_decomposition(tables):
    d = tables["employment_decomposition"].query("sample == 'all' and digitization_change == 'all'")
    fig, axes = canvas("就业扩张与收缩企业的分类人数分解",
                       "两期均完整闭合并可观测文本变化。人数变化按就业总量与份额两项作会计分解。"
                       "\n圆点为该类员工净变化。每家企业等权，单位为每对相邻企业年的平均人数变化。",
                       rows=2, cols=2, size=(11.8, 8.0), bottom=.17, top=.765)
    for family, title, panels in zip(["education", "occupation"], ["学历", "岗位"], [axes[:2], axes[2:]]):
        for direction, label, ax in zip(["expansion", "contraction"], ["就业扩张", "就业收缩"], panels):
            s = d.query("family == @family and employment_change == @direction")
            scale = s.scale_component / s.n
            structure = s.mix_component / s.n
            pos = np.arange(len(s))
            ax.barh(pos, scale, height=.56, color=TEAL, label="总量变化分量")
            ax.barh(pos, structure, height=.56, left=np.where(scale * structure > 0, scale, 0),
                    color="#D0A15E", label="份额变化分量")
            ax.scatter(s.category_change / s.n, pos, color=INK, s=21, label="净变化", zorder=4)
            ax.axvline(0, color=INK, linewidth=.65)
            ax.set_yticks(pos, [CATEGORY_LABELS[k] for k in s.category], fontsize=9)
            ax.invert_yaxis()
            ax.set_title(f"{title} · {label}（{s.n.iloc[0]:,} 对）", loc="left")
            ax.grid(axis="x")
    fig.subplots_adjust(left=.13, wspace=.40)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.085, .85), ncol=3)
    return fig


def draw_transitions(tables, tech):
    d = tables["technology_transitions"].query("year == 'all'")
    fig, axes = canvas("数字技术标记的新增与持续",
                       "企业须在正式面板中有相邻两年有效技术标记。新增后持续按还能观察到第三年的新增样本计算。"
                       "\n新增指上年为 0 且当年为 1。",
                       size=(11.5, 5.8))
    for ax, title in zip(axes, ["上年未识别企业的新增比例", "新增后下一年仍被识别的比例"]):
        cases = d.loc[d["from"].eq(0) & d["to"].eq(1)].set_index("field").reindex(tech)
        v = cases["transition_rate" if ax is axes[0] else "next_year_one_rate"] * 100
        bar = ax.barh(TECH_LABELS, v, color=PALETTE, height=.62)
        ax.bar_label(bar, labels=[f"{r:.1f}%" for r in v], padding=5, fontsize=9)
        ax.set_xlim(0, 104 if ax is axes[1] else v.max() * 1.25)
        ax.set_title(title, loc="left")
        ax.grid(axis="x")
        ax.xaxis.set_major_formatter(PERCENT)
        ax.invert_yaxis()
    fig.subplots_adjust(left=.115, wspace=.45)
    return fig


def draw_horizons(tables):
    d = tables["horizon_support"].query("metric == 'annual_or_level'")
    fig, (spans, common) = canvas("未来结果的可用样本随跨度缩小",
                                  "使用当年综合指数、处理前财年完整核心控制和指定的结果。"
                                  "\n基期结果也须有效，未来两年需有中间年。共同样本要求三个结果时期均有效。",
                                  size=(11.5, 5.4))
    for y, color in zip(CORE_Y, PALETTE):
        s = d.loc[d.outcome.eq(y)]
        plot_line(spans, s, s.complete_n / 1e3, x="h", label=OUTCOME_LABELS[y], color=color)
    spans.set_title("各跨度有效样本", loc="left")
    spans.set_ylabel("企业年（千条）")
    spans.set_ylim(d.complete_n.min() / 1e3 - 4, d.complete_n.max() / 1e3 + 2)
    spans.set_xticks([0, 1, 2], ["当年", "一年后", "两年后"])
    spans.grid(axis="y")
    spans.legend(loc="lower left", ncol=2, fontsize=8)
    n = d.loc[d.h.eq(0)].set_index("outcome").loc[CORE_Y, "h0_h1_h2_common_complete_n"]
    common.set_title("三个跨度的共同样本", loc="left")
    bars = common.barh([OUTCOME_LABELS[y] for y in CORE_Y], n / 1e3, color=PALETTE[:4], height=.55)
    common.bar_label(bars, labels=[f"{value:,}" for value in n], padding=5, fontsize=9)
    common.invert_yaxis()
    common.set_xlim(0, n.max() / 1e3 * 1.26)
    common.grid(axis="x")
    common.set_xlabel("企业年（千条）")
    fig.subplots_adjust(wspace=.55)
    return fig


def draw_composite(p, tables):
    d = tables["digital_trends"].loc[lambda t: t.field.eq(COMPOSITE)]
    fig, (distribution, trend) = canvas("三维等权数字化指数的分布与年度趋势",
                                        "分布以三个维度共同有效的企业年度为分母。年度均值对照九年均有效的固定企业。")
    score = p[COMPOSITE].dropna()
    distribution.hist(score, bins=np.arange(0, 105, 5), weights=np.full(len(score), 100 / len(score)), color=TEAL)
    distribution.set(xlabel="综合数字化指数（点）", ylabel="企业年度占比（%）", title=f"参考样本（{len(score):,} 条）")
    distribution.grid(axis="y")
    for cohort, color, label, linestyle in [("all", TEAL, "各年有效企业", "-"),
                                            ("fixed", ORANGE, "连续九年有效企业", "--")]:
        data = d.loc[d.cohort.eq(cohort)]
        plot_line(trend, data, data["mean"], color=color, label=label, style=linestyle)
    trend.set(ylabel="综合数字化指数均值（点）", title="固定参考分布下的年度位置")
    year_axis(trend, d.year.unique())
    trend.legend()
    return fig


def make_figures(p, tables, tech, destination):
    set_style()
    figures = [
        ("01_sample", draw_sample, (tables,)),
        ("02_distributions", draw_distributions, (p,)),
        ("03_digitization_trends", draw_digital, (tables,)),
        ("04_technology_trends", draw_technologies, (tables, tech)),
        ("05_employment_trends", draw_employment, (tables,)),
        ("06_education_trends", draw_category_trends, (tables, "education")),
        ("07_occupation_trends", draw_category_trends, (tables, "occupation")),
        ("08_closed_composition", draw_closed, (tables,)),
        ("09_digital_groups", draw_groups, (tables,)),
        ("10_correlations", draw_correlations, (tables,)),
        ("11_adjacent_changes", draw_changes, (tables,)),
        ("12_employment_decomposition", draw_decomposition, (tables,)),
        ("13_technology_transitions", draw_transitions, (tables, tech)),
        ("14_horizon_support", draw_horizons, (tables,)),
        ("15_composite_measurement", draw_composite, (p, tables)),
    ]
    for name, draw, args in figures:
        fig = draw(*args)
        fig.savefig(destination / f"{name}.png", dpi=240)
        plt.close(fig)
    return len(figures)
