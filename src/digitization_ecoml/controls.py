import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .common import (
    KEY, as_string, industry_codes, numeric, province_codes, read_stata, retain_eligible,
    safe_ratio, stock_codes,
)
from .features import previous_year


def quant_manifest(source, quant_root=None):
    root = Path(quant_root or source["root"])
    version_file = root / "90_metadata/manifests" / f"{source['dataset_version']}.json"
    manifest = json.loads(version_file.read_text(encoding="utf-8-sig"))
    paths = {
        endpoint: [
            (root / "10_canonical" / path.replace("\\", "/").split("/10_canonical/", 1)[1]).as_posix()
            for path in paths
        ]
        for endpoint, paths in manifest["paths"].items()
    }
    return manifest, paths


class QuantSnapshot:
    """Use the frozen, published Quant Parquet manifest and its DuckDB reader."""

    def __init__(self, connection, source, quant_root=None, quant_project=None):
        project = Path(quant_project or source["project"])
        sys.path.insert(0, str(project / "src"))
        from quant.data.storage.lake import parquet_sql
        from quant.data.universe.service import is_a_share

        self.parquet_sql = parquet_sql
        self.is_a_share = is_a_share
        self.con = connection
        manifest, self.paths = quant_manifest(source, quant_root)
        self.version = manifest["dataset_version"]
        self.row_counts = manifest["row_counts"]

    def read(self, endpoint, columns, clause="", parameters=()):
        fields = ", ".join(f'"{column}"' for column in columns)
        table = self.parquet_sql(self.paths[endpoint])
        return self.con.execute(f"SELECT {fields} FROM {table} {clause}", parameters).df()

    def annual(self, endpoint, columns, sample):
        suffix = sample["annual_suffix"]
        return self.read(
            endpoint, columns, "WHERE end_date BETWEEN ? AND ? AND right(end_date, 4) = ?",
            (f"{sample['first_history_year']}{suffix}", f"{sample['last_year']}{suffix}", suffix),
        )


def access_dates(values):
    return pd.to_datetime(values, format="%Y%m%d", errors="coerce")


def load_security(snapshot, sample, audit):
    mappings = snapshot.read("bse_mapping", ["o_code", "n_code"]).drop_duplicates()
    mappings = mappings.loc[mappings.o_code.str.fullmatch(r"[0-9]{6}\.BJ") & mappings.n_code.str.fullmatch(r"[0-9]{6}\.BJ")]
    if mappings.o_code.duplicated().any() or mappings.n_code.duplicated().any():
        raise ValueError("北交所证券新旧代码映射存在冲突")
    old_codes = dict(zip(mappings.n_code, mappings.o_code))
    master = snapshot.read("stock_basic", ["ts_code", "symbol", "exchange", "list_status", "list_date", "delist_date", "_ingested_at"])
    suffix = master.exchange.map(sample["exchanges"])
    stock_code = stock_codes(master.symbol)
    valid = suffix.notna() & master.ts_code.eq(stock_code + "." + suffix)
    valid &= master.ts_code.fillna("").map(snapshot.is_a_share)
    candidates = master.loc[valid].sort_values("_ingested_at", ascending=False).drop_duplicates("ts_code").copy()
    candidates["_mapped"] = candidates.ts_code.isin(old_codes)
    candidates["_historical"] = candidates.ts_code.replace(old_codes)
    candidates["stock_code"] = candidates._historical.str[:6].astype("string")
    if candidates.groupby("stock_code").exchange.nunique().gt(1).any():
        raise ValueError("六位股票代码对应多个交易所身份")
    candidates["list_date"] = access_dates(candidates.list_date)
    candidates["delist_date"] = access_dates(candidates.delist_date)
    bj = candidates.exchange.eq("BSE")
    candidates.loc[bj, "list_date"] = candidates.loc[bj, "list_date"].clip(lower=pd.Timestamp(sample["bse_first_list_date"]))
    candidates = candidates.sort_values("_mapped", ascending=False, kind="stable").drop_duplicates("stock_code")
    verified = candidates.list_date.notna() & (candidates.list_status.ne("D") | candidates.delist_date.notna())
    candidates = candidates.loc[verified].copy()
    known = set(candidates.stock_code)
    ts_to_code = {row.ts_code: row.stock_code for row in candidates.itertuples()}
    ts_to_code.update(dict(zip(candidates._historical, candidates.stock_code)))
    ts_to_code.update({new: old[:6] for new, old in old_codes.items() if old[:6] in known})
    bare_aliases = {new[:6]: old[:6] for new, old in old_codes.items() if old[:6] in known}
    years = pd.DataFrame({"year": range(sample["first_history_year"], sample["last_year"] + 1)})
    grid = candidates[["stock_code", "list_date", "delist_date", "exchange"]].merge(years, how="cross")
    grid["_period_end"] = access_dates(grid.year.astype(str) + sample["annual_suffix"])
    eligible = grid.list_date.le(grid._period_end) & (grid.delist_date.isna() | grid.delist_date.gt(grid._period_end))
    grid = grid.loc[eligible].sort_values(KEY).reset_index(drop=True)
    audit["证券主表"] = {
        "证券主表物理行": len(master),
        "可识别A股证券": len(candidates),
        "北交所新旧码映射": len(mappings),
        "实际涉及正式期的历史退市证券": int(grid.loc[grid.year.ge(sample["first_year"]) & grid.delist_date.notna(), "stock_code"].nunique()),
        "财年末合资格行": int(grid.year.ge(sample["first_year"]).sum()),
    }
    return SimpleNamespace(
        years=grid, ts_to_code=ts_to_code, bare_aliases=bare_aliases,
        master=candidates[["stock_code", "list_date", "delist_date"]],
    )


def interval_values(grid, events, security, start, end, value, inclusive):
    events = events.copy()
    events["stock_code"] = events.ts_code.map(security.ts_to_code).astype("string")
    events[start], events[end] = access_dates(events[start]), access_dates(events[end])
    events[value] = as_string(events[value])
    events = events[["stock_code", start, end, value]].dropna(subset=["stock_code", start, value]).drop_duplicates()
    rows = grid[[*KEY, "_period_end"]].merge(events, on="stock_code", how="inner")
    in_time = rows[start].le(rows._period_end)
    end_ok = rows[end].ge(rows._period_end) if inclusive else rows[end].gt(rows._period_end)
    rows = rows.loc[in_time & (rows[end].isna() | end_ok)]
    latest_start = rows.groupby(KEY)[start].transform("max")
    rows = rows.loc[rows[start].eq(latest_start)].drop_duplicates([*KEY, value])
    rows = rows.loc[~rows.duplicated(KEY, keep=False)]
    return rows[[*KEY, value]]


def annual_identities(raw, sources, sample, snapshot, security, digital, audit):
    base = retain_eligible(read_stata(raw, sources["annual_identity"]), security, sample, audit, "年度基础信息")
    base["_annual_name"] = as_string(base._annual_name)
    base["_annual_industry"] = industry_codes(base._annual_industry)
    base["_annual_province"] = province_codes(base._annual_province)
    grid = security.years.merge(base, on=KEY, how="left", validate="one_to_one")
    source_columns = [
        *KEY, "_text_name", "_asset_name", "_text_industry", "_asset_industry",
        "_text_province", "_asset_province", "_asset_status",
    ]
    grid = grid.merge(digital[source_columns], on=KEY, how="left", validate="one_to_one")
    names = snapshot.read("namechange", ["ts_code", "start_date", "end_date", "name"])
    intervals = interval_values(grid, names, security, "start_date", "end_date", "name", inclusive=True)
    grid = grid.merge(intervals, on=KEY, how="left", validate="one_to_one")
    formal = grid.year.ge(sample["first_year"])
    comparable = grid._annual_industry.notna() & grid._asset_industry.notna()
    comparable_province = grid._annual_province.notna() & grid._asset_province.notna()
    audit["年度身份核对"] = {
        "历史简称原始区间行": len(names),
        "正式期简称区间命中": int((formal & grid.name.notna()).sum()),
        "正式期D102与赵年度行业共同覆盖": int((formal & comparable).sum()),
        "正式期D102与赵年度行业代码差异": int((formal & comparable & grid._annual_industry.ne(grid._asset_industry)).sum()),
        "正式期D102与赵省份共同覆盖": int((formal & comparable_province).sum()),
        "正式期D102与赵省份代码差异": int((formal & comparable_province & grid._annual_province.ne(grid._asset_province)).sum()),
    }
    grid["company_name"] = grid.name.combine_first(grid._annual_name).combine_first(grid._text_name).combine_first(grid._asset_name)
    grid["z_industry"] = grid._annual_industry.combine_first(grid._text_industry).combine_first(grid._asset_industry)
    grid["z_province"] = grid._annual_province.combine_first(grid._text_province).combine_first(grid._asset_province)
    asset_state = grid._asset_status.map({"ST": True, "*ST": True, "PT": True, "正常上市": False}).astype("boolean")
    zhao_st = grid._annual_st.map({0: False, 1: True}).astype("boolean")
    grid["is_st"] = (
        grid.company_name.str.upper().str.replace("＊", "*", regex=False)
        .str.match(sample["st_name_pattern"]).combine_first(zhao_st).combine_first(asset_state)
    )
    sw = snapshot.read("index_member_all", ["ts_code", "in_date", "out_date", "l1_name"])
    categories = interval_values(grid.loc[grid.z_industry.isna()], sw, security, "in_date", "out_date", "l1_name", inclusive=False)
    grid = grid.merge(categories, on=KEY, how="left", validate="one_to_one")
    sw_fin = grid.l1_name.isin(["银行", "非银金融"]).astype("boolean").where(grid.l1_name.notna())
    grid["is_financial"] = grid.z_industry.str.startswith("J").combine_first(sw_fin)
    audit["年度身份核对"]["申万行业成员物理行"] = len(sw)
    audit["年度身份核对"]["正式期以申万补充金融标记"] = int((formal & grid.z_industry.isna() & sw_fin.notna()).sum())
    return grid[[*KEY, "company_name", "list_date", "delist_date", "is_st", "is_financial", "z_industry", "z_province"]]


def financial_candidates(frame, sample, cfg, comparative_rd=False):
    period = access_dates(frame.end_date)
    frame = frame.copy()
    for column in ("report_type", "end_type", "update_flag"):
        frame[column] = frame[column].astype("string")
    frame["year"] = period.dt.year
    frame["_public"] = pd.concat([access_dates(frame.ann_date), access_dates(frame.f_ann_date)], axis=1).max(axis=1)
    cutoff_year = frame.year + cfg["latest_disclosure_year_offset"]
    cutoff_year += frame.year.eq(sample["first_history_year"]) * cfg["earliest_history_extra_years"]
    accepted_types = frame.report_type.isin(cfg["consolidated_report_types"])
    if comparative_rd:
        comparative = frame.report_type.eq("4") & frame.year.isin(cfg["comparative_rd_years"])
        cutoff_year = cutoff_year.mask(comparative, frame.year + cfg["comparative_rd_window"])
        accepted_types |= comparative
    cutoff = access_dates(cutoff_year.astype("Int64").astype("string") + sample["annual_suffix"])
    valid = (
        period.dt.strftime("%m%d").eq(sample["annual_suffix"])
        & frame._public.gt(period) & frame._public.le(cutoff)
        & accepted_types
    )
    valid &= frame.end_type.eq("4") | frame.end_type.isna()
    frame = frame.loc[valid].copy()
    frame["_pref"] = frame.report_type.map(cfg["original_type_priority"])
    frame["_updated"] = frame.update_flag.eq("1")
    return frame


def ranked_versions(frame, values, order, ascending):
    candidates = frame.drop_duplicates([*KEY, *order, *values]).copy()
    candidates["_version_conflict"] = candidates.duplicated([*KEY, *order], keep=False)
    return candidates.sort_values(order, ascending=ascending)


def select_financial(frame, endpoint, columns, sample, cfg):
    if "_supplement" not in frame:
        frame = frame.assign(_supplement=False)
    eligible = financial_candidates(frame, sample, cfg)
    core = [col for col in columns if col in cfg["core_amounts"]]
    good = eligible[core].notna()
    for col in core:
        if col == "z_total_assets":
            good[col] &= eligible[col].gt(0)
        elif col in cfg["nonnegative_amounts"]:
            good[col] &= eligible[col].ge(0)
    eligible["_core_count"] = good.sum(axis=1)
    order = ["_public", "_pref", "_updated", "_supplement", "_ingested_at"]
    earlier_first = [True, True, False, True, False]
    candidates = ranked_versions(eligible, columns, order, earlier_first)
    archive = candidates.loc[~candidates._supplement].drop_duplicates(KEY)
    orig_count = archive._core_count.where(~archive._version_conflict, -1)
    candidates = candidates.loc[~candidates._version_conflict]
    best = candidates.sort_values(["_core_count", *order], ascending=[False, *earlier_first]).drop_duplicates(KEY)
    archive_count = best.set_index(KEY).index.map(orig_count.set_axis(archive.set_index(KEY).index))
    better = best.loc[best._core_count.gt(archive_count) | pd.isna(archive_count)]
    chosen = pd.concat([better, archive], ignore_index=True).drop_duplicates(KEY).copy()
    conflict = chosen._version_conflict
    chosen.loc[conflict, columns] = np.nan
    chosen[f"_{endpoint}_conflict"] = conflict
    chosen[f"_{endpoint}_public"] = chosen._public.where(~conflict)
    chosen[f"_{endpoint}_report_type"] = chosen.report_type.where(~conflict)
    chosen[f"_{endpoint}_supplement"] = chosen._supplement & ~conflict
    return chosen[[*KEY, *columns, f"_{endpoint}_public", f"_{endpoint}_report_type",
                   f"_{endpoint}_conflict", f"_{endpoint}_supplement"]]


def select_rd_expense(frame, sample, cfg):
    eligible = financial_candidates(frame, sample, cfg, comparative_rd=True)
    eligible = eligible.loc[eligible.z_rd_expense.ge(0)]
    eligible = eligible.assign(_comparative=eligible.report_type.eq("4"))
    order = ["_comparative", "_public", "_pref", "_updated", "_supplement", "_ingested_at"]
    choices = ranked_versions(eligible, ["z_rd_expense"], order, [True, True, True, False, True, False])
    chosen = choices.drop_duplicates(KEY).loc[lambda rows: ~rows._version_conflict]
    return chosen[[*KEY, "z_rd_expense", "_public", "report_type", "_supplement"]].rename(columns={
        "_public": "_rd_expense_public", "report_type": "_rd_expense_report_type",
        "_supplement": "_rd_expense_supplement",
    })


def comparable_revenue(rows, identities, cfg):
    year = access_dates(rows.end_date).dt.year
    rows = rows.assign(year=year).merge(identities[[*KEY, "is_financial"]], on=KEY, how="left", validate="many_to_one")
    financial = rows.comp_type.astype("string").isin(cfg["financial_company_types"]) | rows.is_financial.eq(True).fillna(False)
    overall = rows._income_total_revenue
    ordinary = rows.z_revenue.where(rows.z_revenue.notna(), overall)
    rows["z_operating_revenue"] = ordinary.where(~financial, overall)
    return rows.drop(columns="is_financial")


def selected_holders(frame, sample, cfg):
    frame = frame.copy()
    if "_supplement" not in frame:
        frame["_supplement"] = False
    period, publication = access_dates(frame.end_date), access_dates(frame.ann_date)
    frame["year"] = period.dt.year
    cutoff = access_dates((frame.year + cfg["latest_disclosure_year_offset"]).astype("Int64").astype("string") + sample["annual_suffix"])
    frame = frame.loc[publication.gt(period) & publication.le(cutoff)].copy()
    group = [*KEY, "ann_date", "_batch_id"]
    frame["holder_name"] = as_string(frame.holder_name).str.normalize("NFKC")
    frame["hold_amount"], frame["hold_ratio"] = numeric(frame.hold_amount), numeric(frame.hold_ratio)
    frame = frame.drop_duplicates([*group, "holder_name", "hold_amount", "hold_ratio"])
    frame["_invalid"] = frame.holder_name.isna() | ~frame.hold_amount.gt(0) | ~frame.hold_ratio.between(0, 100)
    frame["_ambiguous_holder"] = frame.duplicated([*group, "holder_name"], keep=False)
    max_hold = frame.groupby(group).hold_amount.transform("max")
    frame["_first"] = frame.hold_ratio.where(frame.hold_amount.eq(max_hold))
    tolerance = cfg["holder_ratio_rounding_points"]
    # 同一披露日的全体与流通榜单仍应隐含同一个总股本。仅上界可无穷。
    frame["_share_floor"] = frame.hold_amount * 100 / (frame.hold_ratio + tolerance)
    frame["_share_ceiling"] = frame.hold_amount * 100 / (frame.hold_ratio - tolerance).clip(lower=0)
    lists = frame.groupby(group, as_index=False).agg(
        count=("holder_name", "size"), invalid=("_invalid", "any"),
        ambiguous=("_ambiguous_holder", "any"), values=("_first", "nunique"),
        top=("_first", "max"), observed=("_ingested_at", "max"), fresh=("_supplement", "all"),
        share_floor=("_share_floor", "max"), share_ceiling=("_share_ceiling", "min"),
    )
    single_list = lists["count"].between(1, 10) & ~lists.ambiguous
    two_lists = lists["count"].between(11, 20) & lists.share_floor.le(lists.share_ceiling)
    valid = lists.loc[(single_list | two_lists) & ~lists.invalid & lists["values"].eq(1)]
    order = ["ann_date", "count", "fresh", "observed"]
    chosen = valid.sort_values(order, ascending=[True, False, True, False]).drop_duplicates(KEY).copy()
    tie_values = chosen[[*KEY, *order]].merge(valid, on=[*KEY, *order], validate="one_to_many").groupby(KEY).top.nunique()
    agreed = chosen.set_index(KEY).index.map(tie_values) == 1
    chosen["z_top1_share"] = (chosen.top / 100).where(agreed)
    chosen["_top1_public"] = access_dates(chosen.ann_date).where(agreed)
    chosen["_top1_supplement"] = chosen.fresh & agreed
    return chosen[[*KEY, "z_top1_share", "_top1_public", "_top1_supplement"]], {
        "原年度公告批次": len(lists), "可独立使用的批次": len(valid), "最终份额不可消歧": int((~agreed).sum()),
        "通过共同总股本核对的双名单企业年": int((chosen["count"].gt(10) & agreed).sum()),
    }


def clean_financial(grid, sample, cfg, audit):
    invalid = grid.z_total_assets.le(0) | grid.z_fixed_assets.gt(grid.z_total_assets)
    grid["z_total_assets"] = grid.z_total_assets.where(grid.z_total_assets.gt(0))
    grid["z_fixed_assets"] = grid.z_fixed_assets.mask(grid.z_fixed_assets.gt(grid.z_total_assets))
    for column in cfg["nonnegative_amounts"]:
        invalid |= grid[column].lt(0)
        grid[column] = grid[column].where(grid[column].ge(0))
    conflict_checks = [column for column in grid if column.endswith("_conflict")]
    conflict = invalid | grid[conflict_checks].eq(True).any(axis=1)
    complete = grid[cfg["core_amounts"]].notna().all(axis=1)
    available = grid[cfg["core_amounts"]].notna().any(axis=1)
    grid["q_financial"] = np.select([conflict, complete, available], ["conflict", "ok", "partial"], default="unavailable")
    formal = grid.year.ge(sample["first_year"])
    audit["合并财务质量"] = {
        "正式期非正或账项不相容的金额行": int((formal & invalid).sum()),
        "正式期任一合并报表同级版本冲突行": int((formal & grid[conflict_checks].eq(True).any(axis=1)).sum()),
        "正式期三张报表的披露日期不同": int((formal & grid[["_income_public", "_balancesheet_public", "_cashflow_public"]].notna().all(axis=1) & grid[["_income_public", "_balancesheet_public", "_cashflow_public"]].nunique(axis=1).gt(1)).sum()),
    }

    lag = previous_year(grid, ["z_total_assets", "z_operating_revenue", "_income_public", "_balancesheet_public"])
    asset_cutoff = grid[["_balancesheet_public", "_income_public"]].max(axis=1)
    prev_assets = lag.z_total_assets.where(lag._balancesheet_public.le(asset_cutoff))
    prev_revenue = lag.z_operating_revenue.where(lag._income_public.le(grid._income_public))
    grid["z_size"] = np.log(grid.z_total_assets)
    grid["z_roa"] = safe_ratio(grid.z_net_profit, (grid.z_total_assets + prev_assets) / 2)
    grid["z_leverage"] = safe_ratio(grid.z_total_liabilities, grid.z_total_assets)
    grid["z_growth"] = safe_ratio(grid.z_operating_revenue, prev_revenue) - 1
    grid["z_capital_intensity"] = safe_ratio(grid.z_fixed_assets, grid.z_total_assets)
    grid["z_cashflow_ratio"] = safe_ratio(grid.z_operating_cashflow, grid.z_total_assets)
    grid["z_listing_age"] = np.log1p(grid.year - grid.list_date.dt.year)
    grid["z_rd_intensity"] = safe_ratio(grid.z_rd_expense, grid.z_operating_revenue)
    grid["z_rd_investment_intensity"] = safe_ratio(grid.z_rd_investment, grid.z_operating_revenue)
    grid["z_capex_ratio"] = safe_ratio(grid.z_capex, grid.z_total_assets)
    grid["z_labor_cost_ratio"] = safe_ratio(grid.z_employee_cash_paid, grid.z_operating_revenue)
    audit["统一营业收入口径"] = {
        "正式期统一收入口径与原列相差一元以上": int((formal & (grid.z_operating_revenue - grid.z_revenue).abs().gt(1)).sum()),
        "正式期由营业总收入补上的原列空值": int((formal & grid.z_revenue.isna() & grid.z_operating_revenue.notna()).sum()),
    }
    return grid.drop(columns=conflict_checks)


def annual_disclosures(snapshot, sample, security, offset):
    raw = snapshot.annual("disclosure_date", ["ts_code", "end_date", "actual_date"], sample)
    period = access_dates(raw.end_date)
    dated = raw.assign(
        stock_code=raw.ts_code.map(security.ts_to_code), year=period.dt.year,
        _annual_public=access_dates(raw.actual_date),
    )
    on_time = dated._annual_public.gt(period) & dated._annual_public.le(period + pd.DateOffset(years=offset))
    return dated.loc[on_time].groupby(KEY, as_index=False)._annual_public.min()


def build_controls(snapshot, source, sample, cfg, security, identities, audit, supplement=()):
    from .supplement import INDICATOR_FIELDS, STATEMENT_KEYS, annual_rd, records_for

    def combined(endpoint, raw):
        local = raw.assign(_ingested_at=pd.to_datetime(raw._ingested_at, utc=True), _supplement=False)
        extra = records_for(supplement, endpoint, list(raw.columns))
        return local if extra.empty else pd.concat([local, extra], ignore_index=True)

    grid = identities
    for endpoint, mapping in source["financial"].items():
        raw = snapshot.annual(endpoint, [*STATEMENT_KEYS, *mapping.values(), "_ingested_at"], sample)
        audit[endpoint] = {
            "版本文件数": len(snapshot.paths[endpoint]),
            "按报告期年度记录": raw.end_date.str[:4].value_counts().sort_index().to_dict(),
        }
        comparative = records_for(supplement, "income_comparative_rd", list(raw.columns)) if endpoint == "income" else None
        raw = combined(endpoint, raw)
        if comparative is not None and not comparative.empty:
            raw = pd.concat([raw, comparative], ignore_index=True)
        raw["stock_code"] = raw.ts_code.map(security.ts_to_code).astype("string")
        raw = raw.dropna(subset="stock_code").rename(columns={column: field for field, column in mapping.items()})
        for field in mapping:
            raw[field] = numeric(raw[field])
        columns = [col for col in mapping if col != "z_rd_expense"]
        if endpoint == "income":
            expense = select_rd_expense(raw, sample, cfg)
            grid = grid.merge(expense, on=KEY, how="left", validate="one_to_one")
            raw = comparable_revenue(raw, identities, cfg)
            columns.append("z_operating_revenue")
        chosen = select_financial(raw, endpoint, columns, sample, cfg)
        grid = grid.merge(chosen, on=KEY, how="left", validate="one_to_one")
        audit[endpoint]["合资格企业及窗口内有效版本"] = grid.loc[grid[f"_{endpoint}_public"].notna()].year.value_counts().sort_index().to_dict()
        audit[endpoint]["采用单股补采版本企业年"] = int(grid[f"_{endpoint}_supplement"].eq(True).sum())
    holders = snapshot.annual("top10_holders", ["ts_code", "end_date", "ann_date", "holder_name", "hold_amount", "hold_ratio", "_batch_id", "_ingested_at"], sample)
    audit["top10_holders"] = {
        "版本文件数": len(snapshot.paths["top10_holders"]),
        "按报告期年度记录": holders.end_date.str[:4].value_counts().sort_index().to_dict(),
    }
    holders = combined("top10_holders", holders)
    holders["stock_code"] = holders.ts_code.map(security.ts_to_code).astype("string")
    top1, holder_audit = selected_holders(holders.dropna(subset="stock_code"), sample, cfg)
    grid = grid.merge(top1, how="left", on=KEY, validate="one_to_one")
    audit["top10_holders"].update(holder_audit)
    audit["top10_holders"]["合资格企业及窗口内有效版本"] = grid.loc[grid.z_top1_share.notna()].year.value_counts().sort_index().to_dict()
    audit["top10_holders"]["采用单股补采版本企业年"] = int(grid._top1_supplement.eq(True).sum())
    rd_endpoint = source["rd_investment"]["endpoint"]
    indicators = snapshot.annual(rd_endpoint, [*INDICATOR_FIELDS, "_ingested_at"], sample)
    rd = annual_rd(combined(rd_endpoint, indicators), security, sample, cfg["latest_disclosure_year_offset"])
    grid = grid.merge(rd.rename(columns={"_supplement": "_rd_supplement"}), on=KEY, how="left", validate="one_to_one")
    published = annual_disclosures(snapshot, sample, security, cfg["latest_disclosure_year_offset"])
    grid = grid.merge(published, on=KEY, how="left", validate="one_to_one")
    audit["财务辅助参考"] = {
        "财务指标2013年报告期记录": int(indicators.end_date.str.startswith("2013").sum()),
        "财务指标2014年报告期记录": int(indicators.end_date.str.startswith("2014").sum()),
        "财务指标2015至2023年报告期记录": int(indicators.end_date.str[:4].between("2015", "2023").sum()),
        "公司基础快照逻辑记录": snapshot.row_counts["stock_company"],
        "使用合资格的研发投入合计": int(grid.z_rd_investment.count()),
        "研发投入来自补采的企业年": int(grid._rd_supplement.eq(True).sum()),
        "研发费用来自补采的企业年": int(grid._rd_expense_supplement.eq(True).sum()),
        "研发费用来自后期年度比较栏的企业年": int(grid._rd_expense_report_type.eq("4").sum()),
        "正式期有可核对的实际年报披露日": int((grid.year.ge(sample["first_year"]) & grid._annual_public.notna()).sum()),
    }
    return clean_financial(grid, sample, cfg, audit)
