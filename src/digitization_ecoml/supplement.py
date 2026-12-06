"""Bounded, resumable single-stock collection through the existing Quant adapter."""

from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import json

import duckdb
from filelock import SoftFileLock
import pandas as pd

from .common import KEY, contracts
from .controls import QuantSnapshot, access_dates, load_security


STATEMENT_KEYS = ("ts_code", "end_date", "ann_date", "f_ann_date", "report_type", "end_type", "comp_type", "update_flag")
HOLDER_FIELDS = ("ts_code", "end_date", "ann_date", "holder_name", "hold_amount", "hold_ratio")
INDICATOR_FIELDS = ("ts_code", "end_date", "ann_date", "update_flag", "rd_exp")


@dataclass(frozen=True)
class Job:
    endpoint: str
    ts_code: str
    years: tuple[int, ...]
    headline_years: tuple[int, ...] = ()


def results(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.endswith("\n") and line.strip()]


def resolved(records):
    return {
        (r["endpoint"], r["ts_code"], int(year))
        for r in records if r["status"] in {"ok", "empty"}
        for year in r["years"]
    }


def records_for(records, endpoint, columns):
    data = []
    for record in records:
        if record["endpoint"] != endpoint or record["status"] != "ok":
            continue
        batch = record["ts_code"] + ":" + ",".join(map(str, record["years"]))
        for values in record["rows"]:
            row = dict(zip(record["fields"], values))
            row.update(_batch_id=batch, _ingested_at=record["observed_at"], _supplement=True)
            data.append(row)
    result = pd.DataFrame.from_records(data, columns=[*columns, "_supplement"])
    result["_ingested_at"] = pd.to_datetime(result._ingested_at, utc=True, format="mixed")
    return result


def annual_rd(raw, security, sample, cutoff_offset):
    data = raw.assign(stock_code=raw.ts_code.map(security.ts_to_code), _rd_public=access_dates(raw.ann_date))
    period = access_dates(data.end_date)
    data["year"] = period.dt.year.astype("Int16")
    data["z_rd_investment"] = pd.to_numeric(data.rd_exp, errors="coerce")
    cutoff = access_dates((data.year + cutoff_offset).astype("string") + sample["annual_suffix"])
    valid = (
        data.z_rd_investment.ge(0) & data.z_rd_investment.lt(float("inf"))
        & period.dt.strftime("%m%d").eq(sample["annual_suffix"])
        & data._rd_public.gt(period) & data._rd_public.le(cutoff)
    )
    data = data.loc[valid].dropna(subset=KEY).copy()
    data["_updated"] = data.update_flag.astype("string").eq("1")
    order = ["_rd_public", "_updated", "_ingested_at"]
    data = data.drop_duplicates([*KEY, *order, "z_rd_investment"])
    data["_ambiguous"] = data.duplicated([*KEY, *order], keep=False)
    data = data.sort_values(order, ascending=[True, False, False]).drop_duplicates(KEY)
    return data.loc[~data._ambiguous, [*KEY, "z_rd_investment", "_rd_public", "_supplement"]]


def make_plan(root, controls=None, panel=None):
    _, sources, processing = contracts(root)
    sample, finance, quant = processing["sample"], processing["financial"], sources["quant"]
    if controls is None:
        controls = pd.read_parquet(root / "Data/processed/controls.parquet")
    if panel is None:
        panel = pd.read_parquet(root / "Data/final/firm_year_panel.parquet", columns=KEY)
    with duckdb.connect(config={"threads": 4}) as connection:
        snapshot = QuantSnapshot(connection, quant)
        security = load_security(snapshot, sample, {})
        rd_source = snapshot.annual(quant["rd_investment"]["endpoint"], [*INDICATOR_FIELDS, "_ingested_at"], sample)
        rd_local = annual_rd(rd_source.assign(_supplement=False), security, sample, finance["latest_disclosure_year_offset"])
        scope = controls.set_index(KEY)
        formal = pd.MultiIndex.from_frame(panel[KEY])
        wanted = pd.concat([panel[KEY], panel[KEY].assign(year=panel.year - 1)]).drop_duplicates()
        needed = pd.MultiIndex.from_frame(wanted).intersection(scope.index)
        opening = pd.MultiIndex.from_frame(wanted.assign(year=wanted.year - 1)).intersection(scope.index)
        jobs = defaultdict(set)
        headline_jobs = defaultdict(set)
        primary_ts = {code: ts_code for ts_code, code in security.ts_to_code.items()}

        def request(endpoint, missing):
            for code, year in missing:
                jobs[(endpoint, primary_ts[code])].add(int(year))

        for endpoint, mapping in quant["financial"].items():
            amount_cols = [col for col in mapping if col in finance["core_amounts"]]
            if endpoint == "income":
                amount_cols += ["z_operating_revenue" if "z_operating_revenue" in scope else "z_revenue"]
            covered = scope.loc[needed, amount_cols].notna().all(axis=1)
            normal_years = needed.get_level_values("year") >= sample["first_year"] - 1
            request(endpoint, needed[~covered.to_numpy() & normal_years])
        request("balancesheet", opening[scope.loc[opening, "z_total_assets"].isna()])
        growth_base = "z_operating_revenue" if "z_operating_revenue" in scope else "z_revenue"
        request("income", opening[scope.loc[opening, growth_base].isna()])
        request("top10_holders", needed[scope.loc[needed, "z_top1_share"].isna()])
        rd_index = pd.MultiIndex.from_frame(rd_local[KEY])
        request(quant["rd_investment"]["endpoint"], needed.difference(rd_index))

        local_expense = snapshot.annual("income", [*STATEMENT_KEYS, "rd_exp", "total_revenue"], sample)
        publication = pd.concat([access_dates(local_expense.ann_date), access_dates(local_expense.f_ann_date)], axis=1).max(axis=1)
        close = access_dates(local_expense.end_date)
        permissible = (
            local_expense.report_type.isin(finance["consolidated_report_types"])
            & (local_expense.end_type.eq("4") | local_expense.end_type.isna())
            & publication.gt(close) & publication.le(close + pd.DateOffset(years=finance["latest_disclosure_year_offset"]))
        )
        available = local_expense.loc[permissible].assign(
            stock_code=local_expense.ts_code.map(security.ts_to_code), year=close.dt.year,
        )
        available_expense = pd.MultiIndex.from_frame(available.loc[available.rd_exp.ge(0), KEY]).unique()
        # Earlier separate expense lines are scarce. The investment series supplies an independent signal of disclosure.
        request("income", formal.intersection(rd_index).difference(available_expense))
        regular = records_for(results(root / quant["supplement"]), "income", [*STATEMENT_KEYS, "rd_exp", "_ingested_at"])
        if not regular.empty:
            from .controls import financial_candidates
            regular["stock_code"] = regular.ts_code.map(security.ts_to_code)
            reported = financial_candidates(regular, sample, finance)
            available_expense = available_expense.union(pd.MultiIndex.from_frame(reported.loc[reported.rd_exp.notna(), KEY]))
        active_rd = pd.MultiIndex.from_frame(rd_local.loc[rd_local.z_rd_investment.gt(0), KEY])
        compare = formal.intersection(active_rd).difference(available_expense)
        selected_years = compare.get_level_values("year").isin(finance["comparative_rd_years"])
        request("income_comparative_rd", compare[selected_years])
        historical = needed.union(opening)
        finance_keys = historical[scope.loc[historical, "is_financial"].eq(True).fillna(False).to_numpy()]
        have_headline = pd.MultiIndex.from_frame(available.loc[available.total_revenue.notna(), KEY]).unique()
        for code, year in finance_keys.difference(have_headline):
            ts_code = primary_ts[code]
            jobs[("income", ts_code)].add(int(year))
            headline_jobs[ts_code].add(int(year))
    return [
        Job(
            endpoint, code, tuple(sorted(years)),
            headline_years=(tuple(sorted(headline_jobs.get(code, ()))) if endpoint == "income" else ()),
        )
        for (endpoint, code), years in sorted(jobs.items())
    ]


def request_arguments(job):
    if job.endpoint == "income_comparative_rd":
        params = ({"period": f"{job.years[0]}1231"} if len(job.years) == 1
                  else {"start_date": f"{job.years[0]+1}0101", "end_date": f"{job.years[-1]+2}1231"})
        return {"ts_code": job.ts_code, "report_type": "4", **params}
    if len(job.years) == 1:
        return {"ts_code": job.ts_code, "period": f"{job.years[0]}1231"}
    if job.endpoint in {"top10_holders", "fina_indicator"}:
        return {"ts_code": job.ts_code, "start_date": f"{job.years[0]}1231", "end_date": f"{job.years[-1]}1231"}
    return {"ts_code": job.ts_code, "start_date": f"{job.years[0]+1}0101", "end_date": f"{job.years[-1]+1}1231"}


def fetch_job(adapter, spec, job):
    response = adapter.fetch(spec, request_arguments(job))
    if len(response.rows) >= spec.max_rows:
        if len(job.years) == 1:
            from quant.data.sources.tushare import SourceError
            raise SourceError("response_limit", "Single-stock annual response reached the published row limit")
        middle = len(job.years) // 2
        left = fetch_job(adapter, spec, Job(job.endpoint, job.ts_code, job.years[:middle]))
        right = fetch_job(adapter, spec, Job(job.endpoint, job.ts_code, job.years[middle:]))
        if left["fields"] != right["fields"] and left["rows"] and right["rows"]:
            raise ValueError("同一单股接口在分段查询中返回不同字段")
        return {**right, "fields": right["fields"] or left["fields"], "rows": left["rows"] + right["rows"],
                "status": "ok" if left["rows"] or right["rows"] else "empty"}
    periods = {f"{year}1231" for year in job.years}
    rows = []
    if response.rows:
        idx = response.fields.index("end_date")
        rows = [row for row in response.rows if str(row[idx]) in periods]
    return {
        "fields": list(response.fields), "rows": rows,
        "observed_at": response.fetched_at.isoformat(), "status": "ok" if rows else "empty",
    }


class DirectSession:
    def __init__(self):
        import threading
        self.local = threading.local()

    def post(self, *args, **kwargs):
        import requests
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
            self.local.session.trust_env = False
        return self.local.session.post(*args, **kwargs)


def pending_requests(plan, stored):
    done = resolved(stored)
    headlines = resolved(r for r in stored if r["status"] == "empty" or "total_revenue" in r["fields"])
    queues = defaultdict(deque)
    for job in plan:
        missing = tuple(
            year for year in job.years
            if (job.endpoint, job.ts_code, year) not in done
            or (year in job.headline_years and (job.endpoint, job.ts_code, year) not in headlines)
        )
        if missing:
            queues[job.endpoint].append(Job(job.endpoint, job.ts_code, missing))
    print("定向单股请求", {endpoint: len(queue) for endpoint, queue in queues.items()}, flush=True)
    return queues


def collect_requests(path, queues, specs):
    from quant.config import load_settings
    from quant.data.sources.tushare import SourceError, TushareAdapter

    settings = load_settings()
    adapter = TushareAdapter(settings, session=DirectSession())
    workers = max(1, settings.prefetch_workers)
    rounds = deque(queues)
    completed = 0
    failures = defaultdict(int)
    with path.open("a", encoding="utf-8") as log, ThreadPoolExecutor(max_workers=workers) as executor:
        live = {}
        while rounds or live:
            while rounds and len(live) < workers:
                endpoint = rounds.popleft()
                job = queues[endpoint].popleft()
                live[executor.submit(fetch_job, adapter, specs[endpoint], job)] = job
            ready, _ = wait(live, return_when=FIRST_COMPLETED)
            for future in ready:
                job = live.pop(future)
                try:
                    payload = future.result()
                    failures[job.endpoint] = 0
                except SourceError as exc:
                    payload = {"status": exc.kind, "fields": [], "rows": []}
                    failures[job.endpoint] += 1
                row = {"endpoint": job.endpoint, "ts_code": job.ts_code, "years": job.years, **payload}
                log.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                log.flush()
                completed += 1
                if completed % 250 == 0:
                    print(f"已尝试 {completed:,} 个请求，排队 {sum(map(len, queues.values())):,}", flush=True)
                if failures[job.endpoint] >= 3:
                    print(f"{job.endpoint} 连续三次请求失败，端点暂停。状态 {payload['status']}", flush=True)
                elif queues[job.endpoint]:
                    rounds.append(job.endpoint)
    print(f"本次定向请求完成，共 {completed:,} 个请求", flush=True)


def run_collection(root, plan, plan_only=False):
    from quant.data.schemas.catalog import load_catalog

    _, sources, _ = contracts(root)
    quant = sources["quant"]
    path = root / quant["supplement"]
    if plan_only:
        pending_requests(plan, results(path))
        return

    catalog = load_catalog()
    columns = {ds: (*STATEMENT_KEYS, *fields.values()) for ds, fields in quant["financial"].items()}
    columns.update(top10_holders=HOLDER_FIELDS, fina_indicator=INDICATOR_FIELDS,
                   income_comparative_rd=(*STATEMENT_KEYS, "rd_exp"))
    specs = {}
    for endpoint, names in columns.items():
        ds = catalog["income" if endpoint == "income_comparative_rd" else endpoint]
        schema = ds.schema_spec.model_copy(update={"fields": {name: ds.schema_spec.fields[name] for name in names}})
        specs[endpoint] = ds.model_copy(update={"schema_spec": schema})
    path.parent.mkdir(parents=True, exist_ok=True)
    with SoftFileLock(path.with_suffix(".lock"), timeout=0):
        if path.is_file() and path.stat().st_size:
            with path.open("r+b") as stream:
                stream.seek(-1, 2)
                if stream.read() != b"\n":
                    stream.seek(0)
                    stream.truncate(stream.read().rfind(b"\n") + 1)
        queues = pending_requests(plan, results(path))
        if queues:
            collect_requests(path, queues, specs)
