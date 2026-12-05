from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml


ROOT = Path(__file__).resolve().parents[2]
KEY = ["stock_code", "year"]
TYPES = {
    "string": pa.string(), "int8": pa.int8(), "int16": pa.int16(),
    "int64": pa.int64(), "float64": pa.float64(), "bool": pa.bool_(),
    "date32": pa.date32(),
}


def contracts(root=ROOT):
    config = root / "Data/config"
    with (config / "fields.yaml").open(encoding="utf-8") as file:
        groups = yaml.safe_load(file)
    fields = pd.DataFrame([
        {"field": field, "group": group, **item}
        for group, columns in groups.items() for field, item in columns.items()
    ])
    with (config / "sources.yaml").open(encoding="utf-8") as file:
        sources = yaml.safe_load(file)
    with (config / "processing.yaml").open(encoding="utf-8") as file:
        processing = yaml.safe_load(file)
    return fields, sources, processing


def input_file(root, pattern):
    files = list(root.glob(pattern))
    if len(files) != 1:
        raise ValueError(f"预期恰好一份源文件 {pattern}，实际找到 {len(files)} 份")
    return files[0]


def archive_member(root, source):
    path = input_file(root, source["archive"])
    with ZipFile(path) as archive:
        for item in archive.infolist():
            name = item.filename
            if not item.flag_bits & 0x800:
                name = name.encode("cp437").decode("gb18030")
            if name == source["member"] or name.endswith("/" + source["member"]):
                return BytesIO(archive.read(item))
    raise ValueError(f"缺少压缩包成员 {source['member']}")


def read_stata(root, source, columns=None):
    columns = columns or source["columns"]
    return pd.read_stata(
        archive_member(root, source), columns=list(columns.values()),
        convert_categoricals=False, convert_dates=False,
    ).rename(columns={raw: field for field, raw in columns.items()})


def as_string(values):
    text = values.astype("string").str.strip()
    return text.mask(text.eq(""))


def stock_codes(values):
    text = as_string(values).str.replace(r"\.0+$", "", regex=True)
    return text.where(text.str.fullmatch(r"[0-9]{1,6}")).str.zfill(6)


def industry_codes(values):
    text = as_string(values).str.upper()
    return text.where(text.str.fullmatch(r"[A-T](?:[0-9]{2})?"))


def province_codes(values):
    text = stock_codes(values)
    return text.where(text.str.fullmatch(r"(?:1[1-5]|2[1-3]|3[1-7]|4[1-6]|5[0-4]|6[1-5]|7[1]|8[12])0000"))


def numeric(values):
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)


def safe_ratio(numerator, denominator):
    return numerator.div(denominator.where(denominator.gt(0))).replace([np.inf, -np.inf], np.nan)


def retain_eligible(frame, security, sample, audit, label):
    years = numeric(frame.year)
    frame = frame.loc[years.between(sample["first_history_year"], sample["last_year"])].copy()
    frame["year"] = years.loc[frame.index].astype("int16")
    codes = stock_codes(frame.stock_code)
    frame["stock_code"] = codes.replace(security.bare_aliases)
    formal = frame.year.ge(sample["first_year"])
    audit[label] = {"期间源行": int(formal.sum()), "期间非六位身份": int((formal & codes.isna()).sum())}
    clean = frame.dropna(subset=KEY).drop_duplicates()
    audit[label]["期间完全重复行"] = int(formal.sum() - codes.loc[formal].isna().sum()
                                            - clean.year.ge(sample["first_year"]).sum())
    eligible = clean.merge(security.years[KEY], on=KEY, how="inner", validate="many_to_one")
    require_unique(eligible, label)
    audit[label]["期间合资格行"] = int(eligible.year.ge(sample["first_year"]).sum())
    if label == "就业":
        eligibility = clean.loc[clean.year.ge(sample["first_year"]), KEY].merge(
            security.master, on="stock_code", how="left", validate="many_to_one",
        )
        period = pd.to_datetime(eligibility.year.astype(str) + sample["annual_suffix"], format="%Y%m%d")
        audit[label].update({
            "主表未识别行": int(eligibility.list_date.isna().sum()),
            "上市前排除行": int(eligibility.list_date.gt(period).sum()),
            "退市后排除行": int(eligibility.delist_date.le(period).sum()),
        })
    return eligible


def require_unique(frame, label):
    if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
        raise ValueError(f"{label} 存在无效或冲突的企业年度主键")


def write_parquet(frame, path, fields):
    by_name = fields.set_index("field")["type"].to_dict()
    schema = pa.schema([
        pa.field(column, TYPES[by_name[column]])
        if column in by_name else pa.field(column, pa.Array.from_pandas(frame[column]).type)
        for column in frame.columns
    ])
    table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
    pq.write_table(table, path, compression="zstd")
