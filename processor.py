import io
import os
from datetime import date as date_cls, datetime
from functools import partial
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

import pandas as pd

# Shared schema for the consolidated report
TARGET_COLUMNS = ["店名", "日期", "櫃名", "機型", "異常狀況", "異常原因", "處理方式"]

DEFAULT_FIELD_KEYWORDS = {
    "date": ["日期"],
    "time": ["時間"],
    "counter_code": ["台號", "台號欄", "台號／櫃名", "台號櫃名", "台號、櫃名"],
    "counter_name": ["櫃名", "欄名", "櫃台", "櫃檯", "櫃檯名稱"],
    "machine": ["機型", "機台", "機種", "機號", "設備"],
    "status_detail": ["異常狀況", "異常情況", "異常情事"],
    "status_category": ["異常情形", "異常分類"],
    "cause": ["異常原因", "備註", "原因"],
    "handling": ["處理方式", "處理結果", "處理情況", "處理方法"],
}

STORE_FIELD_OVERRIDES: Dict[str, Dict[str, Sequence[str]]] = {
    "天母": {"cause": ["Unnamed: 5"]},
    "忠孝": {"machine": ["Unnamed: 4"]},
    "新竹": {"counter_code": ["台號、櫃名"], "counter_name": ["台號、櫃名"]},
    "敦化": {"counter_code": ["台號櫃名"], "counter_name": ["台號櫃名"]},
    "復興店": {"counter_code": ["台號櫃名"], "counter_name": ["台號櫃名"]},
}


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Trim column names and drop fully empty rows."""
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    df = df.dropna(how="all")
    return df


def _strip_repeated_headers(
    df: pd.DataFrame, date_col: str = "日期"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove in-table header rows where the date column literally stores '日期'.
    Also return a parallel dataframe describing the header text used for each row/column.
    """
    if date_col not in df.columns:
        context = pd.DataFrame(
            [[col for col in df.columns]] * len(df), columns=df.columns, index=df.index
        )
        return df, context

    mask = df[date_col].astype(str).str.strip() == "日期"
    last_header = None
    contexts = []

    for idx, row in df.iterrows():
        if mask.loc[idx]:
            last_header = row
        context_row = {}
        for col in df.columns:
            header_value = None if last_header is None else last_header.get(col)
            header_text = (
                header_value.strip()
                if isinstance(header_value, str) and header_value.strip()
                else str(col)
            )
            context_row[col] = header_text
        contexts.append(context_row)

    context_df = pd.DataFrame(contexts, index=df.index)
    cleaned = df.loc[~mask]
    context_df = context_df.loc[~mask]
    return cleaned, context_df


def _normalize_text(value) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    return str(value).strip()


def _match_keywords(value: Optional[str], keywords: Sequence[str]) -> bool:
    if not keywords:
        return False
    text = _normalize_text(value)
    if not text:
        return False
    return any(keyword in text for keyword in keywords if keyword)


def _extract_field(
    df: pd.DataFrame, header_ctx: pd.DataFrame, keywords: Sequence[str]
) -> pd.Series:
    if not keywords:
        return pd.Series([None] * len(df), index=df.index, dtype=object)

    result = pd.Series([None] * len(df), index=df.index, dtype=object)
    for col in df.columns:
        header_matches = header_ctx[col].apply(lambda value: _match_keywords(value, keywords))
        fill_mask = header_matches & result.isna()
        if fill_mask.any():
            result.loc[fill_mask] = df.loc[fill_mask, col]
    return result


def _combine_counter_fields(
    code_series: pd.Series,
    name_series: Optional[pd.Series],
    fallback_description: Optional[pd.Series] = None,
) -> pd.Series:
    """Merge台號與櫃名資訊，確保最終至少保留一個可辨識的字串。"""
    if name_series is None:
        name_series = pd.Series([None] * len(code_series), index=code_series.index)
    if fallback_description is None:
        fallback_description = pd.Series([None] * len(code_series), index=code_series.index)

    combined = []
    for code, name, desc in zip(code_series, name_series, fallback_description):
        code_text = _normalize_text(code)
        name_text = _normalize_text(name)
        desc_text = _normalize_text(desc)
        if code_text and name_text:
            if code_text in name_text or name_text in code_text:
                combined.append(name_text)
            else:
                combined.append(f"{code_text} {name_text}")
        elif code_text:
            combined.append(code_text)
        elif name_text:
            combined.append(name_text)
        else:
            combined.append(desc_text)
    return pd.Series(combined, index=code_series.index)


def _finalize_frame(
    store: str,
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Ensure target columns exist and attach the store name."""
    for column in TARGET_COLUMNS[1:]:
        if column not in frame:
            frame[column] = None
    frame = frame[TARGET_COLUMNS[1:]]
    frame = _propagate_device_info(frame)
    frame.insert(0, "店名", store)
    frame["日期"] = _normalize_dates(frame["日期"])
    frame = frame.dropna(subset=["日期"])
    return frame


def _normalize_dates(series: pd.Series) -> pd.Series:
    """Convert a mixed column (dates, mmdd numbers, strings) into actual dates."""
    normalized = []
    last_valid: Optional[date_cls] = None

    for value in series:
        parsed = _coerce_single_date(value, last_valid)
        normalized.append(parsed)
        if parsed is not None:
            last_valid = parsed
    return pd.Series(normalized, index=series.index)


def _coerce_single_date(value, reference: Optional[date_cls]) -> Optional[date_cls]:
    if pd.isna(value):
        return None

    if isinstance(value, pd.Timestamp):
        return value.date()

    if isinstance(value, datetime):
        return value.date()

    if isinstance(value, date_cls):
        return value

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        if stripped.isdigit() and len(stripped) <= 4:
            parsed = _convert_mmdd(int(stripped), reference)
            if parsed:
                return parsed
        try:
            timestamp = pd.to_datetime(stripped, errors="raise")
            return timestamp.date()
        except Exception:
            return None

    if isinstance(value, (int, float)):
        if pd.isna(value):
            return None
        integer = int(value)
        if abs(integer) < 10000:
            parsed = _convert_mmdd(integer, reference)
            if parsed:
                return parsed
        timestamp = pd.to_datetime(value, errors="coerce")
        return timestamp.date() if not pd.isna(timestamp) else None

    return None


def _convert_mmdd(number: int, reference: Optional[date_cls]) -> Optional[date_cls]:
    """Interpret a numeric mmdd value (e.g. 719 -> July 19) using the reference year."""
    if reference is None or number <= 0:
        return None
    text = f"{number:04d}"
    month = int(text[:-2])
    day = int(text[-2:])
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    year = reference.year
    candidate = date_cls(year, month, day)
    if candidate < reference:
        candidate = date_cls(year + 1, month, day)
    return candidate


def _propagate_device_info(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Some sheets只在異常狀況群組的第一列填台號/櫃名，後續列沿用同一支機台。
    這裡僅對櫃名進行 forward-fill，機型一律沿用原始欄位（避免誤把台號帶入機型）。
    """

    def _has_value(value) -> bool:
        if value is None:
            return False
        if isinstance(value, float) and pd.isna(value):
            return False
        if isinstance(value, str):
            return value.strip() != ""
        return True

    issues = frame["異常狀況"].copy()
    frame["異常狀況"] = issues.ffill()
    issue_sequence = frame["異常狀況"]
    last_issue = None
    last_counter = None
    counters = []

    def _normalize_issue(value):
        if isinstance(value, str):
            trimmed = value.strip()
            return trimmed or None
        if isinstance(value, float) and pd.isna(value):
            return None
        return value

    for counter, issue in zip(frame["櫃名"], issue_sequence):
        normalized_issue = _normalize_issue(issue)
        issue_changed = normalized_issue is not None and normalized_issue != last_issue
        if issue_changed:
            last_issue = normalized_issue
            last_counter = counter if _has_value(counter) else None
        else:
            if _has_value(counter):
                last_counter = counter
            elif normalized_issue and normalized_issue == last_issue:
                counter = last_counter

        counters.append(counter)

    frame["櫃名"] = counters
    return frame


def _get_field_keywords(store: str, field: str) -> Sequence[str]:
    base = list(DEFAULT_FIELD_KEYWORDS.get(field, []))
    overrides = STORE_FIELD_OVERRIDES.get(store, {}).get(field, [])
    for keyword in overrides:
        if keyword not in base:
            base.append(keyword)
    return base


def _parse_store(df: pd.DataFrame, store: str) -> pd.DataFrame:
    df = _standardize_columns(df)
    df, header_ctx = _strip_repeated_headers(df)

    keywords = {field: _get_field_keywords(store, field) for field in DEFAULT_FIELD_KEYWORDS}

    date_series = _extract_field(df, header_ctx, keywords["date"])
    counter_code = _extract_field(df, header_ctx, keywords["counter_code"])
    counter_name = _extract_field(df, header_ctx, keywords["counter_name"])
    counter = _combine_counter_fields(counter_code, counter_name)
    machine = _extract_field(df, header_ctx, keywords["machine"])

    status_detail = _extract_field(df, header_ctx, keywords["status_detail"])
    status_category = _extract_field(df, header_ctx, keywords["status_category"])
    status = status_detail.combine_first(status_category)

    cause = _extract_field(df, header_ctx, keywords["cause"])
    handling = _extract_field(df, header_ctx, keywords["handling"])

    frame = pd.DataFrame(
        {
            "日期": date_series,
            "櫃名": counter,
            "機型": machine,
            "異常狀況": status,
            "異常原因": cause,
            "處理方式": handling,
        }
    )
    return frame


STORE_NAMES = ["復興店", "中壢", "天母", "忠孝", "大巨蛋", "高雄", "新竹", "敦化"]

PARSERS: Dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    name: partial(_parse_store, store=name) for name in STORE_NAMES
}


def build_report(source: Union[str, bytes, os.PathLike[str], io.BytesIO]) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    Read the provided Excel workbook (path or file-like object), normalize the target sheets,
    and return a consolidated dataframe along with each store's cleaned dataframe.
    """
    excel = pd.ExcelFile(source)
    consolidated = []
    per_store: Dict[str, pd.DataFrame] = {}

    for sheet, parser in PARSERS.items():
        if sheet not in excel.sheet_names:
            per_store[sheet] = pd.DataFrame(columns=TARGET_COLUMNS)
            continue
        raw = pd.read_excel(excel, sheet_name=sheet)
        frame = parser(raw)
        cleaned = _finalize_frame(sheet, frame)
        per_store[sheet] = cleaned
        consolidated.append(cleaned)

    if consolidated:
        merged = pd.concat(consolidated, ignore_index=True)
        merged = merged[TARGET_COLUMNS]
        merged = merged.sort_values(by=["日期", "店名", "櫃名"], na_position="last").reset_index(drop=True)
    else:
        merged = pd.DataFrame(columns=TARGET_COLUMNS)

    return merged, per_store
