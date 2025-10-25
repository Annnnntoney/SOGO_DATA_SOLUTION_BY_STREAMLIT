from __future__ import annotations

import io
from pathlib import Path
from typing import List, Tuple

import pandas as pd
import streamlit as st

from processor import build_report

LOCAL_FOLDER_NAME = "SOGO整理專區"
SUPPORTED_SUFFIXES = {".xls", ".xlsx"}

st.set_page_config(page_title="SOGO 報修彙整", layout="wide")
st.title("SOGO 報修暨底座調整自動彙整")
st.caption("上傳原始 Excel 或直接從本機 SOGO整理專區 讀取檔案後，系統會自動整理復興店、中壢、天母、忠孝、大巨蛋、高雄、新竹、敦化等分店的資訊。")


def _find_local_excel_files() -> List[Path]:
    search_sources = [
        Path.cwd(),
        Path.cwd().parent,
        Path.home(),
        Path.home() / "Desktop",
    ]
    files: List[Path] = []
    seen = set()
    for base in search_sources:
        if base is None:
            continue
        folder = base / LOCAL_FOLDER_NAME
        if not folder.is_dir():
            continue
        for path in folder.glob("*.xls*"):
            if path.suffix.lower() not in SUPPORTED_SUFFIXES:
                continue
            if path in seen:
                continue
            seen.add(path)
            files.append(path)
    return sorted(files)


@st.cache_data(show_spinner=False)
def _load_report(file_bytes: bytes) -> Tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    buffer = io.BytesIO(file_bytes)
    return build_report(buffer)


def _render_download(filtered_df: pd.DataFrame) -> None:
    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "下載目前篩選結果（CSV）",
        data=csv_bytes,
        file_name="sogo_report.csv",
        mime="text/csv",
    )


uploaded_file = st.file_uploader("請選擇每天更新的 SOGO 報修 Excel", type=["xlsx", "xls"])
file_bytes: bytes | None = None
source_label: str | None = None

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    source_label = uploaded_file.name
else:
    local_files = _find_local_excel_files()
    if local_files:
        options = {f"{path.name}（{path.parent}）": path for path in local_files}
        default_index = 0
        selection = st.selectbox("或使用本機 SOGO整理專區 的檔案", list(options.keys()), index=default_index)
        chosen_path = options[selection]
        try:
            file_bytes = chosen_path.read_bytes()
            source_label = chosen_path.as_posix()
            st.caption(f"已載入本機檔案：{chosen_path}")
        except Exception as exc:
            st.error(f"讀取本機檔案失敗：{exc}")
    else:
        st.info(
            "找不到名為 SOGO整理專區 的資料夾，請建立該資料夾並放入 Excel，或直接上傳檔案。"
        )


if file_bytes is None:
    st.stop()

try:
    report_df, store_frames = _load_report(file_bytes)
except Exception as exc:  # pragma: no cover - surfaced給使用者
    st.error(f"讀取檔案失敗：{exc}")
    st.stop()

if report_df.empty:
    st.warning("指定的分店沒有資料，請確認 Excel 內容。")
    st.stop()

min_date = report_df["日期"].min()
max_date = report_df["日期"].max()
st.success(
    f"來源：{source_label}，共整理出 {len(report_df):,} 筆資料，日期範圍：{min_date} ～ {max_date}"
)

store_options = sorted(report_df["店名"].unique())
selected_stores = st.multiselect("篩選店別", store_options, default=store_options)

date_range = st.date_input(
    "日期區間",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)
start_date, end_date = date_range if isinstance(date_range, tuple) else (date_range, date_range)

filtered = report_df[
    report_df["店名"].isin(selected_stores)
    & (report_df["日期"] >= start_date)
    & (report_df["日期"] <= end_date)
]

st.subheader("總表")
st.dataframe(filtered, use_container_width=True, hide_index=True)
_render_download(filtered)

with st.expander("各店整理結果"):
    for store in store_options:
        st.markdown(f"#### {store}")
        st.dataframe(store_frames[store], use_container_width=True, hide_index=True)
