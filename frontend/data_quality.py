"""Upload sales data and display the backend's quality report."""

import streamlit as st

from frontend.api_client import UploadError, UploadReport, upload_sales_csv
from frontend.ui import format_count, metric_card, page_heading

REPORT_KEY = "data_quality_report"


def calculate_quality_score(valid_records: int, total_records: int) -> float:
    """Return the percentage of valid records, or zero for an empty dataset."""
    return valid_records / total_records * 100 if total_records else 0.0


def _clear_report() -> None:
    st.session_state.pop(REPORT_KEY, None)


def _render_report(report: UploadReport) -> None:
    score = calculate_quality_score(report["valid_records"], report["total_records"])
    total, valid, invalid, quality = st.columns(4, gap="small")
    with total:
        metric_card("quality-total", "Total Records", format_count(report["total_records"]), "table_rows")
    with valid:
        metric_card("quality-valid", "Valid Records", format_count(report["valid_records"]), "check_circle")
    with invalid:
        metric_card("quality-invalid", "Invalid Records", format_count(report["invalid_records"]), "error_outline")
    with quality:
        metric_card("quality-score", "Data Quality Score", f"{score:.2f}%", "fact_check", progress=score / 100)

    errors, preview = report["errors"], report["preview"]
    with st.container(key="quality-tables", border=True):
        issues_tab, preview_tab = st.tabs([
            f"Error Details ({format_count(len(errors))})",
            f"Cleaned Data Preview ({format_count(len(preview))})",
        ])
        with issues_tab:
            if errors:
                st.dataframe(
                    errors,
                    hide_index=True,
                    row_height=36,
                    column_order=("row_number", "column", "message"),
                    column_config={
                        "row_number": st.column_config.NumberColumn("CSV row", width="small"),
                        "column": st.column_config.TextColumn("Field", width="medium"),
                        "message": st.column_config.TextColumn("Validation message", width="large"),
                    },
                )
            else:
                st.success("No row errors reported.", icon=":material/check_circle:")
        with preview_tab:
            if preview:
                st.dataframe(
                    preview,
                    hide_index=True,
                    row_height=36,
                    column_config={
                        "order_id": "Order ID",
                        "order_date": "Order date",
                        "product_name": "Product",
                        "category": "Category",
                        "quantity": st.column_config.NumberColumn("Units", format="localized"),
                        "unit_price": st.column_config.NumberColumn("Unit price (TRY)", format="accounting"),
                        "region": "Region",
                    },
                )
            else:
                st.caption("No valid records to preview.")


def render_data_quality() -> None:
    """Render file selection, analysis feedback, and the session's report."""
    page_heading("quality", "Data Quality", "Validate sales records before they enter your analytics.")
    with st.container(key="quality-upload", border=True):
        st.markdown("#### Upload sales data")
        file = st.file_uploader(
            "Sales CSV",
            type="csv",
            max_upload_size=5,
            key="sales_csv",
            on_change=_clear_report,
            label_visibility="collapsed",
        )
        analyze = st.button(
            "Analyze Data", type="primary", icon=":material/analytics:", disabled=file is None
        )

        if analyze and file is not None:
            _clear_report()
            with st.spinner("Analyzing sales data..."):
                try:
                    st.session_state[REPORT_KEY] = upload_sales_csv(
                        file.name, file.getvalue()
                    )
                except UploadError as error:
                    st.error(str(error))

    report = st.session_state.get(REPORT_KEY)
    if report is not None:
        _render_report(report)
