"""Upload sales data and display the backend's quality report."""

import streamlit as st

from frontend.api_client import DatasetExpired, UploadError, UploadReport, upload_sales_csv
from frontend.sales_session import DATASET_KEY, REPORT_KEY, active_dataset, reset_sales_dataset, sales_upload_key
from frontend.ui import current_language, localized_table, metric_card, page_heading
from localization import COLUMN_LABELS, DATASET_NOTICE, Language, format_number, format_percent, translate


def calculate_quality_score(valid_records: int, total_records: int) -> float:
    """Return the percentage of valid records, or zero for an empty dataset."""
    return valid_records / total_records * 100 if total_records else 0.0


def _clear_report() -> None:
    st.session_state.pop(REPORT_KEY, None)


def _render_report(report: UploadReport, language: Language) -> None:
    score = calculate_quality_score(report["valid_records"], report["total_records"])
    total, valid, invalid, quality = st.columns(4, gap="small")
    with total:
        metric_card("quality-total", translate("Total Records", language),
                    format_number(report["total_records"], language), "table_rows")
    with valid:
        metric_card("quality-valid", translate("Valid Records", language),
                    format_number(report["valid_records"], language), "check_circle")
    with invalid:
        metric_card("quality-invalid", translate("Invalid Records", language),
                    format_number(report["invalid_records"], language), "error_outline")
    with quality:
        metric_card("quality-score", translate("Data Quality Score", language),
                    format_percent(score, language), "fact_check", progress=score / 100)

    errors, preview = report["errors"], report["preview"]
    with st.container(key="quality-tables", border=True):
        issues_tab, preview_tab = st.tabs([
            translate("Error Details ({count})", language, count=format_number(len(errors), language)),
            translate("Cleaned Data Preview ({count})", language,
                      count=format_number(len(preview), language)),
        ])
        with issues_tab:
            if errors:
                localized_table(
                    _localize_errors(errors, language), language,
                    row_height=36,
                    column_order=("row_number", "column", "message"),
                    column_config={
                        "row_number": st.column_config.NumberColumn(translate("CSV row", language), width="small"),
                        "column": st.column_config.TextColumn(translate("Field", language), width="medium"),
                        "message": st.column_config.TextColumn(
                            translate("Validation message", language), width="large",
                        ),
                    },
                )
            else:
                st.success(translate("No row errors reported.", language), icon=":material/check_circle:")
        with preview_tab:
            if preview:
                localized_table(
                    preview, language,
                    row_height=36,
                    column_config={key: translate(label, language) for key, label in COLUMN_LABELS.items()},
                )
            else:
                st.caption(translate("No valid records to preview.", language))


def _localize_errors(errors: list[dict[str, object]], language: Language) -> list[dict[str, object]]:
    displayed = []
    for error in errors:
        field = str(error["column"])
        label = translate(COLUMN_LABELS[field], language) if language == "tr" and field in COLUMN_LABELS else field
        displayed.append({
            **error,
            "column": f"{label} ({field})" if label != field else field,
            "message": translate(str(error["message"]), language),
        })
    return displayed


CSV_FIELDS = {
    "order_id": "Unique order ID (text).",
    "order_date": "Order date in YYYY-MM-DD format.",
    "product_name": "Product name (text).",
    "category": "Product category (text).",
    "quantity": "Units sold (positive whole number).",
    "unit_price": "Unit price (positive finite number, e.g. 12.50).",
    "region": "Sales region (text).",
}


def render_sales_upload(language: Language, *, show_format: bool = False) -> None:
    """Share the dataset upload controls between both sales pages."""
    with st.container(key="sales-upload" if show_format else "quality-upload", border=True):
        st.markdown(f"#### {translate('Upload sales data', language)}")
        st.info(translate(DATASET_NOTICE, language))
        if show_format:
            st.caption(translate(
                "InsightHub AI is an AI-powered sales analytics demo. It supports sales CSVs in the format below.",
                language,
            ))
            with st.expander(translate("Supported CSV format", language)):
                st.caption(translate(
                    "Use a UTF-8, comma-separated CSV up to 5 MiB. Include all seven columns and fill every required field. "
                    "The demo does not analyze arbitrary CSV columns.",
                    language,
                ))
                st.markdown("\n".join(
                    f"- `{name}` — {translate(description, language)}" for name, description in CSV_FIELDS.items()
                ))
        dataset = active_dataset()
        file = st.file_uploader(
            translate("Sales CSV", language),
            type="csv",
            max_upload_size=5,
            key=sales_upload_key(),
            on_change=_clear_report,
            label_visibility="collapsed",
        )
        analyze = st.button(
            translate("Analyze Data", language), type="primary",
            icon=":material/analytics:", disabled=file is None,
        )

        if analyze and file is not None:
            _clear_report()
            with st.spinner(translate("Analyzing sales data...", language)):
                try:
                    report = upload_sales_csv(file.name, file.getvalue(), language, dataset_token=dataset)
                    token = report.pop("dataset_token", None)
                    expires = report.pop("dataset_expires_at", None)
                    if token and type(expires) is int:
                        reset_sales_dataset()
                        st.session_state[DATASET_KEY] = (token, expires)
                    st.session_state[REPORT_KEY] = report
                    if token and type(expires) is int:
                        st.rerun()
                    if report["valid_records"] == 0 and show_format:
                        st.warning(translate("No valid sales records were found. Review the errors in Data Quality.", language))
                except DatasetExpired as error:
                    reset_sales_dataset()
                    st.error(str(error))
                except UploadError as error:
                    st.error(str(error))


def render_data_quality() -> None:
    """Render the sales upload and the session's validation report."""
    language = current_language()
    page_heading(
        "quality", translate("Data Quality", language),
        translate("Validate sales records before they enter your analytics.", language),
    )
    render_sales_upload(language)
    st.caption(translate("Personal Dataset" if active_dataset() else "Default Sample Dataset", language))
    report = st.session_state.get(REPORT_KEY)
    if report is not None:
        _render_report(report, language)
