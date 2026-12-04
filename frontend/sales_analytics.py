"""Present sales metrics and charts from the backend's upload report."""

from decimal import Decimal
from math import isfinite

import plotly.graph_objects as go
import streamlit as st
from streamlit.navigation.page import StreamlitPage

from frontend.api_client import RevenueRow, SalesAnalytics, UploadError, UploadReport, fetch_sales_analytics
from frontend.data_quality import REPORT_KEY
from frontend.ui import (
    BLUE,
    BORDER,
    CHART_COLORS,
    MUTED,
    NAVY,
    current_language,
    metric_card,
    page_heading,
)
from localization import (
    DEFAULT_LANGUAGE, PLOTLY_TURKISH, Language, currency_affixes, distinct_labels,
    format_currency, format_month, format_number, format_percent, translate,
)


def _series(rows: list[RevenueRow], label: str) -> tuple[list[str], list[float]]:
    values = [float(row["revenue"]) for row in rows]
    if not all(isfinite(value) for value in values):
        raise OverflowError("A revenue value exceeds the chart range.")
    return [str(row[label]) for row in rows], values


def _month_ticks(dates: list[str]) -> list[str]:
    """Select up to six distinct month starts, including both endpoints."""
    count = min(len(dates), 6)
    if count < 2:
        return dates
    return [dates[index * (len(dates) - 1) // (count - 1)] for index in range(count)]


def _short_label(label: str, limit: int = 22) -> str:
    return label if len(label) <= limit else f"{label[:limit - 1]}…"


def build_sales_charts(
    analytics: SalesAnalytics, language: Language = DEFAULT_LANGUAGE,
) -> list[go.Figure]:
    """Build the four charts from the backend's aggregated revenue series."""
    months, monthly_revenue = _series(analytics["monthly_revenue"], "month")
    categories, category_revenue = _series(analytics["revenue_by_category"], "category")
    regions, region_revenue = _series(analytics["revenue_by_region"], "region")
    products, product_revenue = _series(analytics["top_products"], "product_name")
    categories = distinct_labels("category", categories, language)
    region_labels = distinct_labels("region", regions, language)
    revenue_label = translate("Revenue", language)
    prefix, suffix = currency_affixes(language)
    amount_y = f"{prefix}%{{y:,.2f}}{suffix}"
    amount_x = f"{prefix}%{{x:,.2f}}{suffix}"
    amount_slice = f"{prefix}%{{value:,.2f}}{suffix}"

    dates = [f"{month}-01" for month in months]
    ticks = _month_ticks(dates)
    monthly = go.Figure(go.Scatter(
        x=dates,
        y=monthly_revenue,
        mode="lines+markers",
        line={"color": BLUE, "width": 3},
        marker={"size": 7, "color": "#FFFFFF", "line": {"color": BLUE, "width": 2}},
        fill="tozeroy",
        fillcolor="rgba(36, 87, 220, 0.09)",
        customdata=[format_month(month, language) for month in months],
        hovertemplate=f"<b>%{{customdata}}</b><br>{revenue_label}: {amount_y}<extra></extra>",
    ))
    monthly.update_xaxes(
        type="date", tickmode="array", tickvals=ticks,
        ticktext=[format_month(date[:7], language) for date in ticks],
        showspikes=True, spikedash="dot", spikecolor=BORDER,
    )

    category_amounts = [Decimal(str(row["revenue"])) for row in analytics["revenue_by_category"]]
    category_total = sum(category_amounts, Decimal(0))
    # Labels refer to the full report even when a slice is hidden using the legend.
    shares = [
        format_percent(amount * 100 / category_total if category_total else 0, language)
        for amount in category_amounts
    ]
    category = go.Figure(go.Pie(
        labels=categories,
        values=category_revenue,
        hole=0.65,
        sort=False,
        textposition="inside",
        text=shares,
        textinfo="text",
        insidetextfont={"size": 11, "shadow": "auto"},
        marker={"colors": CHART_COLORS, "line": {"color": "#FFFFFF", "width": 2}},
        hovertemplate=f"<b>%{{label}}</b><br>{amount_slice} · %{{text}}<extra></extra>",
    ))
    category.update_layout(
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.06},
        uniformtext={"minsize": 10, "mode": "hide"},
    )
    category.add_annotation(
        x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
        text=(
            f"<b>{format_currency(analytics['total_revenue'], language)}</b>"
            f"<br>{translate('Total Revenue', language)}"
        ),
        font={"size": 12, "color": NAVY},
    )

    region = go.Figure(go.Bar(
        x=regions,
        y=region_revenue,
        marker={"color": region_revenue, "colorscale": [[0, "#7AA5F0"], [1, BLUE]]},
        customdata=region_labels,
        hovertemplate=f"<b>%{{customdata}}</b><br>{revenue_label}: {amount_y}<extra></extra>",
    ))
    region.update_xaxes(
        type="category", tickmode="array", tickvals=regions,
        ticktext=[_short_label(label, 15) for label in region_labels],
    )
    region.update_layout(bargap=0.36, barcornerradius=6)

    product = go.Figure(go.Bar(
        x=product_revenue,
        y=products,
        orientation="h",
        marker_color=CHART_COLORS[:len(products)],
        hovertemplate=f"<b>%{{y}}</b><br>{revenue_label}: {amount_x}<extra></extra>",
    ))
    product.update_yaxes(
        type="category", autorange="reversed", automargin=True,
        tickmode="array", tickvals=products,
        ticktext=[_short_label(label) for label in products],
    )
    money_axis = {
        "title_text": translate("Revenue (TRY)", language), "rangemode": "tozero",
        "tickformat": ",.2~f", "tickprefix": prefix, "ticksuffix": suffix,
    }
    product.update_xaxes(**money_axis)
    product.update_layout(bargap=0.38, barcornerradius=5)

    for figure in (monthly, region):
        figure.update_yaxes(**money_axis)

    charts = [monthly, category, region, product]
    titles = ("Monthly Revenue", "Revenue by Category", "Revenue by Region", "Top 5 Products")
    for title, figure in zip(titles, charts, strict=True):
        figure.update_layout(
            title_text=translate(title, language),
            template="plotly_white",
            title={"x": 0.02, "xanchor": "left", "font": {"size": 17}},
            font={"color": NAVY, "family": "system-ui, sans-serif", "size": 12},
            separators=",." if language == "tr" else ".,",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
            hoverlabel={"bgcolor": NAVY, "font": {"color": "#FFFFFF"}},
            height=326,
            margin={"l": 10, "r": 12, "t": 47, "b": 12},
        )
        axis_style = {"gridcolor": BORDER, "automargin": True, "tickfont_color": MUTED}
        figure.update_xaxes(showgrid=figure is product, **axis_style)
        figure.update_yaxes(showgrid=figure is monthly or figure is region, **axis_style)
    return charts


def render_sales_analytics(data_quality_page: StreamlitPage) -> None:
    """Show the upload report or recover aggregates from persisted sales."""
    language = current_language()
    page_heading(
        "sales", translate("Sales Analytics", language),
        translate("Revenue and order performance across your analyzed sales.", language),
    )
    report: UploadReport | None = st.session_state.get(REPORT_KEY)
    if report is None:
        try:
            analytics = fetch_sales_analytics(language)
        except UploadError as error:
            st.warning(str(error))
            st.button(translate("Try again", language), key="retry-sales-analytics")
            return
        if analytics is None:
            st.info(translate("Upload and analyze a sales CSV in Data Quality to see sales analytics.", language))
            st.page_link(data_quality_page, label=translate("Go to Data Quality", language))
            return
    elif report["valid_records"] == 0:
        st.info(translate("No valid sales records were found. Review the errors in Data Quality.", language))
        st.page_link(data_quality_page, label=translate("Go to Data Quality", language))
        return

    else:
        analytics = report.get("analytics")
    if analytics is None:
        st.info(translate("Sales analytics are unavailable for this report. Reanalyze it in Data Quality.", language))
        st.page_link(data_quality_page, label=translate("Go to Data Quality", language))
        return

    revenue, orders, units, average = st.columns(4, gap="small")
    with revenue:
        metric_card("sales-revenue", translate("Total Revenue", language),
                    format_currency(analytics["total_revenue"], language), "payments")
    with orders:
        metric_card("sales-orders", translate("Total Orders", language),
                    format_number(analytics["total_orders"], language), "receipt_long")
    with units:
        metric_card("sales-units", translate("Units Sold", language),
                    format_number(analytics["units_sold"], language), "inventory_2")
    with average:
        metric_card("sales-average", translate("Average Order Value", language),
                    format_currency(analytics["average_order_value"], language), "shopping_cart")

    try:
        charts = build_sales_charts(analytics, language)
    except OverflowError:
        st.info(translate("A revenue value exceeds the chart range. See the totals above.", language))
        return

    chart_config = {
        "displaylogo": False, "scrollZoom": False, "locale": language,
        "locales": {"tr": {"dictionary": PLOTLY_TURKISH}},
    }
    for start, widths in ((0, (1.5, 1)), (2, (1, 1))):
        columns = st.columns(widths, gap="small")
        for index, column in enumerate(columns, start=start):
            chart = charts[index]
            with column, st.container(key=f"chart-{index}", border=True):
                st.plotly_chart(
                    chart, theme=None, alt=chart.layout.title.text,
                    config=chart_config,
                )
