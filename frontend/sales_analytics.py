"""Present sales metrics and charts from the backend's upload report."""

from math import isfinite

import plotly.graph_objects as go
import streamlit as st
from streamlit.navigation.page import StreamlitPage

from frontend.api_client import RevenueRow, SalesAnalytics, UploadReport
from frontend.data_quality import REPORT_KEY
from frontend.ui import (
    BLUE,
    BORDER,
    CHART_COLORS,
    MUTED,
    NAVY,
    format_count,
    format_try,
    metric_card,
    page_heading,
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


def build_sales_charts(analytics: SalesAnalytics) -> list[go.Figure]:
    """Build the four charts from the backend's aggregated revenue series."""
    months, monthly_revenue = _series(analytics["monthly_revenue"], "month")
    categories, category_revenue = _series(analytics["revenue_by_category"], "category")
    regions, region_revenue = _series(analytics["revenue_by_region"], "region")
    products, product_revenue = _series(analytics["top_products"], "product_name")

    dates = [f"{month}-01" for month in months]
    monthly = go.Figure(go.Scatter(
        x=dates,
        y=monthly_revenue,
        mode="lines+markers",
        line={"color": BLUE, "width": 3},
        marker={"size": 7, "color": "#FFFFFF", "line": {"color": BLUE, "width": 2}},
        fill="tozeroy",
        fillcolor="rgba(36, 87, 220, 0.09)",
        hovertemplate="<b>%{x|%B %Y}</b><br>Revenue: %{y:,.2f} TRY<extra></extra>",
    ))
    monthly.update_xaxes(
        type="date", tickmode="array", tickvals=_month_ticks(dates),
        tickformat="%b %y", showspikes=True, spikedash="dot", spikecolor=BORDER,
    )

    category = go.Figure(go.Pie(
        labels=categories,
        values=category_revenue,
        hole=0.65,
        sort=False,
        textposition="inside",
        texttemplate="%{percent:.0%}",
        insidetextfont={"size": 11, "shadow": "auto"},
        marker={"colors": CHART_COLORS, "line": {"color": "#FFFFFF", "width": 2}},
        hovertemplate="<b>%{label}</b><br>%{value:,.2f} TRY · %{percent:.1%}<extra></extra>",
    ))
    category.update_layout(
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.06},
        uniformtext={"minsize": 10, "mode": "hide"},
    )
    category.add_annotation(
        x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
        text=f"<b>{format_try(analytics['total_revenue'])}</b><br>Total revenue",
        font={"size": 12, "color": NAVY},
    )

    region = go.Figure(go.Bar(
        x=regions,
        y=region_revenue,
        marker={"color": region_revenue, "colorscale": [[0, "#7AA5F0"], [1, BLUE]]},
        hovertemplate="<b>%{x}</b><br>Revenue: %{y:,.2f} TRY<extra></extra>",
    ))
    region.update_xaxes(
        type="category", tickmode="array", tickvals=regions,
        ticktext=[_short_label(label, 15) for label in regions],
    )
    region.update_layout(bargap=0.36, barcornerradius=6)

    product = go.Figure(go.Bar(
        x=product_revenue,
        y=products,
        orientation="h",
        marker_color=CHART_COLORS[:len(products)],
        hovertemplate="<b>%{y}</b><br>Revenue: %{x:,.2f} TRY<extra></extra>",
    ))
    product.update_yaxes(
        type="category", autorange="reversed", automargin=True,
        tickmode="array", tickvals=products,
        ticktext=[_short_label(label) for label in products],
    )
    product.update_xaxes(title_text="Revenue (TRY)", rangemode="tozero", tickformat="~s")
    product.update_layout(bargap=0.38, barcornerradius=5)

    for figure in (monthly, region):
        figure.update_yaxes(title_text="Revenue (TRY)", rangemode="tozero", tickformat="~s")

    charts = [monthly, category, region, product]
    titles = ("Monthly Revenue", "Revenue by Category", "Revenue by Region", "Top 5 Products")
    for title, figure in zip(titles, charts, strict=True):
        figure.update_layout(
            title_text=title,
            template="plotly_white",
            title={"x": 0.02, "xanchor": "left", "font": {"size": 17}},
            font={"color": NAVY, "family": "system-ui, sans-serif", "size": 12},
            separators=".,",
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
    """Show the report saved by Data Quality in the current session."""
    page_heading("sales", "Sales Analytics", "Revenue and order performance across your analyzed sales.")
    report: UploadReport | None = st.session_state.get(REPORT_KEY)
    if report is None:
        st.info("Upload and analyze a sales CSV in Data Quality to see sales analytics.")
        st.page_link(data_quality_page, label="Go to Data Quality")
        return

    if report["valid_records"] == 0:
        st.info("No valid sales records were found. Review the errors in Data Quality.")
        st.page_link(data_quality_page, label="Go to Data Quality")
        return

    analytics = report.get("analytics")
    if analytics is None:
        st.info("Sales analytics are unavailable for this report. Reanalyze it in Data Quality.")
        st.page_link(data_quality_page, label="Go to Data Quality")
        return

    revenue, orders, units, average = st.columns(4, gap="small")
    with revenue:
        metric_card("sales-revenue", "Total Revenue", format_try(analytics["total_revenue"]), "payments")
    with orders:
        metric_card("sales-orders", "Total Orders", format_count(analytics["total_orders"]), "receipt_long")
    with units:
        metric_card("sales-units", "Units Sold", format_count(analytics["units_sold"]), "inventory_2")
    with average:
        metric_card("sales-average", "Average Order Value", format_try(analytics["average_order_value"]), "shopping_cart")

    try:
        charts = build_sales_charts(analytics)
    except OverflowError:
        st.info("A revenue value exceeds the chart range. See the totals above.")
        return

    for start, widths in ((0, (1.5, 1)), (2, (1, 1))):
        columns = st.columns(widths, gap="small")
        for index, column in enumerate(columns, start=start):
            chart = charts[index]
            with column, st.container(key=f"chart-{index}", border=True):
                st.plotly_chart(
                    chart, theme=None, alt=chart.layout.title.text,
                    config={"displaylogo": False, "scrollZoom": False},
                )
