"""Shared, theme-aware ECharts options used across the dashboard."""

from __future__ import annotations

import pandas as pd


def line_chart_options(
    data: pd.DataFrame,
    x_column: str,
    y_column: str,
    y_axis_name: str,
    *,
    smooth: bool | float = False,
    fill: bool = False,
) -> dict[str, object]:
    """Create a compact line chart backed by a pandas dataset."""
    series: dict[str, object] = {
        "type": "line",
        "name": y_axis_name,
        "smooth": smooth,
        "showSymbol": True,
        "symbolSize": 6,
        "lineStyle": {"width": 3},
        "encode": {"x": x_column, "y": y_column},
    }
    if fill:
        series["areaStyle"] = {"opacity": 0.1}
    return {
        "animationDuration": 450,
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "line"}},
        "grid": {"left": 20, "right": 18, "top": 28, "bottom": 34, "containLabel": True},
        "dataset": {"source": data[[x_column, y_column]]},
        "xAxis": {
            "type": "category",
            "boundaryGap": False,
            "name": x_column,
            "nameLocation": "middle",
            "nameGap": 28,
            "axisLabel": {"hideOverlap": True},
        },
        "yAxis": {"type": "value", "name": y_axis_name, "scale": True},
        "series": [series],
    }


def horizontal_bar_options(
    data: pd.DataFrame,
    category_column: str,
    value_column: str,
    *,
    value_name: str,
    category_width: int = 130,
) -> dict[str, object]:
    """Create a responsive, ranked horizontal bar chart."""
    frame = data[[category_column, value_column]].copy()
    frame[category_column] = frame[category_column].astype(str)
    return {
        "animationDuration": 400,
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 14, "right": 22, "top": 18, "bottom": 22, "containLabel": True},
        "dataset": {"source": frame},
        "xAxis": {"type": "value", "name": value_name, "nameLocation": "middle", "nameGap": 28, "scale": True},
        "yAxis": {
            "type": "category",
            "axisLabel": {"width": category_width, "overflow": "truncate", "interval": 0},
            "axisTick": {"show": False},
        },
        "series": [{
            "type": "bar",
            "name": value_name,
            "encode": {"x": value_column, "y": category_column},
            "barMaxWidth": 22,
            "itemStyle": {"borderRadius": [0, 5, 5, 0]},
        }],
    }


def histogram_options(data: pd.DataFrame, value_column: str, count_column: str) -> dict[str, object]:
    """Create a histogram with readable bin labels and hover values."""
    frame = data[[value_column, count_column]].copy()
    frame[value_column] = frame[value_column].map(lambda value: f"{value:.1f}")
    return {
        "animationDuration": 350,
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 20, "right": 12, "top": 20, "bottom": 38, "containLabel": True},
        "dataset": {"source": frame},
        "xAxis": {
            "type": "category",
            "name": value_column,
            "nameLocation": "middle",
            "nameGap": 28,
            "axisLabel": {"hideOverlap": True},
            "axisTick": {"show": False},
        },
        "yAxis": {"type": "value", "name": count_column, "minInterval": 1, "scale": True},
        "series": [{
            "type": "bar",
            "name": count_column,
            "encode": {"x": value_column, "y": count_column},
            "barMaxWidth": 14,
            "itemStyle": {"borderRadius": [3, 3, 0, 0]},
        }],
    }


def recommender_metrics_options(data: pd.DataFrame) -> dict[str, object]:
    """Compare five recommendation methods on the same held-out purchase window."""
    metric_columns = {
        "precision_at_5": "Precision@5",
        "recall_at_5": "Recall@5",
        "f1_at_5": "F1@5",
    }
    source = data[["model", *metric_columns]].rename(
        columns={"model": "Recommendation model", **metric_columns}
    )
    # The held-out scores are small, so use the metric range to keep differences
    # readable instead of flattening every bar against a 100% axis.
    metric_max = float(source[list(metric_columns.values())].max().max())
    axis_max = min(1.0, max(0.05, metric_max * 1.2))
    return {
        "animationDuration": 450,
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "percent"},
        "legend": {"top": 0},
        "grid": {"left": 14, "right": 24, "top": 38, "bottom": 20, "containLabel": True},
        "dataset": {"source": source},
        "xAxis": {
            "type": "value",
            "min": 0,
            "max": axis_max,
            "axisLabel": {"formatter": "percent"},
        },
        "yAxis": {
            "type": "category",
            "inverse": True,
            "axisLabel": {"width": 210, "overflow": "truncate", "interval": 0},
            "axisTick": {"show": False},
        },
        "series": [
            {
                "type": "bar",
                "name": label,
                "encode": {"x": label, "y": "Recommendation model"},
                "barMaxWidth": 14,
            }
            for label in metric_columns.values()
        ],
    }


def segment_scatter_options(data: pd.DataFrame) -> dict[str, object]:
    """Create a semantic-color scatter plot with one series per RFM persona."""
    order = ["High-Value", "Regular", "Occasional", "At-Risk"]
    datasets: list[dict[str, object]] = []
    series: list[dict[str, object]] = []
    for segment in order:
        subset = data.loc[data["Segment"].astype(str).eq(segment), ["Frequency", "Monetary"]]
        if subset.empty:
            continue
        datasets.append({"source": subset})
        series.append({
            "name": segment,
            "type": "scatter",
            "datasetIndex": len(datasets) - 1,
            "encode": {"x": "Frequency", "y": "Monetary"},
            "symbolSize": 8,
            "itemStyle": {"opacity": 0.58},
            "emphasis": {"focus": "series", "itemStyle": {"opacity": 1}},
        })
    return {
        "animationDuration": 400,
        "tooltip": {"trigger": "item"},
        "legend": {"type": "scroll", "bottom": 2},
        "grid": {"left": 24, "right": 18, "top": 18, "bottom": 54, "containLabel": True},
        "dataset": datasets,
        "xAxis": {"type": "log", "logBase": 10, "name": "Invoice frequency (log scale)", "nameLocation": "middle", "nameGap": 32},
        "yAxis": {"type": "log", "logBase": 10, "name": "Customer spend (£, log scale)"},
        "series": series,
    }


def similarity_heatmap_options(data: pd.DataFrame, product_names: list[str]) -> dict[str, object]:
    """Create an interactive item-item similarity matrix from long-form values."""
    labels = [f"{index + 1:02d}" for index in range(len(product_names))]
    return {
        "animationDuration": 350,
        "tooltip": {"trigger": "item", "position": "top"},
        "grid": {"left": 48, "right": 16, "top": 18, "bottom": 70, "containLabel": True},
        "dataset": {"source": data[["ProductIndex", "RelatedIndex", "Product", "Related product", "Similarity"]]},
        "xAxis": {
            "type": "category",
            "data": labels,
            "axisLabel": {"interval": 0, "hideOverlap": True, "fontSize": 10},
            "splitArea": {"show": True},
        },
        "yAxis": {
            "type": "category",
            "data": labels,
            "inverse": True,
            "axisLabel": {"width": 32, "fontSize": 10},
            "splitArea": {"show": True},
        },
        "visualMap": {
            "min": 0,
            "max": 1,
            "dimension": "Similarity",
            "calculable": False,
            "orient": "horizontal",
            "left": "center",
            "bottom": 8,
        },
        "series": [{
            "name": "Cosine similarity",
            "type": "heatmap",
            "encode": {
                "x": "ProductIndex",
                "y": "RelatedIndex",
                "value": "Similarity",
                "tooltip": ["Product", "Related product", "Similarity"],
            },
            "emphasis": {"itemStyle": {"shadowBlur": 8, "shadowColor": "rgba(0, 0, 0, 0.25)"}},
        }],
    }
