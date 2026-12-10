import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from matplotlib.lines import Line2D
from pathlib import Path
from utils import load_ridi_step_length_comparison_errors


st.title("RIDI straight walk analysis")
st.write(
    "This page is to analyze the results of step length estimation by using filtered straight path from RIDI dataset. Please prepare the csv files with [person_placement_num_addition-info_step-estimation-method-name.csv] format name  to be analyzed."
)

results_folder_path = st.text_input(
    "Step-length comparison results folder path",
    r"D:\Code\Python\doctor code scratch\pdr\RIDI_step-length_comparison_results",
)

results_data, load_errors = load_ridi_step_length_comparison_errors(
    Path(results_folder_path).expanduser()
)

if load_errors:
    with st.expander(f"File notices ({len(load_errors)})"):
        for error in load_errors:
            st.write(error)

if results_data.empty:
    st.warning("No valid per-step absolute error data was found in the selected folder.")
else:
    methods = sorted(results_data["Method"].unique(), key=str.lower)
    colors = plt.get_cmap("tab10")
    method_colors = [colors(index % 10) for index in range(len(methods))]
    box_data = [
        results_data.loc[
            results_data["Method"] == method,
            "Absolute error (m)",
        ].to_numpy(dtype=float)
        for method in methods
    ]

    plot_placeholder = st.empty()
    show_outlier = st.checkbox("Show outlier", value=True)

    fig, ax = plt.subplots(figsize=(12, 6))
    boxplot = ax.boxplot(
        box_data,
        positions=range(1, len(methods) + 1),
        widths=0.55,
        patch_artist=True,
        manage_ticks=False,
        showfliers=show_outlier,
    )
    for box, color in zip(boxplot["boxes"], method_colors):
        box.set_facecolor(color)
        box.set_alpha(0.65)
    for whisker in boxplot["whiskers"]:
        whisker.set_color("dimgray")
    for cap in boxplot["caps"]:
        cap.set_color("dimgray")
    for median in boxplot["medians"]:
        median.set_color("black")
        median.set_linewidth(1.5)

    mean_legend_handles = []
    for method_index, (method, values, color) in enumerate(
        zip(methods, box_data, method_colors),
        start=1,
    ):
        values_for_mean = values[np.isfinite(values)]
        if not show_outlier and len(values_for_mean) > 0:
            first_quartile, third_quartile = np.percentile(values_for_mean, [25, 75])
            interquartile_range = third_quartile - first_quartile
            lower_bound = first_quartile - 1.5 * interquartile_range
            upper_bound = third_quartile + 1.5 * interquartile_range
            values_for_mean = values_for_mean[
                (values_for_mean >= lower_bound)
                & (values_for_mean <= upper_bound)
            ]

        if len(values_for_mean) == 0:
            continue

        mean_error = float(np.mean(values_for_mean))
        ax.scatter(
            method_index,
            mean_error,
            marker="D",
            s=42,
            color=color,
            edgecolors="black",
            linewidths=0.7,
            zorder=4,
        )
        legend_label = f"{method}: {mean_error:.4f} m"
        if not show_outlier:
            legend_label += " (outlier excluded)"
        mean_legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="D",
                linestyle="None",
                markerfacecolor=color,
                markeredgecolor="black",
                label=legend_label,
            )
        )

    ax.set_xticks(
        range(1, len(methods) + 1),
        methods,
    )
    ax.set_xlim(0.5, len(methods) + 0.5)
    ax.set_ylabel("Absolute error (m)")
    ax.set_xlabel("Estimation method")
    ax.set_title("Step-length estimation absolute error by method")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(
        handles=mean_legend_handles,
        title="Mean absolute error",
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
    )
    fig.tight_layout(rect=(0, 0, 0.76, 1))
    plot_placeholder.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.caption(
        f"Compared {results_data['Source file'].nunique()} CSV files across "
        f"{len(methods)} methods and {len(results_data)} per-step errors."
    )
