import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from pathlib import Path
from utils import (
    get_ridi_folder_names,
    get_ridi_step_time_range,
    load_ridi_imu_recording,
    smooth_ridi_imu_stream,
)


st.title("RIDI IMU Data Visualization")
st.write("This page visualizes IMU data from the RIDI dataset.")

dataset_path = st.text_input(
    "RIDI dataset folder path",
    r"D:\Media\doctor related\ridi_data_publish_v2\data_publish_v2",
)
dataset_folder = Path(dataset_path).expanduser()

if not dataset_folder.is_dir():
    st.warning("Dataset folder not found. Check the folder path.")
else:
    folder_names = get_ridi_folder_names(dataset_folder)
    if not folder_names:
        st.warning("No recording folders were found in the selected dataset folder.")
    else:
        selected_folder = st.selectbox("Select RIDI recording folder", folder_names)
        recording_folder = dataset_folder / selected_folder
        streams, steps, load_errors = load_ridi_imu_recording(recording_folder)

        filter_steps = st.radio("Filter data by step", ["No", "Yes"], horizontal=True)
        selected_step_range = None
        if filter_steps == "Yes":
            step_numbers = steps["step"].astype(int).tolist()
            if not step_numbers:
                st.warning("No detected steps are available in step.txt.")
            else:
                start_column, end_column = st.columns(2)
                with start_column:
                    starting_step = st.selectbox(
                        "Starting step",
                        step_numbers,
                        format_func=lambda step: f"Step {step}",
                    )
                with end_column:
                    valid_end_steps = [step for step in step_numbers if step >= starting_step]
                    ending_step = st.selectbox(
                        "Ending step",
                        valid_end_steps,
                        index=len(valid_end_steps) - 1,
                        format_func=lambda step: f"Step {step}",
                    )
                selected_step_range = (starting_step, ending_step)

        show_detected_steps = st.radio(
            "Show detected step",
            ["No", "Yes"],
            horizontal=True,
        )
        show_detected_step_index = "No"
        if show_detected_steps == "Yes":
            show_detected_step_index = st.radio(
                "Show detected step index",
                ["No", "Yes"],
                horizontal=True,
            )

        smoothing_mode = st.radio(
            "Smooth signal",
            ["No", "Yes"],
            horizontal=True,
        )
        window_size = 5
        if smoothing_mode == "Yes":
            window_size = st.number_input(
                "Smoothing window size",
                min_value=1,
                value=5,
                step=1,
            )

        for error in load_errors:
            st.warning(error)

        if selected_step_range is None or not steps.empty:
            for stream_name in ("Acceleration", "Angular velocity"):
                st.subheader(
                    "Acceleration" if stream_name == "Acceleration" else "Angular velocity"
                )
                axis_columns = st.columns(3)
                selected_axes = []
                for axis_column, axis_name in zip(axis_columns, ("X", "Y", "Z")):
                    with axis_column:
                        if st.checkbox(
                            f"Show {axis_name} axis",
                            value=True,
                            key=f"{stream_name}_{axis_name}_axis",
                        ):
                            selected_axes.append(axis_name)

                if not selected_axes:
                    st.info("Select at least one axis to display this plot.")
                    continue

                data = streams.get(stream_name)
                if data is None:
                    continue
                if smoothing_mode == "Yes":
                    data = smooth_ridi_imu_stream(data, int(window_size))

                time_min, time_max = None, None
                if selected_step_range is not None:
                    time_min, time_max = get_ridi_step_time_range(
                        steps,
                        selected_step_range[0],
                        selected_step_range[1],
                        data["timestamp"].tolist(),
                    )
                visible_data = data
                if time_min is not None:
                    visible_data = data[
                        (data["timestamp"] >= time_min)
                        & (data["timestamp"] <= time_max)
                    ]
                if visible_data.empty:
                    st.info(f"No {stream_name.lower()} samples fall within the selected step range.")
                    continue

                fig, ax = plt.subplots(figsize=(12, 5))
                axis_colors = {"X": "tab:blue", "Y": "tab:orange", "Z": "tab:green"}
                step_label_added = False
                for axis_name in selected_axes:
                    color = axis_colors[axis_name]
                    ax.plot(
                        visible_data["time"],
                        visible_data[axis_name],
                        color=color,
                        linewidth=0.9,
                        label=axis_name,
                    )

                    if show_detected_steps == "Yes" and not steps.empty:
                        visible_steps = steps
                        if time_min is not None:
                            visible_steps = steps[
                                (steps["timestamp"] >= time_min)
                                & (steps["timestamp"] <= time_max)
                            ]
                        sample_times = visible_data["timestamp"].to_numpy()
                        step_times = visible_steps["timestamp"].to_numpy()
                        if len(step_times):
                            sample_indices = np.abs(
                                sample_times[:, None] - step_times[None, :]
                            ).argmin(axis=0)
                            marker_times = visible_data["time"].to_numpy()[sample_indices]
                            marker_values = visible_data[axis_name].to_numpy()[sample_indices]
                            ax.scatter(
                                marker_times,
                                marker_values,
                                color=color,
                                marker="o",
                                s=22,
                                edgecolors="black",
                                linewidths=0.35,
                                label="Detected step" if not step_label_added else None,
                                zorder=3,
                            )
                            if (
                                show_detected_step_index == "Yes"
                                and axis_name == selected_axes[0]
                            ):
                                step_numbers = visible_steps["step"].to_numpy()
                                for marker_time, marker_value, step_number in zip(
                                    marker_times,
                                    marker_values,
                                    step_numbers,
                                ):
                                    ax.annotate(
                                        f"step-{int(step_number)}",
                                        xy=(marker_time, marker_value),
                                        xytext=(3, 7),
                                        textcoords="offset points",
                                        fontsize=8,
                                        color="black",
                                    )
                            step_label_added = True

                ax.set_title(f"{stream_name} — {selected_folder}")
                ax.set_xlabel("Time from sensor start (seconds)")
                ax.set_ylabel("Angular velocity (rad/s)" if stream_name == "Angular velocity" else "Acceleration (m/s²)")
                ax.grid(True, alpha=0.3)
                ax.legend(title="Axis / event", loc="upper left", bbox_to_anchor=(1.01, 1))
                fig.tight_layout(rect=(0, 0, 0.84, 1))
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
