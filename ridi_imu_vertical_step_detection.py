import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from pathlib import Path
from utils import (
    detect_ridi_steps_and_ranges,
    estimate_ridi_step_length,
    get_ridi_folder_names,
    get_ridi_ground_truth_step_distance,
    get_ridi_step_analysis_range,
    load_ridi_step_length_recording,
)

try:
    from utils import get_ridi_time_analysis_range
except ImportError:
    def get_ridi_time_analysis_range(pose, starting_time, ending_time):
        """Map relative pose times to nearest pose samples when utils is stale."""
        pose_timestamps = pose["timestamp"].to_numpy(dtype=np.float64)
        if len(pose_timestamps) == 0:
            raise ValueError("pose.txt must contain valid samples.")
        if starting_time < 0 or ending_time < starting_time:
            raise ValueError("The time range must start at or after zero and end after its start.")

        first_timestamp = pose_timestamps[0]
        requested_timestamps = np.clip(
            [
                first_timestamp + float(starting_time) * 1_000_000_000.0,
                first_timestamp + float(ending_time) * 1_000_000_000.0,
            ],
            pose_timestamps[0],
            pose_timestamps[-1],
        )

        def nearest_pose_index(timestamp):
            insertion_index = int(np.searchsorted(pose_timestamps, timestamp, side="left"))
            candidates = [
                min(max(insertion_index - 1, 0), len(pose_timestamps) - 1),
                min(max(insertion_index, 0), len(pose_timestamps) - 1),
            ]
            return min(candidates, key=lambda index: abs(pose_timestamps[index] - timestamp))

        start_pose_index, end_pose_index = [
            nearest_pose_index(timestamp) for timestamp in requested_timestamps
        ]
        return {
            "start_pose_index": start_pose_index,
            "end_pose_index": end_pose_index,
            "start_timestamp": float(pose_timestamps[start_pose_index]),
            "end_timestamp": float(pose_timestamps[end_pose_index]),
        }


st.title("RIDI IMU Vertical Step Detection")
st.write(
    "Detect steps from the positive Y axis of RIDI linear acceleration and estimate step lengths."
)

dataset_path = st.text_input(
    "RIDI dataset folder path",
    r"D:\Media\doctor related\ridi_data_publish_v2\data_publish_v2",
)
dataset_folder = Path(dataset_path).expanduser()

if not dataset_folder.is_dir():
    st.warning("Dataset folder not found. Check the folder path.")
else:
    body_folders = [
        folder_name
        for folder_name in get_ridi_folder_names(dataset_folder)
        if "body" in folder_name.lower()
    ]
    if not body_folders:
        st.warning("No RIDI recording folders containing 'body' were found.")
    else:
        selected_folder = st.selectbox("Select RIDI recording folder", body_folders)
        recording_folder = dataset_folder / selected_folder
        pose, steps, imu, load_error = load_ridi_step_length_recording(recording_folder)

        if load_error:
            st.error(load_error)
        else:
            st.subheader("Step filter")
            step_numbers = steps["step"].astype(int).tolist()
            if step_numbers:
                filter_mode = st.radio(
                    "Filter by",
                    ["By step", "By time"],
                    horizontal=True,
                    key=f"ridi_step_filter_mode_{selected_folder}",
                )
            else:
                st.info("step.txt is unavailable; filtering by time is enabled.")
                filter_mode = st.radio(
                    "Filter by",
                    ["By time"],
                    horizontal=True,
                    key=f"ridi_step_filter_mode_{selected_folder}",
                )
            recording_widget_key = f"{dataset_folder.resolve()}_{selected_folder}"

            try:
                if filter_mode == "By step":
                    start_column, end_column = st.columns(2)
                    with start_column:
                        starting_step = st.selectbox(
                            "Starting step",
                            step_numbers,
                            index=0,
                            format_func=lambda step: f"Step {step}",
                        )
                    valid_end_steps = [
                        step for step in step_numbers if step >= starting_step
                    ]
                    with end_column:
                        ending_step = st.selectbox(
                            "Ending step",
                            valid_end_steps,
                            index=len(valid_end_steps) - 1,
                            format_func=lambda step: f"Step {step}",
                        )
                    analysis_range = get_ridi_step_analysis_range(
                        steps, pose, starting_step, ending_step
                    )
                else:
                    maximum_time = float(pose["time"].iloc[-1])
                    start_column, end_column = st.columns(2)
                    with start_column:
                        starting_time = st.number_input(
                            "Starting time (s)",
                            min_value=0.0,
                            max_value=maximum_time,
                            value=0.0,
                            step=0.1,
                            format="%.2f",
                            key=f"ridi_start_time_{recording_widget_key}",
                        )
                    with end_column:
                        ending_time = st.number_input(
                            "Ending time (s)",
                            min_value=float(starting_time),
                            max_value=maximum_time,
                            value=maximum_time,
                            step=0.1,
                            format="%.2f",
                            key=f"ridi_end_time_{recording_widget_key}_{starting_time:.2f}",
                        )
                    analysis_range = get_ridi_time_analysis_range(
                        pose, starting_time, ending_time
                    )
            except ValueError as error:
                st.error(str(error))
                analysis_range = None
            else:
                if analysis_range is not None:
                    st.subheader("GT trajectory")
                    pose_positions = pose[["x", "y"]].to_numpy()
                    pose_positions = pose_positions - pose_positions[0]
                    start_index = analysis_range["start_pose_index"]
                    end_index = analysis_range["end_pose_index"]
                    fig, ax = plt.subplots(figsize=(10, 7))
                    ax.plot(
                        pose_positions[:, 0],
                        pose_positions[:, 1],
                        color="deepskyblue",
                        linewidth=1.8,
                        label="Ground-truth trajectory",
                    )
                    ax.plot(
                        pose_positions[start_index : end_index + 1, 0],
                        pose_positions[start_index : end_index + 1, 1],
                        color="orangered",
                        linewidth=2.8,
                        label="Trajectory analysis range",
                    )
                    ax.scatter(
                        pose_positions[0, 0],
                        pose_positions[0, 1],
                        marker="o",
                        color="limegreen",
                        s=42,
                        label="Starting point",
                        zorder=4,
                    )
                    ax.scatter(
                        pose_positions[-1, 0],
                        pose_positions[-1, 1],
                        marker="x",
                        color="orangered",
                        s=48,
                        label="Finish point",
                        zorder=4,
                    )
                    ax.scatter(
                        pose_positions[start_index, 0],
                        pose_positions[start_index, 1],
                        marker="o",
                        color="darkorange",
                        s=48,
                        label="Analysis starting point",
                        zorder=5,
                    )
                    ax.scatter(
                        pose_positions[end_index, 0],
                        pose_positions[end_index, 1],
                        marker="x",
                        color="mediumpurple",
                        s=52,
                        label="Analysis finish point",
                        zorder=5,
                    )
                    ax.set_title(f"{selected_folder} ground truth trajectory")
                    ax.set_xlabel("X relative to the starting point (m)")
                    ax.set_ylabel("Y relative to the starting point (m)")
                    ax.grid(True, alpha=0.3)
                    ax.set_aspect("equal", adjustable="datalim")
                    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
                    fig.tight_layout(rect=(0, 0, 0.78, 1))
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

                    st.subheader("IMU Step Detection Setup")
                    parameter_columns = st.columns(3)
                    with parameter_columns[0]:
                        smoothing_window = st.number_input(
                            "Signal smoothing window size",
                            min_value=1,
                            value=5,
                            step=1,
                        )
                        min_step_interval = st.number_input(
                            "Min step interval (s)",
                            min_value=0.0,
                            value=0.4,
                            step=0.05,
                            format="%.2f",
                        )
                    with parameter_columns[1]:
                        min_peak_threshold = st.number_input(
                            "Min peak threshold (m/s²)",
                            value=0.5,
                            step=0.1,
                            format="%.2f",
                        )
                        min_prominence = st.number_input(
                            "Min prominence (m/s²)",
                            min_value=0.0,
                            value=0.2,
                            step=0.05,
                            format="%.2f",
                        )
                    with parameter_columns[2]:
                        adaptive_threshold = st.checkbox(
                            "Use adaptive peak threshold",
                            value=True,
                        )
                        adaptive_threshold_factor = st.number_input(
                            "Adaptive threshold factor",
                            min_value=0.0,
                            value=0.7,
                            step=0.1,
                            format="%.2f",
                            disabled=not adaptive_threshold,
                        )
                        adaptive_window_samples = st.number_input(
                            "Adaptive threshold window (samples)",
                            min_value=3,
                            value=51,
                            step=2,
                            disabled=not adaptive_threshold,
                        )

                    standstill_columns = st.columns(2)
                    with standstill_columns[0]:
                        standstill_threshold = st.number_input(
                            "Standstill threshold (m/s²)",
                            min_value=0.0,
                            value=0.15,
                            step=0.05,
                            format="%.2f",
                        )
                        minimum_valley_threshold_multiplier = st.number_input(
                            "Minimum valley threshold multiplier",
                            value=-0.4,
                            step=0.05,
                            format="%.2f",
                        )
                    with standstill_columns[1]:
                        standstill_window_seconds = st.number_input(
                            "Standstill window (s)",
                            min_value=0.01,
                            value=0.5,
                            step=0.1,
                            format="%.2f",
                        )

                    detection_parameters = {
                        "smoothing_window": int(smoothing_window),
                        "min_step_interval_seconds": float(min_step_interval),
                        "min_peak_threshold": float(min_peak_threshold),
                        "min_prominence": float(min_prominence),
                        "adaptive_threshold": adaptive_threshold,
                        "adaptive_threshold_factor": float(adaptive_threshold_factor),
                        "adaptive_window_samples": int(adaptive_window_samples),
                        "standstill_threshold": float(standstill_threshold),
                        "standstill_window_seconds": float(standstill_window_seconds),
                        "minimum_valley_threshold_multiplier": float(
                            minimum_valley_threshold_multiplier
                        ),
                    }
                    imu_analysis, detected_steps, detection_error = detect_ridi_steps_and_ranges(
                        imu,
                        analysis_range["start_timestamp"],
                        analysis_range["end_timestamp"],
                        detection_parameters,
                    )

                    if detection_error:
                        st.warning(detection_error)
                    else:
                        step_options = detected_steps["step"].astype(int).tolist()
                        invalid_range_count = int((~detected_steps["range_valid"]).sum())
                        if invalid_range_count:
                            st.info(
                                f"{invalid_range_count} detected step(s) have no valley below the minimum valley threshold, so no step-length range is shown for them."
                            )
                        selected_steps = st.multiselect(
                            "Steps to be processed",
                            options=step_options,
                            default=step_options,
                            format_func=lambda step: f"Step {step}",
                        )

                        fig, ax = plt.subplots(figsize=(12, 5))
                        ax.plot(
                            imu_analysis["time"],
                            imu_analysis["vertical_acceleration_smooth"],
                            color="black",
                            linewidth=1.2,
                            label="Smoothed positive Y acceleration",
                        )
                        if adaptive_threshold:
                            ax.plot(
                                imu_analysis["time"],
                                imu_analysis["peak_threshold"],
                                color="tab:orange",
                                linestyle="--",
                                linewidth=1,
                                label="Adaptive peak threshold",
                            )

                        if not detected_steps.empty:
                            range_label_added = False
                            peak_indices = detected_steps["end_index"].astype(int).to_numpy()
                            ax.scatter(
                                imu_analysis["time"].to_numpy()[peak_indices],
                                imu_analysis["vertical_acceleration_smooth"].to_numpy()[peak_indices],
                                color="red",
                                s=32,
                                label="Detected step",
                                zorder=4,
                            )
                            for step in selected_steps:
                                step_range = detected_steps.loc[
                                    detected_steps["step"] == step
                                ].iloc[0]
                                if not bool(step_range["range_valid"]):
                                    continue
                                range_indices = slice(
                                    int(step_range["start_index"]),
                                    int(step_range["end_index"]) + 1,
                                )
                                ax.plot(
                                    imu_analysis["time"].iloc[range_indices],
                                    imu_analysis["vertical_acceleration_smooth"].iloc[range_indices],
                                    color="red",
                                    linewidth=2.5,
                                    label=(
                                        "Step-length estimation range"
                                        if not range_label_added
                                        else None
                                    ),
                                )
                                range_label_added = True

                        ax.set_title("Step detection and step-length analysis ranges")
                        ax.set_xlabel("Time from first pose sample (seconds)")
                        ax.set_ylabel("Positive Y linear acceleration (m/s²)")
                        ax.grid(True, alpha=0.3)
                        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
                        fig.tight_layout(rect=(0, 0, 0.8, 1))
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)

                        st.subheader("Step length calculation method")
                        method = st.selectbox(
                            "Select step length calculation method",
                            ["Weinberg", "Kim", "Alvarez"],
                        )
                        k1 = None
                        k2 = None
                        if method == "Weinberg":
                            k1 = st.number_input(
                                "K1",
                                min_value=0.0,
                                value=0.464517,
                                step=0.001,
                                format="%.6f",
                            )
                        elif method == "Kim":
                            k1 = st.number_input(
                                "K1",
                                min_value=0.0,
                                value=0.737855,
                                step=0.001,
                                format="%.6f",
                            )
                        else:
                            k1_column, k2_column = st.columns(2)
                            with k1_column:
                                k1 = st.number_input(
                                    "K1",
                                    min_value=0.0,
                                    value=0.047644,
                                    step=0.001,
                                    format="%.6f",
                                )
                            with k2_column:
                                k2 = st.number_input(
                                    "K2",
                                    value=0.443827,
                                    step=0.001,
                                    format="%.6f",
                                )

                        st.subheader("Estimated Step Length")
                        estimated_rows = []
                        selected_step_rows = detected_steps[
                            detected_steps["step"].isin(selected_steps)
                        ]
                        for _, step_range in selected_step_rows.iterrows():
                            estimated_length = estimate_ridi_step_length(
                                step_range,
                                imu_analysis,
                                method,
                                float(k1),
                                None if k2 is None else float(k2),
                            )
                            ground_truth_start_override = None
                            if int(step_range["step"]) == 1:
                                ground_truth_start_override = analysis_range["start_timestamp"]
                            elif steps.empty:
                                previous_detected_steps = detected_steps[
                                    detected_steps["step"] < step_range["step"]
                                ]
                                if not previous_detected_steps.empty:
                                    previous_peak_index = int(
                                        previous_detected_steps.iloc[-1]["end_index"]
                                    )
                                    ground_truth_start_override = float(
                                        imu_analysis["timestamp"].iloc[previous_peak_index]
                                    )
                            ground_truth_distance = get_ridi_ground_truth_step_distance(
                                pose,
                                steps,
                                step_range["end_timestamp"],
                                start_timestamp_override=ground_truth_start_override,
                            )
                            absolute_error = (
                                abs(estimated_length - ground_truth_distance)
                                if pd.notna(estimated_length)
                                and pd.notna(ground_truth_distance)
                                else float("nan")
                            )
                            estimated_rows.append(
                                {
                                    "Detected step": f"Step {int(step_range['step'])}",
                                    "Starting time (s)": step_range["start_time"],
                                    "Finish time (s)": step_range["end_time"],
                                    "Estimated step length (m)": estimated_length,
                                    "Ground truth traveled distance (m)": ground_truth_distance,
                                    "Absolute Error (m)": absolute_error,
                                }
                            )

                        if estimated_rows:
                            st.dataframe(
                                pd.DataFrame(estimated_rows).round(4),
                                use_container_width=True,
                                hide_index=True,
                            )
                            accumulated_error = sum(
                                row["Absolute Error (m)"]
                                for row in estimated_rows
                                if pd.notna(row["Absolute Error (m)"])
                            )
                            st.write(f"Accumulated error: {accumulated_error:.4f} m")
                        else:
                            st.info("No detected steps are selected for step-length estimation.")
