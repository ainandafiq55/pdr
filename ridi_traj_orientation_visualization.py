import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from matplotlib.lines import Line2D
from pathlib import Path
from tempfile import NamedTemporaryFile
from utils import get_ridi_folder_names, load_ridi_pose_with_orientation


st.title("RIDI Trajectory with Orientation Visualization")
st.write(
    "Create a ground-truth trajectory video with the phone heading aligned from RIDI pose and orientation data. Only body data available due to the phone's orientation variety."
)

dataset_path = st.text_input(
    "RIDI dataset folder path",
    r"D:\Media\doctor related\ridi_data_publish_v2\data_publish_v2",
)
dataset_folder = Path(dataset_path).expanduser()


def create_trajectory_video(data, folder_name):
    """Render an animated XY trajectory and the aligned phone heading to MP4."""
    max_video_frames = 600
    frame_indices = np.linspace(
        0,
        len(data) - 1,
        min(len(data), max_video_frames),
        dtype=int,
    )
    positions = data[["x", "y"]].to_numpy(dtype=np.float64)
    forward_directions = data[["forward_x", "forward_y"]].to_numpy(dtype=np.float64)
    times = data["time"].to_numpy(dtype=np.float64)

    temporary_file = NamedTemporaryFile(suffix=".mp4", delete=False)
    temporary_path = Path(temporary_file.name)
    temporary_file.close()

    fig, ax = plt.subplots(figsize=(10, 7), dpi=100)
    ax.set_title(f"{folder_name} ground truth trajectory with orientation")
    ax.set_xlabel("X relative to the starting point (m)")
    ax.set_ylabel("Y relative to the starting point (m)")
    ax.grid(True, alpha=0.35)
    ax.set_aspect("equal", adjustable="box")

    x_span = float(np.ptp(positions[:, 0]))
    y_span = float(np.ptp(positions[:, 1]))
    margin = max(x_span, y_span, 1.0) * 0.08
    ax.set_xlim(float(positions[:, 0].min() - margin), float(positions[:, 0].max() + margin))
    ax.set_ylim(float(positions[:, 1].min() - margin), float(positions[:, 1].max() + margin))

    trajectory_line, = ax.plot([], [], color="tab:blue", linewidth=1.8, label=folder_name)
    ax.scatter(
        positions[0, 0],
        positions[0, 1],
        marker="o",
        color="green",
        s=38,
        label="Starting point",
        zorder=4,
    )
    ax.scatter(
        positions[-1, 0],
        positions[-1, 1],
        marker="x",
        color="red",
        s=42,
        label="Finish point",
        zorder=4,
    )
    time_label = ax.text(
        0.02,
        0.97,
        "",
        transform=ax.transAxes,
        va="top",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85},
    )
    legend_handles = [
        Line2D([0], [0], color="tab:blue", linewidth=1.8, label=folder_name),
        Line2D([0], [0], marker="o", color="green", linestyle="None", label="Starting point"),
        Line2D([0], [0], marker="x", color="red", linestyle="None", label="Finish point"),
        Line2D([0], [0], color="purple", linewidth=2, linestyle="--", label="Phone orientation (-Z)"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout(rect=(0, 0, 0.82, 1))

    heading_arrow = None
    arrow_length = max(x_span, y_span, 1.0) * 0.055

    try:
        with imageio.get_writer(
            str(temporary_path),
            format="FFMPEG",
            mode="I",
            fps=15,
            codec="libx264",
            pixelformat="yuv420p",
        ) as video_writer:
            for frame_index in frame_indices:
                current_position = positions[frame_index]
                trajectory_line.set_data(
                    positions[: frame_index + 1, 0],
                    positions[: frame_index + 1, 1],
                )
                time_label.set_text(f"Time: {times[frame_index]:.2f} s")

                if heading_arrow is not None:
                    heading_arrow.remove()
                    heading_arrow = None

                direction = forward_directions[frame_index]
                if np.isfinite(direction).all():
                    heading_arrow = ax.annotate(
                        "",
                        xy=(
                            current_position[0] + direction[0] * arrow_length,
                            current_position[1] + direction[1] * arrow_length,
                        ),
                        xytext=(current_position[0], current_position[1]),
                        arrowprops={
                            "arrowstyle": "->",
                            "color": "purple",
                            "linewidth": 2,
                            "mutation_scale": 14,
                        },
                        zorder=5,
                    )

                fig.canvas.draw()
                rgb_frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
                video_writer.append_data(rgb_frame)

            if len(frame_indices) == 1:
                video_writer.append_data(rgb_frame)

        return temporary_path.read_bytes()
    finally:
        plt.close(fig)
        temporary_path.unlink(missing_ok=True)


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
        selected_recording = dataset_folder / selected_folder
        selection_key = f"{dataset_folder.resolve()}::{selected_folder}"

        if st.session_state.get("trajectory_orientation_video_selection") != selection_key:
            st.session_state.pop("trajectory_orientation_video_bytes", None)
            st.session_state.pop("trajectory_orientation_video_selection", None)

        if st.button("Process trajectory with orientation video", type="primary"):
            st.session_state.pop("trajectory_orientation_video_bytes", None)
            st.session_state.pop("trajectory_orientation_video_selection", None)
            trajectory_data, load_error = load_ridi_pose_with_orientation(selected_recording)
            if load_error:
                st.error(load_error)
            else:
                try:
                    with st.spinner("Processing trajectory with orientation video..."):
                        video_bytes = create_trajectory_video(
                            trajectory_data,
                            selected_folder,
                        )
                    st.session_state["trajectory_orientation_video_bytes"] = video_bytes
                    st.session_state["trajectory_orientation_video_selection"] = selection_key
                except Exception as error:
                    st.error(f"Could not process the trajectory video: {error}")

        if st.session_state.get("trajectory_orientation_video_selection") == selection_key:
            st.success("Trajectory with orientation video is ready to download.")
            st.download_button(
                "Download trajectory with orientation video",
                data=st.session_state["trajectory_orientation_video_bytes"],
                file_name=f"{selected_folder}.mp4",
                mime="video/mp4",
                key=f"download_trajectory_orientation_{selected_folder}",
            )
