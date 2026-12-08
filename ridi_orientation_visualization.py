import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from matplotlib.lines import Line2D
from pathlib import Path
from tempfile import NamedTemporaryFile
from utils import get_ridi_folder_names, load_ridi_orientation


st.title("RIDI Phone Orientation Visualization")
st.write(
    "View the initial phone orientation and process an MP4 animation from RIDI quaternion data."
)

dataset_path = st.text_input(
    "RIDI dataset folder path",
    r"D:\Media\doctor related\ridi_data_publish_v2\data_publish_v2",
)
dataset_folder = Path(dataset_path).expanduser()


def rotate_vector_by_quaternion(vector, quaternion):
    """Rotate a vector using an xyzw quaternion."""
    quaternion_vector = quaternion[:3]
    scalar = quaternion[3]
    first_cross = np.cross(quaternion_vector, vector)
    return vector + 2 * (
        scalar * first_cross + np.cross(quaternion_vector, first_cross)
    )


def create_orientation_figure(quaternion, relative_time, folder_name):
    """Create a 3D world reference and phone orientation plot for one frame."""
    axis_colors = {"X": "red", "Y": "limegreen", "Z": "royalblue"}
    basis_vectors = np.eye(3, dtype=np.float64)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title(f"Phone orientation — {folder_name}")
    ax.set_xlabel("World X")
    ax.set_ylabel("World Y")
    ax.set_zlabel("World Z")
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_zlim(-1.2, 1.2)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=-55)
    ax.grid(True, alpha=0.35)

    phone_arrows = []
    for axis_index, (axis_name, color) in enumerate(axis_colors.items()):
        reference_vector = basis_vectors[axis_index]
        ax.quiver(
            0,
            0,
            0,
            *reference_vector,
            color=color,
            linewidth=1.6,
            arrow_length_ratio=0.14,
        )
        phone_vector = rotate_vector_by_quaternion(reference_vector, quaternion)
        phone_arrows.append(
            ax.quiver(
                0,
                0,
                0,
                *phone_vector,
                color=color,
                linewidth=3,
                arrow_length_ratio=0.18,
                linestyle="--",
            )
        )

    time_label = ax.text2D(
        0.04,
        0.95,
        f"Time from first orientation sample: {relative_time:.3f} s",
        transform=ax.transAxes,
        fontsize=12,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.85},
    )

    legend_handles = [
        Line2D([0], [0], color=color, linewidth=1.6, label=f"World reference {axis_name}")
        for axis_name, color in axis_colors.items()
    ]
    legend_handles.extend(
        Line2D(
            [0],
            [0],
            color=color,
            linewidth=3,
            linestyle="--",
            label=f"Phone orientation {axis_name}'",
        )
        for axis_name, color in axis_colors.items()
    )
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout(rect=(0, 0, 0.82, 1))
    return fig, ax, time_label, phone_arrows


def create_orientation_video(frame_data, folder_name):
    """Render sampled xyzw quaternion frames to an MP4 file and return its bytes."""
    max_video_frames = 240
    frame_indices = np.linspace(
        0,
        len(frame_data) - 1,
        min(len(frame_data), max_video_frames),
        dtype=int,
    )
    video_frames = frame_data.iloc[frame_indices][
        ["x", "y", "z", "w", "time"]
    ].to_numpy(dtype=np.float64)
    fps = 15

    temporary_file = NamedTemporaryFile(suffix=".mp4", delete=False)
    temporary_path = Path(temporary_file.name)
    temporary_file.close()

    fig, ax, time_label, phone_arrows = create_orientation_figure(
        video_frames[0, :4], video_frames[0, 4], folder_name
    )
    axis_colors = {"X": "red", "Y": "limegreen", "Z": "royalblue"}
    basis_vectors = np.eye(3, dtype=np.float64)

    try:
        with imageio.get_writer(
            str(temporary_path),
            format="FFMPEG",
            mode="I",
            fps=fps,
            codec="libx264",
            pixelformat="yuv420p",
        ) as video_writer:
            for frame_index, frame in enumerate(video_frames):
                quaternion = frame[:4]
                for arrow in phone_arrows:
                    arrow.remove()
                phone_arrows.clear()

                for axis_index, (axis_name, color) in enumerate(axis_colors.items()):
                    phone_vector = rotate_vector_by_quaternion(
                        basis_vectors[axis_index], quaternion
                    )
                    phone_arrows.append(
                        ax.quiver(
                            0,
                            0,
                            0,
                            *phone_vector,
                            color=color,
                            linewidth=3,
                            arrow_length_ratio=0.18,
                            linestyle="--",
                        )
                    )

                time_label.set_text(
                    f"Time from first orientation sample: {frame[4]:.3f} s"
                )
                fig.canvas.draw()
                rgb_frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
                video_writer.append_data(rgb_frame)

            if len(video_frames) == 1:
                video_writer.append_data(rgb_frame)

        return temporary_path.read_bytes()
    finally:
        plt.close(fig)
        temporary_path.unlink(missing_ok=True)


if not dataset_folder.is_dir():
    st.warning("Dataset folder not found. Check the folder path.")
else:
    folder_names = get_ridi_folder_names(dataset_folder)
    if not folder_names:
        st.warning("No recording folders were found in the selected dataset folder.")
    else:
        selected_folder = st.selectbox("Select RIDI recording folder", folder_names)
        selected_recording = dataset_folder / selected_folder
        orientation_data, load_error = load_ridi_orientation(selected_recording)

        if load_error:
            st.warning(load_error)
        else:
            initial_sample = orientation_data.iloc[0]
            initial_quaternion = initial_sample[["x", "y", "z", "w"]].to_numpy(
                dtype=np.float64
            )
            initial_figure, _, _, _ = create_orientation_figure(
                initial_quaternion,
                initial_sample["time"],
                selected_folder,
            )
            st.pyplot(initial_figure, use_container_width=True)
            plt.close(initial_figure)

            selection_key = f"{dataset_folder.resolve()}::{selected_folder}"
            if st.session_state.get("orientation_video_selection") != selection_key:
                st.session_state.pop("orientation_video_bytes", None)
                st.session_state.pop("orientation_video_selection", None)

            if st.button("Process orientation video", type="primary"):
                st.session_state.pop("orientation_video_bytes", None)
                st.session_state.pop("orientation_video_selection", None)
                try:
                    with st.spinner("Processing orientation video..."):
                        video_bytes = create_orientation_video(
                            orientation_data,
                            selected_folder,
                        )
                    st.session_state["orientation_video_bytes"] = video_bytes
                    st.session_state["orientation_video_selection"] = selection_key
                except Exception as error:
                    st.error(f"Could not process the orientation video: {error}")

            if st.session_state.get("orientation_video_selection") == selection_key:
                st.success("orientation video is ready to download")
                st.download_button(
                    "Download orientation video",
                    data=st.session_state["orientation_video_bytes"],
                    file_name=f"{selected_folder}.mp4",
                    mime="video/mp4",
                    key=f"download_orientation_video_{selected_folder}",
                )
