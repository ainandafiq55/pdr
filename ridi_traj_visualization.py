import matplotlib.pyplot as plt
import streamlit as st

from pathlib import Path
from utils import get_ridi_categories, get_ridi_folder_names, load_ridi_trajectories


st.title("RIDI Ground-Truth Trajectory Visualization")
st.write(
    "This page visualizes ground-truth trajectories from the RIDI dataset."
)

dataset_path = st.text_input(
    "RIDI dataset folder path",
    r"D:\Media\doctor related\ridi_data_publish_v2\data_publish_v2",
)

dataset_folder = Path(dataset_path).expanduser()

if not dataset_folder.is_dir():
    st.warning("Dataset folder not found. Check the folder path.")
else:
    folder_names = get_ridi_folder_names(dataset_folder)
    categories = get_ridi_categories(dataset_folder)

    if not folder_names:
        st.warning("No recording folders were found in the selected dataset folder.")
    else:
        filter_mode = st.radio(
            "Visualize by",
            ["Category", "Folder name"],
            horizontal=True,
        )

        if filter_mode == "Category":
            if not categories:
                st.warning("No categories were found in the recording folder names.")
                trajectories, errors = [], []
            else:
                selected_category = st.selectbox(
                    "Filter by category",
                    ["All", *categories],
                )
                trajectories, errors = load_ridi_trajectories(
                    dataset_folder,
                    category_filter=selected_category,
                )
        else:
            selected_folder = st.selectbox(
                "Select folder",
                folder_names,
            )
            trajectories, errors = load_ridi_trajectories(
                dataset_folder,
                folder_filter=selected_folder,
            )

        if errors:
            with st.expander(f"Skipped recordings ({len(errors)})"):
                for error in errors:
                    st.write(error)

        if not trajectories:
            st.warning("No valid ground-truth trajectories were found for this selection.")
        else:
            fig, ax = plt.subplots(figsize=(12, 8))

            for index, trajectory in enumerate(trajectories):
                positions = trajectory["positions"]
                ax.plot(
                    positions[:, 0],
                    positions[:, 1],
                    linewidth=1.5,
                    label=trajectory["folder_name"],
                )
                ax.scatter(
                    positions[0, 0],
                    positions[0, 1],
                    marker="o",
                    color="green",
                    s=28,
                    label="Starting point" if index == 0 else None,
                )
                ax.scatter(
                    positions[-1, 0],
                    positions[-1, 1],
                    marker="x",
                    color="red",
                    s=32,
                    label="Finish point" if index == 0 else None,
                )

            ax.set_title(
                f"Ground-Truth Trajectories ({len(trajectories)} recordings)"
            )
            ax.set_xlabel("X relative to the starting point (m)")
            ax.set_ylabel("Y relative to the starting point (m)")
            ax.grid(True, alpha=0.35)
            ax.set_aspect("equal", adjustable="datalim")
            ax.legend(title="Recordings", bbox_to_anchor=(1.02, 1), loc="upper left")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            distance_table = [
                {
                    "Folder name": trajectory["folder_name"],
                    "Total distance (m)": trajectory["total_distance_m"],
                }
                for trajectory in trajectories
            ]
            st.dataframe(
                distance_table,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Total distance (m)": st.column_config.NumberColumn(
                        "Total distance (m)",
                        format="%.2f",
                    )
                },
            )
