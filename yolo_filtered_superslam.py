import streamlit as st
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path
from feature_models.superpoint import create
from utils import process_superpoint_trajectory
            
# variables
matching = create()
scale = 0.5
W = int(2160*scale)
H = int(3840*scale)
K = np.array([
        [2671.63477,    0.0,        1031.23813],
        [0.0,           2684.31749, 1873.57076],
        [0.0,           0.0,        1.0]
    ])
K[:2, :] *= scale
K[2, 2] = 1.0

if "traj_yolo" not in st.session_state:
    st.session_state.traj_yolo = None
if "traj_no_filter" not in st.session_state:
    st.session_state.traj_no_filter = None
if "gt_traj" not in st.session_state:
    st.session_state.gt_traj = None

st.title("Super SLAM with YOLO segmentation filter")
st.write("This page is for predict PDR trajectory by using superpoint and YOLO segmentation to filter bad frames")

vid_path = st.text_input(
    "Video file path from android recorder application",
    r"D:/Code/Python/doctor code scratch/Android_PDR/records/new app/lab-elevator_sync/2026-08-03-15-39-45-511.mp4"
)

vid_gt_path = st.text_input(
    "Video trajectory ground truth csv path",
    r"ground_truth/video2_trajectory.csv"
)

yolo_model_path = st.text_input(
    "YOLO segmentation .pt path",
    r"models/yolo26/campusplate-seg-yolo26n.pt"
)

if st.button("Predict Trajectory"):
    if not (Path(vid_path).exists() and Path(vid_gt_path).exists()):
        st.error("Video or csv file not found.")
    else:
        with st.spinner("Processing..."):
            result = process_superpoint_trajectory(
                vid_path, vid_gt_path, W, H, K, matching,
                yolo_model_path=yolo_model_path
            )

            st.session_state.traj_yolo = result["trajectory_yolo_filter"]
            st.session_state.traj_no_filter = result["trajectory_no_filter"]
            st.session_state.gt_traj = result["gt_trajectory"]

            col1, col2 = st.columns(2)

            with col1:
                st.write("**Dengan filter YOLO**")
                st.write("Skipped frames", result["yolo_filter"]["skipped_frames"])
                st.write("Average time each frame", result["yolo_filter"]["average_time"])

            with col2:
                st.write("**Tanpa filter YOLO**")
                st.write("Skipped frames", result["no_filter"]["skipped_frames"])
                st.write("Average time each frame", result["no_filter"]["average_time"])

if (
    st.session_state.traj_yolo is not None and
    st.session_state.traj_no_filter is not None and
    st.session_state.gt_traj is not None
):

    pred_yolo = st.session_state.traj_yolo
    pred_no_filter = st.session_state.traj_no_filter
    gt = st.session_state.gt_traj

    fig, ax = plt.subplots(figsize=(7, 7))

    # Ground Truth
    ax.plot(gt[:, 0], gt[:, 1], "-g", linewidth=2, label="Ground Truth")

    # Prediction - dengan filter YOLO
    ax.plot(pred_yolo[:, 0], pred_yolo[:, 1], "-b", linewidth=2, label="SuperPoint VO (YOLO filter)")

    # Prediction - tanpa filter YOLO
    ax.plot(pred_no_filter[:, 0], pred_no_filter[:, 1], "--r", linewidth=2, label="SuperPoint VO (no filter)")

    # Start
    ax.scatter(gt[0, 0], gt[0, 1], c="green", s=80, marker="o", label="Start")

    # GT End
    ax.scatter(gt[-1, 0], gt[-1, 1], c="red", s=80, marker="o", label="GT End")

    # Prediction End - dengan filter YOLO
    ax.scatter(pred_yolo[-1, 0], pred_yolo[-1, 1], c="blue", s=80, marker="x", label="Pred End (YOLO filter)")

    # Prediction End - tanpa filter YOLO
    ax.scatter(pred_no_filter[-1, 0], pred_no_filter[-1, 1], c="orange", s=80, marker="x", label="Pred End (no filter)")

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Trajectory Comparison")

    ax.set_aspect("equal")
    ax.grid(True)
    ax.legend()

    st.pyplot(fig)