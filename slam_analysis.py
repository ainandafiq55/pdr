import streamlit as st
import matplotlib.pyplot as plt

from utils import process_trajectory_adjustment
            

st.title("VO Analytics")
st.write("This page is for analyze the VO result by adjusting translation scale and rotation")

# ---------- Input File ------------------------------------------------------------
vid_gt_path = st.text_input(
    "Video trajectory ground truth csv path",
    r"ground_truth/video2_trajectory.csv"
)

yolo_filtered_trajectory_path = st.text_input(
    "Video file path from android recorder application",
    r"D:/Dokumen/Kyutech/Doctoral/SAES 2026/with iou/analysis_record_no_filter.xlsx"
)

original_trajectory_path = st.text_input(
    "YOLO segmentation .pt path",
    r"D:/Dokumen/Kyutech/Doctoral/SAES 2026/with iou/analysis_record_yolo_filter.xlsx"
)

# ---------- Parameter Setting -----------------------------------------------------
translation_scale = st.number_input("Translation scale",min_value=0.0,max_value=1.0,value=0.5,step=0.01)
initial_rotation = st.number_input("Initial orientation",min_value=-360.0,max_value=360.0,value=0.0,step=1.0)

# ---------- Process ---------------------------------------------------------------
gt, pred_yolo, pred_no_filter = process_trajectory_adjustment(vid_gt_path,yolo_filtered_trajectory_path,original_trajectory_path)

# -------- Showing the trajectory with current setting -----------------------------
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
