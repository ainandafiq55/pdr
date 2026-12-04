import streamlit as st
from pathlib import Path
from PIL import Image

from utils import *
st.title("Keypoints Competition")
st.write("This page is to select which keypoint is perform best by looking how the annotated bbox transformed by the camera transformation matrix estimation")

st.header("Video Frame Folder Selection") 

folder_path = st.text_input("Image Folder", "D:/Media/doctor related/pdr record frames/lab-toilet_back-camera-face-front/frame_2026-04-13-14-42-44-371")

if folder_path:

    folder = Path(folder_path)

    if not folder.exists():
        st.error("Folder does not exist.")
        st.stop()

    image_files = load_images(folder_path)

    if len(image_files) == 0:
        st.warning("No images found.")
        st.stop()

    filenames = [f.name for f in image_files]

    # ========================================================
    # Frame Selection
    # ========================================================

    col1, col2 = st.columns(2)

    with col1:
        start_frame = st.selectbox("Start Frame",filenames,index=0)

    start_idx = filenames.index(start_frame)
    available_end = filenames[start_idx:]

    with col2:

        default_end = len(available_end) - 1
        end_frame = st.selectbox("End Frame",available_end,index=default_end)

    end_idx = filenames.index(end_frame)
    selected_files = image_files[start_idx:end_idx + 1]

    st.markdown("---")

    # ========================================================
    # Preview Table
    # ========================================================

    st.subheader("Frame Preview")

preview_container = st.container(height=400, border=True)

with preview_container:

    header1, header2, header3 = st.columns([2,4,1])

    header1.markdown("**Preview**")
    header2.markdown("**Filename**")
    header3.markdown("**Description**")

    st.markdown("---")

    for i, img_path in enumerate(selected_files):

        cols = st.columns([2,4,1])

        with cols[0]:

            if i == 0 or i == len(selected_files)-1:
                img = Image.open(img_path)
                st.image(img, width=50)

        with cols[1]:
            st.write(img_path.name)

        with cols[2]:

            if i == 0:
                st.success("Start")

            elif i == len(selected_files)-1:
                st.error("End")

st.markdown("---")
st.subheader("Initial Bounding Box")

left_col, right_col = st.columns(2)
with left_col:

    st.markdown("### Start Frame")

    start_img = image_files[start_idx]

    point_names = [
        "Top Left",
        "Top Right",
        "Bottom Right",
        "Bottom Left"
    ]

    start_polygon = []

    for i, name in enumerate(point_names):

        c1, c2 = st.columns(2)

        with c1:
            x = st.number_input(f"{name} X",min_value=0,key=f"start_x_{i}")

        with c2:
            y = st.number_input(f"{name} Y",min_value=0,key=f"start_y_{i}")

        start_polygon.append([x, y])

    preview = draw_polygon_preview(
        start_img,
        start_polygon
    )

    st.image(preview,caption=start_img.name,use_container_width=True)

with right_col:
    st.markdown("### End Frame")
    end_img = image_files[end_idx]

    point_names = [
        "Top Left",
        "Top Right",
        "Bottom Right",
        "Bottom Left"
    ]

    end_polygon = []

    for i, name in enumerate(point_names):
        c1, c2 = st.columns(2)

        with c1:
            x = st.number_input(f"{name} X",min_value=0,key=f"end_x_{i}")
        with c2:
            y = st.number_input(f"{name} Y",min_value=0,key=f"end_y_{i}")
        end_polygon.append([x, y])

    preview = draw_polygon_preview(end_img,end_polygon)

    st.image(preview,caption=end_img.name,use_container_width=True)

start_ready = all(x > 0 or y > 0 for x, y in start_polygon)

end_ready = all(x > 0 or y > 0 for x, y in end_polygon)

if start_ready and end_ready:
    st.markdown("---")
    # Camera instrinsic features
    st.header("Camera Instrinsic Value Settings") 
    st.write("K value")
    col1, col2 = st.columns(2)

    with col1:
        W_input = st.number_input(
            "Width",
            min_value=1,
            value=2160,
            step=1
        )

    with col2:
        H_input = st.number_input(
            "Height",
            min_value=1,
            value=3840,
            step=1
        )
    st.write("K value")
    default_K = [
        [2671.63477, 0.0, 1031.23813],
        [0.0, 2684.31749, 1873.57076],
        [0.0, 0.0, 1.0]
    ]

    K_input = np.zeros((3, 3))
    for i in range(3):
        cols = st.columns(3)

        for j in range(3):
            with cols[j]:
                K_input[i, j] = st.number_input(
                    f"K[{i},{j}]",
                    value=float(default_K[i][j]),
                    key=f"k_{i}_{j}",
                    label_visibility="collapsed"
                )
    scale = st.number_input(
            "Camera intrinsic reducing ratio",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.1
        )

    K = K_input.copy()
    K[:2, :] *= scale
    K[2, 2] = 1.0
    W = int(W_input * scale)
    H = int(H_input * scale)
    
    # Keypoint selection part
    st.header("Keypoint selection") 
    kp_choice = st.selectbox(
        "Choose the keypoint extractor:", 
        ["ORB", "SIFT", "SuperPoint"])

    matcher_options = {
        "ORB": ["NORM_HAMMING"],
        "SIFT": ["FlannBased"],
        "SuperPoint": ["SuperGlue"]
    }

    matcher_input = st.selectbox(
        "Matcher",
        matcher_options[kp_choice]
    )

    blur_threshold = st.number_input("Laplacian blur threshold",min_value=0,value=300,step=1)
    kp_count_threshold = st.number_input("Minimum keypoints count threshold",min_value=0,value=100,step=1)

    if st.button("Process",use_container_width=True):
        scaled_start_polygon = scale_polygon(start_polygon, scale)
        scaled_end_polygon = scale_polygon(end_polygon, scale)

        if kp_choice == "SuperPoint":
            # Superpoint based proces
            from feature_models.superpoint import create
            matching = create()
            
            result = process_filtered_superpoint_slam(W=W,H=H,image_paths=selected_files,start_polygon_points=scaled_start_polygon,end_polygon_points=scaled_end_polygon,matching=matching, blur_threshold=blur_threshold, kp_count_threshold=kp_count_threshold)

        else :
            if kp_choice == "ORB" :
                from feature_models.orb import create

            elif kp_choice == "SIFT":
                from feature_models.sift import create
            
            detector, matcher = create()

            result = process_filtered_kp_slam(W=W,H=H,K=K,image_paths=selected_files,start_polygon_points=scaled_start_polygon,end_polygon_points=scaled_end_polygon,kp_choice=kp_choice, detector=detector, matcher=matcher, blur_threshold=blur_threshold, kp_count_threshold=kp_count_threshold)

        st.metric("Final IoU", f"{result['iou']:.3f}")
        st.metric("Average Time", f"{result['average_time']}")
        st.metric("Skipped Frames", f"{result['skipped_frames']}")
        st.image(result["image"])