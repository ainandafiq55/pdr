import streamlit as st

# Show app title and description.
st.set_page_config(page_title="Pedestrian Dead Reckoning", page_icon="👨‍🦯‍➡️")

pages = {
    "":[st.Page("home.py", title="Home", icon="🏡", default=True),],
    "Keypoint extraction methods":[
        st.Page("kp_analytics.py", title="Keypoint SLAM Analytics", icon="📈"),
        st.Page("kp_competition.py", title="Keypoint Competition", icon="🏆"),
    ],
    "Data conversion":[
        st.Page("bag_to_pose.py", title="Realsense pose to Route", icon="🗺️"),
        st.Page("data_synchronization.py", title="Data Synchronization", icon="♻️"),],
    "SAES 2026 research":[
        st.Page("yolo_seg.py", title="Test YOLO Segmentation", icon="🎥"),
        st.Page("yolo_filtered_superslam.py", title="Super SLAM with YOLO-seg filter", icon="🦸‍♀️"),
    ],
    "RIDI":[
        st.Page("ridi_traj_visualization.py", title="GT trajectory visualization", icon="🔎"),
        st.Page("ridi_traj_orientation_visualization.py", title="GT trajectory with orientation visualization", icon="➡️"),
        st.Page("ridi_orientation_visualization.py", title="Orientation visualization", icon="🧭"),
        st.Page("ridi_imu_visualization.py", title="IMU visualization", icon="🧐"),
        st.Page("ridi_imu_vertical_step_detection.py", title="IMU step detection", icon="👟"),
        st.Page("ridi_straight_walk_analysis.py", title="Straight walk analysis", icon="📝"),
    ],
}

pg = st.navigation(pages, position="sidebar")
pg.run()
