import streamlit as st

# Show app title and description.
st.set_page_config(page_title="Pedestrian Dead Reckoning", page_icon="👨‍🦯‍➡️")

pages = [
    st.Page("home.py", title="Home", icon="🏡"),
    st.Page("kp_analytics.py", title="Keypoint SLAM Analytics", icon="📈"),
    st.Page("laplacian_tuning.py", title="Laplacian tuning", icon="📈"),
    st.Page("bag_to_pose.py", title="Realsense T265 Into Route Conversion", icon="🗺️"),
    st.Page("data_synchronization.py", title="Data Synchronization", icon="♻️"),
    st.Page("app_t265_sync.py", title="Video and T265 Pose Synchronization", icon="🎥"),
    st.Page("yolo_seg.py", title="Test YOLO Segmentation", icon="🎥"),
    st.Page("yolo_filtered_superslam.py", title="Super SLAM with YOLO segmentation filter", icon="📈"),
    st.Page("slam_analysis.py", title="SLAM result analytics", icon="📈"),
]

pg = st.navigation(pages, position="sidebar")
pg.run()
