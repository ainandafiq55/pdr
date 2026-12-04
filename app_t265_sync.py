import streamlit as st

from pathlib import Path
from utils import get_starting_timestamp

st.title("Application video frames and Realsense T265 pose synchronization")
st.write("Assign current camera position into each video frames based on Realsense T265 record")

st.header("Upload files") 
bag_path = st.text_input(
    "T265 Bag file path",
    r"D:/Media/doctor related/try realsense tracking/lab-elevator_smartphone-sync.bag"
)
acc_csv_path = st.text_input(
    "Choose csv acceleration file from the mobile app",
    r"D:/Code/Python/doctor code scratch/Android_PDR/records/new app/lab-elevator_sync/acc_raw_data_0729151709.csv"
)

if st.button("Get starting timestamp"):
    if not Path(bag_path).exists():
        st.error("Bag file not found.")
    elif not Path(acc_csv_path).exists():
            st.error("Csv file not found.")
    else:
        with st.spinner("Processing..."):
            android_result = get_starting_timestamp(acc_csv_path)
            st.write(android_result["timestamp_s"])