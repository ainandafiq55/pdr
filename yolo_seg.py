import streamlit as st
import numpy as np

from utils import get_yolo_seg, get_largest_segmentation, get_centroid

st.title("YOLO segmentation test page")
st.write("This page is testing the YOLO segmentation")

img = st.text_input(
    "image file path",
    r"sample_image/frame0152.jpg"
)

process_btn = st.button(disabled=(img is None), label="get YOLO-seg prediction")
if process_btn:
    results = get_yolo_seg(img,"models/yolo26/campusplate-seg-yolo26n.pt")
    results = get_largest_segmentation(results)
    
    mask = results["mask"].astype(np.uint8)
    centroid = get_centroid(mask)

    st.write(centroid)
