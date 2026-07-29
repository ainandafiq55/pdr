import streamlit as st
import pandas as pd

from utils import resample_dataframe, dataframe_to_csv_bytes, estimate_sampling_rate

# Session
if "results" not in st.session_state:
    st.session_state.results = None

if "sampling_infos" not in st.session_state:
    st.session_state.sampling_infos = None

st.title("Data synchronization")
st.write("This page is to synchronize data to have same sampling rate")

st.header("Number of data") 

target_hz = st.number_input("Target Sampling Rate (Hz)",min_value=1.0,value=200.0,step=1.0)
num_files = st.number_input("Number of CSV files",min_value=1,max_value=20,value=8,step=1)

st.divider()
uploaded_files = []
for i in range(num_files):
    uploaded = st.file_uploader(f"CSV File {i+1}",type=["csv"],key=f"file_{i}")
    uploaded_files.append(uploaded)

if st.button("Process"):

    if any(f is None for f in uploaded_files):
        st.error("Please upload all CSV files.")
        st.stop()

    results = []
    sampling_infos = []

    with st.spinner("Processing..."):
        for uploaded in uploaded_files:

            df = pd.read_csv(uploaded)
            info = estimate_sampling_rate(df)
            sampling_infos.append({
                "File": uploaded.name,
                "Median Hz": info["median_hz"],
                "Mean Hz": info["mean_hz"],
                "Min Hz": info["min_hz"],
                "Max Hz": info["max_hz"],
                "Std Hz": info["std_hz"],
            })

            # Resampling at desired Hz
            resampled = resample_dataframe(df, target_hz)
            results.append((uploaded.name,resampled))

    st.session_state.results = results
    st.session_state.sampling_infos = sampling_infos
    st.success("Finished!")
if (st.session_state.results and st.session_state.sampling_infos) is not None:

    st.subheader("Sampling Rate Information")
    st.dataframe(
        pd.DataFrame(st.session_state.sampling_infos),
        use_container_width=True
    )
        
    st.divider()
    st.subheader("Download Result")

    for filename, df in st.session_state.results:
        st.download_button(label=f"Download {filename}",data=dataframe_to_csv_bytes(df),file_name=filename.replace(".csv", "_resampled.csv"),mime="text/csv")