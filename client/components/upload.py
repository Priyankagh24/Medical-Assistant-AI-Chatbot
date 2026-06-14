import streamlit as st
from utils.api import upload_pdfs_api


def render_uploader():
    st.sidebar.header("Upload Medical documents (.PDFs)")
    uploaded_files = st.sidebar.file_uploader("Upload multiple PDFs", type="pdf", accept_multiple_files=True)

    if st.sidebar.button("Upload DB"):
        if not uploaded_files:
            st.sidebar.warning("⚠️ Please select at least one PDF first.")
        else:
            with st.spinner("Uploading and processing..."):
                try:
                    response = upload_pdfs_api(uploaded_files)
                    if response.status_code == 200:
                        st.sidebar.success("✅ PDFs uploaded and added to vector DB!")
                    else:
                        st.sidebar.error(f"❌ Upload failed: {response.text}")
                except Exception as e:
                    st.sidebar.error(f"❌ Could not reach server: {str(e)}")