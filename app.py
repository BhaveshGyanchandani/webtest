# app.py
import streamlit as st
from utils import predict_and_visualize
import matplotlib.pyplot as plt

st.set_page_config(page_title="Brain Tumor Segmentation", layout="centered")
st.title("🧠 Brain Tumor Segmentation")
st.markdown("Upload a 3D brain MRI scan (`.nii` or `.nii.gz`) **and** its ground truth mask.")

col1, col2 = st.columns(2)
with col1:
    image_file = st.file_uploader("Upload MRI image", type=["nii", "nii.gz"])
with col2:
    mask_file = st.file_uploader("Upload mask (ground truth)", type=["nii", "nii.gz"])

if image_file and mask_file:
    if st.button("Segment and Predict"):
        with st.spinner("Running model and generating visualization..."):
            image_slice, mask_slice, pred_slice, dice = predict_and_visualize(image_file, mask_file)

        st.success(f"✅ Dice Coefficient: {dice:.4f}")

        # Plot results
        st.markdown("### 🔍 Middle Slice (Axial View)")

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(image_slice, cmap='gray')
        axes[0].set_title("FLAIR/MRI Slice")

        im1 = axes[1].imshow(mask_slice, cmap='viridis')
        axes[1].set_title("Ground Truth Mask")
        fig.colorbar(im1, ax=axes[1])

        im2 = axes[2].imshow(pred_slice, cmap='viridis')
        axes[2].set_title("Predicted Mask")
        fig.colorbar(im2, ax=axes[2])

        st.pyplot(fig)
