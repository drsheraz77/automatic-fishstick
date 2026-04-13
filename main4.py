import cv2
import numpy as np
import streamlit as st

# -----------------------------
# Title and Description
# -----------------------------
st.title("Enhancing Edge Detection and Filtering")
st.write("Upload an image and apply edge detection and filtering interactively.")

# -----------------------------
# File Upload
# -----------------------------
uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Convert file to OpenCV format
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    # Display original image
    st.image(img, caption="Original Image", channels="BGR")

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # -----------------------------
    # Filtering Options
    # -----------------------------
    st.sidebar.header("Filtering Options")
    filter_type = st.sidebar.selectbox("Select Filter", ["None", "Gaussian", "Median"])

    if filter_type == "Gaussian":
        k = st.sidebar.slider("Kernel Size (odd)", 3, 15, 5, step=2)
        gray = cv2.GaussianBlur(gray, (k, k), 0)

    elif filter_type == "Median":
        k = st.sidebar.slider("Kernel Size (odd)", 3, 15, 5, step=2)
        gray = cv2.medianBlur(gray, k)

    # -----------------------------
    # Edge Detection Options
    # -----------------------------
    st.sidebar.header("Edge Detection")
    method = st.sidebar.selectbox("Method", ["Canny", "Sobel", "Laplacian"])

    if method == "Canny":
        t1 = st.sidebar.slider("Threshold 1", 0, 255, 100)
        t2 = st.sidebar.slider("Threshold 2", 0, 255, 200)
        edges = cv2.Canny(gray, t1, t2)

    elif method == "Sobel":
        dx = st.sidebar.selectbox("dx (gradient x)", [0, 1], index=1)
        dy = st.sidebar.selectbox("dy (gradient y)", [0, 1], index=1)
        k = st.sidebar.slider("Kernel Size", 1, 7, 3, step=2)
        edges = cv2.Sobel(gray, cv2.CV_64F, dx, dy, ksize=k)
        edges = np.uint8(np.absolute(edges))

    elif method == "Laplacian":
        k = st.sidebar.slider("Kernel Size", 1, 7, 3, step=2)
        edges = cv2.Laplacian(gray, cv2.CV_64F, ksize=k)
        edges = np.uint8(np.absolute(edges))

    # -----------------------------
    # Output Display
    # -----------------------------
    st.image(edges, caption="Processed Image", use_column_width=True)

else:
    st.info("Please upload an image to begin.")