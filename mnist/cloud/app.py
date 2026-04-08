import streamlit as st
import numpy as np
from PIL import Image
import onnxruntime as ort
from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="MNIST Digit Recognizer", page_icon="✏️", layout="centered")
st.title("✏️ MNIST Handwritten Digit Recognizer")
st.markdown("Draw a digit (0–9) in the canvas below, then click **Predict**.")

@st.cache_resource
def load_model():
    return ort.InferenceSession("mnist_model.onnx")

session = load_model()
input_name = session.get_inputs()[0].name

st.sidebar.header("Canvas Settings")
stroke_width = st.sidebar.slider("Pen width", 10, 40, 20)

canvas_result = st_canvas(
    stroke_width=stroke_width,
    stroke_color="#FFFFFF",
    background_color="#000000",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

predict_btn = st.button("🔍 Predict", use_container_width=True)


def preprocess(image_data):
    arr = image_data.astype("float32")
    arr[arr < 50] = 0

    rows = np.any(arr[:, :, 0] > 0, axis=1)
    cols = np.any(arr[:, :, 0] > 0, axis=0)

    if not rows.any() or not cols.any():
        return np.zeros((1, 28, 28, 1), dtype="float32")

    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    cropped = arr[rmin:rmax+1, cmin:cmax+1, 0]

    h, w = cropped.shape
    if h > w:
        new_h, new_w = 20, max(1, int(20 * w / h))
    else:
        new_h, new_w = max(1, int(20 * h / w)), 20

    pil_crop = Image.fromarray(cropped).resize((new_w, new_h), Image.LANCZOS)
    resized = np.array(pil_crop)

    canvas = np.zeros((28, 28), dtype="float32")
    y_off = (28 - new_h) // 2
    x_off = (28 - new_w) // 2
    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized

    return (canvas / 255.0).reshape(1, 28, 28, 1)


if predict_btn:
    if canvas_result.image_data is None:
        st.warning("Please draw something first!")
    else:
        arr = preprocess(canvas_result.image_data)
        predictions = session.run(None, {input_name: arr})[0][0]
        digit = int(np.argmax(predictions))
        confidence = float(predictions[digit])

        st.success(f"## Predicted digit: **{digit}**")
        st.metric("Confidence", f"{confidence * 100:.1f}%")

        st.subheader("Top 3 predictions")
        for i in np.argsort(predictions)[::-1][:3]:
            st.progress(float(predictions[i]),
                        text=f"Digit {i}: {predictions[i]*100:.1f}%")

st.markdown("---")
st.caption("Model: CNN trained on MNIST | Deployed on Streamlit Cloud")
