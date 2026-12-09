"""Crop Leaf Disease Classifier - CSE 477 Data Mining project (EfficientNet-B0)."""
import json
from pathlib import Path

import streamlit as st
import timm
import torch
from PIL import Image
from torchvision import transforms as T

HERE = Path(__file__).parent
st.set_page_config(page_title="Leaf Disease Classifier", page_icon="🌿")


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    label_map = json.load(open(HERE / "label_map.json"))
    classes = [c for c, i in sorted(label_map.items(), key=lambda x: x[1])]
    model = timm.create_model("efficientnet_b0.ra_in1k", pretrained=False, num_classes=len(classes))
    model.load_state_dict(torch.load(HERE / "effnet.pt", map_location="cpu"))
    model.eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])
    return classes, model, tf


def pretty(label):
    crop, cond = label.split("-", 1)
    cond = cond.replace("_", " ")
    if cond.startswith(crop + " "):
        cond = cond[len(crop) + 1:]
    return crop, cond


st.title("🌿 Crop Leaf Disease Classifier")
st.caption("CSE 477 Data Mining project · EfficientNet-B0 · 14 classes (coffee, maize, rice, tomato)")

classes, model, tf = load_model()
file = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])

if file:
    image = Image.open(file).convert("RGB")
    col1, col2 = st.columns(2)
    col1.image(image, use_container_width=True)
    with torch.no_grad():
        probs = torch.softmax(model(tf(image).unsqueeze(0)), dim=1)[0]
    conf, idx = probs.max(0)
    crop, cond = pretty(classes[int(idx)])
    with col2:
        st.markdown(f"### {crop}")
        (st.success if cond == "Healthy" else st.error)(f"**{cond}**")
        st.metric("Confidence", f"{conf.item():.1%}")
        if conf < 0.6:
            st.warning("Low confidence. Try a clearer photo of one leaf.")
    st.subheader("Top 3 predictions")
    for p, i in zip(*probs.topk(3)):
        c, d = pretty(classes[int(i)])
        st.write(f"{c} · {d}: **{p.item():.1%}**")
        st.progress(float(p))
