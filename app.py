"""LeafCare AI - Crop Leaf Disease Classifier (CSE 477 Data Mining project)."""
import json
from pathlib import Path

import streamlit as st
import timm
import torch
from PIL import Image
from torchvision import transforms as T

HERE = Path(__file__).parent
st.set_page_config(page_title="LeafCare AI · Leaf Disease Detection", page_icon="🌿", layout="centered")

# ---------------- short notes shown with each result ----------------
INFO = {
    "Coffee-Healthy": "No disease signs found. Keep up regular care and check leaves often.",
    "Coffee-Leaf_rust": "A fungal disease that makes orange, powdery spots on the underside of leaves. Badly hit leaves fall early.",
    "Coffee-Phoma": "A fungal leaf spot that makes dark, dead patches on young leaves, often in cool, windy, wet weather.",
    "Maize-Common_rust": "A fungal disease that makes small, cinnamon-brown pustules on both sides of the leaf.",
    "Maize-Healthy": "No disease signs found. Keep up regular care and check leaves often.",
    "Maize-Maize_Lethal_Necrosis": "Caused by two viruses together. Leaves yellow and dry from the edges, and plants can die early.",
    "Maize-Maize_Streak_Virus": "A virus spread by leafhoppers. It makes narrow, broken yellow streaks along the leaf veins.",
    "Maize-Northern_Leaf_Blight": "A fungal disease that makes long, cigar-shaped grey-green to tan lesions on the leaves.",
    "Rice-Healthy": "No disease signs found. Keep up regular care and check leaves often.",
    "Rice-Leaf_Blast": "A fungal disease that makes diamond-shaped spots with grey centres and brown edges.",
    "Tomato-Early_blight": "A fungal disease that makes brown spots with ring patterns, starting on older, lower leaves.",
    "Tomato-Healthy": "No disease signs found. Keep up regular care and check leaves often.",
    "Tomato-Septoria_leaf_spot": "A fungal disease that makes many small round spots with dark borders and pale centres.",
    "Tomato-Yellow_Leaf_Curl_Virus": "A virus spread by whiteflies. Leaves curl upward, turn yellow at the edges and plants stay small.",
}
CROP_ICON = {"Coffee": "☕", "Maize": "🌽", "Rice": "🌾", "Tomato": "🍅"}

# ---------------- style ----------------
st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 3.5rem; max-width: 820px;}
.hero {background: linear-gradient(135deg, #14532d 0%, #15803d 55%, #4ade80 100%);
       border-radius: 22px; padding: 2.2rem 2rem; color: white; margin-bottom: 1.4rem;
       box-shadow: 0 10px 30px rgba(21,128,61,.25);}
.hero h1 {color: white; font-size: 2.3rem; margin: 0 0 .4rem 0; padding: 0;}
.hero p {color: #dcfce7; font-size: 1.05rem; margin: 0;}
.chips {margin-top: 1.1rem;}
.chip {display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35);
       padding: .3rem .8rem; border-radius: 999px; margin: 0 .4rem .4rem 0; font-size: .92rem;}
.steps {display: grid; grid-template-columns: repeat(3, 1fr); gap: .8rem; margin-bottom: 1.4rem;}
.step {background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 14px; padding: .9rem; text-align: center;}
.step b {display: block; color: #166534; margin-top: .2rem;}
.step span {color: #4b5563; font-size: .85rem;}
.card {background: white; border: 1px solid #e5e7eb; border-radius: 18px; padding: 1.4rem 1.5rem;
       box-shadow: 0 4px 18px rgba(0,0,0,.06);}
.crop {font-size: 1rem; color: #6b7280; margin-bottom: .2rem;}
.disease {font-size: 1.7rem; font-weight: 700; margin-bottom: .6rem; line-height: 1.2;}
.badge {display: inline-block; padding: .25rem .75rem; border-radius: 999px; font-size: .85rem; font-weight: 600;}
.ok {background: #dcfce7; color: #166534;} .bad {background: #fee2e2; color: #991b1b;}
.conf-label {display: flex; justify-content: space-between; font-size: .9rem; color: #374151; margin: 1rem 0 .3rem;}
.bar {height: 10px; background: #e5e7eb; border-radius: 999px; overflow: hidden;}
.fill {height: 100%; border-radius: 999px;}
.note {background: #f9fafb; border-left: 4px solid #22c55e; border-radius: 8px; padding: .8rem 1rem;
       margin-top: 1.1rem; color: #374151; font-size: .95rem;}
.warn {background: #fffbeb; border-left: 4px solid #f59e0b; border-radius: 8px; padding: .7rem 1rem;
       margin-top: .9rem; color: #92400e; font-size: .9rem;}
.alt {display: flex; justify-content: space-between; padding: .45rem 0; border-bottom: 1px dashed #e5e7eb;
      font-size: .95rem; color: #374151;}
.footer {text-align: center; color: #9ca3af; font-size: .85rem; margin-top: 2.5rem;}
[data-testid="stFileUploader"] section {border: 2px dashed #86efac; border-radius: 16px; background: #f0fdf4;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Getting ready...")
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


# ---------------- header ----------------
st.markdown("""
<div class="hero">
  <h1>🌿 LeafCare AI</h1>
  <p>Upload a photo of a crop leaf and find out in seconds whether it is healthy or which disease it has.</p>
  <div class="chips">
    <span class="chip">☕ Coffee</span><span class="chip">🌽 Maize</span>
    <span class="chip">🌾 Rice</span><span class="chip">🍅 Tomato</span>
    <span class="chip">14 leaf conditions</span>
  </div>
</div>
<div class="steps">
  <div class="step">📷<b>1. Take a photo</b><span>One leaf, close up</span></div>
  <div class="step">⬆️<b>2. Upload it</b><span>JPG or PNG</span></div>
  <div class="step">🔍<b>3. Get the result</b><span>Disease and confidence</span></div>
</div>
""", unsafe_allow_html=True)

classes, model, tf = load_model()
file = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

if file:
    image = Image.open(file).convert("RGB")
    with torch.no_grad():
        probs = torch.softmax(model(tf(image).unsqueeze(0)), dim=1)[0]
    conf, idx = probs.max(0)
    label = classes[int(idx)]
    crop, cond = pretty(label)
    healthy = cond == "Healthy"
    color = "#16a34a" if healthy else "#dc2626"

    st.write("")
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.image(image, use_container_width=True)
    with right:
        others = "".join(
            f'<div class="alt"><span>{CROP_ICON[pretty(classes[int(i)])[0]]} {" · ".join(pretty(classes[int(i)]))}</span>'
            f'<span>{p.item():.1%}</span></div>'
            for p, i in zip(*probs.topk(3)) if int(i) != int(idx))
        warn = ('<div class="warn">⚠️ Not very sure. Try a clearer, closer photo of a single leaf.</div>'
                if conf < 0.6 else "")
        st.markdown(f"""
<div class="card">
  <div class="crop">{CROP_ICON[crop]} {crop} leaf</div>
  <div class="disease" style="color:{color}">{cond if not healthy else "Healthy leaf"}</div>
  <span class="badge {'ok' if healthy else 'bad'}">{'✓ No disease found' if healthy else '● Disease detected'}</span>
  <div class="conf-label"><span>Confidence</span><b>{conf.item():.1%}</b></div>
  <div class="bar"><div class="fill" style="width:{conf.item()*100:.1f}%; background:{color}"></div></div>
  {warn}
  <div class="note">{INFO[label]}</div>
  <div style="margin-top:1.1rem; font-weight:600; color:#374151;">Other possibilities</div>
  {others}
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="footer">CSE 477 Data Mining Project · East West University<br>'
            'For learning purposes only. Please confirm with an agriculture expert before treating crops.</div>',
            unsafe_allow_html=True)
