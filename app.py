"""Crop Leaf Disease Classifier - CSE 477 Data Mining project (EfficientNet-B0)."""
import json
from pathlib import Path

import streamlit as st
import timm
import torch
from PIL import Image
from torchvision import transforms as T

HERE = Path(__file__).parent
st.set_page_config(page_title="LeafScan · Crop Disease Classifier", page_icon="🌿", layout="wide")

# ------------------------------------------------------------------ styles
st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 3.5rem; max-width: 1150px;}
.hero {background: linear-gradient(135deg, #14532d 0%, #15803d 55%, #65a30d 100%);
       border-radius: 22px; padding: 38px 42px; color: #fff; margin-bottom: 26px;
       box-shadow: 0 10px 30px rgba(21,128,61,.25);}
.hero h1 {color: #fff; font-size: 2.5rem; margin: 0 0 6px 0; padding: 0;}
.hero p {color: #dcfce7; font-size: 1.05rem; margin: 0 0 20px 0;}
.chips {display: flex; gap: 12px; flex-wrap: wrap;}
.chip {background: rgba(255,255,255,.15); border: 1px solid rgba(255,255,255,.25);
       border-radius: 999px; padding: 7px 16px; font-size: .92rem; color: #fff;}
.chip b {font-size: 1.05rem;}
.card {background: #fff; border: 1px solid #e5e7eb; border-radius: 18px; padding: 24px;
       box-shadow: 0 4px 16px rgba(0,0,0,.05); height: 100%;}
.card h3 {margin-top: 0; font-size: 1.1rem; color: #14532d;}
.empty {text-align: center; color: #6b7280; padding: 60px 10px;}
.empty .big {font-size: 3rem;}
.crop {display: inline-block; background: #f0fdf4; color: #15803d; border: 1px solid #bbf7d0;
       border-radius: 999px; padding: 4px 14px; font-weight: 600; font-size: .9rem;}
.cond {font-size: 2rem; font-weight: 800; margin: 12px 0 4px 0;}
.sick {color: #b91c1c;} .well {color: #15803d;}
.sub {color: #6b7280; font-size: .95rem; margin-bottom: 18px;}
.conf-row {display: flex; justify-content: space-between; font-weight: 600; margin-bottom: 6px;}
.bar {background: #f3f4f6; border-radius: 999px; height: 12px; overflow: hidden; margin-bottom: 18px;}
.fill {height: 100%; border-radius: 999px; background: linear-gradient(90deg, #22c55e, #15803d);}
.fill.low {background: linear-gradient(90deg, #f59e0b, #d97706);}
.top {display: flex; justify-content: space-between; font-size: .93rem; margin: 10px 0 4px 0;}
.mini {background: #f3f4f6; border-radius: 999px; height: 7px; overflow: hidden;}
.mini div {height: 100%; background: #86efac; border-radius: 999px;}
.warn {background: #fffbeb; border: 1px solid #fde68a; color: #92400e; border-radius: 12px;
       padding: 10px 14px; font-size: .92rem; margin-bottom: 16px;}
.section {font-size: 1.4rem; font-weight: 800; color: #14532d; margin: 34px 0 14px 0;}
.crop-card {background: #fff; border: 1px solid #e5e7eb; border-radius: 16px; padding: 18px;
            border-top: 5px solid #22c55e; height: 100%;}
.crop-card h4 {margin: 0 0 10px 0;}
.crop-card li {font-size: .92rem; color: #374151; margin-bottom: 3px;}
.step {background: #f0fdf4; border-radius: 16px; padding: 20px; height: 100%;}
.step .n {background: #15803d; color: #fff; width: 32px; height: 32px; border-radius: 50%;
          display: flex; align-items: center; justify-content: center; font-weight: 700; margin-bottom: 10px;}
.step p {color: #374151; font-size: .93rem; margin: 0;}
.foot {text-align: center; color: #9ca3af; font-size: .85rem; margin-top: 40px; padding: 20px;
       border-top: 1px solid #e5e7eb;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ model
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


EMOJI = {"Coffee": "☕", "Maize": "🌽", "Rice": "🌾", "Tomato": "🍅"}
classes, model, tf = load_model()

# ------------------------------------------------------------------ hero
st.markdown("""
<div class="hero">
  <h1>🌿 LeafScan</h1>
  <p>AI-powered crop leaf disease classification · CSE 477 Data Mining Project</p>
  <div class="chips">
    <span class="chip"><b>14</b> classes</span>
    <span class="chip"><b>4</b> crops</span>
    <span class="chip"><b>15,484</b> training images</span>
    <span class="chip"><b>97.2%</b> validation F1</span>
    <span class="chip">EfficientNet-B0</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ upload + result
left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown("#### 📤 Upload a leaf image")
    file = st.file_uploader("Coffee, maize, rice or tomato leaf (JPG or PNG)", type=["jpg", "jpeg", "png"])
    st.caption("Tip: one leaf, close up, filling most of the frame, in good light.")
    image = Image.open(file).convert("RGB") if file else None
    if image:
        st.image(image, width=340)

with right:
    st.markdown("#### 🔬 Diagnosis")
    if image is None:
        st.markdown("""<div class="card"><div class="empty"><div class="big">🍃</div>
            Upload a leaf image to see the prediction here.</div></div>""", unsafe_allow_html=True)
    else:
        with torch.no_grad():
            probs = torch.softmax(model(tf(image).unsqueeze(0)), dim=1)[0]
        conf, idx = probs.max(0)
        crop, cond = pretty(classes[int(idx)])
        healthy = cond == "Healthy"
        pct = conf.item() * 100
        warn = ("<div class='warn'>⚠️ Low confidence. Try a clearer, closer photo of a single leaf.</div>"
                if pct < 60 else "")
        top = ""
        for p, i in zip(*probs.topk(3)):
            c, d = pretty(classes[int(i)])
            top += (f"<div class='top'><span>{EMOJI[c]} {c} · {d}</span><b>{p.item():.1%}</b></div>"
                    f"<div class='mini'><div style='width:{p.item() * 100:.1f}%'></div></div>")
        st.markdown(f"""
<div class="card">
  <span class="crop">{EMOJI[crop]} {crop}</span>
  <div class="cond {'well' if healthy else 'sick'}">{'✅ Healthy leaf' if healthy else '🦠 ' + cond}</div>
  <div class="sub">{'No disease detected.' if healthy else 'Disease detected on this leaf.'}</div>
  {warn}
  <div class="conf-row"><span>Confidence</span><span>{pct:.1f}%</span></div>
  <div class="bar"><div class="fill {'low' if pct < 60 else ''}" style="width:{pct:.1f}%"></div></div>
  <h3>Top 3 predictions</h3>
  {top}
</div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ supported classes
st.markdown("<div class='section'>🌱 Supported crops and diseases</div>", unsafe_allow_html=True)
groups = {}
for c in classes:
    crop, cond = pretty(c)
    groups.setdefault(crop, []).append(cond)
for col, (crop, conds) in zip(st.columns(4), groups.items()):
    items = "".join(f"<li>{d}</li>" for d in conds)
    col.markdown(f"<div class='crop-card'><h4>{EMOJI[crop]} {crop}</h4><ul>{items}</ul></div>",
                 unsafe_allow_html=True)

# ------------------------------------------------------------------ how it works
st.markdown("<div class='section'>⚙️ How it works</div>", unsafe_allow_html=True)
steps = [("Upload", "You upload a photo of a single crop leaf."),
         ("Preprocess", "The image is resized to 224×224 and normalized."),
         ("Classify", "EfficientNet-B0, fine-tuned on 15,484 leaf images, scores all 14 classes."),
         ("Result", "The class with the highest probability is shown with its confidence.")]
for col, (i, (t, d)) in zip(st.columns(4), enumerate(steps, 1)):
    col.markdown(f"<div class='step'><div class='n'>{i}</div><b>{t}</b><p>{d}</p></div>",
                 unsafe_allow_html=True)

st.markdown("""<div class="foot">CSE 477 Data Mining · East West University · Fall 2026<br>
Educational project. Confirm any diagnosis with an agricultural expert before treating crops.</div>""",
            unsafe_allow_html=True)
