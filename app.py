"""LeafCare AI - Crop Leaf Disease Classifier (CSE 477 Data Mining project)."""
import json
from pathlib import Path

import streamlit as st
import timm
import torch
from PIL import Image
from torchvision import transforms as T

HERE = Path(__file__).parent
st.set_page_config(page_title="LeafCare AI · Leaf Disease Detection", page_icon="🌿", layout="wide")

# ---------------- content ----------------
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
ICON = {"Coffee": "☕", "Maize": "🌽", "Rice": "🌾", "Tomato": "🍅"}

# ---------------- style ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');
html, body, .stApp, .stMarkdown, .hero, .sec, .sub, .card, .grid, .tips, .footer {font-family: 'Poppins', sans-serif;}
#MainMenu, footer, [data-testid="stToolbar"] {visibility: hidden;}
[data-testid="stHeader"] {background: transparent;}
.stApp {background: radial-gradient(circle at 10% 0%, #ecfdf3 0%, #f8faf9 45%, #ffffff 100%);}
.block-container {padding-top: 2.5rem; padding-bottom: 2rem; max-width: 1080px;}

/* hero */
.hero {position: relative; overflow: hidden; border-radius: 28px; padding: 2.8rem 2.6rem;
       background: linear-gradient(120deg, #052e16 0%, #14532d 40%, #16a34a 100%); color: #fff;
       box-shadow: 0 20px 50px -15px rgba(20,83,45,.55);}
.hero:before, .hero:after {content: ""; position: absolute; border-radius: 50%; background: rgba(255,255,255,.07);}
.hero:before {width: 340px; height: 340px; right: -80px; top: -120px;}
.hero:after {width: 220px; height: 220px; right: 140px; bottom: -130px;}
.hero-leaf {position: absolute; right: 2.4rem; top: 50%; transform: translateY(-50%); font-size: 7.5rem;
            filter: drop-shadow(0 10px 20px rgba(0,0,0,.25)); opacity: .95;}
.tag {display: inline-block; background: rgba(134,239,172,.18); color: #bbf7d0; border: 1px solid rgba(134,239,172,.4);
      padding: .28rem .85rem; border-radius: 999px; font-size: .8rem; font-weight: 500; letter-spacing: .04em;}
.title {color: #fff; font-size: 3rem; font-weight: 800; margin: .7rem 0 .5rem; line-height: 1.1;}
.title .g {color: #86efac;}
.hero p {color: #d1fae5; font-size: 1.08rem; max-width: 560px; margin: 0; line-height: 1.6;}
.chips {margin-top: 1.4rem; position: relative; z-index: 1;}
.chip {display: inline-block; background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.25);
       padding: .4rem 1rem; border-radius: 12px; margin: 0 .5rem .5rem 0; font-size: .92rem; font-weight: 500;
       backdrop-filter: blur(6px);}

/* section titles */
.sec {font-size: 1.35rem; font-weight: 700; color: #052e16; margin: 2.2rem 0 .2rem;}
.sub {color: #6b7280; font-size: .95rem; margin-bottom: 1rem;}

/* uploader */
[data-testid="stFileUploader"] section {border: 2px dashed #4ade80; border-radius: 20px; background: #ffffff;
    padding: 1.6rem; box-shadow: 0 8px 24px -12px rgba(22,163,74,.35);}

/* cards */
.card {background: #fff; border: 1px solid #eef2ef; border-radius: 24px; padding: 1.7rem 1.8rem;
       box-shadow: 0 12px 35px -18px rgba(0,0,0,.18); color: #111827; height: 100%;}
.img-card img {border-radius: 22px !important; box-shadow: 0 12px 35px -15px rgba(0,0,0,.35);}
.empty {text-align: center; padding: 3.2rem 1.5rem; color: #9ca3af;}
.empty div {font-size: 3.2rem; margin-bottom: .6rem;}
.pill {display: inline-flex; align-items: center; gap: .35rem; padding: .35rem .9rem; border-radius: 999px;
       font-size: .82rem; font-weight: 600;}
.ok {background: #dcfce7; color: #166534;} .bad {background: #fee2e2; color: #b91c1c;}
.res-top {display: flex; justify-content: space-between; align-items: center; gap: 1rem;}
.crop {color: #6b7280; font-size: .95rem; margin: 1rem 0 .1rem;}
.disease {font-size: 2rem; font-weight: 800; line-height: 1.15; margin: 0 0 .2rem;}
.ring {--p: 50; --c: #16a34a; width: 112px; height: 112px; border-radius: 50%; flex-shrink: 0;
       background: conic-gradient(var(--c) calc(var(--p) * 1%), #eef2ef 0); display: grid; place-items: center;}
.ring div {width: 86px; height: 86px; border-radius: 50%; background: #fff; display: grid; place-items: center;
           text-align: center; line-height: 1.1;}
.ring b {font-size: 1.35rem; color: #111827;} .ring small {display: block; font-size: .7rem; color: #6b7280;}
.note {background: linear-gradient(90deg, #f0fdf4, #ffffff); border-left: 4px solid #22c55e; border-radius: 12px;
       padding: .95rem 1.1rem; margin-top: 1.3rem; color: #374151; font-size: .95rem; line-height: 1.55;}
.warn {background: #fffbeb; border-left: 4px solid #f59e0b; border-radius: 12px; padding: .8rem 1rem;
       margin-top: 1rem; color: #92400e; font-size: .9rem;}
.alt-title {margin-top: 1.4rem; font-weight: 600; color: #374151; font-size: .95rem;}
.alt {margin-top: .7rem;} .alt-row {display: flex; justify-content: space-between; font-size: .9rem; color: #4b5563;}
.alt-bar {height: 6px; background: #f1f5f2; border-radius: 999px; margin-top: .3rem; overflow: hidden;}
.alt-bar div {height: 100%; background: #9ca3af; border-radius: 999px;}

/* crops grid */
.grid {display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem;}
.crop-card {background: #fff; border: 1px solid #eef2ef; border-radius: 20px; padding: 1.2rem 1.2rem 1rem;
            box-shadow: 0 8px 24px -16px rgba(0,0,0,.2); transition: transform .2s;}
.crop-card:hover {transform: translateY(-4px);}
.crop-card .ic {font-size: 2rem;} .crop-card h4 {margin: .4rem 0 .6rem; color: #052e16; font-weight: 700; padding: 0;}
.crop-card li {font-size: .86rem; color: #4b5563; margin-bottom: .25rem;}
.crop-card ul {list-style: none; padding-left: 0; margin: 0;}

/* tips */
.tips {display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem;}
.tip {background: #052e16; color: #d1fae5; border-radius: 18px; padding: 1.1rem 1.2rem; font-size: .9rem;}
.tip b {display: block; color: #fff; font-size: 1rem; margin: .3rem 0 .2rem;}
.footer {text-align: center; color: #9ca3af; font-size: .85rem; margin-top: 3rem; padding-top: 1.4rem;
         border-top: 1px solid #e5e7eb;}
@media (max-width: 800px) {
  .grid {grid-template-columns: repeat(2, 1fr);} .tips {grid-template-columns: 1fr;}
  .hero-leaf {display: none;} .title {font-size: 2.2rem;} .hero {padding: 2rem 1.5rem;}
}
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


classes, model, tf = load_model()

# ---------------- hero ----------------
st.markdown("""
<div class="hero">
  <div class="hero-leaf">🌿</div>
  <span class="tag">AI-POWERED PLANT HEALTH</span>
  <div class="title">LeafCare <span class="g">AI</span></div>
  <p>Snap a photo of a crop leaf and find out in seconds whether it is healthy or which disease it has.</p>
  <div class="chips">
    <span class="chip">☕ Coffee</span><span class="chip">🌽 Maize</span>
    <span class="chip">🌾 Rice</span><span class="chip">🍅 Tomato</span><span class="chip">🩺 14 leaf conditions</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ---------------- diagnose ----------------
st.markdown('<div class="sec">Diagnose a leaf</div><div class="sub">Upload a clear photo of a single leaf (JPG or PNG).</div>',
            unsafe_allow_html=True)
file = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

left, right = st.columns([1, 1.15], gap="large")
if not file:
    with left:
        st.markdown('<div class="card empty"><div>🍃</div>Your leaf photo will appear here</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="card empty"><div>🔬</div>The diagnosis will appear here after you upload a photo</div>',
                    unsafe_allow_html=True)
else:
    image = Image.open(file).convert("RGB")
    with st.spinner("Analysing the leaf..."):
        with torch.no_grad():
            probs = torch.softmax(model(tf(image).unsqueeze(0)), dim=1)[0]
    conf, idx = probs.max(0)
    label = classes[int(idx)]
    crop, cond = pretty(label)
    healthy = cond == "Healthy"
    color = "#16a34a" if healthy else "#dc2626"

    with left:
        st.markdown('<div class="img-card">', unsafe_allow_html=True)
        st.image(image, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        alts = ""
        for p, i in zip(*probs.topk(3)):
            if int(i) == int(idx):
                continue
            c, d = pretty(classes[int(i)])
            alts += (f'<div class="alt"><div class="alt-row"><span>{ICON[c]} {c} · {d}</span><span>{p.item():.1%}</span></div>'
                     f'<div class="alt-bar"><div style="width:{max(p.item() * 100, 1.5):.1f}%"></div></div></div>')
        warn = ('<div class="warn">⚠️ Not very sure about this one. Try a clearer, closer photo of a single leaf.</div>'
                if conf < 0.6 else "")
        st.markdown(f"""
<div class="card">
  <div class="res-top">
    <div>
      <span class="pill {'ok' if healthy else 'bad'}">{'✓ Healthy' if healthy else '● Disease detected'}</span>
      <div class="crop">{ICON[crop]} {crop} leaf</div>
      <div class="disease" style="color:{color}">{'Healthy leaf' if healthy else cond}</div>
    </div>
    <div class="ring" style="--p:{conf.item() * 100:.1f}; --c:{color}">
      <div><span><b>{conf.item():.0%}</b><small>confidence</small></span></div>
    </div>
  </div>
  {warn}
  <div class="note">{INFO[label]}</div>
  <div class="alt-title">Other possibilities</div>
  {alts}
</div>
""", unsafe_allow_html=True)

# ---------------- what it detects ----------------
st.markdown('<div class="sec">What LeafCare AI can detect</div><div class="sub">4 crops, 14 leaf conditions.</div>',
            unsafe_allow_html=True)
groups = {}
for c in classes:
    crop, cond = pretty(c)
    groups.setdefault(crop, []).append(cond)
cards = "".join(
    f'<div class="crop-card"><div class="ic">{ICON[crop]}</div><h4>{crop}</h4><ul>'
    + "".join(f"<li>{'✅' if d == 'Healthy' else '🦠'} {d}</li>" for d in conds) + "</ul></div>"
    for crop, conds in groups.items())
st.markdown(f'<div class="grid">{cards}</div>', unsafe_allow_html=True)

# ---------------- tips ----------------
st.markdown('<div class="sec">Tips for the best result</div><div class="sub">A good photo makes a big difference.</div>',
            unsafe_allow_html=True)
st.markdown("""
<div class="tips">
  <div class="tip">🍃<b>One leaf at a time</b>Keep a single leaf in the photo and let it fill most of the frame.</div>
  <div class="tip">☀️<b>Good, even light</b>Use daylight and avoid strong shadows or very dark photos.</div>
  <div class="tip">🔍<b>Show the spots</b>Make sure the spots or colour changes on the leaf are sharp and in focus.</div>
</div>
<div class="footer">🌿 LeafCare AI · CSE 477 Data Mining Project · East West University<br>
For learning purposes only. Please confirm with an agriculture expert before treating crops.</div>
""", unsafe_allow_html=True)
