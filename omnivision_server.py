#!/usr/bin/env python3
"""
omnivision_server.py — Web UI + REST server for OmniVision Species100
======================================================================
Starts a local Flask server that lets you:
  • Upload any image and see top-5 predictions + confidence bars
  • Run a full validation-set evaluation with per-class accuracy
  • Browse all 100 class names and their category

Usage:
    pip install flask torch torchvision pillow
    python omnivision_server.py --checkpoint checkpoints/best.pt

Then open http://localhost:7860 in your browser.

Optional flags:
    --checkpoint  PATH     path to .pt checkpoint (required for real inference)
    --data-dir    PATH     data root for eval mode  [./data]
    --host        HOST     bind address             [127.0.0.1]
    --port        PORT     port number              [7860]
    --image-size  H W      must match training      [64 64]
    --patch-size  INT      must match training      [8]
    --dim         INT      must match training      [256]
    --depth       INT      must match training      [6]
    --heads       INT      must match training      [4]
"""

import os, sys, io, base64, json, time, math, argparse, importlib.util, traceback
from pathlib import Path
from typing import List, Dict, Optional

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

# ── Flask ─────────────────────────────────────────────────────────────────────
try:
    from flask import Flask, request, jsonify, Response
except ImportError:
    sys.exit("Flask not installed. Run: pip install flask")

# ── Import model from training file ───────────────────────────────────────────
_TRAIN_FILE = Path(__file__).parent / "omnivision_species.py"

def _load_training_module():
    if not _TRAIN_FILE.exists():
        print(f"[warn] '{_TRAIN_FILE}' not found — model unavailable; running in demo mode.")
        return None
    spec = importlib.util.spec_from_file_location("omnivision_species", _TRAIN_FILE)
    mod  = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:
        print(f"[warn] Could not load training module: {e} — running in demo mode.")
        return None
    return mod

_tv = _load_training_module()
OmniVision               = getattr(_tv, "OmniVision",               None)
HybridOmniVision         = getattr(_tv, "HybridOmniVision",         None)
ModelEMA                 = getattr(_tv, "ModelEMA",                 None)
make_species100_datasets = getattr(_tv, "make_species100_datasets",  None)

# ─────────────────────────────────────────────────────────────────────────────
# Class registry — 100 species (matches training label layout)
# ─────────────────────────────────────────────────────────────────────────────
FLOWERS = [
    "Pink Primrose","Hard-leaved Pocket Orchid","Canterbury Bells","Sweet Pea",
    "English Marigold","Tiger Lily","Moon Orchid","Bird of Paradise","Monkshood",
    "Globe Thistle","Snapdragon","Colt's Foot","King Protea","Spear Thistle",
    "Yellow Iris","Globe Flower","Purple Coneflower","Peruvian Lily","Balloon Flower",
    "Giant White Arum Lily","Fire Lily","Pincushion Flower","Fritillary","Red Ginger",
    "Grape Hyacinth","Corn Poppy","Prince of Wales Feathers","Stemless Gentian","Artichoke",
    "Sweet William","Carnation","Garden Phlox","Love in the Mist","Mexican Aster",
    "Alpine Sea Holly","Ruby-lipped Cattleya","Cape Flower","Great Masterwort",
    "Siam Tulip","Lenten Rose",
]  # 40

ANIMALS = [
    "Abyssinian","Bengal","Birman","Bombay","British Shorthair","Egyptian Mau",
    "Maine Coon","Persian","Ragdoll","Russian Blue","Siamese","Sphynx",
    "American Bulldog","American Pit Bull Terrier","Basset Hound","Beagle",
    "Boxer","Chihuahua","English Cocker Spaniel","English Setter",
    "German Shorthaired","Great Pyrenees","Havanese","Japanese Chin","Keeshond",
    "Leonberger","Miniature Pinscher","Newfoundland","Pomeranian","Pug",
    "Saint Bernard","Samoyed","Scottish Terrier","Shiba Inu",
    "Staffordshire Bull Terrier","Wheaten Terrier","Yorkshire Terrier",
]  # 37

BIRDS = [
    "Black-footed Albatross","Laysan Albatross","Sooty Albatross","Groove-billed Ani",
    "Crested Auklet","Least Auklet","Parakeet Auklet","Rhinoceros Auklet",
    "Brewer Blackbird","Red-winged Blackbird","Rusty Blackbird","Yellow-headed Blackbird",
    "Bobolink","Indigo Bunting","Lazuli Bunting","Painted Bunting",
    "Cardinal","Spotted Catbird","Gray Catbird","Yellow-breasted Chat",
    "Eastern Towhee","Chuck-will Widow","Brandt Cormorant",
]  # 23

CLASS_NAMES: List[str] = FLOWERS + ANIMALS + BIRDS  # len == 100

CATEGORY = (
    ["flower"] * 40 +
    ["animal"] * 37 +
    ["bird"]   * 23
)

CATEGORY_COLORS = {"flower": "#a8e6a3", "animal": "#f4c87a", "bird": "#7ab8f4"}
CATEGORY_EMOJIS = {"flower": "🌸", "animal": "🐾", "bird": "🐦"}

assert len(CLASS_NAMES) == 100, f"Expected 100 classes, got {len(CLASS_NAMES)}"

# ─────────────────────────────────────────────────────────────────────────────
# Inference helpers
# ─────────────────────────────────────────────────────────────────────────────
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

def build_inference_transform(image_size):
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

def load_model(args):
    """
    Build and load the correct model class based on --backbone.
      --backbone none          → OmniVision  (scratch, patch-based)
      --backbone efficientnet* → HybridOmniVision (pretrained CNN + transformer)

    Returns (live_model, ema_model_or_None).
    ema_model is preferred for inference when available — it is the smoothed
    shadow copy saved alongside the live weights in the checkpoint.
    """
    use_hybrid = getattr(args, "backbone", "none") != "none"

    # ── Choose class ──────────────────────────────────────────────────────────
    if use_hybrid:
        if HybridOmniVision is None:
            print("[warn] HybridOmniVision not found in training module — falling back to OmniVision.")
            use_hybrid = False
        else:
            cls = HybridOmniVision
    if not use_hybrid:
        if OmniVision is None:
            print("[warn] OmniVision not found — demo mode.")
            return None, None
        cls = OmniVision

    # ── Build model ───────────────────────────────────────────────────────────
    common = dict(
        dim=args.dim, depth=args.depth, heads=args.heads,
        num_classes=100,
        drop_path_rate=getattr(args, "drop_path", 0.0),
    )
    try:
        if use_hybrid:
            model = cls(
                backbone_name=args.backbone,
                image_size=tuple(args.image_size),
                pretrained=False,          # weights come from checkpoint
                **common,
            )
        else:
            model = cls(
                image_size=tuple(args.image_size),
                patch_size=args.patch_size,
                **common,
            )
    except Exception as e:
        print(f"[warn] Model construction failed: {e} — demo mode.")
        return None, None

    # ── Load checkpoint ───────────────────────────────────────────────────────
    ema_model = None
    if args.checkpoint and os.path.isfile(args.checkpoint):
        ck = torch.load(args.checkpoint, map_location=_device)

        # Live weights
        state = ck.get("model", ck)
        try:
            model.load_state_dict(state, strict=False)
            print(f"[ok] Live weights loaded from '{args.checkpoint}'")
        except Exception as e:
            print(f"[warn] Partial weight load: {e}")

        # EMA weights — preferred for inference (more accurate)
        if getattr(args, "use_ema", True) and ck.get("ema") and ModelEMA is not None:
            try:
                ema_obj = ModelEMA(model, decay=0.9999)
                ema_obj.load_state_dict(ck["ema"])
                ema_model = ema_obj.ema.to(_device).eval()
                print(f"[ok] EMA weights loaded — using EMA model for inference")
            except Exception as e:
                print(f"[warn] EMA load failed ({e}) — using live model")
    else:
        print(f"[warn] Checkpoint '{args.checkpoint}' not found — random weights (demo).")

    model = model.to(_device).eval()
    return model, ema_model

@torch.no_grad()
def predict(model, img: Image.Image, transform, device: str, top_k=5) -> List[Dict]:
    img = img.convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)
    logits = model(tensor)
    probs  = F.softmax(logits, dim=-1)[0]
    vals, idxs = probs.topk(min(top_k, 100))
    results = []
    for v, i in zip(vals.tolist(), idxs.tolist()):
        results.append({
            "rank":       len(results) + 1,
            "label":      i,
            "name":       CLASS_NAMES[i],
            "category":   CATEGORY[i],
            "confidence": round(v * 100, 2),
            "color":      CATEGORY_COLORS[CATEGORY[i]],
            "emoji":      CATEGORY_EMOJIS[CATEGORY[i]],
        })
    return results

def image_to_b64(img: Image.Image, max_side=320) -> str:
    img = img.copy()
    img.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()

# ─────────────────────────────────────────────────────────────────────────────
# Embedded HTML UI  (single-file SPA — no external build step)
# ─────────────────────────────────────────────────────────────────────────────
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>OmniVision · Species100</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=JetBrains+Mono:wght@300;400;600&display=swap" rel="stylesheet">
<style>
  :root {
    --bg:        #0b0f0e;
    --surface:   #111815;
    --border:    #1e2e28;
    --green:     #3dffa0;
    --green-dim: #1a7a4a;
    --amber:     #f4c87a;
    --blue:      #7ab8f4;
    --text:      #d4e8df;
    --muted:     #4d6b5c;
    --radius:    12px;
  }
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'JetBrains Mono', monospace;
    font-size: 13px;
    min-height: 100vh;
    overflow-x: hidden;
  }
  /* ── noise overlay ── */
  body::before {
    content:''; position:fixed; inset:0; pointer-events:none; z-index:999;
    background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='0.035'/%3E%3C/svg%3E");
    opacity: 0.4;
  }
  /* ── header ── */
  header {
    padding: 28px 40px 20px;
    border-bottom: 1px solid var(--border);
    display: flex; align-items: baseline; gap: 16px;
  }
  header h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 28px; font-weight: 400;
    color: var(--green);
    letter-spacing: -0.5px;
  }
  header span {
    color: var(--muted); font-size: 11px; letter-spacing: 2px; text-transform: uppercase;
  }
  .status-dot {
    width:8px; height:8px; border-radius:50%; background:var(--green);
    animation: pulse 2s ease-in-out infinite; margin-left: auto;
    box-shadow: 0 0 8px var(--green);
  }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.3} }

  /* ── layout ── */
  main {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0;
    min-height: calc(100vh - 72px);
  }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }

  /* ── panel ── */
  .panel {
    padding: 32px 40px;
    border-right: 1px solid var(--border);
  }
  .panel:last-child { border-right: none; }
  .panel-title {
    font-size: 10px; letter-spacing: 3px; text-transform: uppercase;
    color: var(--muted); margin-bottom: 24px;
  }

  /* ── drop zone ── */
  #drop-zone {
    border: 1.5px dashed var(--green-dim);
    border-radius: var(--radius);
    padding: 40px 24px;
    text-align: center;
    cursor: pointer;
    transition: border-color .2s, background .2s;
    position: relative;
    background: rgba(61,255,160,0.02);
  }
  #drop-zone:hover, #drop-zone.drag-over {
    border-color: var(--green);
    background: rgba(61,255,160,0.06);
  }
  #drop-zone input { position:absolute; inset:0; opacity:0; cursor:pointer; width:100%; height:100%; }
  .drop-icon { font-size: 36px; margin-bottom: 12px; }
  .drop-label { color: var(--muted); line-height:1.7; }
  .drop-label strong { color: var(--green); }

  /* ── preview ── */
  #preview-wrap {
    display:none; margin-top:20px;
    border-radius: var(--radius); overflow: hidden;
    position: relative; border: 1px solid var(--border);
  }
  #preview-wrap img {
    width:100%; display:block; max-height:300px; object-fit:contain;
    background: #0d1511;
  }
  #preview-wrap .img-overlay {
    position:absolute; bottom:0; left:0; right:0;
    background: linear-gradient(transparent, rgba(0,0,0,0.8));
    padding: 12px 14px 10px;
    font-size: 11px; color: var(--muted);
  }

  /* ── classify button ── */
  #classify-btn {
    margin-top: 20px;
    width: 100%;
    padding: 14px;
    background: var(--green);
    color: var(--bg);
    border: none;
    border-radius: var(--radius);
    font-family: 'JetBrains Mono', monospace;
    font-size: 13px; font-weight: 600;
    cursor: pointer;
    letter-spacing: 1px;
    text-transform: uppercase;
    transition: opacity .15s, transform .1s;
    display: none;
  }
  #classify-btn:hover { opacity: 0.88; }
  #classify-btn:active { transform: scale(0.98); }
  #classify-btn.loading { opacity: 0.5; pointer-events: none; }

  /* ── spinner ── */
  .spinner {
    display: inline-block;
    width: 12px; height: 12px;
    border: 2px solid var(--bg);
    border-top-color: transparent;
    border-radius: 50%;
    animation: spin .6s linear infinite;
    margin-right: 8px; vertical-align: middle;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* ── results panel ── */
  #results-panel { display: flex; flex-direction: column; gap: 0; }

  /* ── top prediction hero ── */
  #hero {
    display: none;
    background: rgba(61,255,160,0.04);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 20px 22px;
    margin-bottom: 24px;
  }
  #hero .hero-cat {
    font-size: 10px; letter-spacing:2px; text-transform:uppercase;
    color: var(--muted); margin-bottom: 6px;
  }
  #hero .hero-name {
    font-family: 'DM Serif Display', serif;
    font-size: 26px; color: var(--green);
    letter-spacing: -0.3px;
  }
  #hero .hero-conf {
    margin-top: 8px; font-size: 32px; font-weight: 600;
    letter-spacing: -1px;
  }
  #hero .hero-conf span { font-size: 14px; color: var(--muted); font-weight:300; }

  /* ── top-5 bars ── */
  #bars { display:none; }
  .bar-row {
    display: flex; align-items: center; gap: 10px;
    padding: 10px 0;
    border-bottom: 1px solid var(--border);
    animation: fadeSlide .3s ease both;
  }
  @keyframes fadeSlide { from{opacity:0;transform:translateX(-8px)} to{opacity:1;transform:none} }
  .bar-rank { width:18px; color:var(--muted); font-size:11px; text-align:right; flex-shrink:0; }
  .bar-info { flex:1; min-width:0; }
  .bar-label {
    display:flex; justify-content:space-between; align-items:center;
    margin-bottom: 5px;
  }
  .bar-name { font-size:12px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:180px; }
  .bar-pct  { font-size:12px; font-weight:600; flex-shrink:0; margin-left:8px; }
  .bar-track {
    height: 5px; background: var(--border);
    border-radius: 3px; overflow: hidden;
  }
  .bar-fill {
    height: 100%; border-radius: 3px;
    width: 0; transition: width .6s cubic-bezier(.4,0,.2,1);
  }
  .bar-badge {
    font-size: 9px; padding: 2px 7px; border-radius: 20px;
    letter-spacing:1px; text-transform:uppercase; flex-shrink:0;
    font-weight: 600;
  }

  /* ── tabs ── */
  .tabs {
    display: flex; gap: 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 24px;
  }
  .tab {
    padding: 10px 20px; cursor: pointer; font-size: 11px;
    letter-spacing: 1.5px; text-transform: uppercase; color: var(--muted);
    border-bottom: 2px solid transparent; transition: color .15s, border-color .15s;
    background: none; border-top:none; border-left:none; border-right:none;
    font-family: 'JetBrains Mono', monospace; margin-bottom: -1px;
  }
  .tab.active { color: var(--green); border-bottom-color: var(--green); }
  .tab-content { display: none; }
  .tab-content.active { display: block; }

  /* ── eval section ── */
  #eval-section {}
  #eval-btn {
    padding: 11px 22px;
    border: 1.5px solid var(--green-dim);
    background: transparent; color: var(--green);
    border-radius: var(--radius);
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px; cursor: pointer; letter-spacing: 1px;
    text-transform: uppercase;
    transition: border-color .15s, background .15s;
    margin-bottom: 20px;
  }
  #eval-btn:hover { border-color: var(--green); background: rgba(61,255,160,0.06); }
  #eval-btn.loading { opacity:0.5; pointer-events:none; }

  /* ── accuracy metrics ── */
  .metrics-grid {
    display: grid; grid-template-columns: repeat(3,1fr); gap: 12px;
    margin-bottom: 24px; display:none;
  }
  .metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius); padding: 16px 14px;
    text-align: center;
  }
  .metric-card .m-label { font-size:9px; letter-spacing:2px; text-transform:uppercase; color:var(--muted); margin-bottom:8px; }
  .metric-card .m-val { font-family:'DM Serif Display',serif; font-size:28px; color:var(--green); }
  .metric-card .m-sub { font-size:10px; color:var(--muted); margin-top:3px; }

  /* ── per-class table ── */
  #class-table-wrap { display:none; max-height:340px; overflow-y:auto; }
  #class-table-wrap::-webkit-scrollbar { width:4px; }
  #class-table-wrap::-webkit-scrollbar-track { background:var(--bg); }
  #class-table-wrap::-webkit-scrollbar-thumb { background:var(--border); border-radius:2px; }
  table { width:100%; border-collapse:collapse; }
  th {
    text-align:left; font-size:9px; letter-spacing:2px; text-transform:uppercase;
    color:var(--muted); padding:8px 10px; position:sticky; top:0;
    background:var(--surface); border-bottom:1px solid var(--border);
  }
  td { padding:7px 10px; font-size:11px; border-bottom:1px solid rgba(255,255,255,0.03); }
  tr:hover td { background: rgba(61,255,160,0.03); }
  .acc-bar { display:inline-block; height:3px; background:var(--green); border-radius:2px; vertical-align:middle; margin-right:6px; }

  /* ── classes explorer ── */
  #classes-list {
    display: grid; grid-template-columns: 1fr 1fr; gap: 6px;
    max-height: 400px; overflow-y: auto;
  }
  #classes-list::-webkit-scrollbar { width:4px; }
  #classes-list::-webkit-scrollbar-thumb { background:var(--border); border-radius:2px; }
  .cls-item {
    display:flex; align-items:center; gap:8px;
    padding:6px 10px; border-radius:6px;
    font-size:11px; background: var(--surface);
    border: 1px solid var(--border);
  }
  .cls-num { color:var(--muted); font-size:10px; width:24px; flex-shrink:0; }

  /* ── toast ── */
  #toast {
    position:fixed; bottom:24px; right:24px; z-index:1000;
    background:var(--surface); border:1px solid var(--border);
    border-radius:8px; padding:12px 18px; font-size:12px;
    max-width:300px; opacity:0; transform:translateY(8px);
    transition: opacity .2s, transform .2s; pointer-events:none;
  }
  #toast.show { opacity:1; transform:none; }
  #toast.err { border-color:#f47a7a; color:#f47a7a; }
  #toast.ok  { border-color:var(--green); color:var(--green); }
</style>
</head>
<body>

<header>
  <h1>OmniVision</h1>
  <span id="header-sub">Species · 100 Classes · ViT Linear Attention</span>
  <div class="status-dot" id="status-dot" title="Model ready"></div>
</header>

<main>
  <!-- ── Left: Upload + Classify ─────────────────────────────────────── -->
  <div class="panel">
    <div class="panel-title">Image Classification</div>

    <div id="drop-zone">
      <input type="file" id="file-input" accept="image/*">
      <div class="drop-icon">🔬</div>
      <div class="drop-label">
        <strong>Drop an image here</strong><br>
        or click to browse · jpg, png, webp
      </div>
    </div>

    <div id="preview-wrap">
      <img id="preview-img" src="" alt="preview">
      <div class="img-overlay" id="img-meta"></div>
    </div>

    <button id="classify-btn">Classify Image</button>

    <!-- Results below upload on mobile -->
    <div id="results-panel" style="margin-top:28px">
      <div id="hero">
        <div class="hero-cat" id="hero-cat"></div>
        <div class="hero-name" id="hero-name"></div>
        <div class="hero-conf" id="hero-conf"></div>
      </div>
      <div id="bars"></div>
    </div>
  </div>

  <!-- ── Right: Eval + Classes ───────────────────────────────────────── -->
  <div class="panel">
    <div class="tabs">
      <button class="tab active" data-tab="eval">Evaluation</button>
      <button class="tab" data-tab="classes">All Classes</button>
    </div>

    <!-- Eval tab -->
    <div class="tab-content active" id="tab-eval">
      <div id="eval-section">
        <p style="color:var(--muted);font-size:12px;line-height:1.7;margin-bottom:16px;">
          Run a full pass over the validation split and compute
          top-1 / top-5 accuracy and per-class breakdown.
        </p>
        <button id="eval-btn">▶ Run Validation Eval</button>
        <div class="metrics-grid" id="metrics-grid">
          <div class="metric-card">
            <div class="m-label">Top-1 Acc</div>
            <div class="m-val" id="m-top1">—</div>
            <div class="m-sub">overall</div>
          </div>
          <div class="metric-card">
            <div class="m-label">Top-5 Acc</div>
            <div class="m-val" id="m-top5">—</div>
            <div class="m-sub">overall</div>
          </div>
          <div class="metric-card">
            <div class="m-label">Val Loss</div>
            <div class="m-val" id="m-loss">—</div>
            <div class="m-sub">cross-entropy</div>
          </div>
        </div>
        <div id="class-table-wrap">
          <table id="class-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Class</th>
                <th>Category</th>
                <th>Accuracy</th>
              </tr>
            </thead>
            <tbody id="class-table-body"></tbody>
          </table>
        </div>
        <div id="eval-log" style="color:var(--muted);font-size:11px;line-height:1.8;"></div>
      </div>
    </div>

    <!-- Classes tab -->
    <div class="tab-content" id="tab-classes">
      <div style="display:flex;gap:8px;margin-bottom:14px;flex-wrap:wrap;">
        <button class="filter-btn active" data-filter="all"
          style="padding:5px 14px;border-radius:20px;border:1px solid var(--border);
                 background:var(--green);color:var(--bg);font-family:inherit;
                 font-size:11px;cursor:pointer;letter-spacing:1px;">All</button>
        <button class="filter-btn" data-filter="flower"
          style="padding:5px 14px;border-radius:20px;border:1px solid var(--border);
                 background:transparent;color:var(--muted);font-family:inherit;
                 font-size:11px;cursor:pointer;letter-spacing:1px;">🌸 Flowers</button>
        <button class="filter-btn" data-filter="animal"
          style="padding:5px 14px;border-radius:20px;border:1px solid var(--border);
                 background:transparent;color:var(--muted);font-family:inherit;
                 font-size:11px;cursor:pointer;letter-spacing:1px;">🐾 Animals</button>
        <button class="filter-btn" data-filter="bird"
          style="padding:5px 14px;border-radius:20px;border:1px solid var(--border);
                 background:transparent;color:var(--muted);font-family:inherit;
                 font-size:11px;cursor:pointer;letter-spacing:1px;">🐦 Birds</button>
      </div>
      <div id="classes-list"></div>
    </div>
  </div>
</main>

<div id="toast"></div>

<script>
// ── Data from server ───────────────────────────────────────────────────────
const CLASS_NAMES = __CLASS_NAMES_JSON__;
const CATEGORY    = __CATEGORY_JSON__;
const CAT_COLORS  = { flower:"#a8e6a3", animal:"#f4c87a", bird:"#7ab8f4" };
const CAT_EMOJIS  = { flower:"🌸", animal:"🐾", bird:"🐦" };

// ── Tabs ──────────────────────────────────────────────────────────────────
document.querySelectorAll('.tab').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(t=>t.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(t=>t.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
  });
});

// ── Build classes list ────────────────────────────────────────────────────
const classesList = document.getElementById('classes-list');
function buildClassList(filter='all') {
  classesList.innerHTML = '';
  CLASS_NAMES.forEach((name, i) => {
    const cat = CATEGORY[i];
    if (filter !== 'all' && cat !== filter) return;
    const div = document.createElement('div');
    div.className = 'cls-item';
    div.innerHTML = `<span class="cls-num">${i}</span>
      <span style="color:${CAT_COLORS[cat]}">${CAT_EMOJIS[cat]}</span>
      <span>${name}</span>`;
    classesList.appendChild(div);
  });
}
buildClassList();

document.querySelectorAll('.filter-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.filter-btn').forEach(b => {
      b.style.background = 'transparent';
      b.style.color = 'var(--muted)';
    });
    btn.style.background = 'var(--green)';
    btn.style.color = 'var(--bg)';
    buildClassList(btn.dataset.filter);
  });
});

// ── Toast ─────────────────────────────────────────────────────────────────
function toast(msg, type='ok') {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.className = 'show ' + type;
  clearTimeout(el._t);
  el._t = setTimeout(() => { el.className = ''; }, 3200);
}

// ── Drop-zone drag events ──────────────────────────────────────────────────
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
let currentFile = null;

dropZone.addEventListener('dragover', e => {
  e.preventDefault(); dropZone.classList.add('drag-over');
});
['dragleave','drop'].forEach(ev =>
  dropZone.addEventListener(ev, e => {
    e.preventDefault(); dropZone.classList.remove('drag-over');
    if (ev === 'drop' && e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]);
  })
);
fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) loadFile(fileInput.files[0]);
});

function loadFile(file) {
  if (!file.type.startsWith('image/')) { toast('Please drop an image file', 'err'); return; }
  currentFile = file;
  const reader = new FileReader();
  reader.onload = e => {
    const img = document.getElementById('preview-img');
    img.src = e.target.result;
    document.getElementById('img-meta').textContent =
      `${file.name}  ·  ${(file.size/1024).toFixed(1)} KB`;
    document.getElementById('preview-wrap').style.display = 'block';
    document.getElementById('classify-btn').style.display = 'block';
    // Clear old results
    document.getElementById('hero').style.display = 'none';
    document.getElementById('bars').style.display = 'none';
    document.getElementById('bars').innerHTML = '';
  };
  reader.readAsDataURL(file);
}

// ── Classify ──────────────────────────────────────────────────────────────
document.getElementById('classify-btn').addEventListener('click', async () => {
  if (!currentFile) return;
  const btn = document.getElementById('classify-btn');
  btn.classList.add('loading');
  btn.innerHTML = '<span class="spinner"></span>Classifying…';

  const fd = new FormData();
  fd.append('image', currentFile);
  try {
    const res = await fetch('/predict', { method:'POST', body:fd });
    const data = await res.json();
    if (!res.ok) { toast(data.error || 'Server error', 'err'); return; }
    renderResults(data.predictions);
  } catch(e) {
    toast('Connection error — is the server running?', 'err');
  } finally {
    btn.classList.remove('loading');
    btn.innerHTML = 'Classify Image';
  }
});

function renderResults(preds) {
  if (!preds || !preds.length) return;
  const top = preds[0];

  // Hero
  const hero = document.getElementById('hero');
  hero.style.display = 'block';
  document.getElementById('hero-cat').textContent =
    `${CAT_EMOJIS[top.category]}  ${top.category.toUpperCase()}  ·  rank #1`;
  document.getElementById('hero-name').textContent = top.name;
  document.getElementById('hero-conf').innerHTML =
    `${top.confidence.toFixed(1)}<span>%  confidence</span>`;
  hero.style.borderColor = CAT_COLORS[top.category] + '55';

  // Bars
  const barsEl = document.getElementById('bars');
  barsEl.style.display = 'block';
  barsEl.innerHTML = '<div class="panel-title" style="margin-bottom:16px">Top-5 Predictions</div>';

  preds.forEach((p, idx) => {
    const row = document.createElement('div');
    row.className = 'bar-row';
    row.style.animationDelay = (idx * 0.08) + 's';
    const color = CAT_COLORS[p.category];
    row.innerHTML = `
      <div class="bar-rank">${p.rank}</div>
      <div class="bar-info">
        <div class="bar-label">
          <span class="bar-name">${p.emoji} ${p.name}</span>
          <span class="bar-pct" style="color:${color}">${p.confidence.toFixed(1)}%</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" id="fill-${idx}" style="background:${color}"></div>
        </div>
      </div>
      <div class="bar-badge" style="background:${color}22;color:${color}">${p.category}</div>
    `;
    barsEl.appendChild(row);
    // animate
    requestAnimationFrame(() => {
      setTimeout(() => {
        document.getElementById(`fill-${idx}`).style.width = p.confidence + '%';
      }, 60 + idx * 80);
    });
  });

  toast(`Predicted: ${top.name} (${top.confidence.toFixed(1)}%)`, 'ok');
}

// ── Eval ──────────────────────────────────────────────────────────────────
document.getElementById('eval-btn').addEventListener('click', async () => {
  const btn = document.getElementById('eval-btn');
  const log = document.getElementById('eval-log');
  btn.classList.add('loading');
  btn.innerHTML = '<span class="spinner"></span>Running eval…';
  log.textContent = 'Evaluating validation set — this may take a few minutes…';

  try {
    const res = await fetch('/eval');
    const data = await res.json();
    if (!res.ok) { toast(data.error || 'Eval failed', 'err'); return; }
    renderEval(data);
  } catch(e) {
    toast('Eval error — check server console', 'err');
    log.textContent = 'Error: ' + e.message;
  } finally {
    btn.classList.remove('loading');
    btn.innerHTML = '▶ Run Validation Eval';
  }
});

function renderEval(data) {
  // Metric cards
  const grid = document.getElementById('metrics-grid');
  grid.style.display = 'grid';
  document.getElementById('m-top1').textContent =
    (data.top1 * 100).toFixed(1) + '%';
  document.getElementById('m-top5').textContent =
    (data.top5 * 100).toFixed(1) + '%';
  document.getElementById('m-loss').textContent =
    data.loss.toFixed(3);

  // Per-class table
  if (data.per_class && data.per_class.length) {
    const wrap = document.getElementById('class-table-wrap');
    const tbody = document.getElementById('class-table-body');
    wrap.style.display = 'block';
    tbody.innerHTML = '';
    data.per_class.forEach(row => {
      const cat = CATEGORY[row.label];
      const color = CAT_COLORS[cat];
      const pct = (row.acc * 100).toFixed(0);
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td style="color:var(--muted)">${row.label}</td>
        <td>${CLASS_NAMES[row.label]}</td>
        <td><span style="color:${color}">${CAT_EMOJIS[cat]} ${cat}</span></td>
        <td>
          <span class="acc-bar" style="width:${pct * 0.7}px;background:${color}"></span>
          ${pct}%
        </td>`;
      tbody.appendChild(tr);
    });
  }
  document.getElementById('eval-log').textContent = '';
  toast(`Eval complete · top-1 ${(data.top1*100).toFixed(1)}%`, 'ok');
}

// ── Status ping ──────────────────────────────────────────────────────────
async function pingStatus() {
  try {
    const r = await fetch('/status');
    const d = await r.json();
    const dot = document.getElementById('status-dot');
    const backbone = d.backbone && d.backbone !== 'none' ? d.backbone : 'scratch';
    const ema      = d.ema_loaded ? ' · EMA ✓' : '';
    if (d.model_loaded) {
      dot.style.background = 'var(--green)';
      dot.style.boxShadow  = '0 0 8px var(--green)';
      dot.title = `Model ready · ${d.device} · ${backbone}${ema}`;
    } else {
      dot.style.background = 'var(--amber)';
      dot.style.boxShadow  = '0 0 8px var(--amber)';
      dot.title = 'Demo mode — no checkpoint loaded';
    }
    // Surface backbone + EMA in the header subtitle
    const sub = document.getElementById('header-sub');
    if (sub) {
      sub.textContent = `Species · 100 Classes · ${backbone}${ema}`;
    }
  } catch {}
}
pingStatus();
</script>
</body>
</html>
"""

# ─────────────────────────────────────────────────────────────────────────────
# Flask app
# ─────────────────────────────────────────────────────────────────────────────
app   = Flask(__name__)
_model       = None   # live model
_ema_model   = None   # EMA shadow — preferred for inference when available
_transform   = None
_device      = "cpu"
_args_global = None

def _infer_model():
    """Return EMA model if loaded, else live model."""
    return _ema_model if _ema_model is not None else _model

@app.route("/")
def index():
    page = HTML_PAGE \
        .replace("__CLASS_NAMES_JSON__", json.dumps(CLASS_NAMES)) \
        .replace("__CATEGORY_JSON__",    json.dumps(CATEGORY))
    return Response(page, mimetype="text/html")

@app.route("/status")
def status():
    args = _args_global
    return jsonify({
        "model_loaded": _model is not None,
        "ema_loaded":   _ema_model is not None,
        "device":       _device,
        "num_classes":  100,
        "backbone":     getattr(args, "backbone", "none"),
        "image_size":   getattr(args, "image_size", [224, 224]),
        "dim":          getattr(args, "dim", 256),
        "depth":        getattr(args, "depth", 6),
        "drop_path":    getattr(args, "drop_path", 0.0),
    })

@app.route("/predict", methods=["POST"])
def predict_route():
    if "image" not in request.files:
        return jsonify({"error": "No image field in request"}), 400
    f = request.files["image"]
    try:
        img = Image.open(f.stream).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Cannot open image: {e}"}), 400

    if _model is None:
        # Demo mode — plausible random predictions
        import random
        idxs = random.sample(range(100), 5)
        raw_confs = sorted([random.uniform(5, 80) for _ in range(5)], reverse=True)
        total = sum(raw_confs)
        preds = []
        for rank, (i, c) in enumerate(zip(idxs, raw_confs), 1):
            cat = CATEGORY[i]
            preds.append({
                "rank": rank, "label": i,
                "name": CLASS_NAMES[i], "category": cat,
                "confidence": round(c / total * 100, 2),
                "color": CATEGORY_COLORS[cat], "emoji": CATEGORY_EMOJIS[cat],
            })
        return jsonify({"predictions": preds, "demo": True})

    # Use EMA model for inference when available (more accurate)
    preds = predict(_infer_model(), img, _transform, _device, top_k=5)
    return jsonify({"predictions": preds, "ema": _ema_model is not None})

@app.route("/eval")
def eval_route():
    if _model is None or make_species100_datasets is None:
        return jsonify({"error": "Model or dataset not available (demo mode)"}), 503
    args = _args_global
    # Prefer EMA model for evaluation — matches training-time eval behaviour
    eval_m = _infer_model()
    try:
        from torch.utils.data import DataLoader as DL
        _, val_ds, _ = make_species100_datasets(args.data_dir, image_size=tuple(args.image_size))
        loader = DL(val_ds, batch_size=64, num_workers=0, pin_memory=False)

        tot_loss = tot1 = tot5 = 0.0
        total = 0
        per_class_correct = [0] * 100
        per_class_total   = [0] * 100

        eval_m.eval()
        with torch.no_grad():
            for imgs, labels in loader:
                imgs, labels = imgs.to(_device), labels.to(_device)
                logits = eval_m(imgs)
                loss   = F.cross_entropy(logits, labels).item()
                bs     = imgs.size(0)
                tot_loss += loss * bs
                total    += bs

                _, top1_pred = logits.topk(1, dim=1)
                _, top5_pred = logits.topk(min(5, logits.size(1)), dim=1)
                tot1 += top1_pred.squeeze(1).eq(labels).sum().item()
                tot5 += top5_pred.eq(labels.unsqueeze(1)).any(dim=1).sum().item()

                for gt, p1 in zip(labels.tolist(), top1_pred.squeeze(1).tolist()):
                    per_class_total[gt]   += 1
                    per_class_correct[gt] += int(gt == p1)

        per_class = []
        for i in range(100):
            if per_class_total[i] > 0:
                per_class.append({
                    "label": i,
                    "acc":   per_class_correct[i] / per_class_total[i],
                    "n":     per_class_total[i],
                })
        per_class.sort(key=lambda x: x["acc"], reverse=True)

        return jsonify({
            "top1":      tot1 / max(total, 1),
            "top5":      tot5 / max(total, 1),
            "loss":      tot_loss / max(total, 1),
            "per_class": per_class,
            "ema_used":  _ema_model is not None,
            "backbone":  getattr(args, "backbone", "none"),
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="OmniVision Species100 — inference server")
    # Checkpoint
    p.add_argument("--checkpoint",   type=str,   default=None,
                   help="Path to .pt checkpoint (best.pt or last.pt)")
    p.add_argument("--data-dir",     type=str,   default="./data",
                   help="Data root for /eval endpoint")
    # Server
    p.add_argument("--host",         type=str,   default="127.0.0.1")
    p.add_argument("--port",         type=int,   default=7860)
    # Architecture — must match training args exactly
    p.add_argument("--backbone",     type=str,   default="none",
                   choices=["none", "efficientnet_b0", "efficientnet_b2",
                             "convnext_tiny", "resnet50"],
                   help="'none' = scratch OmniVision.  "
                        "Must match --backbone used during training.")
    p.add_argument("--image-size",   type=int,   nargs=2, default=[224, 224])
    p.add_argument("--patch-size",   type=int,   default=16,
                   help="Patch size (ignored when --backbone != none)")
    p.add_argument("--dim",          type=int,   default=384)
    p.add_argument("--depth",        type=int,   default=6)
    p.add_argument("--heads",        type=int,   default=6)
    p.add_argument("--drop-path",    type=float, default=0.0,
                   help="DropPath rate used at training (needed to reconstruct model)")
    # EMA
    p.add_argument("--use-ema",      action="store_true", default=True,
                   help="Load EMA weights from checkpoint if present (recommended)")
    p.add_argument("--no-ema",       dest="use_ema", action="store_false")
    return p.parse_args()

def main():
    global _model, _ema_model, _transform, _device, _args_global
    args         = parse_args()
    _args_global = args
    _device      = "cuda" if torch.cuda.is_available() else "cpu"
    _transform   = build_inference_transform(tuple(args.image_size))
    _model, _ema_model = load_model(args)

    backbone_str  = args.backbone if args.backbone != "none" else "scratch (OmniVision)"
    infer_str     = "EMA ✓" if _ema_model else ("live weights" if _model else "demo mode")
    model_ok      = _model is not None

    print(f"""
╔═══════════════════════════════════════════════════════╗
║      OmniVision · Species100 · Inference Server      ║
╠═══════════════════════════════════════════════════════╣
║  Open →   http://{args.host}:{args.port:<33}║
║  Device : {_device:<44}║
║  Backbone: {backbone_str:<43}║
║  Weights : {infer_str:<43}║
║  Image  : {str(tuple(args.image_size)):<44}║
║  Dim/D/H: {args.dim}/{args.depth}/{args.heads:<41}║
╚═══════════════════════════════════════════════════════╝
""", flush=True)

    app.run(host=args.host, port=args.port, debug=False, threaded=True)

if __name__ == "__main__":
    main()