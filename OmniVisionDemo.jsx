import { useState, useRef, useCallback } from "react";

const CLASS_NAMES = [
  "Pink Primrose","Hard-leaved Pocket Orchid","Canterbury Bells","Sweet Pea",
  "English Marigold","Tiger Lily","Moon Orchid","Bird of Paradise","Monkshood",
  "Globe Thistle","Snapdragon","Colt's Foot","King Protea","Spear Thistle",
  "Yellow Iris","Globe Flower","Purple Coneflower","Peruvian Lily","Balloon Flower",
  "Giant White Arum Lily","Fire Lily","Pincushion Flower","Fritillary","Red Ginger",
  "Grape Hyacinth","Corn Poppy","Prince of Wales Feathers","Stemless Gentian","Artichoke",
  "Sweet William","Carnation","Garden Phlox","Love in the Mist","Mexican Aster",
  "Alpine Sea Holly","Ruby-lipped Cattleya","Cape Flower","Great Masterwort",
  "Siam Tulip","Lenten Rose",
  "Abyssinian","Bengal","Birman","Bombay","British Shorthair","Egyptian Mau",
  "Maine Coon","Persian","Ragdoll","Russian Blue","Siamese","Sphynx",
  "American Bulldog","American Pit Bull Terrier","Basset Hound","Beagle",
  "Boxer","Chihuahua","English Cocker Spaniel","English Setter",
  "German Shorthaired","Great Pyrenees","Havanese","Japanese Chin","Keeshond",
  "Leonberger","Miniature Pinscher","Newfoundland","Pomeranian","Pug",
  "Saint Bernard","Samoyed","Scottish Terrier","Shiba Inu",
  "Staffordshire Bull Terrier","Wheaten Terrier","Yorkshire Terrier",
  "Black-footed Albatross","Laysan Albatross","Sooty Albatross","Groove-billed Ani",
  "Crested Auklet","Least Auklet","Parakeet Auklet","Rhinoceros Auklet",
  "Brewer Blackbird","Red-winged Blackbird","Rusty Blackbird","Yellow-headed Blackbird",
  "Bobolink","Indigo Bunting","Lazuli Bunting","Painted Bunting",
  "Cardinal","Spotted Catbird","Gray Catbird","Yellow-breasted Chat",
  "Eastern Towhee","Chuck-will Widow","Brandt Cormorant",
];

const CATEGORY = [
  ...Array(40).fill("flower"),
  ...Array(37).fill("animal"),
  ...Array(23).fill("bird"),
];

const CAT = {
  flower: { color: "#a8e6a3", bg: "rgba(168,230,163,0.12)", emoji: "🌸", label: "Flower" },
  animal: { color: "#f4c87a", bg: "rgba(244,200,122,0.12)", emoji: "🐾", label: "Animal" },
  bird:   { color: "#7ab8f4", bg: "rgba(122,184,244,0.12)", emoji: "🐦", label: "Bird"   },
};

// Simulated model inference — deterministic from image name
function mockPredict(filename) {
  const seed = [...(filename || "x")].reduce((a, c) => a + c.charCodeAt(0), 0);
  const top = (seed * 37 + 13) % 100;
  const results = [];
  const used = new Set([top]);
  results.push({ label: top, conf: 62 + (seed % 28) });
  let s = seed;
  while (results.length < 5) {
    s = (s * 1664525 + 1013904223) & 0xffffffff;
    const idx = Math.abs(s) % 100;
    if (!used.has(idx)) { used.add(idx); results.push({ label: idx, conf: 0 }); }
  }
  // assign declining confidences
  const remaining = 100 - results[0].conf;
  const weights = [0.42, 0.25, 0.18, 0.10, 0.05];
  for (let i = 1; i < 5; i++) results[i].conf = Math.round(remaining * weights[i - 1]);
  return results.map((r, i) => ({
    rank: i + 1,
    label: r.label,
    name: CLASS_NAMES[r.label],
    category: CATEGORY[r.label],
    confidence: r.conf,
  }));
}

// Mock eval stats
const MOCK_EVAL = {
  top1: 0.743, top5: 0.941, loss: 0.872,
  per_class: CLASS_NAMES.map((_, i) => ({
    label: i,
    acc: 0.55 + Math.sin(i * 1.37) * 0.35,
    n: 20 + (i % 15),
  })).sort((a, b) => b.acc - a.acc),
};

// ── Sub-components ────────────────────────────────────────────────────────────
function ConfBar({ pct, color, delay }) {
  const [w, setW] = useState(0);
  const timerRef = useRef();
  const ref = useCallback(node => {
    if (!node) return;
    clearTimeout(timerRef.current);
    timerRef.current = setTimeout(() => setW(pct), delay);
  }, [pct, delay]);
  return (
    <div ref={ref} style={{
      height: 5, background: "rgba(255,255,255,0.07)",
      borderRadius: 3, overflow: "hidden",
    }}>
      <div style={{
        height: "100%", width: `${w}%`, background: color,
        borderRadius: 3, transition: "width 0.65s cubic-bezier(.4,0,.2,1)",
      }} />
    </div>
  );
}

function PredictionCard({ pred, rank }) {
  const cat = CAT[pred.category];
  return (
    <div style={{
      display: "flex", alignItems: "center", gap: 10,
      padding: "11px 0",
      borderBottom: "1px solid rgba(255,255,255,0.05)",
      animation: `fadeSlide 0.3s ${rank * 0.07}s both`,
    }}>
      <div style={{ width: 18, textAlign: "right", color: "#4d6b5c", fontSize: 11, flexShrink: 0 }}>
        {rank}
      </div>
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 5, alignItems: "center" }}>
          <span style={{ fontSize: 12, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis", maxWidth: 180 }}>
            {cat.emoji} {pred.name}
          </span>
          <span style={{ fontSize: 12, fontWeight: 600, color: cat.color, flexShrink: 0, marginLeft: 8 }}>
            {pred.confidence.toFixed(1)}%
          </span>
        </div>
        <ConfBar pct={pred.confidence} color={cat.color} delay={80 + rank * 80} />
      </div>
      <div style={{
        fontSize: 9, padding: "2px 8px", borderRadius: 20,
        background: cat.bg, color: cat.color,
        letterSpacing: "1px", textTransform: "uppercase", fontWeight: 600, flexShrink: 0,
      }}>
        {cat.label}
      </div>
    </div>
  );
}

function ClassExplorer() {
  const [filter, setFilter] = useState("all");
  const filtered = CLASS_NAMES
    .map((n, i) => ({ name: n, label: i, category: CATEGORY[i] }))
    .filter(x => filter === "all" || x.category === filter);

  return (
    <div>
      <div style={{ display: "flex", gap: 8, marginBottom: 14, flexWrap: "wrap" }}>
        {[["all","All","#3dffa0"],["flower","🌸 Flowers","#a8e6a3"],
          ["animal","🐾 Animals","#f4c87a"],["bird","🐦 Birds","#7ab8f4"]].map(([f, label, col]) => (
          <button key={f} onClick={() => setFilter(f)} style={{
            padding: "5px 14px", borderRadius: 20, border: "1px solid",
            borderColor: filter === f ? col : "rgba(255,255,255,0.1)",
            background: filter === f ? col : "transparent",
            color: filter === f ? "#0b0f0e" : "#4d6b5c",
            fontFamily: "inherit", fontSize: 11, cursor: "pointer", letterSpacing: "1px",
            transition: "all .15s",
          }}>{label}</button>
        ))}
      </div>
      <div style={{
        display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6,
        maxHeight: 360, overflowY: "auto", paddingRight: 4,
      }}>
        {filtered.map(x => {
          const cat = CAT[x.category];
          return (
            <div key={x.label} style={{
              display: "flex", alignItems: "center", gap: 8,
              padding: "6px 10px", borderRadius: 6, fontSize: 11,
              background: "rgba(255,255,255,0.025)",
              border: "1px solid rgba(255,255,255,0.05)",
            }}>
              <span style={{ color: "#4d6b5c", fontSize: 10, width: 24, flexShrink: 0 }}>{x.label}</span>
              <span style={{ color: cat.color }}>{cat.emoji}</span>
              <span>{x.name}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function EvalPanel() {
  const [state, setState] = useState("idle"); // idle | running | done
  const [data, setData] = useState(null);

  const runEval = () => {
    setState("running");
    setTimeout(() => { setState("done"); setData(MOCK_EVAL); }, 1800);
  };

  return (
    <div>
      <p style={{ color: "#4d6b5c", fontSize: 12, lineHeight: 1.7, marginBottom: 16 }}>
        Run a full pass over the validation split and compute top-1 / top-5
        accuracy and per-class breakdown.
      </p>
      <button onClick={runEval} disabled={state === "running"} style={{
        padding: "11px 22px", border: "1.5px solid",
        borderColor: state === "running" ? "#4d6b5c" : "#1a7a4a",
        background: "transparent", color: "#3dffa0",
        borderRadius: 12, fontFamily: "inherit", fontSize: 12, cursor: "pointer",
        letterSpacing: "1px", textTransform: "uppercase", opacity: state === "running" ? 0.5 : 1,
        marginBottom: 20, display: "flex", alignItems: "center", gap: 8,
      }}>
        {state === "running" ? (
          <><span style={{
            display: "inline-block", width: 12, height: 12,
            border: "2px solid #3dffa0", borderTopColor: "transparent",
            borderRadius: "50%", animation: "spin .6s linear infinite",
          }} /> Running…</>
        ) : "▶ Run Validation Eval"}
      </button>

      {state === "done" && data && (
        <>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3,1fr)", gap: 12, marginBottom: 24 }}>
            {[
              ["Top-1 Acc", (data.top1 * 100).toFixed(1) + "%", "overall"],
              ["Top-5 Acc", (data.top5 * 100).toFixed(1) + "%", "overall"],
              ["Val Loss",  data.loss.toFixed(3), "cross-entropy"],
            ].map(([label, val, sub]) => (
              <div key={label} style={{
                background: "rgba(255,255,255,0.025)",
                border: "1px solid rgba(255,255,255,0.07)",
                borderRadius: 12, padding: "16px 14px", textAlign: "center",
              }}>
                <div style={{ fontSize: 9, letterSpacing: "2px", textTransform: "uppercase", color: "#4d6b5c", marginBottom: 8 }}>{label}</div>
                <div style={{ fontFamily: "'Georgia', serif", fontSize: 28, color: "#3dffa0" }}>{val}</div>
                <div style={{ fontSize: 10, color: "#4d6b5c", marginTop: 3 }}>{sub}</div>
              </div>
            ))}
          </div>

          <div style={{ fontSize: 10, letterSpacing: "2px", textTransform: "uppercase", color: "#4d6b5c", marginBottom: 12 }}>
            Per-Class Accuracy
          </div>
          <div style={{ maxHeight: 280, overflowY: "auto", paddingRight: 4 }}>
            <table style={{ width: "100%", borderCollapse: "collapse" }}>
              <thead>
                <tr>
                  {["#","Class","Category","Accuracy"].map(h => (
                    <th key={h} style={{
                      textAlign: "left", fontSize: 9, letterSpacing: "2px",
                      textTransform: "uppercase", color: "#4d6b5c", padding: "8px 10px",
                      position: "sticky", top: 0, background: "#0b0f0e",
                      borderBottom: "1px solid rgba(255,255,255,0.07)",
                    }}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {data.per_class.map(row => {
                  const cat = CAT[CATEGORY[row.label]];
                  const pct = Math.max(0, Math.min(100, row.acc * 100));
                  return (
                    <tr key={row.label}>
                      <td style={{ padding: "7px 10px", fontSize: 11, color: "#4d6b5c" }}>{row.label}</td>
                      <td style={{ padding: "7px 10px", fontSize: 11 }}>{CLASS_NAMES[row.label]}</td>
                      <td style={{ padding: "7px 10px", fontSize: 11, color: cat.color }}>{cat.emoji} {cat.label}</td>
                      <td style={{ padding: "7px 10px", fontSize: 11 }}>
                        <span style={{
                          display: "inline-block", height: 3, width: pct * 0.7,
                          background: cat.color, borderRadius: 2, verticalAlign: "middle", marginRight: 6,
                        }} />
                        {pct.toFixed(0)}%
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}

// ── Main App ──────────────────────────────────────────────────────────────────
export default function App() {
  const [tab, setTab] = useState("classify");
  const [imgSrc, setImgSrc] = useState(null);
  const [imgName, setImgName] = useState("");
  const [predictions, setPredictions] = useState(null);
  const [classifying, setClassifying] = useState(false);
  const [dragging, setDragging] = useState(false);
  const fileInputRef = useRef();

  const handleFile = (file) => {
    if (!file || !file.type.startsWith("image/")) return;
    const reader = new FileReader();
    reader.onload = e => {
      setImgSrc(e.target.result);
      setImgName(file.name);
      setPredictions(null);
    };
    reader.readAsDataURL(file);
  };

  const classify = () => {
    if (!imgName) return;
    setClassifying(true);
    setPredictions(null);
    setTimeout(() => {
      setPredictions(mockPredict(imgName));
      setClassifying(false);
    }, 900);
  };

  const top = predictions?.[0];

  return (
    <div style={{
      background: "#0b0f0e", color: "#d4e8df",
      fontFamily: "'JetBrains Mono', 'Courier New', monospace",
      fontSize: 13, minHeight: "100vh",
    }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=JetBrains+Mono:wght@300;400;600&display=swap');
        @keyframes fadeSlide { from{opacity:0;transform:translateX(-8px)} to{opacity:1;transform:none} }
        @keyframes spin { to{transform:rotate(360deg)} }
        @keyframes ping { 0%,100%{opacity:1} 50%{opacity:.3} }
        * { box-sizing:border-box; margin:0; padding:0; }
        ::-webkit-scrollbar { width:4px; }
        ::-webkit-scrollbar-track { background:transparent; }
        ::-webkit-scrollbar-thumb { background:rgba(255,255,255,0.1); border-radius:2px; }
      `}</style>

      {/* Header */}
      <div style={{
        padding: "22px 32px 18px",
        borderBottom: "1px solid rgba(255,255,255,0.06)",
        display: "flex", alignItems: "center", gap: 14,
      }}>
        <span style={{
          fontFamily: "'DM Serif Display', serif",
          fontSize: 26, color: "#3dffa0", letterSpacing: "-0.3px",
        }}>OmniVision</span>
        <span style={{ color: "#4d6b5c", fontSize: 10, letterSpacing: "2.5px", textTransform: "uppercase" }}>
          Species · 100 Classes
        </span>
        <div style={{ marginLeft: "auto", display: "flex", alignItems: "center", gap: 8 }}>
          <div style={{
            width: 7, height: 7, borderRadius: "50%", background: "#3dffa0",
            boxShadow: "0 0 8px #3dffa0", animation: "ping 2s ease-in-out infinite",
          }} />
          <span style={{ fontSize: 10, color: "#4d6b5c" }}>DEMO MODE</span>
        </div>
      </div>

      {/* Tabs */}
      <div style={{
        display: "flex", borderBottom: "1px solid rgba(255,255,255,0.06)",
        padding: "0 32px",
      }}>
        {[["classify","Classify Image"],["eval","Evaluation"],["classes","All 100 Classes"]].map(([id, label]) => (
          <button key={id} onClick={() => setTab(id)} style={{
            padding: "11px 18px", background: "none",
            border: "none", borderBottom: "2px solid",
            borderBottomColor: tab === id ? "#3dffa0" : "transparent",
            color: tab === id ? "#3dffa0" : "#4d6b5c",
            fontFamily: "inherit", fontSize: 11, cursor: "pointer",
            letterSpacing: "1.5px", textTransform: "uppercase",
            marginBottom: -1, transition: "color .15s, border-color .15s",
          }}>{label}</button>
        ))}
      </div>

      <div style={{ padding: 32 }}>

        {/* ── Classify tab ──────────────────────────────────────────── */}
        {tab === "classify" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 40, maxWidth: 900 }}>
            {/* Left: upload */}
            <div>
              <div
                onDragOver={e => { e.preventDefault(); setDragging(true); }}
                onDragLeave={() => setDragging(false)}
                onDrop={e => { e.preventDefault(); setDragging(false); handleFile(e.dataTransfer.files[0]); }}
                onClick={() => fileInputRef.current?.click()}
                style={{
                  border: `1.5px dashed ${dragging ? "#3dffa0" : "#1a7a4a"}`,
                  borderRadius: 12, padding: "36px 20px", textAlign: "center",
                  cursor: "pointer", transition: "border-color .2s, background .2s",
                  background: dragging ? "rgba(61,255,160,0.06)" : "rgba(61,255,160,0.02)",
                }}
              >
                <input
                  ref={fileInputRef} type="file" accept="image/*"
                  style={{ display: "none" }}
                  onChange={e => handleFile(e.target.files[0])}
                />
                <div style={{ fontSize: 34, marginBottom: 10 }}>🔬</div>
                <div style={{ color: "#4d6b5c", lineHeight: 1.8, fontSize: 12 }}>
                  <strong style={{ color: "#3dffa0" }}>Drop an image here</strong><br />
                  or click to browse · jpg, png, webp
                </div>
              </div>

              {imgSrc && (
                <div style={{
                  marginTop: 16, borderRadius: 10, overflow: "hidden",
                  border: "1px solid rgba(255,255,255,0.07)", position: "relative",
                }}>
                  <img src={imgSrc} alt="preview" style={{
                    width: "100%", maxHeight: 260, objectFit: "contain",
                    display: "block", background: "#0d1511",
                  }} />
                  <div style={{
                    position: "absolute", bottom: 0, left: 0, right: 0,
                    background: "linear-gradient(transparent,rgba(0,0,0,0.75))",
                    padding: "12px 12px 8px", fontSize: 10, color: "#4d6b5c",
                  }}>
                    {imgName}
                  </div>
                </div>
              )}

              {imgSrc && (
                <button onClick={classify} disabled={classifying} style={{
                  marginTop: 14, width: "100%", padding: 14,
                  background: "#3dffa0", color: "#0b0f0e",
                  border: "none", borderRadius: 10, fontFamily: "inherit",
                  fontSize: 13, fontWeight: 600, cursor: "pointer",
                  letterSpacing: "1px", textTransform: "uppercase",
                  opacity: classifying ? 0.5 : 1, transition: "opacity .15s",
                  display: "flex", alignItems: "center", justifyContent: "center", gap: 8,
                }}>
                  {classifying ? (
                    <><span style={{
                      width: 13, height: 13, border: "2px solid #0b0f0e",
                      borderTopColor: "transparent", borderRadius: "50%",
                      animation: "spin .6s linear infinite",
                    }} />Classifying…</>
                  ) : "Classify Image"}
                </button>
              )}
            </div>

            {/* Right: results */}
            <div>
              {!predictions && !classifying && (
                <div style={{
                  height: "100%", display: "flex", alignItems: "center",
                  justifyContent: "center", color: "#4d6b5c", fontSize: 12,
                  flexDirection: "column", gap: 10, minHeight: 200,
                }}>
                  <span style={{ fontSize: 28 }}>🌿</span>
                  Upload an image and click Classify
                </div>
              )}

              {predictions && top && (
                <>
                  {/* Hero */}
                  <div style={{
                    background: CAT[top.category].bg,
                    border: `1px solid ${CAT[top.category].color}33`,
                    borderRadius: 12, padding: "18px 20px", marginBottom: 20,
                    animation: "fadeSlide .3s ease both",
                  }}>
                    <div style={{ fontSize: 10, letterSpacing: "2px", textTransform: "uppercase", color: "#4d6b5c", marginBottom: 5 }}>
                      {CAT[top.category].emoji}  {top.category.toUpperCase()}  · RANK #1
                    </div>
                    <div style={{ fontFamily: "'DM Serif Display', serif", fontSize: 24, color: CAT[top.category].color, letterSpacing: "-0.3px" }}>
                      {top.name}
                    </div>
                    <div style={{ marginTop: 8, fontSize: 30, fontWeight: 600, letterSpacing: "-1px" }}>
                      {top.confidence.toFixed(1)}
                      <span style={{ fontSize: 13, color: "#4d6b5c", fontWeight: 300 }}>%  confidence</span>
                    </div>
                  </div>

                  {/* Top-5 bars */}
                  <div style={{ fontSize: 10, letterSpacing: "3px", textTransform: "uppercase", color: "#4d6b5c", marginBottom: 12 }}>
                    Top-5 Predictions
                  </div>
                  {predictions.map(p => <PredictionCard key={p.label} pred={p} rank={p.rank} />)}
                </>
              )}
            </div>
          </div>
        )}

        {/* ── Eval tab ──────────────────────────────────────────────── */}
        {tab === "eval" && (
          <div style={{ maxWidth: 700 }}>
            <EvalPanel />
          </div>
        )}

        {/* ── Classes tab ───────────────────────────────────────────── */}
        {tab === "classes" && (
          <div style={{ maxWidth: 700 }}>
            <ClassExplorer />
          </div>
        )}
      </div>

      {/* Note */}
      <div style={{
        position: "fixed", bottom: 16, right: 20,
        fontSize: 10, color: "#2a4a38", letterSpacing: "1px",
      }}>
        DEMO · connect to Flask server for real inference
      </div>
    </div>
  );
}
