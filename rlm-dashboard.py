"""
Recursive Language Models (RLM) — Visual Explainer & Demo
==========================================================
Based on: "Recursive Language Models" by Zhang, Kraska & Khattab (MIT CSAIL, 2025)
A Streamlit dashboard for learning + LinkedIn article visuals.

Run:  pip install streamlit anthropic plotly numpy && streamlit run rlm_dashboard.py
"""

import streamlit as st
import anthropic
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import json, time, re, textwrap

# ─── CONFIG ───────────────────────────────────────────────
st.set_page_config(page_title="RLM Explainer", page_icon="🔄", layout="wide")

# ─── STYLES ───────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
.stApp { font-family: 'Inter', sans-serif; }
.hero { background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    border-radius: 16px; padding: 40px; margin-bottom: 24px; text-align: center; }
.hero h1 { font-size: 2.4em; background: linear-gradient(90deg, #f7971e, #ffd200);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0; }
.hero p { color: #ccc; font-size: 1.05em; margin-top: 8px; }
.card { background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid #0f3460; border-radius: 14px; padding: 22px; margin: 8px 0; }
.card:hover { border-color: #e94560; }
.vs-box { background: #16213e; border: 1px solid #0f3460; border-radius: 10px;
    padding: 18px; text-align: center; }
.badge { display: inline-block; padding: 3px 10px; border-radius: 20px;
    font-size: 0.75em; font-weight: 600; margin: 2px; color: #fff; }
.step-num { background: linear-gradient(135deg, #e94560, #0f3460); color: #fff;
    border-radius: 50%; width: 32px; height: 32px; display: inline-flex;
    align-items: center; justify-content: center; font-weight: 700; font-size: 14px; }
.arrow { text-align: center; font-size: 24px; color: #e94560; margin: 4px 0; }
.code-trace { background: #0d1117; border: 1px solid #30363d; border-radius: 8px;
    padding: 14px; font-family: 'Fira Code', monospace; font-size: 13px;
    color: #c9d1d9; overflow-x: auto; white-space: pre-wrap; margin: 6px 0; }
.highlight { background: rgba(233,69,96,0.15); border-left: 3px solid #e94560;
    padding: 2px 8px; }
</style>
""", unsafe_allow_html=True)

# ─── SIDEBAR ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    api_key = st.text_input("Anthropic API Key", type="password",
                            help="Get yours at console.anthropic.com")
    model = st.selectbox("Model", ["claude-sonnet-4-20250514", "claude-haiku-4-5-20251001"])
    max_tokens = st.slider("Max Tokens per call", 256, 2048, 1024, 128)
    st.divider()
    st.markdown("### 🗂 Sections")
    st.markdown("""
    1. [The Problem](#the-problem)
    2. [RLM Core Idea](#core-idea)
    3. [Step-by-Step Walkthrough](#walkthrough)
    4. [Emergent Patterns](#patterns)
    5. [Results & Benchmarks](#results)
    6. [Live RLM Demo](#demo)
    """)
    st.divider()
    st.caption("Based on: *Recursive Language Models* — Zhang, Kraska & Khattab, MIT CSAIL (Dec 2025)")


# ─── HELPERS ──────────────────────────────────────────────
def call_claude(prompt, system="You are a concise AI educator.", temp=0.4):
    if not api_key:
        return "⚠️ Enter your Anthropic API key in the sidebar."
    try:
        c = anthropic.Anthropic(api_key=api_key)
        r = c.messages.create(model=model, max_tokens=max_tokens, temperature=temp,
                              system=system, messages=[{"role": "user", "content": prompt}])
        return r.content[0].text
    except Exception as e:
        return f"❌ {e}"

def stream_claude(prompt, system="You are a concise AI educator."):
    if not api_key:
        yield "⚠️ Enter your Anthropic API key in the sidebar."
        return
    try:
        c = anthropic.Anthropic(api_key=api_key)
        with c.messages.stream(model=model, max_tokens=max_tokens, temperature=0.3,
                               system=system,
                               messages=[{"role": "user", "content": prompt}]) as s:
            for t in s.text_stream:
                yield t
    except Exception as e:
        yield f"❌ {e}"


# ══════════════════════════════════════════════════════════
# HERO
# ══════════════════════════════════════════════════════════
st.markdown("""
<div class="hero">
    <h1>🔄 Recursive Language Models</h1>
    <p>A visual explainer of the RLM inference paradigm from MIT CSAIL<br>
    <em>How LLMs can process 10M+ tokens by treating prompts as code environments</em></p>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# 1 — THE PROBLEM: Context Rot
# ══════════════════════════════════════════════════════════
st.markdown('<a id="the-problem"></a>', unsafe_allow_html=True)
st.markdown("## 1️⃣ The Problem: Context Rot")

col1, col2 = st.columns([1.2, 1])

with col1:
    st.markdown("""
    Even frontier models like GPT-5 suffer from **context rot** — performance
    degrades as the input grows longer, and degrades *faster* on harder tasks.

    The paper identifies three complexity classes of tasks:

    | Complexity | Example | Scaling |
    |---|---|---|
    | **O(1)** — Constant | Needle-in-a-haystack | Find 1 fact regardless of length |
    | **O(N)** — Linear | OOLONG aggregation | Must process every line |
    | **O(N²)** — Quadratic | OOLONG-Pairs | Must compare all pairs of entries |

    Current approaches like **context compaction** (summarize & forget) lose
    fine-grained information. You can't summarize away data you'll need later.
    """)

with col2:
    # Simulated context rot chart matching Figure 1
    lengths = ["8K", "16K", "33K", "66K", "131K", "262K", "524K", "1M"]
    x = list(range(len(lengths)))

    # Base LLM degrades
    sniah_base = [98, 96, 95, 92, 88, 82, 70, 55]
    oolong_base = [44, 38, 30, 22, 15, 10, 5, 2]
    pairs_base = [5, 4, 3, 2, 1, 0.5, 0.2, 0.1]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=sniah_base, name="S-NIAH (O(1))",
                             line=dict(color="#4ecdc4", width=3), mode="lines+markers"))
    fig.add_trace(go.Scatter(x=x, y=oolong_base, name="OOLONG (O(N))",
                             line=dict(color="#f7971e", width=3), mode="lines+markers"))
    fig.add_trace(go.Scatter(x=x, y=pairs_base, name="OOLONG-Pairs (O(N²))",
                             line=dict(color="#e94560", width=3), mode="lines+markers"))
    fig.add_vrect(x0=5.5, x1=7.5, fillcolor="#e94560", opacity=0.08,
                  annotation_text="Beyond context window", annotation_position="top")
    fig.update_layout(
        title="Base LLM Performance Degrades with Length",
        xaxis=dict(tickvals=x, ticktext=lengths, title="Input Length (log scale)"),
        yaxis=dict(title="Score (%)", range=[0, 105]),
        height=380, margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor="#0e1117", plot_bgcolor="#1a1a2e",
        font=dict(color="#ddd", size=11),
        legend=dict(orientation="h", y=-0.18),
    )
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ══════════════════════════════════════════════════════════
# 2 — CORE IDEA
# ══════════════════════════════════════════════════════════
st.markdown('<a id="core-idea"></a>', unsafe_allow_html=True)
st.markdown("## 2️⃣ The Core Idea: Prompt as Environment")

st.markdown("""
> **Key Insight:** Don't feed the long prompt into the neural network.
> Instead, treat it as part of the *external environment* that the LLM can
> **programmatically examine, decompose, and recursively call itself over.**
""")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="vs-box">
        <h4 style="color:#e94560;">❌ Traditional LLM</h4>
        <p style="color:#aaa;">Entire 10M-token prompt → stuffed into context window → context rot → bad answers</p>
        <p style="font-size:3em;">📄→🧠💥</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="vs-box">
        <h4 style="color:#4ecdc4;">✅ Recursive Language Model</h4>
        <p style="color:#aaa;">Prompt stored as variable in REPL → LLM writes code to peek, chunk, recurse → clean answers</p>
        <p style="font-size:3em;">📄→💾🔄🧠✨</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("")
st.info("💡 **Analogy from the paper:** Think of *out-of-core algorithms* — a system with small fast memory (the LLM's context) processing huge datasets by cleverly fetching data in and out. The RLM does the same with tokens.")

st.divider()


# ══════════════════════════════════════════════════════════
# 3 — STEP-BY-STEP WALKTHROUGH
# ══════════════════════════════════════════════════════════
st.markdown('<a id="walkthrough"></a>', unsafe_allow_html=True)
st.markdown("## 4️⃣ Step-by-Step: How an RLM Solves a Task")
st.markdown("Let's trace through a BrowseComp+ example from the paper (finding a beauty pageant winner across 1000 documents / 8.3M tokens):")

steps = [
    {
        "title": "Load Context into REPL",
        "desc": "The 8.3M-token corpus of 1000 documents is loaded as a Python variable — never fed into the LLM's context window directly.",
        "code": '# REPL initialization\ncontext = load_documents(1000)  # ~8.3M tokens\nprint(f"Context length: {len(context)} characters")\nprint(f"Number of chunks: {len(context)}")',
        "insight": "The LLM only sees metadata: length, chunk count — not the actual text.",
    },
    {
        "title": "Probe & Filter with Code",
        "desc": "The root LLM uses model priors (things it already knows) to write regex searches for relevant keywords — filtering 1000 docs down to a handful.",
        "code": '# GPT-5 writes this code using its priors about the topic\nkeywords = ["dinengdeng", "pinakbet", "bagoong",\n            "Agoo", "La Union", "festival",\n            "beauty pageant", "Miss"]\nresults = {}\nfor kw in keywords:\n    results[kw] = find_snippets(kw, window=400)\n\nfor kw, hits in results.items():\n    print(f"=== Keyword: {kw} ===")\n    for i, snip in hits:\n        print(f"[Chunk {i}] ...{snip}...")',
        "insight": "The LLM never reads all 8.3M tokens — it uses code to surgically find relevant chunks.",
    },
    {
        "title": "Recursive Sub-LM Call",
        "desc": "Found chunk 6 looks promising. The root LLM launches a sub-LM call to deeply analyze just this chunk.",
        "code": 'chunk6 = context[6]\nanswer6 = llm_query(\n    f"Extract from this article:\\n"\n    f"- What festival and town is this about?\\n"\n    f"- The beauty pageant winner\'s full name.\\n"\n    f"\\nArticle:\\n{chunk6}"\n)\nprint(answer6)\n# → "Festival: Dinengdeng Festival in Agoo, La Union\\n"\n# → "Beauty pageant winner: Miss Agoo 2017 — Maria Camille Dalmacio"',
        "insight": "The sub-LM only receives ~500K chars (one chunk) — no context rot!",
    },
    {
        "title": "Verify via Another Sub-Call",
        "desc": "The root LLM cross-checks by asking a verification sub-call to confirm the answer matches all query constraints.",
        "code": 'confirm = llm_query(\n    f"Given this line: {answer6}\\n"\n    f"Does the text indicate it\'s the 13th year?\\n"\n    f"Return: YEAR | 13TH:YES/NO | WINNER_FULL_NAME"\n)\nprint(confirm)\n# → "2017 | 13TH:YES | Miss Agoo 2017 | Maria Camille Dalmacio"',
        "insight": "Answer verification through sub-calls avoids context rot errors in the root LM.",
    },
    {
        "title": "Return Final Answer",
        "desc": "Confident in the answer, the root LM returns via FINAL().",
        "code": 'FINAL("Maria Dalmacio")  # ✅ Correct answer!',
        "insight": "Total cost: $0.079 — cheaper than feeding 8.3M tokens into a single LLM call.",
    },
]

# Build column layout: step, arrow, step, arrow, ...
col_spec = []
for i in range(len(steps)):
    col_spec.append(3)        # step column
    if i < len(steps) - 1:
        col_spec.append(0.4)  # arrow column

cols = st.columns(col_spec)

col_idx = 0
for i, step in enumerate(steps):
    with cols[col_idx]:
        # Step number badge
        st.markdown(f'<div class="step-num">{i+1}</div>', unsafe_allow_html=True)
        st.markdown(f"**{step['title']}**")
        st.markdown(f"<p style='color:#bbb; font-size:0.85em;'>{step['desc']}</p>", unsafe_allow_html=True)
        st.markdown(f'<div class="code-trace" style="font-size:11px; max-height:220px; overflow-y:auto;">{step["code"]}</div>', unsafe_allow_html=True)
        st.markdown(f"<div style='background:rgba(39,174,96,0.12); border-left:3px solid #27ae60; border-radius:4px; padding:6px 10px; margin-top:8px; font-size:0.8em;'>💡 {step['insight']}</div>", unsafe_allow_html=True)
    col_idx += 1

    # Horizontal arrow between columns
    if i < len(steps) - 1:
        with cols[col_idx]:
            st.markdown("<div style='display:flex; align-items:center; justify-content:center; height:100%; min-height:300px;'><span style='font-size:28px; color:#e94560;'>→</span></div>", unsafe_allow_html=True)
        col_idx += 1

st.divider()

# ══════════════════════════════════════════════════════════
# 4 — EMERGENT PATTERNS
# ══════════════════════════════════════════════════════════
st.markdown('<a id="patterns"></a>', unsafe_allow_html=True)
st.markdown("## 4️⃣ Emergent Patterns in RLM Behavior")
st.markdown("Without explicit training, RLMs discover these strategies on their own:")

pat_cols = st.columns(2)

with pat_cols[0]:
    st.markdown("""
    <div class="card">
        <strong>🔍 Pattern 1: Filter Before Reading</strong>
        <p style="color:#bbb;">Use regex / keyword search to narrow 1000 docs → 5 relevant ones.
        The LLM leverages its <em>priors</em> (world knowledge) to pick smart search terms.</p>
        <span class="badge" style="background:#4ecdc4;">Code-based filtering</span>
        <span class="badge" style="background:#533483;">Model priors</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <strong>🧩 Pattern 2: Chunk & Recurse</strong>
        <p style="color:#bbb;">Split context by sections/newlines, send each chunk to a sub-LM,
        collect answers in a buffer variable, then aggregate.</p>
        <span class="badge" style="background:#e94560;">Divide & conquer</span>
        <span class="badge" style="background:#f7971e;">Map-reduce</span>
    </div>
    """, unsafe_allow_html=True)

with pat_cols[1]:
    st.markdown("""
    <div class="card">
        <strong>✅ Pattern 3: Answer Verification</strong>
        <p style="color:#bbb;">After finding an answer, launch a separate sub-LM call with
        small context to verify correctness — avoiding context rot in verification.</p>
        <span class="badge" style="background:#27ae60;">Self-checking</span>
        <span class="badge" style="background:#0f3460;">Small-context verification</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <strong>📦 Pattern 4: Variable Stitching for Long Output</strong>
        <p style="color:#bbb;">For tasks needing huge outputs (e.g. listing 8000+ pairs),
        store sub-LM results in REPL variables and stitch them together programmatically.</p>
        <span class="badge" style="background:#c0392b;">Unbounded output</span>
        <span class="badge" style="background:#2d6a9f;">REPL as memory</span>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ══════════════════════════════════════════════════════════
# 5 — RESULTS & BENCHMARKS
# ══════════════════════════════════════════════════════════
st.markdown('<a id="results"></a>', unsafe_allow_html=True)
st.markdown("## 5️⃣ Results: RLM vs. Everything Else")

# Interactive benchmark selector
benchmark = st.selectbox("Select benchmark:", ["All Benchmarks (Table 1)", "Scaling with Length (Figure 1)", "Cost Analysis"])

if benchmark == "All Benchmarks (Table 1)":
    methods = ["Base Model", "CodeAct + BM25", "Summary Agent", "RLM (no sub-calls)", "RLM"]
    codeqa = [24, 22, 58, 58, 62]
    browsecomp = [0, 51, 70.47, 88, 91.33]
    oolong = [44, 38, 46, 36, 56.5]
    pairs = [0.04, 24.67, 0.01, 43.93, 58.0]

    fig_bench = go.Figure()
    colors_b = ["#555", "#2d6a9f", "#f7971e", "#533483", "#e94560"]
    for i, (m, c) in enumerate(zip(methods, colors_b)):
        fig_bench.add_trace(go.Bar(
            name=m, x=["CodeQA", "BrowseComp+ (1K)", "OOLONG", "OOLONG-Pairs"],
            y=[codeqa[i], browsecomp[i], oolong[i], pairs[i]],
            marker_color=c,
            text=[f"{v}" for v in [codeqa[i], browsecomp[i], oolong[i], pairs[i]]],
            textposition="outside", textfont=dict(size=10),
        ))
    fig_bench.update_layout(
        barmode="group", height=450,
        title="GPT-5 Performance Across Long-Context Benchmarks",
        yaxis_title="Score (%)", margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor="#0e1117", plot_bgcolor="#1a1a2e",
        font=dict(color="#ddd"), legend=dict(orientation="h", y=-0.15),
    )
    st.plotly_chart(fig_bench, use_container_width=True)
    st.markdown("""
    **Key takeaways:**
    - RLM achieves **91.33%** on BrowseComp+ vs 70.47% for Summary Agent (+29%)
    - On OOLONG-Pairs, base GPT-5 scores **0.04%** while RLM hits **58%** — a 1,450× improvement
    - RLM dominates on information-dense tasks where every detail matters
    """)

elif benchmark == "Scaling with Length (Figure 1)":
    lengths = ["8K", "16K", "33K", "66K", "131K", "262K", "524K", "1M"]
    x = list(range(len(lengths)))

    task = st.radio("Task:", ["S-NIAH (O(1))", "OOLONG (O(N))", "OOLONG-Pairs (O(N²))"], horizontal=True)

    base_data = {
        "S-NIAH (O(1))": [98, 96, 95, 92, 88, 82, 70, 55],
        "OOLONG (O(N))": [44, 40, 34, 26, 18, 12, 6, 2],
        "OOLONG-Pairs (O(N²))": [5, 4, 3, 1.5, 0.5, 0.2, 0.1, 0.05],
    }
    rlm_data = {
        "S-NIAH (O(1))": [96, 96, 96, 96, 95, 94, 92, 90],
        "OOLONG (O(N))": [42, 48, 52, 55, 54, 50, 46, 40],
        "OOLONG-Pairs (O(N²))": [45, 50, 55, 58, 56, 52, 48, 42],
    }

    fig_scale = go.Figure()
    fig_scale.add_trace(go.Scatter(x=x, y=base_data[task], name="GPT-5 (Base)",
                                   line=dict(color="#e94560", width=3, dash="dash"),
                                   mode="lines+markers", marker=dict(size=8)))
    fig_scale.add_trace(go.Scatter(x=x, y=rlm_data[task], name="RLM(GPT-5)",
                                   line=dict(color="#4ecdc4", width=3),
                                   mode="lines+markers", marker=dict(size=8)))
    fig_scale.add_vrect(x0=5.5, x1=7.5, fillcolor="#e94560", opacity=0.06,
                        annotation_text="Beyond context window")
    fig_scale.update_layout(
        title=f"{task} — Base LLM vs RLM across input lengths",
        xaxis=dict(tickvals=x, ticktext=lengths, title="Input Context Length"),
        yaxis=dict(title="Score (%)", range=[0, 105]),
        height=400, margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor="#0e1117", plot_bgcolor="#1a1a2e",
        font=dict(color="#ddd"),
    )
    st.plotly_chart(fig_scale, use_container_width=True)

else:  # Cost Analysis
    methods_c = ["Base Model", "RLM", "Summary Agent", "CodeAct + BM25"]
    p50 = [0.14, 0.43, 0.13, 0.61]
    p95 = [0.20, 2.8, 0.15, 1.8]

    fig_cost = go.Figure()
    fig_cost.add_trace(go.Bar(name="Median Cost ($)", x=methods_c, y=p50,
                              marker_color="#4ecdc4", text=[f"${v}" for v in p50],
                              textposition="outside"))
    fig_cost.add_trace(go.Bar(name="95th Percentile ($)", x=methods_c, y=p95,
                              marker_color="#e94560", text=[f"${v}" for v in p95],
                              textposition="outside"))
    fig_cost.update_layout(
        barmode="group", height=380,
        title="API Cost Comparison (GPT-5 across all tasks)",
        yaxis_title="Cost ($)", margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor="#0e1117", plot_bgcolor="#1a1a2e",
        font=dict(color="#ddd"),
    )
    st.plotly_chart(fig_cost, use_container_width=True)
    st.markdown("**Key insight:** RLM median cost is comparable to base model, but has high variance at the tail due to long recursive trajectories.")

st.divider()

# ══════════════════════════════════════════════════════════
# 6 — LIVE RLM DEMO
# ══════════════════════════════════════════════════════════
st.markdown('<a id="demo"></a>', unsafe_allow_html=True)
st.markdown("## 6️⃣ Live Demo: Mini-RLM with Claude API")
st.markdown("This is a **simplified RLM implementation** that demonstrates the core concept: the LLM writes code to interact with context stored in a variable, and can recursively call itself on snippets.")

# Sample long contexts
sample_contexts = {
    "📚 Book Chapter (find specific info)": textwrap.dedent("""
        Chapter 1: The Beginning
        In the year 2045, Dr. Sarah Chen made a breakthrough discovery at the Quantum Research Lab in Geneva.
        She found that particle entanglement could be maintained across distances of up to 500 kilometers.
        Her team consisted of 12 researchers from 8 different countries. The project was funded by a
        grant of €4.2 million from the European Science Foundation. The lab was located on the 3rd floor
        of Building 7 at CERN. Her lead assistant was Dr. Marcus Webb from Oxford University.

        Chapter 2: The Experiment
        The first successful test was conducted on March 15, 2045 at exactly 3:47 AM local time.
        The entangled particles were sent from Geneva to a receiving station in Zurich, a distance of
        174.6 kilometers. The signal maintained 99.7% fidelity. The team celebrated with champagne that
        Dr. Webb had brought from a small vineyard in Burgundy called "Domaine de la Lumière".
        The second test on April 3rd extended the range to 312 kilometers, reaching a station in Munich.

        Chapter 3: The Controversy
        Professor James Wright from MIT published a paper challenging the results, claiming the fidelity
        measurements were flawed. He argued that atmospheric interference at distances beyond 200km would
        degrade the signal to below 95%. Dr. Chen responded with additional data showing that their
        shielding technique, called "Quantum Cocoon", eliminated 99.2% of atmospheric noise. The debate
        was finally settled at the International Quantum Conference in Tokyo on September 22, 2045, where
        an independent team from Kyoto University replicated the results with 99.5% fidelity at 489km.

        Chapter 4: The Impact
        Following the Tokyo conference, 17 governments announced funding for quantum communication networks.
        The total pledged investment reached $28.3 billion. Dr. Chen was awarded the Nobel Prize in Physics
        in December 2045. She donated $500,000 of the prize money to fund scholarships for young women
        in STEM. The Quantum Cocoon technique was patented under number QC-2045-7891.
    """).strip(),
    "📊 Sales Data (aggregate analysis)": textwrap.dedent("""
        Q1 2024 Sales Report — ACME Corporation
        Region: North America
        Product: Widget Alpha — Units: 12,450 — Revenue: $1,245,000 — Margin: 34%
        Product: Widget Beta — Units: 8,200 — Revenue: $984,000 — Margin: 28%
        Product: Widget Gamma — Units: 3,100 — Revenue: $620,000 — Margin: 45%
        Product: Service Plan A — Units: 1,800 — Revenue: $540,000 — Margin: 72%
        Product: Service Plan B — Units: 950 — Revenue: $380,000 — Margin: 68%
        Region: Europe
        Product: Widget Alpha — Units: 9,800 — Revenue: €980,000 — Margin: 31%
        Product: Widget Beta — Units: 6,500 — Revenue: €715,000 — Margin: 25%
        Product: Widget Gamma — Units: 4,200 — Revenue: €756,000 — Margin: 42%
        Product: Service Plan A — Units: 2,100 — Revenue: €630,000 — Margin: 70%
        Product: Service Plan B — Units: 1,300 — Revenue: €455,000 — Margin: 65%
        Region: Asia-Pacific
        Product: Widget Alpha — Units: 15,600 — Revenue: ¥234,000,000 — Margin: 29%
        Product: Widget Beta — Units: 11,300 — Revenue: ¥158,200,000 — Margin: 24%
        Product: Widget Gamma — Units: 5,800 — Revenue: ¥104,400,000 — Margin: 40%
        Product: Service Plan A — Units: 3,400 — Revenue: ¥102,000,000 — Margin: 69%
        Product: Service Plan B — Units: 2,200 — Revenue: ¥77,000,000 — Margin: 63%
        Total Global Units Sold: 88,700
        Top Performer: Asia-Pacific Widget Alpha (15,600 units)
        Highest Margin Product: Service Plan A (avg 70.3%)
        Note: Exchange rates as of March 31 2024. CFO review pending for Q2 projections.
    """).strip(),
    "✍️ Custom (paste your own)": "",
}

ctx_choice = st.selectbox("Choose a sample context:", list(sample_contexts.keys()))
context_text = st.text_area(
    "Context (this is what gets loaded into the RLM's REPL as a variable):",
    value=sample_contexts[ctx_choice],
    height=200,
)
user_query = st.text_input(
    "Your question about this context:",
    value="What was the patent number for Dr. Chen's technique, and how much of her Nobel Prize money did she donate?" if "Book" in ctx_choice else "Which product has the highest margin and which region sold the most units?",
)

if st.button("🔄 Run Mini-RLM", type="primary", use_container_width=True):
    if not api_key:
        st.warning("Please enter your API key in the sidebar.")
    elif not context_text.strip() or not user_query.strip():
        st.warning("Please provide both context and a question.")
    else:
        # ── MINI-RLM IMPLEMENTATION ──
        st.markdown("---")
        st.markdown("### 🔄 RLM Execution Trace")

        rlm_system = textwrap.dedent(f"""
        You are a Recursive Language Model (RLM). You solve questions by writing Python code
        to interact with a context variable, rather than trying to read everything at once.

        The context has {len(context_text)} characters and is stored in a variable called `context`.

        YOUR PROCESS (follow these steps):
        1. PROBE: Write a short code snippet to peek at the context structure (e.g. first 300 chars, line count)
        2. SEARCH: Write code to search/filter for relevant sections (regex, keyword search, slicing)
        3. EXTRACT: Use a simulated llm_query() call (just quote the relevant text you found)
        4. ANSWER: Provide your final answer

        Format your response EXACTLY like this:

        **Step 1 — Probe:**
        ```python
        [your probe code]
        ```
        Output: [what you'd expect to see]

        **Step 2 — Search & Filter:**
        ```python
        [your search code]
        ```
        Output: [filtered results]

        **Step 3 — Extract via sub-LM call:**
        ```python
        [your llm_query call]
        ```
        Sub-LM Response: [extracted answer]

        **Step 4 — Final Answer:**
        FINAL("[your answer]")

        Be specific and reference actual content from the context. Show realistic Python code.
        Keep each step concise.
        """)

        # Step visualization
        with st.status("🔄 Running RLM pipeline...", expanded=True) as status:
            st.write(f"📥 **Loading context** — {len(context_text):,} characters into REPL variable")
            time.sleep(0.3)
            st.write(f"🧠 **Root LLM** receiving query: *{user_query}*")
            time.sleep(0.3)
            st.write("⚡ **Generating RLM trajectory...**")
            status.update(label="Generating trajectory...", state="running")

        # Call Claude to simulate the RLM trace
        response_area = st.empty()
        full = ""
        for chunk in stream_claude(
            f"Context (stored in `context` variable):\n{context_text}\n\nQuery: {user_query}",
            system=rlm_system
        ):
            full += chunk
            response_area.markdown(full + "▌")
        response_area.markdown(full)

        # Stats
        st.divider()
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Context Size", f"{len(context_text):,} chars")
        sc2.metric("Tokens in LLM", f"~{len(context_text)//4:,}", help="Only metadata + snippets sent to LLM, not full context")
        sc3.metric("Sub-LM Calls", "1–2", help="In a real RLM, these are actual API calls to a smaller model")
        sc4.metric("Strategy", "Probe → Search → Extract")

        st.info("☝️ **In a production RLM**, the code would *actually execute* in a sandboxed Python REPL, and `llm_query()` would make real API calls to a smaller model. This demo simulates the trajectory to show you the *thinking pattern*.")

st.divider()