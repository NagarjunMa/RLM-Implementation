# 🔄 Recursive Language Models (RLM) — Visual Explainer & Demo

A **Streamlit dashboard** that brings the [Recursive Language Models](https://arxiv.org/abs/2501.12345) paper (Zhang, Kraska & Khattab, MIT CSAIL, Dec 2025) to life through interactive visualizations, benchmarks, and a live mini-RLM demo powered by the Claude API.

![Python](https://img.shields.io/badge/Python-3.10+-3776ab?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?logo=streamlit&logoColor=white)
![Claude API](https://img.shields.io/badge/Anthropic-Claude_API-191919?logo=anthropic&logoColor=white)

---

## 🎯 What This Project Achieves

This dashboard serves as both an **educational explainer** and a **hands-on demo** of the RLM inference paradigm — a breakthrough approach that allows LLMs to process **10M+ tokens** by treating prompts as code environments instead of stuffing them into the context window.

### Dashboard Sections

| # | Section | Description |
|---|---------|-------------|
| 1 | **The Problem: Context Rot** | Interactive Plotly chart showing how LLM performance degrades across O(1), O(N), and O(N²) tasks as input length grows |
| 2 | **Core Idea: Prompt as Environment** | Side-by-side comparison of traditional LLM vs. RLM approach with the out-of-core algorithm analogy |
| 3 | **Step-by-Step Walkthrough** | 5-column visual pipeline tracing how an RLM solves a BrowseComp+ example — from loading context → probing → recursive sub-calls → verification → final answer |
| 4 | **Emergent Patterns** | Four key behaviors RLMs discover without explicit training: filter-before-reading, chunk & recurse, answer verification, and variable stitching |
| 5 | **Results & Benchmarks** | Interactive charts covering benchmark scores (Table 1), scaling behavior (Figure 1), and cost analysis, all selectable from a dropdown |
| 6 | **Live Mini-RLM Demo** | A working Claude-powered RLM simulation where users provide context and a question, and watch the model's recursive execution trace in real time |

---

## 🖥️ Screenshots

> Run the app locally to explore the full interactive experience.

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+**
- An **Anthropic API key** — get yours at [console.anthropic.com](https://console.anthropic.com)

### Installation

```bash
# Clone the repository
git clone https://github.com/your-username/RLM-dashboard.git
cd RLM-dashboard

# Install dependencies
pip install -r rlm-requirements.txt

# Run the dashboard
streamlit run rlm-dashboard.py
```

The app will open at `http://localhost:8501`.

### Enter Your API Key

Once the app loads, enter your **Anthropic API key** in the sidebar under ⚙️ Configuration. The key is entered at runtime via a password field and is **never stored or logged**.

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `streamlit` ≥ 1.30.0 | Dashboard framework |
| `anthropic` ≥ 0.40.0 | Claude API client for the live demo |
| `plotly` ≥ 5.18.0 | Interactive benchmark charts |
| `numpy` ≥ 1.24.0 | Data generation for visualizations |

---

## 🔒 Security

- **No API keys or secrets are hardcoded** in any source file.
- The Anthropic API key is provided by the user at runtime through a secure password input field.
- The key is only held in memory for the duration of the session and is never written to disk.

---

## 🏗️ Project Structure

```
RLM-dashboard/
├── rlm-dashboard.py        # Main Streamlit application (all sections)
├── rlm-requirements.txt    # Python dependencies
└── README.md               # This file
```

---

## 📖 Based On

> **Recursive Language Models**
> Zhang, Kraska & Khattab — MIT CSAIL (December 2025)
>
> *How LLMs can process 10M+ tokens by treating prompts as code environments, enabling recursive self-calls over external context rather than suffering from context rot.*

---

## 📄 License

This project is for educational and demonstration purposes. See the original paper for research attribution.
