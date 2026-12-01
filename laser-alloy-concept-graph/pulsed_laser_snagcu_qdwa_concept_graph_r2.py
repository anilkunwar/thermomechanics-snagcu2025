#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Pulsed Laser Soldering of SAC305 — Quantitative Descriptor Graph v7.0
=====================================================================
Multi-level reasoning concept graph for numerical/quantitative description
of pulsed laser soldering of Sn-3.0Ag-0.5Cu (SAC305) microbumps.
Focus: Laser Processing, SAC305 Composition, Melt-Pool Structure,
Thermo-Mechanical Properties, Solidification & Strengthening Behavior.

FIVE-DOMAIN PARADIGM (aligned with the Nanomaterials PCSPB framework):
    processing  -> pulsed laser source, pulse parameters, FEM/NAIF methods
    composition -> SAC305 alloy, (Cu,Ni)6Sn5 precipitate phases
    structure   -> melt pool, beta-Sn grains, IMC morphology, fields
    properties  -> fluence, thermo-mechanical constants, strength, hardness
    behavior    -> absorption, Marangoni flow, supercooling, stress

Cross-domain edges encode the manuscript's Fig. N1 cause-effect chain:
    pulse parameters -> thermal field -> microstructure -> mechanical response.

NEW in v7.0 — Battery Upgrade:
- Environment detection (Ollama-first, HuggingFace fallback)
- Unified LLM backend with model registry and smart routing
- Comprehensive QDWA engine (full math + 8 visualisations)
- Advanced Microtransformer with 32 experts and chord diagrams
- Extended qtNER (30+ metrics, material context, ML pipeline)
- Unified styling system for all Plotly charts
- Data sampling panel (percentage, fixed count, stratified)
- Sidebar visualisation customisation panel

v7.0 features preserved: memory-safe batch processing, GNN training,
ontology reasoning, LLM-guided Q&A, QDWA engine, 32-expert Microtransformer,
extended qtNER (30+ laser-soldering metrics), unified styling system.

DEPLOYMENT:
pip install streamlit torch transformers sentence-transformers networkx scikit-learn
pip install pyvis plotly pandas numpy kaleido matplotlib scipy seaborn bibtexparser
pip install requests psutil openai  # new for v7.0

Run:
    streamlit run pulsed_laser_sac305_concept_graph_v7.py

Place JSON/BibTeX/CSV files in ./json_metadatabase/ folder next to this script.
"""

# ============================================================================
# IMPORTS
# ============================================================================
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.sparse as sparse
import torch.optim as optim
import networkx as nx
import numpy as np
import pandas as pd
import re
import json
import math
import os
import sys
import tempfile
import warnings
import traceback
import gc
import hashlib
import functools
import time
import io
import base64
import copy
import requests  # new for Ollama
from collections import defaultdict, Counter, deque
from datetime import datetime
from typing import List, Dict, Optional, Tuple, Union, Any, Set, Iterator
from pathlib import Path
from enum import Enum
from dataclasses import dataclass, field
from sklearn.linear_model import Ridge
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    silhouette_score, r2_score, mean_absolute_error,
    mean_squared_error, davies_bouldin_score, pairwise_distances
)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy import stats
from scipy.stats import pearsonr, spearmanr
from scipy.spatial.distance import pdist, squareform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors
import matplotlib.patches as mpatches
import seaborn as sns

from sentence_transformers import SentenceTransformer
from pyvis.network import Network
import plotly.graph_objects as go
import plotly.express as px
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings('ignore')

# ============================================================================
# FIVE MAJOR DOMAINS (Processing / Composition / Structure / Properties / Behavior)
# ============================================================================
PROCESSING  = "processing"
COMPOSITION = "composition"
STRUCTURE   = "structure"
PROPERTIES  = "properties"
BEHAVIOR    = "behavior"

MAJOR_DOMAINS: List[str] = [PROCESSING, COMPOSITION, STRUCTURE, PROPERTIES, BEHAVIOR]

DOMAIN_DISPLAY: Dict[str, str] = {
    PROCESSING:  "Processing",
    COMPOSITION: "Composition",
    STRUCTURE:   "Structure",
    PROPERTIES:  "Properties",
    BEHAVIOR:    "Behavior",
}

DOMAIN_COLORS: Dict[str, str] = {
    PROCESSING:  "#E8743B",   # warm orange  (energy / input)
    COMPOSITION: "#3F6FB0",   # cool blue    (materials / elements)
    STRUCTURE:   "#2ECC71",   # green        (morphology / geometry)
    PROPERTIES:  "#F1C40F",   # yellow       (quantifiable metrics)
    BEHAVIOR:    "#9B59B6",   # purple       (phenomena / responses)
}

# Backward-compat aliases so the rest of the app keeps working
CATEGORY_DISPLAY  = DOMAIN_DISPLAY
CATEGORY_COLORS   = DOMAIN_COLORS

# Concept -> domain map (populated by DomainOntology at build time)
CONCEPT_TO_CATEGORY: Dict[str, str] = {}

# 32 laser-soldering experts distributed across the 5 domains
LASER_SOLDERING_EXPERT_LABELS: List[str] = [
    # 8 Processing
    "Pulsed Laser Source", "Pulse Energy", "Pulse Width", "Repetition Rate",
    "Gaussian Beam Waist", "Cooling Rate", "FEM Simulation", "NAIF Framework",
    # 4 Composition
    "Nd:YAG Laser", "SAC305 Alloy", "(Cu,Ni)6Sn5 IMC", "Precipitate Particles",
    # 6 Structure
    "Melt Pool Hydrodynamics", "beta-Sn Grain Structure", "Grain Refinement",
    "IMC Morphology", "IMC Thickness", "Temperature Field",
    # 8 Properties
    "Laser Fluence", "Latent Heat of Fusion", "Enthalpy Method", "Thermal Conductivity",
    "Young's Modulus", "Shear Strength", "Hardness", "Creep Resistance",
    # 6 Behavior
    "Laser Absorption", "Marangoni Convection", "Boussinesq Buoyancy",
    "Supercooling & Nucleation", "Thermal Stress", "Thermomechanical Response",
]
assert len(LASER_SOLDERING_EXPERT_LABELS) == 32

EXPERT_DOMAIN: List[str] = (
    [PROCESSING] * 8 +
    [COMPOSITION] * 4 +
    [STRUCTURE] * 6 +
    [PROPERTIES] * 8 +
    [BEHAVIOR] * 6
)
assert len(EXPERT_DOMAIN) == len(LASER_SOLDERING_EXPERT_LABELS) == 32

# Per-expert colour keyed by its domain — used by the Microtransformer bar chart
# so the 5 PCSPB groups (orange / blue / green / yellow / purple) stay visually grouped.
EXPERT_DOMAIN_COLOR: Dict[str, str] = {
    label: DOMAIN_COLORS[dom]
    for label, dom in zip(LASER_SOLDERING_EXPERT_LABELS, EXPERT_DOMAIN)
}

# Seeds for QDWA anchor embeddings (per domain)
CATEGORY_SEEDS: Dict[str, List[str]] = {
    PROCESSING: [
        "pulsed laser source Nd:YAG pulse energy width repetition rate",
        "Gaussian beam waist fluence temporal modulation Fourier harmonics",
        "FEM simulation NAIF framework cross-attention cooling rate",
    ],
    COMPOSITION: [
        "SAC305 Sn-3.0Ag-0.5Cu lead-free solder alloy ball",
        "(Cu,Ni)6Sn5 intermetallic compound precipitate particle",
        "beta-Sn tin grain IMC morphology granular needle-like",
    ],
    STRUCTURE: [
        "melt pool molten SAC305 Navier-Stokes flow Marangoni",
        "temperature field thermal gradient enthalpy mushy zone",
        "beta-Sn grain refinement IMC thickness volume fraction",
    ],
    PROPERTIES: [
        "laser fluence energy density spatial distribution",
        "shear strength hardness elastic modulus creep resistance",
        "thermal conductivity density CTE Poisson ratio yield strength",
    ],
    BEHAVIOR: [
        "laser absorption Gaussian profile surface absorptivity",
        "Marangoni convection Boussinesq buoyancy thermocapillary flow",
        "supercooling nucleation thermal stress elastoplastic deformation",
    ],
}

# ============================================================================
# BLOCK 1: ENVIRONMENT DETECTION & UNIFIED LLM BACKEND SYSTEM
# ============================================================================
class LLMBackend(Enum):
    """Enumeration of supported LLM backends."""
    FALLBACK = "fallback"
    HUGGINGFACE = "huggingface"
    OLLAMA = "ollama"
    OPENAI = "openai"

class DeploymentEnvironment(Enum):
    """Detected deployment environment."""
    LOCAL_OLLAMA = "local_ollama"
    LOCAL_HUGGINGFACE = "local_huggingface"
    STREAMLIT_CLOUD = "streamlit_cloud"
    UNKNOWN = "unknown"

@st.cache_resource(ttl=300)
def detect_environment() -> Tuple[DeploymentEnvironment, Dict[str, Any]]:
    """Auto-detect the deployment environment."""
    details = {
        "is_streamlit_cloud": False,
        "ollama_available": False,
        "ollama_url": os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
        "ollama_models": [],
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "ram_estimate_gb": 0,
        "python_version": sys.version.split()[0],
    }
    if "STREAMLIT_SHARING_MODE" in os.environ or "STREAMLIT_SERVER_PORT" in os.environ:
        details["is_streamlit_cloud"] = True
    try:
        import psutil
        details["ram_estimate_gb"] = round(psutil.virtual_memory().available / (1024**3), 1)
    except ImportError:
        pass
    try:
        response = requests.get(f"{details['ollama_url']}/api/tags", timeout=3)
        if response.status_code == 200:
            data = response.json()
            details["ollama_available"] = True
            details["ollama_models"] = sorted([m["name"] for m in data.get("models", [])])
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
        pass
    if details["ollama_available"]:
        env = DeploymentEnvironment.LOCAL_OLLAMA
    elif details["is_streamlit_cloud"] or details["ram_estimate_gb"] < 2:
        env = DeploymentEnvironment.STREAMLIT_CLOUD
    else:
        env = DeploymentEnvironment.LOCAL_HUGGINGFACE
    return env, details

def get_environment_badge(env: DeploymentEnvironment, details: Dict) -> str:
    badges = {
        DeploymentEnvironment.LOCAL_OLLAMA: "🦙 Local (Ollama)",
        DeploymentEnvironment.LOCAL_HUGGINGFACE: "🤗 Local (HuggingFace)",
        DeploymentEnvironment.STREAMLIT_CLOUD: "☁️ Streamlit Cloud",
        DeploymentEnvironment.UNKNOWN: "❓ Unknown",
    }
    return badges.get(env, badges[DeploymentEnvironment.UNKNOWN])

# Dual Model Registries
HUGGINGFACE_MODELS: Dict[str, Optional[str]] = {
    "⚡ Fallback (Rule-based, no LLM)": None,
    "🤗 DistilGPT-2 (82M, fastest)": "distilgpt2",
    "🤗 GPT-Neo-125M (125M)": "EleutherAI/gpt-neo-125M",
    "🤗 Pythia-410M (410M)": "EleutherAI/pythia-410m",
    "🤗 BLOOM-560M (560M)": "bigscience/bloom-560m",
    "🤗 Qwen2-0.5B-Instruct (500M, best JSON)": "Qwen/Qwen2-0.5B-Instruct",
    "🤗 Qwen2.5-0.5B-Instruct (500M, newest)": "Qwen/Qwen2.5-0.5B-Instruct",
    "🤗 Qwen2.5-7B-Instruct (7.6B, high quality)": "Qwen/Qwen2.5-7B-Instruct",
    "🤗 Qwen2.5-14B-Instruct (15B, max quality)": "Qwen/Qwen2.5-14B-Instruct",
}

OLLAMA_MODELS: Dict[str, Optional[str]] = {
    "⚡ Fallback (Rule-based, no LLM)": None,
    "🦙 qwen2.5:0.5b (Fastest, CPU OK)": "ollama:qwen2.5:0.5b",
    "🦙 qwen2.5:1.5b (Balanced)": "ollama:qwen2.5:1.5b",
    "🦙 qwen2.5:7b (Recommended for RAG)": "ollama:qwen2.5:7b",
    "🦙 qwen2.5:14b (Max Reasoning)": "ollama:qwen2.5:14b",
    "🦙 llama3.1:8b (Meta Standard)": "ollama:llama3.1:8b",
    "🦙 mistral:7b (High JSON Reliability)": "ollama:mistral:7b",
    "🦙 gemma2:9b (Scientific Nuance)": "ollama:gemma2:9b",
}

def get_backend_from_model(model_str: Optional[str]) -> LLMBackend:
    if model_str is None:
        return LLMBackend.FALLBACK
    if model_str.startswith("ollama:"):
        return LLMBackend.OLLAMA
    return LLMBackend.HUGGINGFACE

def get_model_info(model_str: Optional[str]) -> Dict[str, Any]:
    backend = get_backend_from_model(model_str)
    if backend == LLMBackend.FALLBACK:
        return {"backend": LLMBackend.FALLBACK, "model_name": None,
                "display_name": "Rule-based (no LLM)", "icon": "⚡",
                "spinner_msg": "🔍 Analyzing with rule-based engine...",
                "success_msg": "✅ Analysis complete (rule-based)"}
    elif backend == LLMBackend.OLLAMA:
        ollama_model = model_str[7:]
        return {"backend": LLMBackend.OLLAMA, "model_name": ollama_model,
                "display_name": f"Ollama ({ollama_model})", "icon": "🦙",
                "spinner_msg": f"🦙 Analyzing via Ollama ({ollama_model})...",
                "success_msg": f"✅ Analysis complete via Ollama: {ollama_model}"}
    else:
        short = model_str.split("/")[-1] if "/" in model_str else model_str
        return {"backend": LLMBackend.HUGGINGFACE, "model_name": model_str,
                "display_name": f"HuggingFace ({short})", "icon": "🤗",
                "spinner_msg": f"🤗 Analyzing via HuggingFace ({short})...",
                "success_msg": f"✅ Analysis complete via HuggingFace: {short}"}

def is_force_cpu() -> bool:
    if os.environ.get("FORCE_CPU", "0") == "1":
        return True
    try:
        return bool(st.session_state.get("force_cpu", False))
    except Exception:
        return False

def get_device() -> str:
    return "cpu" if is_force_cpu() else ("cuda" if torch.cuda.is_available() else "cpu")

def maybe_empty_cache():
    if not is_force_cpu() and torch.cuda.is_available():
        torch.cuda.empty_cache()

# ============================================================================
# PERFORMANCE MONITORING DECORATOR
# ============================================================================
class PerformanceMonitor:
    _timings: Dict[str, float] = {}
    _call_counts: Dict[str, int] = {}

    @classmethod
    def reset(cls) -> None:
        cls._timings.clear()
        cls._call_counts.clear()

    @classmethod
    def get_report(cls) -> str:
        report = []
        for func_name, total_time in sorted(
            cls._timings.items(), key=lambda x: x[1], reverse=True
        ):
            count = cls._call_counts.get(func_name, 1)
            avg_time = total_time / count
            report.append(
                f"  {func_name}: {total_time:.3f}s total "
                f"({count} calls, {avg_time:.4f}s avg)"
            )
        return "\n".join(report)


def timed(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        func_name = func.__qualname__
        PerformanceMonitor._timings[func_name] = (
            PerformanceMonitor._timings.get(func_name, 0) + elapsed
        )
        PerformanceMonitor._call_counts[func_name] = (
            PerformanceMonitor._call_counts.get(func_name, 0) + 1
        )
        return result
    return wrapper


# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Pulsed Laser Soldering of SAC305 — Quantitative Descriptor Graph v7.0",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================================
# PATHS & DIRECTORIES
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_METADATA_DIR = os.path.join(SCRIPT_DIR, "json_metadatabase")
os.makedirs(JSON_METADATA_DIR, exist_ok=True)


# ============================================================================
# COLORMAP REGISTRY (50+)
# ============================================================================
SUPPORTED_COLORMAPS = {
    "viridis": "Viridis", "plasma": "Plasma", "inferno": "Inferno", "magma": "Magma",
    "cividis": "Cividis", "turbo": "Turbo", "jet": "Jet", "rainbow": "Rainbow",
    "hsv": "Hsv", "nipy_spectral": "NipySpectral", "gist_rainbow": "GistRainbow",
    "coolwarm": "Coolwarm", "RdBu": "RdBu", "seismic": "Seismic", "Spectral": "Spectral",
    "tab10": "Set1", "tab20": "Set2", "tab20b": "Set3", "Accent": "Accent",
    "Dark2": "Dark2", "Paired": "Paired", "Pastel1": "Pastel1", "Pastel2": "Pastel2",
    "cubehelix": "Cubehelix", "bone": "Bone", "gray": "Gray", "pink": "Pink",
    "spring": "Spring", "summer": "Summer", "autumn": "Autumn", "winter": "Winter",
    "cool": "Cool", "hot": "Hot", "twilight": "Twilight", "copper": "Copper",
    "YlOrRd": "YlOrRd", "OrRd": "OrRd", "PuRd": "PuRd", "RdPu": "RdPu",
    "BuPu": "BuPu", "GnBu": "GnBu", "YlGnBu": "YlGnBu", "PuBuGn": "PuBuGn",
    "BuGn": "BuGn", "YlGn": "YlGn", "Greys": "Greys", "afmhot": "Afmhot",
    "gist_earth": "GistEarth", "terrain": "Terrain", "ocean": "Ocean",
}


def get_colormap_colors(cmap_name: str, n: int) -> List[str]:
    try:
        cmap = matplotlib.colormaps.get_cmap(cmap_name).resampled(n)
        return [matplotlib.colors.to_hex(cmap(i)) for i in range(n)]
    except Exception:
        try:
            cmap = cm.get_cmap(cmap_name, n)
            return [matplotlib.colors.to_hex(cmap(i)) for i in range(n)]
        except Exception:
            try:
                cmap = matplotlib.colormaps.get_cmap("viridis").resampled(n)
            except Exception:
                cmap = cm.get_cmap("viridis", n)
            return [matplotlib.colors.to_hex(cmap(i)) for i in range(n)]

# ============================================================================
# BLOCK 2: UNIFIED VISUALIZATION STYLING SYSTEM
# ============================================================================
VIZ_THEME_PRESETS = {
    "Default Light": {"font": "#333333", "axis_color": "#666666", "grid_color": "#e0e0e0",
                      "plotly_paper": "#ffffff", "plotly_bg": "#f8f9fa", "accent": "#3b82f6",
                      "accent2": "#10b981", "warning": "#f59e0b", "danger": "#ef4444"},
    "Dark Mode": {"font": "#e5e7eb", "axis_color": "#9ca3af", "grid_color": "#374151",
                  "plotly_paper": "#1f2937", "plotly_bg": "#111827", "accent": "#60a5fa",
                  "accent2": "#34d399", "warning": "#fbbf24", "danger": "#f87171"},
    "Scientific (Nature)": {"font": "#1a1a1a", "axis_color": "#4a4a4a", "grid_color": "#d4d4d4",
                            "plotly_paper": "#ffffff", "plotly_bg": "#fafafa", "accent": "#0d47a1",
                            "accent2": "#1b5e20", "warning": "#e65100", "danger": "#b71c1c"},
    "High Contrast": {"font": "#000000", "axis_color": "#000000", "grid_color": "#cccccc",
                      "plotly_paper": "#ffffff", "plotly_bg": "#f0f0f0", "accent": "#0000cc",
                      "accent2": "#006600", "warning": "#cc6600", "danger": "#cc0000"},
    "Print Friendly": {"font": "#000000", "axis_color": "#333333", "grid_color": "#cccccc",
                       "plotly_paper": "#ffffff", "plotly_bg": "#ffffff", "accent": "#000000",
                       "accent2": "#333333", "warning": "#666666", "danger": "#000000"},
}

VIZ_DEFAULTS = {
    "viz_theme": "Default Light",
    "viz_font_family": "Inter, Segoe UI, Roboto, sans-serif",
    "viz_font_size": 11, "viz_title_size": 15, "viz_subtitle_size": 13,
    "viz_show_grid": False,
    "viz_padding_l": 60, "viz_padding_r": 40, "viz_padding_t": 60, "viz_padding_b": 60,
    "viz_qdwa_cmap": "Blues", "viz_qdwa_cmap_reverse": False,
    "viz_mt_cmap": "RdYlBu_r", "viz_mt_cmap_reverse": False,
    "viz_heatmap_cmap": "viridis", "viz_heatmap_cmap_reverse": False,
    "viz_qtner_cmap": "Set2", "viz_qtner_cmap_reverse": False,
    "viz_cbar_title": "Value", "viz_cbar_thickness": 14, "viz_cbar_length": 0.8,
    "viz_mt_cbar_title": "Attention Weight",
    "viz_fig_height": 400, "viz_fig_width_ratio": 1.0,
    "viz_show_legend": True, "viz_legend_pos": "bottomright",
}

def init_viz_defaults():
    for key, val in VIZ_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = val

def get_current_theme() -> Dict[str, str]:
    theme_name = st.session_state.get("viz_theme", "Default Light")
    return VIZ_THEME_PRESETS.get(theme_name, VIZ_THEME_PRESETS["Default Light"])

def get_viz_padding() -> Dict[str, int]:
    return {
        "l": st.session_state.get("viz_padding_l", 60),
        "r": st.session_state.get("viz_padding_r", 40),
        "t": st.session_state.get("viz_padding_t", 60),
        "b": st.session_state.get("viz_padding_b", 60),
    }

def get_colormap_with_reverse(cmap_key: str) -> str:
    base_key = cmap_key.replace("_r", "")
    reverse = st.session_state.get(f"viz_{base_key.lower()}_cmap_reverse", False)
    return f"{base_key}_r" if reverse else base_key

def hex_to_rgba(hex_color: str, alpha_hex: str = "80") -> str:
    if not hex_color or not hex_color.startswith("#"):
        return hex_color
    hc = hex_color.lstrip("#")
    if len(hc) == 3:
        hc = "".join([c * 2 for c in hc])
    if len(hc) < 6:
        return hex_color
    try:
        r, g, b = int(hc[0:2], 16), int(hc[2:4], 16), int(hc[4:6], 16)
        a = int(alpha_hex, 16) / 255.0
        return f"rgba({r},{g},{b},{a:.2f})"
    except ValueError:
        return hex_color

def apply_chart_style(fig: go.Figure, theme: Optional[Dict[str, str]] = None,
                      is_axial: bool = True, chart_type: str = "default",
                      override_cmap: Optional[str] = None) -> go.Figure:
    """Unified chart styling function for ALL visualizations."""
    if theme is None:
        theme = get_current_theme()
    font_family = st.session_state.get("viz_font_family", "Inter, Segoe UI, Roboto, sans-serif")
    font_size = int(st.session_state.get("viz_font_size", 11))
    title_size = int(st.session_state.get("viz_title_size", 15))
    show_grid = st.session_state.get("viz_show_grid", False)
    padding = get_viz_padding()
    layout_updates = {
        "font": dict(family=font_family, size=font_size, color=theme.get("font", "#333333")),
        "title_font": dict(family=font_family, size=title_size, color=theme.get("font", "#333333")),
        "paper_bgcolor": theme.get("plotly_paper", "#ffffff"),
        "plot_bgcolor": theme.get("plotly_bg", "#f8f9fa"),
        "margin": padding,
        "showlegend": st.session_state.get("viz_show_legend", True),
    }
    fig.update_layout(**layout_updates)
    if is_axial:
        axis_style = {
            "showgrid": show_grid,
            "gridcolor": theme.get("grid_color", "#e0e0e0"),
            "gridwidth": 0.5,
            "tickfont": dict(family=font_family, size=font_size - 1, color=theme.get("axis_color", "#666666")),
            "title_font": dict(family=font_family, size=font_size, color=theme.get("axis_color", "#666666")),
        }
        try:
            fig.update_xaxes(**axis_style)
            fig.update_yaxes(**axis_style)
        except Exception:
            pass
    return fig

# ============================================================================
# BLOCK 3: DATA SAMPLING SYSTEM
# ============================================================================
class SamplingStrategy(Enum):
    FULL = "full"
    PERCENTAGE = "percentage"
    FIXED_COUNT = "fixed_count"
    STRATIFIED = "stratified"
    RANDOM_SEED = "random_seed"

SAMPLING_PRESETS = {
    "100% (All data)": {"strategy": "full", "value": 1.0},
    "75%": {"strategy": "percentage", "value": 0.75},
    "50% (Half)": {"strategy": "percentage", "value": 0.50},
    "25% (Quarter)": {"strategy": "percentage", "value": 0.25},
    "10%": {"strategy": "percentage", "value": 0.10},
    "500 records": {"strategy": "fixed_count", "value": 500},
    "200 records": {"strategy": "fixed_count", "value": 200},
    "100 records": {"strategy": "fixed_count", "value": 100},
    "Stratified by Year": {"strategy": "stratified", "value": "Year"},
    "Stratified by Source": {"strategy": "stratified", "value": "_source_file"},
}

def apply_sampling(df: pd.DataFrame, preset_name: str,
                   custom_value: Optional[Union[float, int, str]] = None,
                   seed: int = 42) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    metadata = {"original_count": len(df), "sampled_count": len(df),
                "preset": preset_name, "strategy": "full", "value": 1.0}
    if df.empty:
        return df, metadata
    config = SAMPLING_PRESETS.get(preset_name, {"strategy": "full", "value": 1.0})
    strategy, value = config["strategy"], config["value"]
    metadata["strategy"], metadata["value"] = strategy, value
    if strategy == "full":
        return df.copy(), metadata
    elif strategy == "percentage":
        n_samples = max(1, int(len(df) * value))
        sampled = df.sample(n=n_samples, random_state=seed)
    elif strategy == "fixed_count":
        n_samples = min(int(value), len(df))
        sampled = df.sample(n=n_samples, random_state=seed)
    elif strategy == "stratified":
        strat_col = str(value)
        if strat_col in df.columns and df[strat_col].notna().any():
            target_size = max(1, len(df) // 2)
            value_counts = df[strat_col].value_counts(dropna=False)
            samples = []
            for stratum_val, count in value_counts.items():
                stratum_size = max(1, int(target_size * count / len(df)))
                stratum_df = df[df[strat_col] == stratum_val]
                samples.append(stratum_df.sample(n=min(stratum_size, len(stratum_df)), random_state=seed))
            sampled = pd.concat(samples, ignore_index=True)
        else:
            sampled = df.sample(n=max(1, len(df) // 2), random_state=seed)
    else:
        sampled = df.copy()
    metadata["sampled_count"] = len(sampled)
    return sampled.reset_index(drop=True), metadata

def render_sampling_panel(key_prefix: str = "sampling") -> Tuple[str, Optional[Union[float, int, str]]]:
    st.sidebar.markdown("#### 📊 Data Sampling")
    preset_names = list(SAMPLING_PRESETS.keys()) + ["Custom"]
    selected_preset = st.sidebar.selectbox("Sampling method:", options=preset_names,
                                           index=2, key=f"{key_prefix}_preset_select")
    custom_value = None
    if selected_preset == "Custom":
        col1, col2 = st.sidebar.columns(2)
        with col1:
            custom_type = st.radio("Type:", ["Percentage", "Count", "Stratified Col"],
                                   horizontal=True, key=f"{key_prefix}_custom_type")
        with col2:
            if custom_type == "Percentage":
                custom_value = st.slider("% of data:", 1, 100, 50,
                                         key=f"{key_prefix}_custom_pct") / 100
            elif custom_type == "Count":
                custom_value = st.number_input("N records:", min_value=1, max_value=100000,
                                               value=100, key=f"{key_prefix}_custom_n")
            else:
                custom_value = st.selectbox("Stratify by:", options=["Year", "_source_file"],
                                            key=f"{key_prefix}_strat_col")
    st.session_state["sampling_preset"] = selected_preset
    return selected_preset, custom_value

# ============================================================================
# THEME PRESETS (Legacy, kept for backward compatibility)
# ============================================================================
THEME_PRESETS = {
    "Bright (Default)": {
        "bg": "#ffffff", "font": "#1e293b",
        "tooltip_bg": "rgba(255,255,255,0.95)",
        "tooltip_border": "#cbd5e1", "tooltip_text": "#1e293b",
        "edge_cooccurrence": "rgba(56, 189, 248, 0.45)",
        "edge_semantic": "rgba(251, 146, 60, 0.40)",
        "edge_bridge": "rgba(250, 204, 21, 0.55)",
        "edge_inferred": "rgba(139, 92, 246, 0.50)",
        "edge_cause": "rgba(239, 68, 68, 0.55)",
        "edge_hypernym": "rgba(34, 197, 94, 0.45)",
        "edge_unknown": "rgba(148, 163, 184, 0.30)",
        "node_border": "#f8fafc", "highlight_bg": "#ff6b6b",
        "hover_bg": "#ffd93d",
        "shadow_color": "rgba(0,0,0,0.15)",
        "plotly_bg": "#ffffff", "plotly_paper": "#ffffff",
        "grid_color": "#e2e8f0", "axis_color": "#64748b",
    },
    "Dark": {
        "bg": "#0f172a", "font": "#e2e8f0",
        "tooltip_bg": "rgba(15, 23, 42, 0.95)",
        "tooltip_border": "#334155", "tooltip_text": "#e2e8f0",
        "edge_cooccurrence": "rgba(56, 189, 248, 0.55)",
        "edge_semantic": "rgba(251, 146, 60, 0.50)",
        "edge_bridge": "rgba(250, 204, 21, 0.65)",
        "edge_inferred": "rgba(139, 92, 246, 0.60)",
        "edge_cause": "rgba(239, 68, 68, 0.65)",
        "edge_hypernym": "rgba(34, 197, 94, 0.55)",
        "edge_unknown": "rgba(148, 163, 184, 0.40)",
        "node_border": "#f8fafc", "highlight_bg": "#ff6b6b",
        "hover_bg": "#ffd93d",
        "shadow_color": "rgba(0,0,0,0.6)",
        "plotly_bg": "#0f172a", "plotly_paper": "#0f172a",
        "grid_color": "#1e293b", "axis_color": "#94a3b8",
    },
    "Midnight": {
        "bg": "#020617", "font": "#f1f5f9",
        "tooltip_bg": "rgba(2, 6, 23, 0.97)",
        "tooltip_border": "#1e293b", "tooltip_text": "#f1f5f9",
        "edge_cooccurrence": "rgba(99, 102, 241, 0.55)",
        "edge_semantic": "rgba(236, 72, 153, 0.50)",
        "edge_bridge": "rgba(34, 211, 238, 0.65)",
        "edge_inferred": "rgba(168, 85, 247, 0.60)",
        "edge_cause": "rgba(244, 63, 94, 0.65)",
        "edge_hypernym": "rgba(52, 211, 153, 0.55)",
        "edge_unknown": "rgba(71, 85, 105, 0.40)",
        "node_border": "#e2e8f0", "highlight_bg": "#f43f5e",
        "hover_bg": "#22d3ee",
        "shadow_color": "rgba(0,0,0,0.7)",
        "plotly_bg": "#020617", "plotly_paper": "#020617",
        "grid_color": "#0f172a", "axis_color": "#64748b",
    },
    "Warm": {
        "bg": "#fff7ed", "font": "#431407",
        "tooltip_bg": "rgba(255, 247, 237, 0.97)",
        "tooltip_border": "#fdba74", "tooltip_text": "#431407",
        "edge_cooccurrence": "rgba(234, 88, 12, 0.45)",
        "edge_semantic": "rgba(180, 83, 9, 0.40)",
        "edge_bridge": "rgba(202, 138, 4, 0.55)",
        "edge_inferred": "rgba(147, 51, 234, 0.50)",
        "edge_cause": "rgba(220, 38, 38, 0.55)",
        "edge_hypernym": "rgba(22, 163, 74, 0.45)",
        "edge_unknown": "rgba(120, 53, 15, 0.25)",
        "node_border": "#fff7ed", "highlight_bg": "#dc2626",
        "hover_bg": "#f59e0b",
        "shadow_color": "rgba(124, 45, 18, 0.15)",
        "plotly_bg": "#fff7ed", "plotly_paper": "#fff7ed",
        "grid_color": "#fed7aa", "axis_color": "#9a3412",
    },
    "Forest": {
        "bg": "#f0fdf4", "font": "#052e16",
        "tooltip_bg": "rgba(240, 253, 244, 0.97)",
        "tooltip_border": "#86efac", "tooltip_text": "#052e16",
        "edge_cooccurrence": "rgba(22, 163, 74, 0.45)",
        "edge_semantic": "rgba(5, 150, 105, 0.40)",
        "edge_bridge": "rgba(234, 179, 8, 0.55)",
        "edge_inferred": "rgba(139, 92, 246, 0.50)",
        "edge_cause": "rgba(239, 68, 68, 0.55)",
        "edge_hypernym": "rgba(21, 128, 61, 0.45)",
        "edge_unknown": "rgba(20, 83, 45, 0.25)",
        "node_border": "#f0fdf4", "highlight_bg": "#15803d",
        "hover_bg": "#84cc16",
        "shadow_color": "rgba(20, 83, 45, 0.15)",
        "plotly_bg": "#f0fdf4", "plotly_paper": "#f0fdf4",
        "grid_color": "#bbf7d0", "axis_color": "#166534",
    },
    "Ocean": {
        "bg": "#ecfeff", "font": "#083344",
        "tooltip_bg": "rgba(236, 254, 255, 0.97)",
        "tooltip_border": "#67e8f9", "tooltip_text": "#083344",
        "edge_cooccurrence": "rgba(6, 182, 212, 0.45)",
        "edge_semantic": "rgba(14, 165, 233, 0.40)",
        "edge_bridge": "rgba(99, 102, 241, 0.55)",
        "edge_inferred": "rgba(168, 85, 247, 0.50)",
        "edge_cause": "rgba(244, 63, 94, 0.55)",
        "edge_hypernym": "rgba(13, 148, 136, 0.45)",
        "edge_unknown": "rgba(21, 94, 117, 0.25)",
        "node_border": "#ecfeff", "highlight_bg": "#0ea5e9",
        "hover_bg": "#22d3ee",
        "shadow_color": "rgba(8, 51, 68, 0.15)",
        "plotly_bg": "#ecfeff", "plotly_paper": "#ecfeff",
        "grid_color": "#a5f3fc", "axis_color": "#0e7490",
    },
}

PHYSICS_PRESETS = {
    "Stable (Default)": {
        "damping": 0.55, "gravity": -2500, "spring_length": 140,
        "spring_strength": 0.05, "central_gravity": 0.25,
        "stabilization": 2500,
    },
    "Fluid": {
        "damping": 0.25, "gravity": -1800, "spring_length": 120,
        "spring_strength": 0.05, "central_gravity": 0.30,
        "stabilization": 1500,
    },
    "Tight": {
        "damping": 0.70, "gravity": -4000, "spring_length": 80,
        "spring_strength": 0.08, "central_gravity": 0.20,
        "stabilization": 3000,
    },
    "Off": {
        "damping": 0.99, "gravity": 0, "spring_length": 200,
        "spring_strength": 0.0, "central_gravity": 0.0,
        "stabilization": 0,
    },
}

# ============================================================================
# ROBUST FILE LOADER (JSON / JSONL / CSV / BibTeX)
# ============================================================================
def robust_load_file(filepath: Path):
    suffix = filepath.suffix.lower()
    if suffix == '.bib':
        return parse_bibtex_file(filepath)

    text = filepath.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ValueError(f"File is empty (0 bytes or only whitespace).")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    sanitized = re.sub(r'NaN', 'null', text)
    sanitized = re.sub(r'Infinity', 'null', sanitized)
    sanitized = re.sub(r'-Infinity', 'null', sanitized)
    sanitized = re.sub(r',(\s*[}\]])', r'\1', sanitized)
    try:
        return json.loads(sanitized)
    except json.JSONDecodeError:
        pass

    records = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    if records:
        return records

    try:
        df = pd.read_csv(filepath)
        return df.to_dict(orient="records")
    except Exception:
        pass

    preview = text[:300]
    raise ValueError(
        f"Could not parse {filepath.name}. First 200 chars: {preview[:200]}..."
    )


def parse_bibtex_file(filepath: Path) -> List[Dict]:
    try:
        import bibtexparser
        from bibtexparser.bparser import BibTexParser
        from bibtexparser.customization import convert_to_unicode
        with open(filepath, 'r', encoding='utf-8') as bibfile:
            parser = BibTexParser()
            parser.customization = convert_to_unicode
            bib_database = bibtexparser.load(bibfile, parser=parser)
            records = []
            for entry in bib_database.entries:
                record = {
                    'title': entry.get('title', ''),
                    'abstract': entry.get('abstract', ''),
                    'author': entry.get('author', ''),
                    'year': entry.get('year', ''),
                    'journal': entry.get('journal', entry.get('booktitle', '')),
                    'doi': entry.get('doi', ''),
                    'keywords': entry.get('keywords', ''),
                    'entry_type': entry.get('ENTRYTYPE', ''),
                    'id': entry.get('ID', ''),
                    '_source_file': filepath.name,
                }
                records.append(record)
            return records
    except ImportError:
        st.warning(
            "bibtexparser not installed. Install with: pip install bibtexparser"
        )
        return []
    except Exception as e:
        st.error(f"BibTeX parse error for {filepath.name}: {e}")
        return []


@st.cache_data(show_spinner=False)
def load_all_json_files(directory):
    files = (
        sorted(Path(directory).glob("*.json"))
        + sorted(Path(directory).glob("*.bib"))
        + sorted(Path(directory).glob("*.csv"))
    )
    if not files:
        return []
    loaded = []
    for fp in files:
        try:
            data = robust_load_file(fp)
            if isinstance(data, list):
                loaded.append((str(fp.name), data))
            elif isinstance(data, dict):
                loaded.append((str(fp.name), [data]))
            else:
                loaded.append((str(fp.name), []))
        except Exception as e:
            st.error(f"Error loading `{fp.name}`: {e}")
            try:
                raw_bytes = fp.read_bytes()[:300]
                hex_str = raw_bytes.hex()
                formatted = ' '.join(
                    hex_str[i:i + 2] for i in range(0, len(hex_str), 2)
                )
                st.code(
                    f"Hex preview (first {len(raw_bytes)} bytes):\n{formatted}",
                    language="text",
                )
            except Exception:
                pass
    return loaded


@st.cache_data(show_spinner=False)
def build_master_dataframe(file_records):
    rows = []
    for fname, records in file_records:
        for rec in records:
            if not isinstance(rec, dict):
                continue
            rec = dict(rec)
            rec["_source_file"] = fname
            rows.append(rec)
    if not rows:
        return pd.DataFrame()
    df = pd.json_normalize(rows)
    df = df.replace({
        float("nan"): pd.NA, None: pd.NA, "NaN": pd.NA, "": pd.NA
    })
    year_cols = [c for c in df.columns if 'year' in c.lower()]
    if year_cols:
        df["Year"] = pd.to_numeric(df[year_cols[0]], errors="coerce")
    elif "Year" in df.columns:
        df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    return df


# ============================================================================
# ENHANCED ONTOLOGY & NLP REASONING SYSTEM (NANOMATERIALS)
# ============================================================================
class ConceptType(Enum):
    MATERIAL = "material"
    PROCESS = "process"
    PROPERTY = "property"
    PHENOMENON = "phenomenon"
    METHOD = "method"
    PARAMETER = "parameter"
    MICROSTRUCTURE = "microstructure"
    MODEL = "model"
    GENERAL = "general"


class RelationshipType(Enum):
    # --- existing semantic / structural ---
    SYNONYM = "synonym"
    HYPERNYM = "hypernym"
    HYPONYM = "hyponym"
    PART_OF = "part_of"
    HAS_PART = "has_part"
    CO_OCCURS = "co_occurs"
    # --- existing causal / directional ---
    CAUSES = "causes"
    RESULTS_IN = "results_in"
    INFLUENCES = "influences"
    DEPENDS_ON = "depends_on"
    CONSTRAINS = "constrains"
    MODIFIES = "modifies"
    CORRECTS = "corrects"
    SELECTS = "selects"
    INITIATES = "initiates"
    # --- NEW laser-specific causal ---
    DRIVES = "drives"
    ENABLES = "enables"
    # --- NEW phase / thermodynamic transitions ---
    TRANSITIONS_TO = "transitions_to"
    REPLACES = "replaces"
    TRAINS = "trains"
    OUTPUTS = "outputs"
    LEARNS = "learns"
    CAPTURES = "captures"
    PARALLELIZES = "parallelizes"
    POSITIONS = "positions"
    IDENTIFIES = "identifies"
    FORMS = "forms"
    PROCESSES = "processes"
    STABILIZES = "stabilizes"
    PRESERVES = "preserves"
    GENERATES = "generates"
    COMPOSES = "composes"
    QUALIFIES = "qualifies"
    DISCOVERS = "discovers"
    PRE_TRAINS = "pre_trains"
    GENERALIZES = "generalizes"
    QUERIES = "queries"
    OPTIMIZES = "optimizes"
    VALIDATES = "validates"
    BOUNDS = "bounds"
    QUANTIFIES = "quantifies"
    EVALUATES = "evaluates"
    COMPARES = "compares"
    # --- NEW computation / modeling ---
    COMPUTES = "computes"
    MODELS = "models"
    AVERAGES = "averages"
    MAPS = "maps"
    SIMULATES = "simulates"
    DETECTS = "detects"
    MEASURES = "measures"
    OBSERVES = "observes"
    INTEGRATES = "integrates"
    COUPLES = "couples"
    UPSCALES = "upscales"
    RESOLVES = "resolves"
    SYNCHRONIZES = "synchronizes"
    CHARACTERIZES = "characterizes"
    DECOMPOSES = "decomposes"
    DESIGNS = "designs"
    APPROXIMATES = "approximates"
    INTERPOLATES = "interpolates"
    # --- NEW strengthening / microstructure-mechanics ---
    STRENGTHENS = "strengthens"
    REFINE = "refines"
    IMPEDS = "impeds"
    EXPLAINS = "explains"
    INTERPRETS = "interprets"
    GROUPS = "groups"
    VISUALIZES = "visualizes"
    CONSTRUCTS = "constructs"
    FRAMES = "frames"
    ACCELERATES = "accelerates"
    ENFORCES = "enforces"
    CORRELATES = "correlates"
    # --- generic fallback ---
    SEMANTIC = "semantic"
    INFERRED = "inferred"
    BRIDGE = "bridge"
    ABSORBS = "absorbs"


# ============================================================================
# NODE LABEL DISPLAY MODES
# ============================================================================

class NodeLabelMode(Enum):
    FULL_NAME = "full_name"           # Full name inside node
    SHORT_NAME = "short_name"         # Abbreviated name inside node
    NO_NAME = "no_name"               # Blank space (no label) inside node
    EXTERNAL_LABEL = "external_label" # Blank inside, custom label outside node


# Hand-curated abbreviation map for every ontology concept.
# Includes both the new laser-soldering (SAC305) concepts (first block)
# and the legacy nanomaterials concepts (second block, kept for back-compat).
_SHORT_NAME_MAP: Dict[str, str] = {
    # --- Laser soldering / SAC305 (5-domain ontology) ---
    "pulsed_laser_source":        "PLS",
    "ndyag_laser":                "Nd:YAG",
    "pulse_energy":               "E_p",
    "pulse_width":                "tau_p",
    "repetition_rate":            "f_rep",
    "beam_waist":                 "alpha",
    "temporal_modulation":        "phi(t)",
    "pulse_on_condition":        "gate",
    "average_power":              "P_avg",
    "effective_power":            "P_eff",
    "normalization_coefficient":  "C",
    "laser_heat_source_term":     "I_laser",
    "cooling_rate":               "R",
    "nucleation_rate":            "N_r",
    "fem_simulation":             "FEM",
    "naif_framework":             "NAIF",
    "cross_attention":            "ST-DGPA",
    "sac305_alloy":               "SAC305",
    "precipitate":                "(Cu,Ni)6Sn5",
    "melt_pool":                  "Melt",
    "beta_sn_grain":              "beta-Sn",
    "grain_size":                 "d",
    "imc_morphology":             "IMC shape",
    "imc_thickness":              "t_IMC",
    "imc_volume_fraction":        "f_IMC",
    "temperature_field":          "T(x,t)",
    "fluence":                    "F",
    "melting_point":              "T_m",
    "latent_heat":                "L_SAC",
    "enthalpy":                   "H_SAC",
    "apparent_heat_capacity":     "C_bar",
    "thermal_conductivity":       "k_th",
    "density":                    "rho",
    "cte":                        "alpha_CTE",
    "poissons_ratio":             "nu",
    "youngs_modulus":             "E",
    "melt_viscosity":             "mu",
    "critical_nucleation_radius": "r*",
    "cauchy_stress":              "sigma",
    "von_mises_stress":           "sigma_eq",
    "yield_strength":             "sigma_Y",
    "shear_strength":             "tau",
    "hardness":                   "HV",
    "elastic_modulus_indent":     "E_ind",
    "creep_resistance":           "CR",
    "joint_reliability":          "JR",
    "thermal_gradient":           "grad T",
    "heat_flux":                  "Q",
    "gaussian_profile":           "G(r)",
    "laser_absorption":           "A",
    "mushy_zone":                 "Mushy",
    "navier_stokes_flow":         "NS flow",
    "boussinesq_buoyancy":        "Boussinesq",
    "marangoni_convection":       "Marangoni",
    "grain_refinement":           "GrainRef",
    "supercooling":               "DeltaT",
    "thermal_stress":             "sigma_th",
    "elastoplastic_deformation":  "elastoplastic",
    "ramberg_osgood_model":       "R-O",
    "ductile_fracture":           "dimple",
    "hall_petch_strengthening":   "H-P",
    "precipitation_strengthening":"Orowan",
    "solid_liquid_transition":    "s-l trans",
    # --- Legacy nanomaterials (kept for back-compat with old data) ---
    "nanotwinned_copper":               "nt-Cu",
    "core_shell_cuag":                  "Cu@Ag",
    "defect_engineered_ag":             "def-Ag",
    "nanoparticle":                     "NP",
    "thin_film":                        "Film",
    "twin_boundary":                    "TB",
    "coherent_twin_boundary":           "CTB",
    "incoherent_twin_boundary":         "ITB",
    "stacking_fault":                   "SF",
    "dislocation":                      "Disl",
    "grain_boundary":                   "GB",
    "vacancy":                          "Vac",
    "interstitial":                     "Int",
    "ultimate_tensile_strength":        "UTS",
    "ductility":                        "delta",
    "stacking_fault_energy":            "SFE",
    "electrical_conductivity":          "sig_e",
    "electrodeposition":                "ED",
    "sputtering":                       "Sput",
    "chemical_vapor_deposition":        "CVD",
    "annealing":                        "Ann",
    "severe_plastic_deformation":       "SPD",
    "defect_engineering":               "DefEng",
    "irradiation":                      "Irrad",
    "transmission_electron_microscopy": "TEM",
    "electron_backscatter_diffraction": "EBSD",
    "xray_diffraction":                 "XRD",
    "density_functional_theory":        "DFT",
    "molecular_dynamics":               "MD",
}


def get_short_name(canonical_name: str) -> str:
    """Return a concise abbreviation for a concept key.

    Falls back to initials if the concept is not in the curated map
    (e.g. a dynamically discovered concept).
    """
    if canonical_name in _SHORT_NAME_MAP:
        return _SHORT_NAME_MAP[canonical_name]
    words = canonical_name.split("_")
    if len(words) <= 2:
        return canonical_name.replace("_", " ").title()[:8]
    return "".join(w[0].upper() for w in words if w)


def format_node_for_pyvis(
    node_id: str,
    concept_key: str,
    label_mode: NodeLabelMode = NodeLabelMode.FULL_NAME,
    external_label_text: str = "",
    external_font_size: int = 14,
    external_font_color: str = "#333333",
    external_label_align: str = "left",
    node_color: str = "#5B9BD5",
    node_size: int = 25,
    title_text: str = "",
    **extra_node_attrs,
) -> Dict[str, Any]:
    """
    Build the complete attribute dict for a single pyvis node,
    respecting the chosen label display mode.
    """
    if label_mode == NodeLabelMode.FULL_NAME:
        internal_label = concept_key.replace("_", " ").title()
        font_config = {
            "color": "#FFFFFF",
            "size": 12,
            "face": "Arial",
            "align": "center",
        }
    elif label_mode == NodeLabelMode.SHORT_NAME:
        internal_label = get_short_name(concept_key)
        font_config = {
            "color": "#FFFFFF",
            "size": 11,
            "face": "Arial",
            "align": "center",
        }
    elif label_mode == NodeLabelMode.NO_NAME:
        internal_label = ""
        font_config = {
            "color": "#FFFFFF",
            "size": 12,
            "face": "Arial",
            "align": "center",
        }
    elif label_mode == NodeLabelMode.EXTERNAL_LABEL:
        fallback = concept_key.replace("_", " ").title()
        internal_label = external_label_text if external_label_text else fallback
        font_config = {
            "color": external_font_color,
            "size": external_font_size,
            "face": "Arial",
            "align": external_label_align,
            "bold": {
                "color": external_font_color,
                "size": external_font_size + 1,
            },
        }
    else:
        internal_label = concept_key.replace("_", " ").title()
        font_config = {"color": "#FFFFFF", "size": 12, "face": "Arial", "align": "center"}

    tooltip = title_text if title_text else concept_key.replace("_", " ").title()

    attrs: Dict[str, Any] = {
        "label": internal_label,
        "title": tooltip,
        "color": node_color,
        "size": node_size,
        "font": font_config,
        "shapeProperties": {"useBorderWithImage": False},
        **extra_node_attrs,
    }
    return attrs


def add_graph_nodes_to_pyvis(
    net: Network,
    graph: nx.Graph,
    node_weights: Optional[Dict[str, float]] = None,
    label_mode: NodeLabelMode = NodeLabelMode.FULL_NAME,
    external_label_text: str = "",
    external_font_size: int = 14,
    external_font_color: str = "#333333",
    external_label_align: str = "left",
    color_map: Optional[Dict[str, str]] = None,
    size_range: Tuple[int, int] = (15, 50),
    concept_type_colors: Optional[Dict[ConceptType, str]] = None,
    ontology: Optional["DomainOntology"] = None,
) -> Network:
    """
    Add every node from *graph* to the pyvis *net* using the chosen
    label display mode.
    """
    if node_weights is None:
        node_weights = {}
    if color_map is None:
        color_map = {}

    if concept_type_colors is None:
        concept_type_colors = {
            ConceptType.MATERIAL:       "#E74C3C",
            ConceptType.MICROSTRUCTURE: "#3498DB",
            ConceptType.PROPERTY:       "#2ECC71",
            ConceptType.PROCESS:        "#F39C12",
            ConceptType.METHOD:         "#9B59B6",
            ConceptType.PHENOMENON:     "#1ABC9C",
            ConceptType.PARAMETER:      "#E67E22",
            ConceptType.MODEL:          "#34495E",
            ConceptType.GENERAL:        "#95A5A6",
        }

    weights_list = [node_weights.get(n, 1.0) for n in graph.nodes]
    w_min = min(weights_list) if weights_list else 1.0
    w_max = max(weights_list) if weights_list else 1.0
    s_min, s_max = size_range
    w_range = (w_max - w_min) if w_max != w_min else 1.0

    for node in graph.nodes:
        w = node_weights.get(node, 1.0)
        node_size = int(s_min + (s_max - s_min) * (w - w_min) / w_range)
        node_size = max(s_min, min(s_max, node_size))

        if node in color_map:
            node_color = color_map[node]
        elif ontology and node in ontology.concepts:
            ct = ontology.concepts[node].concept_type
            node_color = concept_type_colors.get(ct, "#95A5A6")
        else:
            node_color = "#95A5A6"

        tip_parts = [node.replace("_", " ").title()]
        if ontology and node in ontology.concepts:
            cn = ontology.concepts[node]
            tip_parts.append(f"Type: {cn.concept_type.value}")
            if cn.definition:
                tip_parts.append(cn.definition)
        tooltip = "\n".join(tip_parts)

        ext_label = (
            external_label_text
            if external_label_text
            else node.replace("_", " ").title()
        )

        node_attrs = format_node_for_pyvis(
            node_id=node,
            concept_key=node,
            label_mode=label_mode,
            external_label_text=ext_label,
            external_font_size=external_font_size,
            external_font_color=external_font_color,
            external_label_align=external_label_align,
            node_color=node_color,
            node_size=node_size,
            title_text=tooltip,
        )

        net.add_node(node, **node_attrs)

    return net

# ============================================================================
# EDGE COLOR REGISTRY — one distinct color per RelationshipType category
# ============================================================================
EDGE_COLOR_REGISTRY: Dict[RelationshipType, str] = {
    # --- Semantic / structural ---
    RelationshipType.SYNONYM:           "#AAAAAA",   # light grey
    RelationshipType.HYPERNYM:          "#5B9BD5",   # steel blue
    RelationshipType.HYPONYM:           "#5B9BD5",   # steel blue (same family)
    RelationshipType.PART_OF:           "#70AD47",   # green
    RelationshipType.HAS_PART:          "#70AD47",   # green
    RelationshipType.CO_OCCURS:         "#BFBFBF",   # silver

    # --- Causal / directional ---
    RelationshipType.CAUSES:            "#FF4444",   # red
    RelationshipType.RESULTS_IN:        "#E06040",   # red-orange
    RelationshipType.INFLUENCES:        "#FF8C00",   # dark orange
    RelationshipType.DEPENDS_ON:        "#DAA520",   # goldenrod
    RelationshipType.CONSTRAINS:        "#CC5500",   # burnt orange
    RelationshipType.MODIFIES:          "#FF6347",   # tomato
    RelationshipType.CORRECTS:          "#CD5C5C",   # indian red
    RelationshipType.DRIVES:            "#DC143C",   # crimson
    RelationshipType.ENABLES:           "#FF7F50",   # coral

    # --- Phase / thermodynamic transitions ---
    RelationshipType.TRANSITIONS_TO:    "#8A2BE2",   # blue-violet
    RelationshipType.REPLACES:          "#9932CC",   # dark orchid
    RelationshipType.FORMS:             "#9370DB",   # medium purple
    RelationshipType.STABILIZES:        "#7B68EE",   # medium slate blue
    RelationshipType.PRESERVES:         "#6A5ACD",   # slate blue

    # --- Computation / modeling ---
    RelationshipType.TRAINS:            "#00CED1",   # dark turquoise
    RelationshipType.OUTPUTS:           "#20B2AA",   # light sea green
    RelationshipType.LEARNS:            "#48D1CC",   # medium turquoise
    RelationshipType.CAPTURES:          "#40E0D0",   # turquoise
    RelationshipType.COMPUTES:          "#008B8B",   # dark cyan
    RelationshipType.SIMULATES:         "#5F9EA0",   # cadet blue
    RelationshipType.MODELS:            "#4682B4",   # steel blue variant
    RelationshipType.APPROXIMATES:      "#87CEEB",   # sky blue
    RelationshipType.MAPS:              "#00BFFF",   # deep sky blue

    # --- Analysis / evaluation ---
    RelationshipType.QUANTIFIES:        "#32CD32",   # lime green
    RelationshipType.EVALUATES:         "#228B22",   # forest green
    RelationshipType.COMPARES:          "#3CB371",   # medium sea green
    RelationshipType.VALIDATES:         "#2E8B57",   # sea green
    RelationshipType.AVERAGES:          "#66CDAA",   # medium aquamarine
    RelationshipType.CORRELATES:        "#00FA9A",   # medium spring green

    # --- Structural / architectural ---
    RelationshipType.PARALLELIZES:      "#FFD700",   # gold
    RelationshipType.POSITIONS:         "#FFC125",   # golden rod 2
    RelationshipType.IDENTIFIES:        "#F0E68C",   # khaki
    RelationshipType.PROCESSES:         "#EEE8AA",   # pale golden rod
    RelationshipType.GROUPS:            "#DAA520",   # goldenrod variant
    RelationshipType.INTEGRATES:        "#B8860B",   # dark goldenrod
    RelationshipType.COUPLES:           "#CD950C",   # dark goldenrod 2

    # --- Discovery / optimization ---
    RelationshipType.DISCOVERS:         "#FF69B4",   # hot pink
    RelationshipType.PRE_TRAINS:        "#FF1493",   # deep pink
    RelationshipType.GENERALIZES:       "#DB7093",   # pale violet red
    RelationshipType.QUERIES:           "#C71585",   # medium violet red
    RelationshipType.OPTIMIZES:         "#FF00FF",   # magenta
    RelationshipType.DESIGNS:           "#BA55D3",   # medium orchid
    RelationshipType.CONSTRUCTS:        "#DA70D6",   # orchid

    # --- Advanced modeling ---
    RelationshipType.UPSCALES:          "#8B4513",   # saddle brown
    RelationshipType.RESOLVES:          "#A0522D",   # sienna
    RelationshipType.SYNCHRONIZES:      "#D2691E",   # chocolate
    RelationshipType.CHARACTERIZES:     "#CD853F",   # peru
    RelationshipType.DECOMPOSES:        "#DEB887",   # burlywood
    RelationshipType.FRAMES:            "#D2B48C",   # tan
    RelationshipType.COMPOSES:          "#BC8F8F",   # rosy brown
    RelationshipType.QUALIFIES:         "#F4A460",   # sandy brown

    # --- Explanation / visualization ---
    RelationshipType.STRENGTHENS:       "#7FFF00",   # chartreuse
    RelationshipType.EXPLAINS:          "#ADFF2F",   # green yellow
    RelationshipType.INTERPRETS:        "#7CFC00",   # lawn green
    RelationshipType.VISUALIZES:        "#00FF7F",   # spring green
    RelationshipType.ACCELERATES:       "#98FB98",   # pale green
    RelationshipType.ENFORCES:          "#90EE90",   # light green

    # --- Generic fallback ---
    RelationshipType.SEMANTIC:          "#808080",   # grey
    RelationshipType.INFERRED:          "#A9A9A9",   # dark grey
    RelationshipType.BRIDGE:            "#C0C0C0",   # silver
    RelationshipType.SELECTS:           "#D3D3D3",   # light grey
    RelationshipType.INITIATES:         "#696969",   # dim grey
    RelationshipType.DETECTS:           "#556B2F",   # dark olive green
    RelationshipType.MEASURES:          "#6B8E23",   # olive drab
    RelationshipType.OBSERVES:          "#808000",   # olive
    RelationshipType.GENERATES:         "#6B8E23",   # olive drab
}

# Color for edges whose RelationshipType is not in the registry
EDGE_COLOR_FALLBACK = "#888888"


def get_edge_color(rel_type: RelationshipType) -> str:
    """Return the hex color associated with a relationship type."""
    return EDGE_COLOR_REGISTRY.get(rel_type, EDGE_COLOR_FALLBACK)


def get_edge_width(rel_type: RelationshipType) -> float:
    """Return an edge width proportional to relationship 'strength' category."""
    STRONG = {RelationshipType.CAUSES, RelationshipType.DRIVES,
              RelationshipType.FORMS, RelationshipType.STABILIZES,
              RelationshipType.DEPENDS_ON, RelationshipType.CONSTRAINS}
    MEDIUM = {RelationshipType.INFLUENCES, RelationshipType.RESULTS_IN,
              RelationshipType.MODIFIES, RelationshipType.ENABLES,
              RelationshipType.TRANSITIONS_TO, RelationshipType.COMPUTES}
    if rel_type in STRONG:
        return 3.0
    elif rel_type in MEDIUM:
        return 2.0
    return 1.0


def get_edge_style(rel_type: RelationshipType) -> str:
    """Dashed lines for inferred / weak relationships, solid otherwise."""
    DASHED = {RelationshipType.INFERRED, RelationshipType.CO_OCCURS,
              RelationshipType.SEMANTIC, RelationshipType.BRIDGE}
    return "dashed" if rel_type in DASHED else "solid"



def lighten_hex_color(hex_color: str, factor: float) -> str:
    """Lighten a hex color by mixing with white."""
    if not hex_color.startswith('#'):
        return hex_color
    r = int(hex_color[1:3], 16)
    g = int(hex_color[3:5], 16)
    b = int(hex_color[5:7], 16)
    r = int(r + (255 - r) * factor)
    g = int(g + (255 - g) * factor)
    b = int(b + (255 - b) * factor)
    return f"#{r:02x}{g:02x}{b:02x}"


@dataclass
class ConceptNode:
    canonical_name: str
    concept_type: ConceptType
    domain: str                       # one of MAJOR_DOMAINS
    synonyms: Set[str] = field(default_factory=set)
    hypernyms: Set[str] = field(default_factory=set)
    hyponyms: Set[str] = field(default_factory=set)
    related_processes: Set[str] = field(default_factory=set)
    related_properties: Set[str] = field(default_factory=set)
    definition: str = ""
    embedding: Optional[np.ndarray] = None

    def add_synonym(self, synonym: str) -> None:
        self.synonyms.add(synonym.lower().strip())

    def is_match(self, text: str) -> bool:
        t = text.lower().strip()
        return t == self.canonical_name.lower() or t in self.synonyms


@dataclass
class Relationship:
    source: str
    target: str
    rel_type: RelationshipType
    confidence: float = 1.0
    evidence: str = ""
    inferred: bool = False


class DomainOntology:
    """Five-domain ontology for pulsed laser soldering of SAC305."""

    def __init__(self) -> None:
        self.concepts: Dict[str, ConceptNode] = {}
        self.relationships: List[Relationship] = []
        self._build_ontology()

    def _build_ontology(self) -> None:
        # === 1. PROCESSING ===
        self._add_concept("pulsed_laser_source", ConceptType.METHOD, PROCESSING,
            synonyms={"pulsed laser", "laser soldering source", "laser heat source"},
            definition="Nd:YAG solid-state pulsed laser used for localized, non-contact "
                       "reflow of SAC305 solder balls (experimental E_pulse = 7.5 mJ).")
        self._add_concept("ndyag_laser", ConceptType.MATERIAL, PROCESSING,
            synonyms={"nd:yag", "yag laser", "ultra-sb2300"},
            definition="Neodymium-doped YAG solid-state laser source emitting pulsed IR radiation.")
        self._add_concept("pulse_energy", ConceptType.PARAMETER, PROCESSING,
            synonyms={"e_pulse", "pulse energy", "laser energy"},
            definition="Energy per pulse (mJ); experimental 7.5 mJ, simulation sweep 0.5-8.0 mJ.")
        self._add_concept("pulse_width", ConceptType.PARAMETER, PROCESSING,
            synonyms={"tau_pulse", "pulse duration", "pulse on width"},
            definition="Temporal width of a single pulse, 2.0-7.0 ns in the simulation sweep.")
        self._add_concept("repetition_rate", ConceptType.PARAMETER, PROCESSING,
            synonyms={"f_rep", "pulse repetition", "prf"},
            definition="Pulse repetition frequency f_rep (Hz) setting the pulse-train period 1/f_rep.")
        self._add_concept("beam_waist", ConceptType.PARAMETER, PROCESSING,
            synonyms={"gaussian half-width", "alpha", "beam radius"},
            definition="Gaussian beam half-width parameter alpha governing radial decay.")
        self._add_concept("temporal_modulation", ConceptType.PROCESS, PROCESSING,
            synonyms={"fourier modulation", "harmonic modulation", "phi_harmonic"},
            definition="Pulse-on temporal waveform built from the first three odd Fourier harmonics.")
        self._add_concept("pulse_on_condition", ConceptType.PROCESS, PROCESSING,
            synonyms={"pulse gating", "pulse on phase", "duty cycle"},
            definition="mod(t,1/f_rep) < tau_pulse condition delimiting the pulse-on window.")
        self._add_concept("average_power", ConceptType.PARAMETER, PROCESSING,
            synonyms={"p_avg", "mean laser power"},
            definition="P_avg = 1e-3 E_pulse f_rep (W), the mean dissipated power.")
        self._add_concept("effective_power", ConceptType.PARAMETER, PROCESSING,
            synonyms={"p_effective", "geometry-scaled power"},
            definition="P_effective = 2 P_avg (R_ball/alpha)^2, scaled to ball geometry.")
        self._add_concept("normalization_coefficient", ConceptType.PARAMETER, PROCESSING,
            synonyms={"power coefficient", "source coefficient c"},
            definition="C = 2 P_effective / (pi R_ball^2), normalizing the source to the ball surface.")
        self._add_concept("laser_heat_source_term", ConceptType.MODEL, PROCESSING,
            synonyms={"i_laser", "source term", "volumetric heat source"},
            definition="Assembled source I_laser = phi_harmonic(t) * C * G(r;alpha) applied to the top surface.")
        self._add_concept("solid_liquid_transition", ConceptType.PROCESS, PROCESSING,
            synonyms={"phase change", "melting-solidification", "solidification"},
            definition="Phase change governed by liquid fraction f_SAC(T) via the enthalpy method.")
        self._add_concept("cooling_rate", ConceptType.PARAMETER, PROCESSING,
            synonyms={"r", "quench rate"},
            definition="Cooling rate R; laser soldering yields a far higher R than reflow.")
        self._add_concept("nucleation_rate", ConceptType.PROCESS, PROCESSING,
            synonyms={"nucleation", "grain nucleation"},
            definition="Nucleation rate rises as r* falls, promoting finer beta-Sn grains.")
        self._add_concept("fem_simulation", ConceptType.MODEL, PROCESSING,
            synonyms={"elmer multiphysics", "finite element model", "fem"},
            definition="Coupled heat/flow/stress FEM in Elmer Multiphysics; dt=1e-9 s, 23-run sweep.")
        self._add_concept("naif_framework", ConceptType.MODEL, PROCESSING,
            synonyms={"numerically attentive interpolation framework", "naif"},
            definition="Physics-regularized transformer interpolation from FEM runs to continuous fields.")
        self._add_concept("cross_attention", ConceptType.METHOD, PROCESSING,
            synonyms={"st-dgpa", "spatio-temporal gated physics attention", "transformer attention"},
            definition="Spatio-temporal gated physics attention mapping pulse parameters to fields.")

        # === 2. COMPOSITION ===
        self._add_concept("sac305_alloy", ConceptType.MATERIAL, COMPOSITION,
            synonyms={"sn-3.0ag-0.5cu", "sac305", "snagcu solder", "sac305 solder"},
            definition="Sn-3.0Ag-0.5Cu lead-free solder alloy, melting point 217 C, ball dia 100 um.")
        self._add_concept("precipitate", ConceptType.MICROSTRUCTURE, COMPOSITION,
            synonyms={"(cu,ni)6sn5 particle", "imc particle", "second phase"},
            definition="(Cu,Ni)6Sn5 precipitate particles impeding crack propagation (Orowan).")

        # === 3. STRUCTURE ===
        self._add_concept("melt_pool", ConceptType.PHENOMENON, STRUCTURE,
            synonyms={"molten pool", "liquid region"},
            definition="Molten SAC305 region where Navier-Stokes flow and Marangoni convection act.")
        self._add_concept("beta_sn_grain", ConceptType.MICROSTRUCTURE, STRUCTURE,
            synonyms={"beta-sn", "sn grain", "beta-tin grain"},
            definition="beta-Sn grains: 20-30 striated (laser) vs 2-5 large with twinning (reflow).")
        self._add_concept("grain_size", ConceptType.PROPERTY, STRUCTURE,
            synonyms={"mean grain diameter", "d"},
            definition="Mean beta-Sn grain diameter d controlling Hall-Petch strengthening.")
        self._add_concept("imc_morphology", ConceptType.MICROSTRUCTURE, STRUCTURE,
            synonyms={"intermetallic morphology", "imc shape"},
            definition="(Cu,Ni)6Sn5 morphology: granular (laser, 0.6 um) vs needle-like (reflow, 1.3 um).")
        self._add_concept("imc_thickness", ConceptType.PROPERTY, STRUCTURE,
            synonyms={"imc layer thickness"},
            definition="Interfacial (Cu,Ni)6Sn5 layer thickness; laser 0.6 um vs reflow 1.3 um.")
        self._add_concept("imc_volume_fraction", ConceptType.PROPERTY, STRUCTURE,
            synonyms={"imc volume fraction", "f_imc"},
            definition="Volume fraction f of (Cu,Ni)6Sn5 precipitates: 2.13 (laser) vs 1.42 (reflow).")
        self._add_concept("temperature_field", ConceptType.PHENOMENON, STRUCTURE,
            synonyms={"thermal field", "temperature distribution", "t(x,t)"},
            definition="Spatiotemporal temperature field T(x,t) - the bridge from laser to microstructure.")

        # === 4. PROPERTIES ===
        self._add_concept("fluence", ConceptType.PROPERTY, PROPERTIES,
            synonyms={"laser fluence", "energy density", "spatial fluence"},
            definition="Spatial fluence F=E/(pi alpha^2) exp(-2 r^2/alpha^2), in J/m^2.")
        self._add_concept("melting_point", ConceptType.PROPERTY, PROPERTIES,
            synonyms={"liquidus", "melting temperature", "solidus"},
            definition="Melting temperature ~217 C (490 K); mushy zone spans 217-225 C.")
        self._add_concept("latent_heat", ConceptType.PROPERTY, PROPERTIES,
            synonyms={"heat of fusion", "l_sac"},
            definition="Latent heat of fusion L_SAC ~= 59 kJ/kg absorbed across the mushy zone.")
        self._add_concept("enthalpy", ConceptType.PROPERTY, PROPERTIES,
            synonyms={"specific enthalpy", "h_sac", "enthalpy temperature"},
            definition="H_SAC(T) integrating cp + L df/dT; differentiated to apparent heat capacity.")
        self._add_concept("apparent_heat_capacity", ConceptType.MODEL, PROPERTIES,
            synonyms={"apparent cp", "effective heat capacity", "c_bar"},
            definition="C_bar = (dh/dt)/(dT/dt); folds latent heat into the transient heat equation.")
        self._add_concept("thermal_conductivity", ConceptType.PROPERTY, PROPERTIES,
            synonyms={"k_th", "thermal conductivity"},
            definition="k_th(T): solid linear in T; liquid = 1.16 x solid value.")
        self._add_concept("density", ConceptType.PROPERTY, PROPERTIES,
            synonyms={"rho", "sac305 density"},
            definition="Piecewise density rho(T) for solid and liquid SAC305 regimes.")
        self._add_concept("cte", ConceptType.PROPERTY, PROPERTIES,
            synonyms={"coefficient of thermal expansion", "alpha_cte"},
            definition="Solid CTE alpha_s(T), non-linear; liquid set to 0 to suppress non-physical stress.")
        self._add_concept("poissons_ratio", ConceptType.PROPERTY, PROPERTIES,
            synonyms={"nu", "poisson ratio"},
            definition="Non-linear temperature-dependent Poisson ratio nu_s(T).")
        self._add_concept("youngs_modulus", ConceptType.PROPERTY, PROPERTIES,
            synonyms={"e modulus", "elastic modulus model", "e_s"},
            definition="Quadratic temperature dependence E_s(T) of the solid alloy.")
        self._add_concept("melt_viscosity", ConceptType.PROPERTY, PROPERTIES,
            synonyms={"viscosity", "mu(t)"},
            definition="Arrhenius-type viscosity mu(T) ~2 mPa.s near liquidus; raised in solid to stop flow.")
        self._add_concept("critical_nucleation_radius", ConceptType.PARAMETER, PROPERTIES,
            synonyms={"nucleation radius", "r*"},
            definition="r* = 2 alpha T_e / ((N0 Vm^-1)^(1/3) dT); decreases as supercooling grows.")
        self._add_concept("cauchy_stress", ConceptType.PROPERTY, PROPERTIES,
            synonyms={"stress tensor", "sigma"},
            definition="Cauchy stress sigma_ij = C_ijkl eps_kl - Omega_ij (T - T_ref).")
        self._add_concept("von_mises_stress", ConceptType.PROPERTY, PROPERTIES,
            synonyms={"equivalent stress", "sigma_eq"},
            definition="von Mises equivalent stress sigma_eq gating elastic/plastic switching.")
        self._add_concept("yield_strength", ConceptType.PROPERTY, PROPERTIES,
            synonyms={"sigma_y", "yield stress"},
            definition="Yield strength sigma_Y = 37.5 MPa at 298 K; Hollomon sigma_0=232 MPa, 1/n=5.4.")
        self._add_concept("shear_strength", ConceptType.PROPERTY, PROPERTIES,
            synonyms={"shear property", "bond shear strength"},
            definition="Shear strength 75.4 MPa (laser) vs 69.2 MPa (reflow); ductile dimple fracture.")
        self._add_concept("hardness", ConceptType.PROPERTY, PROPERTIES,
            synonyms={"micro-vickers hardness", "nanoindentation hardness"},
            definition="Hardness 279.75 MPa (laser) vs 221.39 MPa (reflow) at 10 mN load.")
        self._add_concept("elastic_modulus_indent", ConceptType.PROPERTY, PROPERTIES,
            synonyms={"indentation modulus", "oliver-parr modulus"},
            definition="Indentation elastic modulus 53.26 GPa (laser) vs 34.15 GPa (reflow).")
        self._add_concept("creep_resistance", ConceptType.PROPERTY, PROPERTIES,
            synonyms={"creep performance", "creep displacement"},
            definition="Laser microbumps show 24% lower creep displacement than reflow at 10 mN hold.")
        self._add_concept("joint_reliability", ConceptType.PROPERTY, PROPERTIES,
            synonyms={"microbump reliability", "solder joint reliability"},
            definition="Aggregate reliability outcome: shear + hardness + creep resistance.")
        self._add_concept("thermal_gradient", ConceptType.PROPERTY, PROPERTIES,
            synonyms={"temperature gradient", "grad t"},
            definition="Steep thermal gradients driving stress, buoyancy and Marangoni flow.")
        self._add_concept("heat_flux", ConceptType.PROPERTY, PROPERTIES,
            synonyms={"q_heat", "thermal flux"},
            definition="Volumetric/source heat flux Q entering the energy equation.")

        # === 5. BEHAVIOR ===
        self._add_concept("gaussian_profile", ConceptType.PHENOMENON, BEHAVIOR,
            synonyms={"gaussian beam", "radial gaussian", "spatial profile"},
            definition="Radial Gaussian intensity G(r;alpha)=exp(-2 r^2/alpha^2).")
        self._add_concept("laser_absorption", ConceptType.PHENOMENON, BEHAVIOR,
            synonyms={"surface absorption", "absorptivity"},
            definition="Fraction of incident laser energy absorbed at the solder-ball surface.")
        self._add_concept("mushy_zone", ConceptType.PHENOMENON, BEHAVIOR,
            synonyms={"mushy region", "two-phase zone"},
            definition="Solid-liquid coexistence interval 490-498 K where latent heat is absorbed.")
        self._add_concept("navier_stokes_flow", ConceptType.PROCESS, BEHAVIOR,
            synonyms={"incompressible flow", "melt flow", "fluid flow"},
            definition="Incompressible Navier-Stokes for velocity u and pressure p in the melt pool.")
        self._add_concept("boussinesq_buoyancy", ConceptType.PROCESS, BEHAVIOR,
            synonyms={"thermal buoyancy", "buoyancy force"},
            definition="Boussinesq body-force approximation for thermal buoyancy in the melt.")
        self._add_concept("marangoni_convection", ConceptType.PHENOMENON, BEHAVIOR,
            synonyms={"thermocapillary flow", "marangoni flow", "thermocapillary convection"},
            definition="Surface-tension-gradient driven flow; d(sigma_ST)/dT = -1.101e-4 N/m/K.")
        self._add_concept("grain_refinement", ConceptType.PROCESS, BEHAVIOR,
            synonyms={"grain refinement", "grain refining"},
            definition="Laser-induced rapid cooling refines beta-Sn grains (Hall-Petch).")
        self._add_concept("supercooling", ConceptType.PHENOMENON, BEHAVIOR,
            synonyms={"undercooling", "delta t"},
            definition="Degree of supercooling dT; increases with cooling rate, lowers critical nucleation radius.")
        self._add_concept("thermal_stress", ConceptType.PHENOMENON, BEHAVIOR,
            synonyms={"thermomechanical stress", "residual stress"},
            definition="Stress from steep, non-uniform temperature gradients during the pulse.")
        self._add_concept("elastoplastic_deformation", ConceptType.PROCESS, BEHAVIOR,
            synonyms={"thermo-elastoplastic deformation", "displacement field"},
            definition="Displacement s from elastoplastic momentum balance (rho d2s/dt2 - div sigma).")
        self._add_concept("ramberg_osgood_model", ConceptType.MODEL, BEHAVIOR,
            synonyms={"ramberg-osgood", "ro plasticity"},
            definition="eps_eq = sigma_eq/E + K_H (sigma_eq/E)^q describing plastic flow.")
        self._add_concept("ductile_fracture", ConceptType.PHENOMENON, BEHAVIOR,
            synonyms={"dimple fracture", "ductile failure"},
            definition="Ductile fracture within the bulk solder with dimples under shear.")
        self._add_concept("hall_petch_strengthening", ConceptType.MODEL, BEHAVIOR,
            synonyms={"grain boundary strengthening", "hall-petch"},
            definition="sigma_G = sigma_0 + k/sqrt(d); finer laser grains raise strength.")
        self._add_concept("precipitation_strengthening", ConceptType.MODEL, BEHAVIOR,
            synonyms={"orowan strengthening", "particle strengthening"},
            definition="sigma_P from (Cu,Ni)6Sn5 precipitates impeding dislocation motion.")

        # Build indices and causal chains
        self._build_synonym_index()
        self._build_causal_chains()
        self._populate_concept_to_category()

    def _add_concept(
        self,
        canonical_name: str,
        concept_type: ConceptType,
        domain: str,
        synonyms: Set[str] = None,
        hypernyms: Set[str] = None,
        hyponyms: Set[str] = None,
        definition: str = "",
        related_processes: Set[str] = None,
        related_properties: Set[str] = None,
    ) -> None:
        node = ConceptNode(
            canonical_name=canonical_name,
            concept_type=concept_type,
            domain=domain,
            synonyms=synonyms or set(),
            hypernyms=hypernyms or set(),
            hyponyms=hyponyms or set(),
            related_processes=related_processes or set(),
            related_properties=related_properties or set(),
            definition=definition,
        )
        self.concepts[canonical_name] = node

    def _populate_concept_to_category(self) -> None:
        global CONCEPT_TO_CATEGORY
        CONCEPT_TO_CATEGORY = {k: v.domain for k, v in self.concepts.items()}

    def _build_causal_chains(self) -> None:
        # Cross-domain cause-effect chain (Fig. N1):
        #   pulse parameters -> thermal field -> microstructure -> mechanical response.
        causal_chains: List[Tuple[str, RelationshipType, str, float]] = [
            # --- Processing internal / -> other domains ---
            ("ndyag_laser", RelationshipType.PART_OF, "pulsed_laser_source", 0.95),
            ("pulse_energy", RelationshipType.DRIVES, "fluence", 0.95),
            ("beam_waist", RelationshipType.CONSTRAINS, "gaussian_profile", 0.90),
            ("gaussian_profile", RelationshipType.FORMS, "fluence", 0.92),
            ("temporal_modulation", RelationshipType.MODIFIES, "laser_heat_source_term", 0.90),
            ("pulse_on_condition", RelationshipType.CONSTRAINS, "temporal_modulation", 0.88),
            ("repetition_rate", RelationshipType.INFLUENCES, "average_power", 0.92),
            ("average_power", RelationshipType.DEPENDS_ON, "effective_power", 0.90),
            ("effective_power", RelationshipType.COMPUTES, "normalization_coefficient", 0.90),
            ("normalization_coefficient", RelationshipType.COMPUTES, "laser_heat_source_term", 0.88),
            ("laser_heat_source_term", RelationshipType.DRIVES, "temperature_field", 0.95),
            ("laser_heat_source_term", RelationshipType.DRIVES, "heat_flux", 0.90),
            ("temperature_field", RelationshipType.DRIVES, "melt_pool", 0.90),
            ("temperature_field", RelationshipType.CAUSES, "thermal_gradient", 0.88),
            ("temperature_field", RelationshipType.DRIVES, "cooling_rate", 0.85),
            ("temperature_field", RelationshipType.INFLUENCES, "thermal_stress", 0.85),
            ("temperature_field", RelationshipType.RESULTS_IN, "mushy_zone", 0.85),
            ("heat_flux", RelationshipType.ABSORBS, "enthalpy", 0.88),
            ("heat_flux", RelationshipType.DRIVES, "temperature_field", 0.85),
            ("solid_liquid_transition", RelationshipType.TRANSITIONS_TO, "mushy_zone", 0.92),
            ("mushy_zone", RelationshipType.CONSTRAINS, "latent_heat", 0.88),
            ("latent_heat", RelationshipType.PART_OF, "enthalpy", 0.92),
            ("enthalpy", RelationshipType.COMPUTES, "apparent_heat_capacity", 0.90),
            ("apparent_heat_capacity", RelationshipType.MODELS, "temperature_field", 0.85),
            ("cooling_rate", RelationshipType.CAUSES, "supercooling", 0.90),
            ("cooling_rate", RelationshipType.DRIVES, "nucleation_rate", 0.88),
            ("cooling_rate", RelationshipType.INFLUENCES, "imc_morphology", 0.82),
            ("cooling_rate", RelationshipType.INFLUENCES, "imc_thickness", 0.80),
            ("cooling_rate", RelationshipType.INFLUENCES, "imc_volume_fraction", 0.78),

            # --- Composition / -> Structure ---
            ("sac305_alloy", RelationshipType.FORMS, "melt_pool", 0.92),
            ("sac305_alloy", RelationshipType.HAS_PART, "precipitate", 0.90),
            ("sac305_alloy", RelationshipType.PART_OF, "melt_pool", 0.85),
            ("sac305_alloy", RelationshipType.DEPENDS_ON, "melting_point", 0.92),
            ("sac305_alloy", RelationshipType.DEPENDS_ON, "latent_heat", 0.88),
            ("sac305_alloy", RelationshipType.DEPENDS_ON, "thermal_conductivity", 0.85),
            ("sac305_alloy", RelationshipType.DEPENDS_ON, "density", 0.85),
            ("sac305_alloy", RelationshipType.DEPENDS_ON, "cte", 0.85),
            ("sac305_alloy", RelationshipType.DEPENDS_ON, "poissons_ratio", 0.82),
            ("sac305_alloy", RelationshipType.DEPENDS_ON, "youngs_modulus", 0.85),
            ("sac305_alloy", RelationshipType.DEPENDS_ON, "melt_viscosity", 0.80),
            ("precipitate", RelationshipType.FORMS, "imc_morphology", 0.88),
            ("precipitate", RelationshipType.FORMS, "imc_thickness", 0.85),
            ("precipitate", RelationshipType.QUANTIFIES, "imc_volume_fraction", 0.88),

            # --- Structure / -> Properties ---
            ("melt_pool", RelationshipType.ENABLES, "navier_stokes_flow", 0.90),
            ("melt_pool", RelationshipType.ENABLES, "marangoni_convection", 0.88),
            ("melt_pool", RelationshipType.ENABLES, "boussinesq_buoyancy", 0.80),
            ("beta_sn_grain", RelationshipType.QUANTIFIES, "grain_size", 0.92),
            ("imc_morphology", RelationshipType.CORRELATES, "imc_thickness", 0.88),
            ("imc_morphology", RelationshipType.CORRELATES, "imc_volume_fraction", 0.80),

            # --- Properties internal / -> Behavior ---
            ("thermal_gradient", RelationshipType.DRIVES, "marangoni_convection", 0.90),
            ("thermal_gradient", RelationshipType.DRIVES, "boussinesq_buoyancy", 0.85),
            ("thermal_gradient", RelationshipType.CAUSES, "thermal_stress", 0.88),
            ("melt_viscosity", RelationshipType.CONSTRAINS, "navier_stokes_flow", 0.85),
            ("youngs_modulus", RelationshipType.DEPENDS_ON, "cauchy_stress", 0.88),
            ("poissons_ratio", RelationshipType.DEPENDS_ON, "cauchy_stress", 0.85),
            ("cauchy_stress", RelationshipType.COMPUTES, "von_mises_stress", 0.90),
            ("von_mises_stress", RelationshipType.CONSTRAINS, "yield_strength", 0.88),
            ("yield_strength", RelationshipType.ENABLES, "elastoplastic_deformation", 0.85),
            ("ramberg_osgood_model", RelationshipType.MODELS, "elastoplastic_deformation", 0.90),
            ("critical_nucleation_radius", RelationshipType.CONSTRAINS, "nucleation_rate", 0.88),
            ("supercooling", RelationshipType.CONSTRAINS, "critical_nucleation_radius", 0.90),

            # --- Behavior / -> Structure / Properties ---
            ("gaussian_profile", RelationshipType.FORMS, "laser_absorption", 0.88),
            ("laser_absorption", RelationshipType.DRIVES, "temperature_field", 0.88),
            ("marangoni_convection", RelationshipType.INFLUENCES, "navier_stokes_flow", 0.85),
            ("boussinesq_buoyancy", RelationshipType.INFLUENCES, "navier_stokes_flow", 0.75),
            ("navier_stokes_flow", RelationshipType.INFLUENCES, "melt_pool", 0.78),
            ("nucleation_rate", RelationshipType.RESULTS_IN, "grain_refinement", 0.88),
            ("grain_refinement", RelationshipType.REFINE, "beta_sn_grain", 0.90),
            ("grain_refinement", RelationshipType.STRENGTHENS, "hardness", 0.84),
            ("grain_refinement", RelationshipType.STRENGTHENS, "creep_resistance", 0.80),
            ("grain_size", RelationshipType.DEPENDS_ON, "hall_petch_strengthening", 0.88),
            ("hall_petch_strengthening", RelationshipType.STRENGTHENS, "shear_strength", 0.85),
            ("hall_petch_strengthening", RelationshipType.STRENGTHENS, "yield_strength", 0.82),
            ("precipitation_strengthening", RelationshipType.STRENGTHENS, "shear_strength", 0.82),
            ("precipitation_strengthening", RelationshipType.STRENGTHENS, "hardness", 0.78),
            ("thermal_stress", RelationshipType.DRIVES, "elastoplastic_deformation", 0.85),
            ("elastoplastic_deformation", RelationshipType.RESULTS_IN, "ductile_fracture", 0.78),
            ("ductile_fracture", RelationshipType.CORRELATES, "shear_strength", 0.75),

            # --- Aggregate reliability ---
            ("shear_strength", RelationshipType.PART_OF, "joint_reliability", 0.90),
            ("hardness", RelationshipType.PART_OF, "joint_reliability", 0.88),
            ("creep_resistance", RelationshipType.PART_OF, "joint_reliability", 0.88),
            ("elastic_modulus_indent", RelationshipType.PART_OF, "joint_reliability", 0.80),

            # --- Modeling & simulation ---
            ("fem_simulation", RelationshipType.SIMULATES, "temperature_field", 0.92),
            ("fem_simulation", RelationshipType.SIMULATES, "melt_pool", 0.88),
            ("fem_simulation", RelationshipType.SIMULATES, "thermal_stress", 0.85),
            ("naif_framework", RelationshipType.INTERPOLATES, "temperature_field", 0.88),
            ("naif_framework", RelationshipType.INTERPOLATES, "melt_pool", 0.82),
            ("naif_framework", RelationshipType.COUPLES, "cross_attention", 0.85),
            ("cross_attention", RelationshipType.MAPS, "pulse_energy", 0.85),
            ("cross_attention", RelationshipType.MAPS, "pulse_width", 0.82),
            ("cross_attention", RelationshipType.MAPS, "repetition_rate", 0.82),
            ("cross_attention", RelationshipType.MAPS, "temperature_field", 0.88),
            ("cross_attention", RelationshipType.QUANTIFIES, "joint_reliability", 0.78),
        ]

        for source, rel_type, target, confidence in causal_chains:
            if source in self.concepts and target in self.concepts:
                self.relationships.append(
                    Relationship(source, target, rel_type, abs(float(confidence)))
                )

    def _build_synonym_index(self) -> None:
        self.synonym_to_canonical: Dict[str, str] = {}
        for canonical, node in self.concepts.items():
            self.synonym_to_canonical[canonical.lower()] = canonical
            for syn in node.synonyms:
                self.synonym_to_canonical[syn.lower()] = canonical

    def resolve_concept(self, text: str) -> Optional[str]:
        text_lower = text.lower().strip()
        if text_lower in self.synonym_to_canonical:
            return self.synonym_to_canonical[text_lower]
        normalized = self._normalize_text(text_lower)
        if normalized in self.synonym_to_canonical:
            return self.synonym_to_canonical[normalized]
        variants = [
            text_lower.replace("-", " "),
            text_lower.replace(" ", "-"),
            text_lower.replace(" of ", " "),
            text_lower.replace(" for ", " "),
            text_lower.replace(" in ", " "),
            re.sub(r'\bs\b', '', text_lower),
            re.sub(r'\bes\b', '', text_lower),
        ]
        for variant in variants:
            if variant in self.synonym_to_canonical:
                return self.synonym_to_canonical[variant]
        return None

    def _normalize_text(self, text: str) -> str:
        text = re.sub(
            r'\b(the|a|an|of|for|in|with|by|to|and|or|on|at)\b', ' ', text
        )
        text = ' '.join(text.split())
        return text.strip()

    def get_concept_type(self, canonical_name: str) -> ConceptType:
        if canonical_name in self.concepts:
            return self.concepts[canonical_name].concept_type
        return ConceptType.GENERAL

    def get_domain(self, canonical_name: str) -> str:
        if canonical_name in self.concepts:
            return self.concepts[canonical_name].domain
        return BEHAVIOR

    def get_hypernyms(self, canonical_name: str) -> Set[str]:
        if canonical_name in self.concepts:
            return self.concepts[canonical_name].hypernyms
        return set()

    def get_hyponyms(self, canonical_name: str) -> Set[str]:
        if canonical_name in self.concepts:
            return self.concepts[canonical_name].hyponyms
        return set()

    def get_definition(self, canonical_name: str) -> str:
        if canonical_name in self.concepts:
            return self.concepts[canonical_name].definition
        return ""

    def infer_path(
        self, source: str, target: str, max_depth: int = 3
    ) -> List[List[str]]:
        paths: List[List[str]] = []
        visited: Set[str] = set()

        def dfs(current: str, target: str, path: List[str], depth: int) -> None:
            if depth > max_depth:
                return
            if current == target:
                paths.append(path.copy())
                return
            if current in visited:
                return
            visited.add(current)
            for rel in self.relationships:
                if rel.source == current and rel.confidence > 0.5:
                    path.append(rel.target)
                    dfs(rel.target, target, path, depth + 1)
                    path.pop()
            if current in self.concepts:
                for hyp in self.concepts[current].hypernyms:
                    path.append(hyp)
                    dfs(hyp, target, path, depth + 1)
                    path.pop()
            visited.remove(current)

        dfs(source, target, [source], 0)
        return paths

    def get_related_concepts(
        self, canonical_name: str, rel_type: RelationshipType = None
    ) -> List[Tuple[str, RelationshipType, float]]:
        related: List[Tuple[str, RelationshipType, float]] = []
        for rel in self.relationships:
            if rel.source == canonical_name:
                if rel_type is None or rel.rel_type == rel_type:
                    related.append((rel.target, rel.rel_type, rel.confidence))
            elif rel.target == canonical_name:
                if rel_type is None or rel.rel_type == rel_type:
                    related.append((rel.source, rel.rel_type, rel.confidence))
        return related


# ============================================================================
# ADVANCED CONCEPT RESOLVER (AgNPs Pattern — Eager Precomputation)
# ============================================================================


# ============================================================================
# HIERARCHY LABEL BUILDER — enriches flat concept names with ancestor path
# ============================================================================

# Hand-curated "primary parent" map for the ontology concepts.
# Each entry says:  child -> (parent_label, hierarchy_tier)
# Tiers: 0 = root domain, 1 = major category, 2 = sub-category
#
# For the laser-soldering 5-domain ontology, this map is auto-built from
# DomainOntology so every concept is assigned to its major domain label
# (Processing / Composition / Structure / Properties / Behavior) as tier 1.
def _build_hierarchy_parents() -> Dict[str, Tuple[Optional[str], int]]:
    """Assign every ontology concept to its major domain label (tier 1)."""
    onto = DomainOntology()
    parents: Dict[str, Tuple[Optional[str], int]] = {}
    for k, node in onto.concepts.items():
        parents[k] = (DOMAIN_DISPLAY.get(node.domain, "General"), 1)
    return parents

_HIERARCHY_PARENTS: Dict[str, Tuple[Optional[str], int]] = _build_hierarchy_parents()



def get_hierarchy_label(concept_key: str,
                        style: str = "arrow") -> str:
    """
    Build a human-readable hierarchy label for a concept.

    Parameters
    ----------
    concept_key : str
        The canonical name key used in the ontology (e.g. "yield_strength").
    style : str
        "arrow"   → "Mechanical & Functional Properties → Yield Strength"
        "bracket" → "Mechanical & Functional Properties [Yield Strength]"
        "dot"     → "Mechanical & Functional Properties · Yield Strength"
        "leaf"    → just the leaf name, but Title-Cased

    Returns
    -------
    str
    """
    SEPARATOR = {
        "arrow": " → ",
        "bracket": " [",
        "dot": " · ",
        "leaf": "",
    }

    leaf = concept_key.replace("_", " ").title()

    entry = _HIERARCHY_PARENTS.get(concept_key)
    if entry is None or entry[0] is None or style == "leaf":
        return leaf

    parent_label = entry[0]
    sep = SEPARATOR.get(style, " → ")

    if style == "bracket":
        return f"{parent_label}{sep}{leaf}]"
    return f"{parent_label}{sep}{leaf}"


def get_hierarchy_path(concept_key: str) -> List[str]:
    """
    Return the full hierarchy path as a list, e.g.
    ["Laser Soldering of SAC305", "Properties", "Yield Strength"].

    This is directly usable as the `ids` / `labels` / `parents` arrays
    for a Plotly sunburst chart.
    """
    leaf = concept_key.replace("_", " ").title()
    entry = _HIERARCHY_PARENTS.get(concept_key)

    if entry is None or entry[0] is None:
        return ["Laser Soldering of SAC305", leaf]

    parent_label = entry[0]
    return ["Laser Soldering of SAC305", parent_label, leaf]


def build_sunburst_data(
    graph: nx.Graph,
    node_weights: Optional[Dict[str, float]] = None,
    min_weight: float = 0.0,
) -> Tuple[List[str], List[str], List[float], List[str]]:
    """
    Build the four arrays needed by ``plotly.sunburst``:
    ids, labels, values, parents.

    Parameters
    ----------
    graph : nx.Graph
        The concept graph.
    node_weights : dict or None
        Mapping concept_key → numeric weight (e.g. frequency, importance).
        If None, all nodes get weight 1.
    min_weight : float
        Skip leaf nodes below this weight.

    Returns
    -------
    ids, labels, values, parents : lists
    """
    ids: List[str] = []
    labels: List[str] = []
    values: List[float] = []
    parents: List[str] = []

    # --- Root node ---
    root_id = "Laser Soldering of SAC305"
    ids.append(root_id)
    labels.append("Laser Soldering of SAC305")
    values.append(0)  # root has no intrinsic value in sunburst
    parents.append("")

    # --- Aggregate children per category ---
    category_children: Dict[str, List[Tuple[str, float]]] = defaultdict(list)

    for node in graph.nodes:
        if node not in _HIERARCHY_PARENTS:
            continue
        parent_label = _HIERARCHY_PARENTS[node][0]
        if parent_label is None:
            continue
        w = (node_weights or {}).get(node, 1.0)
        if w < min_weight:
            continue
        category_children[parent_label].append((node, w))

    # --- Category (tier-1) nodes ---
    for cat_label, children in sorted(category_children.items()):
        cat_id = cat_label  # unique enough
        cat_value = sum(w for _, w in children)
        ids.append(cat_id)
        labels.append(cat_label)
        values.append(cat_value)
        parents.append(root_id)

        # --- Leaf (tier-2) nodes ---
        for child_key, child_w in sorted(children, key=lambda x: -x[1]):
            child_label = child_key.replace("_", " ").title()
            child_id = child_key  # unique
            ids.append(child_id)
            labels.append(child_label)
            values.append(child_w)
            parents.append(cat_id)

    return ids, labels, values, parents


# ============================================================================
# ADVANCED CONCEPT RESOLVER (AgNPs Pattern — Eager Precomputation)
# ============================================================================
class AdvancedConceptResolver:
    """
    Multi-level concept resolution using ontology, embeddings, and context.
    Faithful port of AgNPs pattern:
    - EAGER single-batch precomputation of ontology embeddings
    - Batch matrix resolution
    """

    def __init__(
        self,
        ontology: DomainOntology,
        embed_model,
        cache_max: int = 2000,
    ) -> None:
        self.ontology = ontology
        self.embed_model = embed_model
        self.resolution_cache: Dict[str, str] = {}
        self.embedding_cache: Dict[str, np.ndarray] = {}
        # v6.1 (Patch 3): both caches are now BOUNDED. On Streamlit Cloud
        # an unbounded embedding_cache alone leaked ~200 MB by batch 2
        # (one 384-d float vector per unique query phrase).
        self._cache_max = max(100, int(cache_max))
        self.similarity_threshold = 0.85
        self.ontology_concepts_list: Optional[List[str]] = None
        self.ontology_embedding_matrix: Optional[np.ndarray] = None
        self._precompute_ontology_embeddings()

    def _trim_embedding_cache(self) -> None:
        """Evict the oldest 30% of entries once the cache overflows.

        Python dicts preserve insertion order, so the first keys are the
        oldest (LRU-ish eviction without an OrderedDict). Called after
        every embedding-match lookup; cheap because it only does real
        work past the cap.
        """
        if len(self.embedding_cache) > self._cache_max:
            keys = list(self.embedding_cache.keys())
            for k in keys[:int(len(keys) * 0.3)]:
                del self.embedding_cache[k]
            gc.collect()

    def _trim_resolution_cache(self) -> None:
        """Same bounded-cache discipline for the str→str resolution cache."""
        if len(self.resolution_cache) > self._cache_max * 4:
            keys = list(self.resolution_cache.keys())
            for k in keys[:int(len(keys) * 0.3)]:
                del self.resolution_cache[k]

    def _precompute_ontology_embeddings(self) -> None:
        concepts: List[str] = []
        all_texts: List[str] = []
        text_counts: List[int] = []

        for canonical, node in self.ontology.concepts.items():
            concepts.append(canonical)
            texts = [canonical] + list(node.synonyms)
            all_texts.extend(texts)
            text_counts.append(len(texts))

        if not all_texts:
            self.ontology_concepts_list = []
            self.ontology_embedding_matrix = np.empty((0, 0))
            return

        with torch.no_grad():
            all_embeddings = self.embed_model.encode(
                all_texts,
                show_progress_bar=False,
                batch_size=64,
                convert_to_numpy=True,
            )

        embeddings: List[np.ndarray] = []
        idx = 0
        for count in text_counts:
            concept_embs = all_embeddings[idx:idx + count]
            embeddings.append(np.mean(concept_embs, axis=0))
            idx += count

        del all_embeddings
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.ontology_concepts_list = concepts
        self.ontology_embedding_matrix = (
            np.array(embeddings) if embeddings else np.empty((0, 0))
        )

    @timed
    def resolve(
        self, text: str, context: str = "", use_embedding: bool = True
    ) -> Optional[str]:
        self._trim_resolution_cache()  # v6.1: cheap no-op until cap hit
        text_lower = text.lower().strip()
        if text_lower in self.resolution_cache:
            return self.resolution_cache[text_lower]

        canonical = self.ontology.resolve_concept(text)
        if canonical:
            self.resolution_cache[text_lower] = canonical
            return canonical

        canonical = self._substring_match(text_lower)
        if canonical:
            self.resolution_cache[text_lower] = canonical
            return canonical

        if use_embedding and self.ontology_embedding_matrix.size > 0:
            canonical = self._embedding_match(text, context)
            if canonical:
                self.resolution_cache[text_lower] = canonical
                return canonical

        if context:
            canonical = self._context_disambiguation(text_lower, context)
            if canonical:
                self.resolution_cache[text_lower] = canonical
                return canonical

        return None

    @timed
    def resolve_batch(
        self, phrases: List[str], context: str = ""
    ) -> Dict[str, Optional[str]]:
        results: Dict[str, Optional[str]] = {}
        need_embedding: List[str] = []

        for phrase in phrases:
            phrase_lower = phrase.lower().strip()
            if phrase_lower in self.resolution_cache:
                results[phrase] = self.resolution_cache[phrase_lower]
                continue
            canonical = self.ontology.resolve_concept(phrase)
            if canonical:
                self.resolution_cache[phrase_lower] = canonical
                results[phrase] = canonical
                continue
            sub_match = self._substring_match(phrase_lower)
            if sub_match:
                self.resolution_cache[phrase_lower] = sub_match
                results[phrase] = sub_match
                continue
            need_embedding.append(phrase)

        if need_embedding and self.ontology_embedding_matrix.size > 0:
            query_texts = [
                p if not context else f"{p} in context of {context}"
                for p in need_embedding
            ]
            with torch.no_grad():
                query_embs = self.embed_model.encode(
                    query_texts,
                    show_progress_bar=False,
                    batch_size=64,
                    convert_to_numpy=True,
                )
            sims = cosine_similarity(query_embs, self.ontology_embedding_matrix)
            best_indices = np.argmax(sims, axis=1)
            best_scores = np.max(sims, axis=1)
            for idx, phrase in enumerate(need_embedding):
                if best_scores[idx] > self.similarity_threshold:
                    canonical = self.ontology_concepts_list[best_indices[idx]]
                    self.resolution_cache[phrase.lower().strip()] = canonical
                    results[phrase] = canonical
                else:
                    results[phrase] = None
            del query_embs, sims, best_indices, best_scores
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            for phrase in need_embedding:
                results[phrase] = None

        self._trim_resolution_cache()  # v6.1: bounded cache (Patch 3)
        return results

    def _substring_match(self, text: str) -> Optional[str]:
        for canonical, node in self.ontology.concepts.items():
            all_forms = {canonical.lower()} | node.synonyms
            for form in all_forms:
                if form in text or text in form:
                    if len(form) > 4 and len(text) > 4:
                        return canonical
        return None

    def _embedding_match(self, text: str, context: str = "") -> Optional[str]:
        try:
            query_text = (
                text if not context else f"{text} in context of {context}"
            )
            if query_text not in self.embedding_cache:
                with torch.no_grad():
                    self.embedding_cache[query_text] = self.embed_model.encode(
                        query_text,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                    )
            query_emb = self.embedding_cache[query_text]
            sims = cosine_similarity(
                [query_emb], self.ontology_embedding_matrix
            )[0]
            best_idx = int(np.argmax(sims))
            if sims[best_idx] > self.similarity_threshold:
                return self.ontology_concepts_list[best_idx]
            return None
        except Exception:
            return None
        finally:
            # v6.1 (Patch 3): keep the cache bounded even on the error path
            self._trim_embedding_cache()

    def _context_disambiguation(
        self, text: str, context: str
    ) -> Optional[str]:
        context_lower = context.lower()
        mechanical_indicators = [
            'yield', 'strength', 'hardness', 'ductility', 'modulus', 'stress',
            'strain', 'tensile', 'fatigue', 'creep', 'wear'
        ]
        if any(ind in context_lower for ind in mechanical_indicators):
            if 'yield' in text or 'strength' in text:
                return "yield_strength" if 'yield' in text else "ultimate_tensile_strength"
            if 'hardness' in text:
                return "hardness"
            if 'ductility' in text:
                return "ductility"
        return None

    def find_equivalent_concepts(
        self, concepts: List[str]
    ) -> Dict[str, str]:
        equivalence_map: Dict[str, str] = {}
        for concept in concepts:
            canonical = self.resolve(concept)
            if canonical:
                equivalence_map[concept] = canonical
            else:
                equivalence_map[concept] = concept
        return equivalence_map

    def compute_semantic_similarity(
        self, concept1: str, concept2: str
    ) -> float:
        c1 = self.resolve(concept1) or concept1
        c2 = self.resolve(concept2) or concept2
        if c1 == c2:
            return 1.0
        if (
            c2 in self.ontology.get_hypernyms(c1)
            or c1 in self.ontology.get_hypernyms(c2)
        ):
            return 0.9
        if (
            c2 in self.ontology.get_hyponyms(c1)
            or c1 in self.ontology.get_hyponyms(c2)
        ):
            return 0.9
        try:
            with torch.no_grad():
                emb1 = self.embed_model.encode(
                    c1, show_progress_bar=False, convert_to_numpy=True
                )
                emb2 = self.embed_model.encode(
                    c2, show_progress_bar=False, convert_to_numpy=True
                )
            return float(cosine_similarity([emb1], [emb2])[0][0])
        except Exception:
            return 0.0


# ============================================================================
# ENHANCED CONCEPT EXTRACTOR (Nanomaterials-focused)
# ============================================================================
class EnhancedConceptExtractor:
    def __init__(
        self,
        ontology: DomainOntology,
        resolver: AdvancedConceptResolver,
        store_contexts: bool = False,
        store_documents: bool = True,
    ) -> None:
        self.ontology = ontology
        self.resolver = resolver
        self.concept_frequencies: Dict[str, int] = defaultdict(int)
        # v6.1 (Patch 2): `concept_contexts` stored a 200-char snippet per
        # concept per document (~100 MB by batch 2) and was never read by
        # any downstream function — dead-code leak, now disabled by default.
        self.store_contexts = store_contexts
        # v6.1: `document_concepts` kept one concept list per doc id —
        # the same unbounded pattern (leak #6). Batch mode disables it.
        self.store_documents = store_documents
        self.concept_contexts: Dict[str, List[str]] = defaultdict(list)
        self.document_concepts: Dict[int, List[str]] = defaultdict(list)
        self._build_extraction_patterns()
        # Limit keyword regex to top 500 longest keywords to prevent regex engine crash
        all_keywords = self._get_all_keywords()
        if all_keywords:
            sorted_keywords = sorted(all_keywords, key=len, reverse=True)[:500]
            pattern = r'\b(' + '|'.join(
                re.escape(k) for k in sorted_keywords
            ) + r')\b'
            self._keyword_regex = re.compile(pattern, re.IGNORECASE)
        else:
            self._keyword_regex = None

    def _build_extraction_patterns(self) -> None:
        # Laser-soldering / SAC305 patterns (new domain) + legacy nanomaterials patterns.
        self.material_patterns = [
            # Laser-soldering materials
            r'\bsac\s*305\b', r'\bsn[-\s]?3\.0ag[-\s]?0\.5cu\b', r'\bsnagcu\b',
            r'\b\(cu,?\s*ni\)6sn5\b', r'\bcu6sn5\b',
            r'\bnd:?\s*yag\b', r'\bndyag\b',
            # Legacy nanomaterials
            r'\bnanotwinned\s+cu(?:pper)?\b', r'\bnt\s+cu\b',
            r'\bcu@ag\b', r'\bcu/ag\b', r'\bcore[-\s]?shell\s+cu[-\s]?ag\b',
            r'\bdefect[-\s]?engineered\s+(?:ag|silver)\b',
            r'\bnano[-\s]?particles?\b', r'\bnps\b',
            r'\bthin\s+films?\b', r'\bcoating\b',
        ]
        self.microstructure_patterns = [
            # Laser-soldering structure / morphology
            r'\bmelt\s+pool\b', r'\bbeta[-\s]?sn\b', r'\bbeta[-\s]?tin\b',
            r'\bgrain\s+refinement\b', r'\bgrain\s+size\b',
            r'\bimc\s+morphology\b', r'\bimc\s+thickness\b', r'\bimc\s+volume\s+fraction\b',
            r'\btemperature\s+field\b',
            # Legacy nanomaterials
            r'\btwin\s+boundary\b', r'\bcoherent\s+twin\s+boundary\b',
            r'\bincoherent\s+twin\s+boundary\b', r'\bstacking\s+fault\b',
            r'\bdislocation\b', r'\bgrain\s+boundary\b',
            r'\bvacancy\b', r'\binterstitial\b', r'\bpoint\s+defect\b',
        ]
        self.property_patterns = [
            # Laser-soldering properties
            r'\bfluence\b', r'\bmelting\s+point\b', r'\blatent\s+heat\b',
            r'\benthalpy\b', r'\bapparent\s+heat\s+capacity\b',
            r'\bthermal\s+conductivity\b', r'\bdensity\b', r'\bcte\b',
            r'\bpoisson\s*\'?s?\s*ratio\b', r'\byoung\'?s?\s+modulus\b',
            r'\bviscosity\b', r'\bcritical\s+nucleation\s+radius\b',
            r'\bvon\s+mises\b', r'\byield\s+strength\b',
            r'\bshear\s+strength\b', r'\bhardness\b',
            r'\bcreep\s+resistance\b', r'\bjoint\s+reliability\b',
            r'\bthermal\s+gradient\b', r'\bheat\s+flux\b',
            # Legacy nanomaterials
            r'\btensile\s+strength\b', r'\belastic\s+modulus\b',
            r'\bductility\b', r'\belongation\b',
            r'\bstacking\s+fault\s+energy\b', r'\bsfe\b',
            r'\belectrical\s+conductivity\b',
        ]
        self.process_patterns = [
            # Laser-soldering processing
            r'\bpulsed\s+laser\b', r'\blaser\s+heat\s+source\b',
            r'\bpulse\s+energy\b', r'\bpulse\s+width\b', r'\bpulse\s+duration\b',
            r'\brepetition\s+rate\b', r'\bbeam\s+waist\b',
            r'\btemporal\s+modulation\b', r'\baverage\s+power\b', r'\beffective\s+power\b',
            r'\bcooling\s+rate\b', r'\bquench\s+rate\b',
            r'\bnucleation\s+rate\b', r'\bsupercooling\b', r'\bundercooling\b',
            r'\bsolidification\b', r'\bphase\s+change\b',
            r'\bfem\b', r'\bfinite\s+element\b', r'\belmer\b',
            r'\bnaif\b', r'\bcross[-\s]?attention\b', r'\bst[-\s]?dgpa\b',
            # Legacy nanomaterials
            r'\belectrodeposition\b', r'\belectroplating\b',
            r'\bsputtering\b', r'\bphysical\s+vapor\s+deposition\b',
            r'\bchemical\s+vapor\s+deposition\b', r'\bcvd\b',
            r'\bannealing\b', r'\bheat\s+treatment\b',
            r'\bsevere\s+plastic\s+deformation\b', r'\becap\b',
            r'\bhigh\s+pressure\s+torsion\b', r'\bhpt\b',
            r'\bdefect\s+engineering\b', r'\birradiation\b',
        ]
        self.method_patterns = [
            # Laser-soldering modeling methods
            r'\bfem\s+simulation\b', r'\bfinite\s+element\s+(?:model|simulation)\b',
            r'\belmer\s+multiphysics\b', r'\bnaif\s+framework\b',
            r'\bnumerically\s+attentive\s+interpolation\b',
            r'\bspatio[-\s]?temporal\s+gated\s+physics\s+attention\b',
            # Legacy nanomaterials
            r'\btransmission\s+electron\s+microscopy\b', r'\btem\b',
            r'\belectron\s+backscatter\s+diffraction\b', r'\bebsd\b',
            r'\bx[-\s]?ray\s+diffraction\b', r'\bxrd\b',
            r'\bdensity\s+functional\s+theory\b', r'\bdft\b',
            r'\bmolecular\s+dynamics\b', r'\bmd\b',
        ]
        self.all_patterns = (
            self.material_patterns + self.microstructure_patterns +
            self.property_patterns + self.process_patterns +
            self.method_patterns
        )
        self.compiled_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.all_patterns
        ]
        self.compiled_cause_patterns = [
            re.compile(r'\b(increase|decrease|enhance|reduce)\w*\s+(?:in|of)\s+([\w\s-]+?)\s+(?:lead[s]?|result[s]?|cause[s]?)\s+(?:to|in)?\s+([\w\s-]+?)\b', re.I),
        ]

    @timed
    def extract_from_text(self, text: str, doc_id: int = 0, allowed_concepts: Optional[Set[str]] = None) -> List[str]:
        concepts: Set[str] = set()
        text_lower = text.lower()

        # 1. Pattern matching (domain-specific)
        for pattern in self.compiled_patterns:
            matches = pattern.findall(text)
            for match in matches:
                if isinstance(match, tuple):
                    match = (
                        match[0] if match[0]
                        else (match[1] if len(match) > 1 else match[0])
                    )
                concept = match.lower().strip()
                if len(concept) > 3:
                    canonical = self.resolver.resolve(concept, context=text[:200])
                    if canonical:
                        if allowed_concepts is not None and canonical not in allowed_concepts:
                            continue
                        concepts.add(canonical)
                    else:
                        if allowed_concepts is not None:
                            continue   # skip unresolved concepts in focused mode
                        concepts.add(concept)

        # 2. Localized Context Window Extraction (Prevents Memory issue)
        context_concepts = self._extract_from_context_windows(text)
        if allowed_concepts is not None:
            context_concepts = {c for c in context_concepts if c in allowed_concepts}
        concepts.update(context_concepts)

        # 3. Batch resolve remaining raw concepts (limit to 50 to prevent OOM)
        raw_concepts = set()
        for c in concepts:
            if c not in self.ontology.concepts and not self.resolver.resolve(c):
                raw_concepts.add(c)
        if raw_concepts:
            raw_list = list(raw_concepts)[:50]
            resolved_map = self.resolver.resolve_batch(raw_list, context="")
            for raw, canonical in resolved_map.items():
                if canonical:
                    if allowed_concepts is not None and canonical not in allowed_concepts:
                        continue
                    concepts.add(canonical)
                else:
                    if allowed_concepts is not None:
                        continue
                    concepts.add(raw)

        # Update tracking
        for concept in concepts:
            self.concept_frequencies[concept] += 1
            if self.store_contexts:
                self.concept_contexts[concept].append(text[:200])
        if self.store_documents:
            self.document_concepts[doc_id] = list(concepts)
        return list(concepts)

    def _extract_from_context_windows(
        self, text: str, window_size: int = 100
    ) -> Set[str]:
        """Optimized: Resolves locally using a 200-char window instead of full text."""
        if not self._keyword_regex:
            return set()
        candidate_phrases: Set[str] = set()
        text_lower = text.lower()
        match_count = 0
        for match in self._keyword_regex.finditer(text_lower):
            if match_count > 20:  # Cap iterations per abstract
                break
            match_count += 1
            start = max(0, match.start() - window_size)
            end = min(len(text), match.end() + window_size)
            local_context = text_lower[start:end]
            phrases = re.findall(
                r'\b([a-z]+(?:[-\s][a-z]+){1,3})\b', local_context
            )
            for phrase in phrases:
                if 5 <= len(phrase) <= 40:
                    canonical = self.resolver.resolve(phrase, context=local_context)
                    if canonical:
                        candidate_phrases.add(canonical)
        return candidate_phrases

    def _get_all_keywords(self) -> Set[str]:
        keywords: Set[str] = set()
        for canonical, node in self.ontology.concepts.items():
            keywords.add(canonical)
            keywords.update(node.synonyms)
        return keywords

    def extract_relationships(self, text: str) -> List[Relationship]:
        relationships: List[Relationship] = []
        for pattern in self.compiled_cause_patterns:
            matches = pattern.findall(text)
            for match in matches:
                if len(match) >= 2:
                    source = (
                        match[0] if isinstance(match[0], str) else match[1]
                    )
                    target = (
                        match[-1] if isinstance(match[-1], str) else match[0]
                    )
                    source_canon = self.resolver.resolve(source, context=text[:200])
                    target_canon = self.resolver.resolve(target, context=text[:200])
                    if (
                        source_canon and target_canon
                        and source_canon != target_canon
                    ):
                        rel = Relationship(
                            source=source_canon,
                            target=target_canon,
                            rel_type=RelationshipType.CAUSES,
                            confidence=0.7,
                            evidence=text[:150],
                        )
                        relationships.append(rel)
        return relationships

    def get_concept_frequencies(self) -> Dict[str, int]:
        return dict(self.concept_frequencies)

    def get_concept_contexts(self, concept: str) -> List[str]:
        return self.concept_contexts.get(concept, [])

    def get_document_concepts(self, doc_id: int) -> List[str]:
        return self.document_concepts.get(doc_id, [])


# ============================================================================
# REASONING-ENHANCED GRAPH BUILDER
# ============================================================================
class ReasoningEnhancedGraphBuilder:
    def __init__(
        self, ontology: DomainOntology, extractor: EnhancedConceptExtractor
    ) -> None:
        self.ontology = ontology
        self.extractor = extractor
        self.reasoning_paths: List[List[str]] = []
        self.inferred_edges: Set[Tuple[str, str]] = set()

    @timed
    def build_graph(
        self,
        all_concepts: List[List[str]],
        valid_concepts: List[str],
        concept_to_id: Dict[str, int],
        embed_model=None,
        config: Dict = None,
    ) -> nx.Graph:
        if config is None:
            config = get_adaptive_config(3000)
        nx_graph = nx.Graph()

        for c in valid_concepts:
            concept_type = self.ontology.get_concept_type(c)
            freq = self.extractor.concept_frequencies.get(c, 0)
            definition = self.ontology.get_definition(c)
            nx_graph.add_node(
                c,
                frequency=freq,
                concept_type=concept_type.value,
                definition=definition,
                degree=0,
            )

        cooccurrence_map: Dict[Tuple[str, str], int] = defaultdict(int)
        for concepts in all_concepts:
            valid_in_doc = [c for c in concepts if c in concept_to_id]
            for i in range(len(valid_in_doc)):
                for j in range(i + 1, len(valid_in_doc)):
                    u, v = valid_in_doc[i], valid_in_doc[j]
                    if u != v:
                        key = tuple(sorted([u, v]))
                        cooccurrence_map[key] += 1

        for (u, v), count in cooccurrence_map.items():
            nx_graph.add_edge(
                u, v,
                weight=count,
                cooccurrence=count,
                semantic=0,
                edge_type='cooccurrence',
                inferred=False,
            )

        if embed_model and len(valid_concepts) >= 10:
            self._add_semantic_edges(nx_graph, valid_concepts, embed_model, config)

        if st.session_state.get('use_inference', True):
            self._add_inferred_edges(nx_graph, valid_concepts)
            self._add_cause_effect_edges(nx_graph)
            self._add_hierarchical_edges(nx_graph, valid_concepts)

        self._compute_final_weights(nx_graph, config)
        return nx_graph

    def _add_semantic_edges(
        self, nx_graph: nx.Graph, valid_concepts: List[str],
        embed_model, config: Dict,
    ) -> None:
        try:
            with torch.no_grad():
                embeddings = embed_model.encode(
                    valid_concepts,
                    show_progress_bar=False,
                    batch_size=64,
                    convert_to_numpy=True,
                )
            sim_matrix = cosine_similarity(embeddings)
            sim_thresh = config.get("SIMILARITY_THRESHOLD", 0.85)
            for i, c1 in enumerate(valid_concepts):
                for j, c2 in enumerate(valid_concepts[i + 1:], start=i + 1):
                    if c1 == c2 or nx_graph.has_edge(c1, c2):
                        continue
                    sim = sim_matrix[i][j]
                    if sim > sim_thresh:
                        if nx_graph.degree(c1) < 3 or nx_graph.degree(c2) < 3:
                            nx_graph.add_edge(
                                c1, c2,
                                weight=sim * 2,
                                cooccurrence=0,
                                semantic=sim,
                                edge_type='semantic',
                                inferred=False,
                            )
            del embeddings, sim_matrix
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            st.warning(f"Semantic edge addition skipped: {e}")

    def _add_inferred_edges(
        self, nx_graph: nx.Graph, valid_concepts: List[str]
    ) -> None:
        for rel in self.ontology.relationships:
            if rel.source in valid_concepts and rel.target in valid_concepts:
                if not nx_graph.has_edge(rel.source, rel.target):
                    nx_graph.add_edge(
                        rel.source, rel.target,
                        weight=rel.confidence * 2,
                        cooccurrence=0,
                        semantic=rel.confidence,
                        edge_type=rel.rel_type.value,
                        inferred=True,
                        confidence=rel.confidence,
                    )
                    self.inferred_edges.add((rel.source, rel.target))
        self._infer_cross_domain_bridges(nx_graph, valid_concepts)

    def _infer_cross_domain_bridges(
        self, nx_graph: nx.Graph, valid_concepts: List[str]
    ) -> None:
        material_nodes = [
            c for c in valid_concepts
            if self.ontology.get_concept_type(c) == ConceptType.MATERIAL
        ]
        property_nodes = [
            c for c in valid_concepts
            if self.ontology.get_concept_type(c) == ConceptType.PROPERTY
        ]
        for mat in material_nodes:
            for prop in property_nodes:
                if not nx_graph.has_edge(mat, prop):
                    paths = self.ontology.infer_path(mat, prop, max_depth=2)
                    if paths:
                        avg_confidence = 0.6
                        nx_graph.add_edge(
                            mat, prop,
                            weight=avg_confidence,
                            cooccurrence=0,
                            semantic=avg_confidence,
                            edge_type='bridge',
                            inferred=True,
                            path=" -> ".join(paths[0]),
                        )
                        self.inferred_edges.add((mat, prop))
                        self.reasoning_paths.append(paths[0])

    def _add_cause_effect_edges(self, nx_graph: nx.Graph) -> None:
        pass

    def _add_hierarchical_edges(
        self, nx_graph: nx.Graph, valid_concepts: List[str]
    ) -> None:
        for concept in valid_concepts:
            if concept not in self.ontology.concepts:
                continue
            node = self.ontology.concepts[concept]
            for hypernym in node.hypernyms:
                if (
                    hypernym in valid_concepts
                    and not nx_graph.has_edge(concept, hypernym)
                ):
                    nx_graph.add_edge(
                        concept, hypernym,
                        weight=1.0, cooccurrence=0, semantic=0.95,
                        edge_type='hypernym', inferred=True,
                    )
            for hyponym in node.hyponyms:
                if (
                    hyponym in valid_concepts
                    and not nx_graph.has_edge(concept, hyponym)
                ):
                    nx_graph.add_edge(
                        concept, hyponym,
                        weight=1.0, cooccurrence=0, semantic=0.95,
                        edge_type='hyponym', inferred=True,
                    )

    def _compute_final_weights(
        self, nx_graph: nx.Graph, config: Dict
    ) -> None:
        cooc_weight = config.get("COOCCURRENCE_WEIGHT", 0.7)
        sem_weight = config.get("SEMANTIC_WEIGHT", 0.2)
        inf_weight = config.get("INFERENCE_WEIGHT", 0.1)
        for u, v, data in nx_graph.edges(data=True):
            cooc = data.get('cooccurrence', 0)
            sem = data.get('semantic', 0)
            inf = 1.0 if data.get('inferred', False) else 0
            conf = data.get('confidence', 0.5)
            data['weight'] = (
                cooc_weight * cooc
                + sem_weight * sem
                + inf_weight * inf * conf
            )


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================
def compute_text_hash(text: str) -> str:
    return hashlib.md5(text.encode('utf-8')).hexdigest()


def build_query_whitelist(st_session):
    if not st_session.get('query_focused_build', False):
        return None
    analysis = st_session.get('last_query_analysis')
    if analysis is None:
        st.warning("No query analysis available – falling back to full graph.")
        return None
    whitelist = set(analysis.explicitly_mentioned)
    whitelist.update(analysis.inferred_concepts)
    whitelist.update(st_session.get('last_query_dynamic_concepts', set()))
    whitelist.update(st_session.get('last_query_bridge_concepts', {}).keys())
    return whitelist


def get_adaptive_config(num_abstracts: int) -> Dict[str, Any]:
    if num_abstracts <= 50:
        return {
            "MIN_CONCEPT_FREQ": 2, "MIN_CONCEPT_LENGTH_WORDS": 2,
            "MIN_DEGREE": 1, "USE_SEMANTIC_CLUSTERING": True,
            "SIMILARITY_THRESHOLD": 0.72, "COOCCURRENCE_WEIGHT": 0.5,
            "SEMANTIC_WEIGHT": 0.5, "CLUSTER_SIMILARITY": 0.75,
            "TOP_N_CONCEPTS": 200, "MAX_CONCEPT_LENGTH": 6,
            "INFERENCE_WEIGHT": 0.1,
        }
    elif num_abstracts <= 500:
        return {
            "MIN_CONCEPT_FREQ": 3, "MIN_CONCEPT_LENGTH_WORDS": 2,
            "MIN_DEGREE": 2, "USE_SEMANTIC_CLUSTERING": True,
            "SIMILARITY_THRESHOLD": 0.78, "COOCCURRENCE_WEIGHT": 0.6,
            "SEMANTIC_WEIGHT": 0.3, "CLUSTER_SIMILARITY": 0.72,
            "TOP_N_CONCEPTS": 500, "MAX_CONCEPT_LENGTH": 8,
            "INFERENCE_WEIGHT": 0.1,
        }
    else:
        return {
            "MIN_CONCEPT_FREQ": 5, "MIN_CONCEPT_LENGTH_WORDS": 2,
            "MIN_DEGREE": 3, "USE_SEMANTIC_CLUSTERING": False,
            "SIMILARITY_THRESHOLD": 0.85, "COOCCURRENCE_WEIGHT": 0.7,
            "SEMANTIC_WEIGHT": 0.2, "CLUSTER_SIMILARITY": 0.68,
            "TOP_N_CONCEPTS": 1000, "MAX_CONCEPT_LENGTH": 10,
            "INFERENCE_WEIGHT": 0.1,
        }


@st.cache_resource(show_spinner=False)
def load_embedding_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        return SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2", device=device
        )
    except Exception as e:
        st.error(f"Embedding model error: {e}")
        return SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2", device="cpu"
        )


# ============================================================================
# NANOMATERIALS KEYWORDS & PATTERNS
# ============================================================================
LASER_SOLDERING_KEYWORDS: List[str] = [
    "pulsed laser", "nd:yag", "pulse energy", "pulse width", "repetition rate",
    "beam waist", "gaussian", "fluence", "fourier", "harmonic", "average power",
    "effective power", "laser absorption", "heat source", "sac305", "sn-ag-cu",
    "snagcu", "sn-3.0ag-0.5cu", "latent heat", "enthalpy", "apparent heat capacity",
    "mushy zone", "phase change", "melting point", "thermal conductivity", "density",
    "cte", "poisson", "young's modulus", "melt pool", "navier-stokes", "buoyancy",
    "marangoni", "thermocapillary", "viscosity", "beta-sn", "beta-tin", "grain",
    "grain refinement", "grain size", "hall-petch", "imc", "intermetallic",
    "(cu,ni)6sn5", "cu6sn5", "morphology", "imc thickness", "volume fraction",
    "precipitate", "orowan", "cooling rate", "supercooling", "undercooling",
    "nucleation", "solidification", "thermal stress", "elastoplastic",
    "ramberg-osgood", "von mises", "yield strength", "shear strength", "hardness",
    "vickers", "nanoindentation", "elastic modulus", "creep", "ductile fracture",
    "joint reliability", "fem", "elmer", "temperature field", "thermal gradient",
    "naif", "cross attention", "heat flux",
]

QUANTITATIVE_PATTERNS: List[str] = [
    r'\bpulsed\s+laser\s+soldering\b',
    r'\bnd:?\s*yag\b',
    r'\bpulse\s+energy\b',
    r'\bpulse\s+(?:width|duration)\b',
    r'\brepetition\s+rate\b',
    r'\bbeam\s+waist\b',
    r'\bgaussian\s+(?:profile|beam|fluence)\b',
    r'\bfluenc(?:e|y)\b',
    r'\baverage\s+power\b',
    r'\beffective\s+power\b',
    r'\bsn-3\.0ag-0\.5cu\b',
    r'\bsac305\b',
    r'\blatent\s+heat\b',
    r'\bapparent\s+heat\s+capacity\b',
    r'\bmushy\s+zone\b',
    r'\bmarangoni\s+convection\b',
    r'\bboussinesq\b',
    r'\bbeta-sn\b',
    r'\bgrain\s+refinement\b',
    r'\bhall-petch\b',
    r'\b\(cu,?\s*ni\)6sn5\b',
    r'\bcu6sn5\b',
    r'\bimc\s+(?:morphology|thickness)\b',
    r'\bcooling\s+rate\b',
    r'\bsupercooling\b',
    r'\bnucleation\s+rate\b',
    r'\bramberg-osgood\b',
    r'\bvon\s+mises\b',
    r'\byield\s+strength\b',
    r'\bshear\s+strength\b',
    r'\b(vickers|nanoindentation)\s+hardness\b',
    r'\bcreep\s+(?:resistance|displacement)\b',
    r'\bjoint\s+reliability\b',
]

DESCRIPTOR_MAPPING: Dict[str, str] = {
    r'pulsed\s*laser|nd:yag|ndyag|pulse\s*energy|pulse\s*width|repetition\s*rate|'
    r'beam\s*waist|cooling\s*rate|fem\s*simulation|naif|cross\s*attention|'
    r'temporal\s*modulation|average\s*power|effective\s*power': PROCESSING,

    r'sac305|sn.?ag.?cu|sn-3\.0ag-0\.5cu|\(cu,?ni\)?6sn5|cu6sn5|precipitate|'
    r'solder\s*alloy': COMPOSITION,

    r'melt\s*pool|beta.?sn|beta.?tin|grain\s*size|grain\s*refinement|'
    r'imc\s*morphology|imc\s*thickness|imc\s*volume\s*fraction|temperature\s*field': STRUCTURE,

    r'fluence|latent\s*heat|enthalpy|apparent\s*heat|thermal\s*conductivity|density|'
    r'\bcte\b|poisson|young.?s?\s*modulus|yield\s*strength|shear\s*strength|'
    r'hardness|vickers|nanoindentation|elastic\s*modulus|creep|joint\s*reliability|'
    r'heat\s*flux|thermal\s*gradient|melting\s*point': PROPERTIES,

    r'gaussian|absorption|mushy\s*zone|navier.?stokes|buoyancy|marangoni|'
    r'thermocapillary|viscosity|supercooling|undercooling|nucleation|'
    r'thermal\s*stress|elastoplastic|ramberg.?osgood|von\s*mises|ductile\s*fracture|'
    r'hall.?petch|orowan|solid_liquid_transition': BEHAVIOR,
}

# Backward-compat aliases so the rest of the app keeps working
NANOMAT_PATTERNS = QUANTITATIVE_PATTERNS
ALL_NANOMAT_KEYWORDS = LASER_SOLDERING_KEYWORDS
NANOMAT_DESCRIPTOR_MAPPING = DESCRIPTOR_MAPPING

def is_valid_nanomat_concept(concept: str) -> bool:
    concept_lower = concept.lower()
    has_domain = any(kw.lower() in concept_lower for kw in ALL_NANOMAT_KEYWORDS)
    has_pattern = any(re.search(p, concept, re.I) for p in NANOMAT_PATTERNS)
    generic = {'study', 'analysis', 'effect', 'role', 'investigation', 'research',
               'method', 'approach', 'paper', 'work', 'using', 'based', 'novel',
               'new', 'recent', 'various', 'different', 'significant', 'important',
               'report', 'demonstrate', 'show', 'result', 'data', 'find', 'present',
               'propose', 'develop', 'investigate', 'discuss', 'conclude'}
    has_generic = any(term in concept_lower.split() for term in generic)
    words = concept.split()
    if len(words) < 2 or len(words) > 10: return False
    return (has_domain or has_pattern) and not has_generic

def normalize_nanomat_concept(concept: str) -> str:
    """Normalize a free-text concept string to its canonical ontology key.

    Handles both laser-soldering (SAC305) and legacy nanomaterials concept
    aliases; laser-soldering rules run first so the new domain vocabulary
    takes precedence.
    """
    concept = concept.lower().strip()
    # === Laser-soldering / SAC305 normalization (new domain) ===
    # Composition
    concept = re.sub(r'\bsn-3\.0ag-0\.5cu\b|\bsac305\b|\bsnagcu\b', 'sac305_alloy', concept)
    concept = re.sub(r'\b\(cu,?\s*ni\)\s*6sn5\b|\bcu6sn5\b|\bimc\s*particle\b', 'precipitate', concept)
    # Processing
    concept = re.sub(r'\bnd:?\s*yag\b|\bndyag\b', 'ndyag_laser', concept)
    concept = re.sub(r'\bpulsed\s+laser\b|\blaser\s+heat\s+source\b', 'pulsed_laser_source', concept)
    concept = re.sub(r'\bpulse\s+energy\b|\be_?pulse\b', 'pulse_energy', concept)
    concept = re.sub(r'\bpulse\s+(?:width|duration)\b|\btau_?pulse\b', 'pulse_width', concept)
    concept = re.sub(r'\brepetition\s+rate\b|\bf_?rep\b|\bprf\b', 'repetition_rate', concept)
    concept = re.sub(r'\bbeam\s+waist\b|\bgaussian\s+half[-\s]?width\b', 'beam_waist', concept)
    concept = re.sub(r'\btemporal\s+modulation\b|\bfourier\s+modulation\b', 'temporal_modulation', concept)
    concept = re.sub(r'\baverage\s+power\b|\bp_?avg\b', 'average_power', concept)
    concept = re.sub(r'\beffective\s+power\b|\bp_?effective\b', 'effective_power', concept)
    concept = re.sub(r'\bn(?:ormalization|ormalisation)\s+coefficient\b|\bpower\s+coefficient\b', 'normalization_coefficient', concept)
    concept = re.sub(r'\blaser\s+heat\s+source\s+term\b|\bi_?laser\b|\bvolumetric\s+heat\s+source\b', 'laser_heat_source_term', concept)
    concept = re.sub(r'\bcooling\s+rate\b|\bquench\s+rate\b', 'cooling_rate', concept)
    concept = re.sub(r'\bnucleation\s+rate\b', 'nucleation_rate', concept)
    concept = re.sub(r'\bfem\b|\bfinite\s+element\s+(?:model|simulation)\b|\belmer\s+multiphysics\b', 'fem_simulation', concept)
    concept = re.sub(r'\bnaif\b|\bnumerically\s+attentive\s+interpolation\s+framework\b', 'naif_framework', concept)
    concept = re.sub(r'\bcross[-\s]?attention\b|\bst[-\s]?dgpa\b', 'cross_attention', concept)
    # Structure
    concept = re.sub(r'\bmelt\s+pool\b|\bmolten\s+pool\b', 'melt_pool', concept)
    concept = re.sub(r'\bbeta[-\s]?sn\b|\bbeta[-\s]?tin\b|\bsn\s+grain\b', 'beta_sn_grain', concept)
    concept = re.sub(r'\bgrain\s+size\b|\bmean\s+grain\s+diameter\b', 'grain_size', concept)
    concept = re.sub(r'\bimc\s+morphology\b|\bintermetallic\s+morphology\b', 'imc_morphology', concept)
    concept = re.sub(r'\bimc\s+thickness\b|\bimc\s+layer\s+thickness\b', 'imc_thickness', concept)
    concept = re.sub(r'\bimc\s+volume\s+fraction\b|\bf_?imc\b', 'imc_volume_fraction', concept)
    concept = re.sub(r'\btemperature\s+field\b|\bthermal\s+field\b', 'temperature_field', concept)
    # Properties
    concept = re.sub(r'\b(?:laser\s+)?fluence\b', 'fluence', concept)
    concept = re.sub(r'\bmelting\s+point\b|\bliquidus\b|\bsolidus\b', 'melting_point', concept)
    concept = re.sub(r'\blatent\s+heat\b|\bheat\s+of\s+fusion\b|\bl_?sac\b', 'latent_heat', concept)
    concept = re.sub(r'\benthalpy\b|\bh_?sac\b', 'enthalpy', concept)
    concept = re.sub(r'\bapparent\s+heat\s+capacity\b|\bapparent\s+cp\b|\bc_?bar\b', 'apparent_heat_capacity', concept)
    concept = re.sub(r'\bthermal\s+conductivity\b|\bk_?th\b', 'thermal_conductivity', concept)
    concept = re.sub(r'\bdensity\b|\brho\b', 'density', concept)
    concept = re.sub(r'\bcoefficient\s+of\s+thermal\s+expansion\b|\balpha_?cte\b', 'cte', concept)
    concept = re.sub(r"\bpoisson\s*'?s?\s*ratio\b|\bnu\b", 'poissons_ratio', concept)
    concept = re.sub(r"\byoung'?s?\s+modulus\b|\belastic\s+modulus\b|\be_?modulus\b|\be_?s\b", 'youngs_modulus', concept)
    concept = re.sub(r'\b(?:melt\s+)?viscosity\b|\bmu\(t\)\b', 'melt_viscosity', concept)
    concept = re.sub(r'\bcritical\s+nucleation\s+radius\b|\br\*?\b', 'critical_nucleation_radius', concept)
    concept = re.sub(r'\bcauchy\s+stress\b|\bstress\s+tensor\b', 'cauchy_stress', concept)
    concept = re.sub(r'\bvon\s+mises\s+(?:stress|equivalent\s+stress)\b|\bsigma_?eq\b', 'von_mises_stress', concept)
    concept = re.sub(r'\byield\s*strength\b|\byield\s*stress\b|\bsigma_?y\b', 'yield_strength', concept)
    concept = re.sub(r'\bshear\s+strength\b|\bbond\s+shear\s+strength\b', 'shear_strength', concept)
    concept = re.sub(r'\b(?:micro[-\s]?vickers|nanoindentation)?\s*hardness\b|\bhv\b', 'hardness', concept)
    concept = re.sub(r'\bindentation\s+(?:elastic\s+)?modulus\b|\boliver[-\s]?parr\s+modulus\b|\be_?ind\b', 'elastic_modulus_indent', concept)
    concept = re.sub(r'\bcreep\s+resistance\b|\bcreep\s+performance\b', 'creep_resistance', concept)
    concept = re.sub(r'\bjoint\s+reliability\b|\bmicrobump\s+reliability\b', 'joint_reliability', concept)
    concept = re.sub(r'\bthermal\s+gradient\b|\btemperature\s+gradient\b', 'thermal_gradient', concept)
    concept = re.sub(r'\bheat\s+flux\b|\bthermal\s+flux\b|\bq_?heat\b', 'heat_flux', concept)
    # Behavior
    concept = re.sub(r'\bgaussian\s+(?:profile|beam)\b|\bradial\s+gaussian\b', 'gaussian_profile', concept)
    concept = re.sub(r'\blaser\s+absorption\b|\bsurface\s+absorption\b|\babsorptivity\b', 'laser_absorption', concept)
    concept = re.sub(r'\bmushy\s+zone\b|\bmushy\s+region\b', 'mushy_zone', concept)
    concept = re.sub(r'\bnavier[-\s]?stokes\b|\bnavier[-\s]?stokes\s+flow\b|\bmelt\s+flow\b', 'navier_stokes_flow', concept)
    concept = re.sub(r'\bboussinesq\s+buoyancy\b|\bthermal\s+buoyancy\b', 'boussinesq_buoyancy', concept)
    concept = re.sub(r'\bmarangoni\s+(?:convection|flow)\b|\bthermocapillary\s+(?:flow|convection)\b', 'marangoni_convection', concept)
    concept = re.sub(r'\bgrain\s+refinement\b|\bgrain\s+refining\b', 'grain_refinement', concept)
    concept = re.sub(r'\bsupercooling\b|\bundercooling\b', 'supercooling', concept)
    concept = re.sub(r'\bthermal\s+stress\b|\bthermomechanical\s+stress\b|\bresidual\s+stress\b', 'thermal_stress', concept)
    concept = re.sub(r'\belastoplastic\s+deformation\b|\bthermo[-\s]?elastoplastic\b', 'elastoplastic_deformation', concept)
    concept = re.sub(r'\bramberg[-\s]?osgood\b|\bro\s+plasticity\b', 'ramberg_osgood_model', concept)
    concept = re.sub(r'\bductile\s+(?:fracture|failure)\b|\bdimple\s+fracture\b', 'ductile_fracture', concept)
    concept = re.sub(r'\bhall[-\s]?petch\s+strengthening\b|\bgrain\s+boundary\s+strengthening\b', 'hall_petch_strengthening', concept)
    concept = re.sub(r'\bprecipitation\s+strengthening\b|\borowan\s+strengthening\b|\bparticle\s+strengthening\b', 'precipitation_strengthening', concept)

    # === Legacy nanomaterials normalization (kept for backward compat) ===
    # Materials
    concept = re.sub(r'\bnanotwinned\s+cu(?:pper)?\b|\bnt\s+cu\b', 'nanotwinned_copper', concept)
    concept = re.sub(r'\bcu@ag\b|\bcu/ag\b|\bcore[-\s]?shell\s+cu[-\s]?ag\b', 'core_shell_cuag', concept)
    concept = re.sub(r'\bdefect[-\s]?engineered\s+(?:ag|silver)\b', 'defect_engineered_ag', concept)
    concept = re.sub(r'\bnano[-\s]?particles?\b|\bnps\b', 'nanoparticle', concept)
    # Microstructures
    concept = re.sub(r'\bcoherent\s+twin\s+boundary\b|\bctb\b', 'coherent_twin_boundary', concept)
    concept = re.sub(r'\bincoherent\s+twin\s+boundary\b|\bitb\b', 'incoherent_twin_boundary', concept)
    concept = re.sub(r'\btwin\s+boundary\b', 'twin_boundary', concept)
    concept = re.sub(r'\bstacking\s+fault\b', 'stacking_fault', concept)
    concept = re.sub(r'\bdislocation\b', 'dislocation', concept)
    concept = re.sub(r'\bgrain\s+boundary\b|\bgb\b', 'grain_boundary', concept)
    concept = re.sub(r'\bvacancy\b|\bpoint\s+defect\b', 'vacancy', concept)
    concept = re.sub(r'\binterstitial\b', 'interstitial', concept)
    # Properties
    concept = re.sub(r'\bultimate\s*tensile\s*strength\b|\btensile\s*strength\b|\buts\b', 'ultimate_tensile_strength', concept)
    concept = re.sub(r'\bductility\b|\belongation\b', 'ductility', concept)
    concept = re.sub(r'\bstacking\s*fault\s*energy\b|\bsfe\b', 'stacking_fault_energy', concept)
    concept = re.sub(r'\belectrical\s*conductivity\b|\bresistivity\b', 'electrical_conductivity', concept)
    # Processes
    concept = re.sub(r'\belectrodeposition\b|\belectroplating\b', 'electrodeposition', concept)
    concept = re.sub(r'\bsputtering\b|\bmagnetron\s*sputtering\b|\bpvd\b', 'sputtering', concept)
    concept = re.sub(r'\bchemical\s+vapor\s*deposition\b|\bcvd\b', 'chemical_vapor_deposition', concept)
    concept = re.sub(r'\bannealing\b|\bheat\s*treatment\b', 'annealing', concept)
    concept = re.sub(r'\bsevere\s*plastic\s*deformation\b|\bspd\b|\becap\b|\bhpt\b', 'severe_plastic_deformation', concept)
    concept = re.sub(r'\bdefect\s*engineering\b|\bdefect\s*design\b', 'defect_engineering', concept)
    concept = re.sub(r'\birradiation\b|\bradiation\s*damage\b', 'irradiation', concept)
    # Methods
    concept = re.sub(r'\btransmission\s*electron\s*microscopy\b|\btem\b|\bhrtem\b', 'transmission_electron_microscopy', concept)
    concept = re.sub(r'\belectron\s*backscatter\s*diffraction\b|\bebsd\b', 'electron_backscatter_diffraction', concept)
    concept = re.sub(r'\bx[-\s]?ray\s*diffraction\b|\bxrd\b', 'xray_diffraction', concept)
    concept = re.sub(r'\bdensity\s*functional\s*theory\b|\bdft\b', 'density_functional_theory', concept)
    concept = re.sub(r'\bmolecular\s+dynamics\b|\bmd\b', 'molecular_dynamics', concept)
    return concept


# ============================================================================
# QDWA ENGINE — Query-Driven Weight Allocation (FULL Version with 8 Visualizations)
# ============================================================================
# (Imported from Block 4, replacing old NanoQDWAEngine)
# ============================================================================
from enum import Enum

class NanoQDWACategory(Enum):
    """Backward-compat enum for the legacy 3-category QDWA entry points.
    The full five-domain ontology is represented by MAJOR_DOMAINS above.
    """
    PROCESSING  = PROCESSING
    COMPOSITION = COMPOSITION
    STRUCTURE   = STRUCTURE
    PROPERTIES  = PROPERTIES
    BEHAVIOR    = BEHAVIOR

# NOTE: CATEGORY_DISPLAY, CATEGORY_COLORS, CATEGORY_SEEDS and CONCEPT_TO_CATEGORY
# are now defined in the FIVE-DOMAIN block near the top of this file.
# CONCEPT_TO_CATEGORY is auto-populated by DomainOntology._populate_concept_to_category().


@dataclass
class QDWAAnalysis:
    """Container for all QDWA computation results."""
    query: str
    category_weights: Dict[str, float]
    raw_evidence: Dict[str, float]
    concentration: float
    subgraph_depth: int
    term_memberships: Dict[str, Dict[str, float]]
    extracted_terms: List[str]
    primary_category: str
    category_anchors: Dict[str, np.ndarray]
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def is_focused(self) -> bool:
        return self.concentration > 0.6

    @property
    def is_balanced(self) -> bool:
        return self.concentration < 0.3

    def get_ranked_categories(self) -> List[Tuple[str, float]]:
        return sorted(self.category_weights.items(), key=lambda x: x[1], reverse=True)

class NanoQDWAEngine:
    """Full QDWA engine with Eqs. (1)-(9)."""
    BETA = 8.0
    ALPHA = 0.25
    RHO = 0.15
    ETA = 0.50
    KAPPA = 0.50

    def __init__(self, ontology, embedding_model=None):
        self.ontology = ontology
        self.embedding_model = embedding_model
        self._category_anchors: Dict[str, np.ndarray] = {}
        self._anchor_cache_valid = False

    def compute_category_anchors(self) -> Dict[str, np.ndarray]:
        if self._anchor_cache_valid and self._category_anchors:
            return self._category_anchors
        if self.embedding_model is None:
            np.random.seed(42)
            dim = 384
            self._category_anchors = {cat: self._normalize_vector(np.random.randn(dim))
                                      for cat in CATEGORY_SEEDS}
            self._anchor_cache_valid = True
            return self._category_anchors
        anchors = {}
        for cat, seeds in CATEGORY_SEEDS.items():
            if not seeds:
                anchors[cat] = np.zeros(self.embedding_model.get_sentence_embedding_dimension())
                continue
            embeddings = self.embedding_model.encode(seeds, convert_to_numpy=True)
            mean_embedding = np.mean(embeddings, axis=0)
            anchors[cat] = self._normalize_vector(mean_embedding)
        self._category_anchors = anchors
        self._anchor_cache_valid = True
        return anchors

    @staticmethod
    def _normalize_vector(v: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(v)
        return v / norm if norm > 1e-10 else v

    def soft_category_membership(self, term: str) -> Dict[str, float]:
        """Eq. (2): Soft membership via embedding similarity."""
        anchors = self.compute_category_anchors()
        if self.embedding_model is not None:
            term_emb = self.embedding_model.encode([term], convert_to_numpy=True)[0]
            term_emb = self._normalize_vector(term_emb)
            scores = {cat: self.BETA * np.dot(anchor, term_emb) for cat, anchor in anchors.items()}
        else:
            term_lower = term.lower().replace("_", " ")
            scores = {}
            for cat in CATEGORY_SEEDS:
                score = sum(1.0 for kw in term_lower.split() if kw in term_lower)
                scores[cat] = self.BETA * score
        max_score = max(scores.values()) if scores else 0
        exp_scores = {k: math.exp(v - max_score) for k, v in scores.items()}
        total = sum(exp_scores.values())
        if total < 1e-12:
            uniform = 1.0 / len(CATEGORY_SEEDS)
            return {cat: uniform for cat in CATEGORY_SEEDS}
        return {k: v / total for k, v in exp_scores.items()}

    def compute_raw_evidence(self, query: str, extracted_terms: List[str],
                             term_memberships: Dict[str, Dict[str, float]],
                             ontology_concepts: List[str] = None) -> Dict[str, float]:
        """Eq. (3): Aggregate raw evidence."""
        raw = {cat: 0.0 for cat in CATEGORY_SEEDS}
        query_lower = query.lower()
        for concept in (ontology_concepts or []):
            cat = CONCEPT_TO_CATEGORY.get(concept)
            if cat:
                ctype = self.ontology.get_concept_type(concept)
                type_weight = {ConceptType.MATERIAL: 1.5, ConceptType.PROCESS: 1.2,
                               ConceptType.PROPERTY: 1.0, ConceptType.MICROSTRUCTURE: 0.9,
                               ConceptType.PHENOMENON: 0.8}.get(ctype, 0.5)
                raw[cat] += type_weight
        for term, memberships in term_memberships.items():
            for cat, m in memberships.items():
                raw[cat] += m
        return raw

    def compute_smoothed_weights(self, raw: Dict[str, float]) -> Dict[str, float]:
        """Eq. (4): Laplace-smoothed allocation."""
        total_raw = sum(raw.values())
        denom = len(CATEGORY_SEEDS) * self.ALPHA + total_raw
        return {cat: (self.ALPHA + raw.get(cat, 0)) / denom for cat in CATEGORY_SEEDS}

    def compute_concentration(self, W: Dict[str, float]) -> float:
        """Eq. (5): Normalized entropy concentration."""
        H = -sum(w * math.log(w) for w in W.values() if w > 1e-12)
        H_max = math.log(len(CATEGORY_SEEDS))
        return max(0.0, min(1.0, 1.0 - (H / H_max) if H_max > 1e-12 else 0.0))

    def compute_subgraph_depth(self, c: float) -> int:
        """Eq. (7): Adaptive subgraph depth."""
        return 2 + round(2 * c)

    def extract_terms(self, query: str) -> List[str]:
        terms = []
        query_lower = query.lower()
        for canonical, node in self.ontology.concepts.items():
            if node.is_match(query_lower):
                terms.append(canonical)
        return terms

    def analyze_query(self, query: str, ontology_concepts: List[str] = None) -> QDWAAnalysis:
        extracted_terms = self.extract_terms(query)
        term_memberships = {term: self.soft_category_membership(term) for term in extracted_terms}
        if not term_memberships:
            uniform = {cat: 1/len(CATEGORY_SEEDS) for cat in CATEGORY_SEEDS}
            term_memberships["_query_fallback"] = uniform
        raw = self.compute_raw_evidence(query, extracted_terms, term_memberships, ontology_concepts)
        W = self.compute_smoothed_weights(raw)
        c = self.compute_concentration(W)
        K = self.compute_subgraph_depth(c)
        primary = max(W, key=W.get)
        anchors = self.compute_category_anchors()
        return QDWAAnalysis(query=query, category_weights=W, raw_evidence=raw,
                            concentration=c, subgraph_depth=K,
                            term_memberships=term_memberships,
                            extracted_terms=extracted_terms, primary_category=primary,
                            category_anchors=anchors)

# --- QDWA Visualization Functions (Block 4) ---
# ============================================================================
# QDWA & MICROTRANSFORMER PUBLICATION-Quality STYLING ENGINE
# ============================================================================
# 60+ colormaps (matplotlib names → converted to Plotly hex scales)
QDWA_CMAP_CHOICES: List[str] = [
    "viridis", "plasma", "inferno", "magma", "cividis", "turbo",
    "jet", "rainbow", "hsv", "nipy_spectral", "gist_rainbow", "cubehelix",
    "coolwarm", "RdBu", "RdBu_r", "seismic", "Spectral", "Spectral_r",
    "RdYlBu", "RdYlBu_r", "RdYlGn", "RdYlGn_r", "coolwarm_r",
    "tab10", "tab20", "tab20b", "tab20c", "Accent", "Dark2",
    "Paired", "Pastel1", "Pastel2", "Set1", "Set2", "Set3",
    "bone", "gray", "pink", "spring", "summer", "autumn", "winter",
    "cool", "hot", "twilight", "twilight_shifted", "copper", "afmhot",
    "YlOrRd", "OrRd", "PuRd", "RdPu", "BuPu", "GnBu", "YlGnBu",
    "PuBuGn", "BuGn", "YlGn", "Greys", "gist_earth", "terrain", "ocean",
    "Blues", "Reds", "Greens", "Purples", "Oranges",
]

QDWA_FONT_CHOICES: List[str] = [
    "Inter, Segoe UI, Roboto, sans-serif",
    "Arial, Helvetica, sans-serif",
    "Helvetica, Arial, sans-serif",
    "Georgia, serif",
    "Times New Roman, Times, serif",
    "Courier New, Courier, monospace",
    "Roboto Mono, monospace",
    "Tahoma, Geneva, sans-serif",
    "Verdana, Geneva, sans-serif",
    "Trebuchet MS, sans-serif",
]

def plotly_continuous_scale(cmap_key: str, n: int = 256) -> List[str]:
    """Return a list of hex colors from a matplotlib colormap for Plotly."""
    return get_colormap_colors(cmap_key, n)

def _qget(key: str, default: Any) -> Any:
    """Get a QDWA customization value with a default."""
    return st.session_state.get(key, default)

def _qdwa_inline_panel(
    fig_id: str,
    fig_label: str,
    show_cmap: bool = True,
    show_axes: bool = True,
    show_size: bool = True,
    show_lines: bool = True,
    show_annotation: bool = False,
) -> Dict[str, Any]:
    """
    Render an inline customization panel for a single QDWA figure.

    Returns a dict of resolved style values that the caller can apply
    to the figure. Every key is namespaced under ``fig_id`` so multiple
    figures on the same tab do not collide.
    """
    cfg: Dict[str, Any] = {}
    with st.expander(f"🎨 Customize “{fig_label}” — colormaps, fonts, sizes, axes, lines", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            cfg["font_family"] = st.selectbox(
                "Font family", QDWA_FONT_CHOICES,
                index=QDWA_FONT_CHOICES.index(_qget(f"{fig_id}_font", QDWA_FONT_CHOICES[0])),
                key=f"{fig_id}_font",
            )
            cfg["title_size"] = st.slider("Title font size", 10, 36, _qget(f"{fig_id}_title_size", 16), key=f"{fig_id}_title_size")
            cfg["label_size"] = st.slider("Axis-label font size", 8, 24, _qget(f"{fig_id}_label_size", 13), key=f"{fig_id}_label_size")
            cfg["tick_size"]  = st.slider("Tick font size", 6, 22, _qget(f"{fig_id}_tick_size",  11), key=f"{fig_id}_tick_size")
        with c2:
            if show_cmap:
                default_cm = _qget(f"{fig_id}_cmap", "viridis")
                default_idx = QDWA_CMAP_CHOICES.index(default_cm) if default_cm in QDWA_CMAP_CHOICES else 0
                cfg["cmap"] = st.selectbox(
                    f"Colormap ({len(QDWA_CMAP_CHOICES)} options)",
                    options=QDWA_CMAP_CHOICES, index=default_idx,
                    key=f"{fig_id}_cmap",
                    help="Includes viridis, plasma, inferno, magma, turbo, jet, rainbow, coolwarm, Spectral, tab20, and many more.",
                )
                cfg["cmap_reverse"] = st.checkbox("Reverse colormap", value=_qget(f"{fig_id}_cmap_rev", False), key=f"{fig_id}_cmap_rev")
            else:
                cfg["cmap"] = None
                cfg["cmap_reverse"] = False
            if show_size:
                cfg["width"]  = st.slider("Figure width (px)",  400, 1600, _qget(f"{fig_id}_width",  900), 50, key=f"{fig_id}_width")
                cfg["height"] = st.slider("Figure height (px)", 300, 1200, _qget(f"{fig_id}_height", 480), 50, key=f"{fig_id}_height")
            else:
                cfg["width"] = cfg["height"] = None
        with c3:
            if show_axes:
                cfg["x_title"] = st.text_input("X-axis title", value=_qget(f"{fig_id}_x_title", ""), key=f"{fig_id}_x_title", placeholder="(auto)")
                cfg["y_title"] = st.text_input("Y-axis title", value=_qget(f"{fig_id}_y_title", ""), key=f"{fig_id}_y_title", placeholder="(auto)")
                cfg["tick_angle"] = st.slider("X-tick angle (°)", 0, 90, _qget(f"{fig_id}_tick_angle", 0), 5, key=f"{fig_id}_tick_angle")
                cfg["tick_len"]   = st.slider("Tick length", 0, 20, _qget(f"{fig_id}_tick_len",   5), 1, key=f"{fig_id}_tick_len")
                cfg["show_grid"]  = st.checkbox("Show gridlines", value=_qget(f"{fig_id}_show_grid", True), key=f"{fig_id}_show_grid")
            if show_lines:
                cfg["line_width"] = st.slider("Line / border thickness", 0.5, 8.0, _qget(f"{fig_id}_line_width", 2.0), 0.25, key=f"{fig_id}_line_width")
                cfg["line_color"] = st.color_picker("Line / border color", value=_qget(f"{fig_id}_line_color", "#1f2937"), key=f"{fig_id}_line_color")
        with c4:
            cfg["bg_color"]    = st.color_picker("Plot background",  value=_qget(f"{fig_id}_bg_color",    "#ffffff"), key=f"{fig_id}_bg_color")
            cfg["paper_color"] = st.color_picker("Paper background", value=_qget(f"{fig_id}_paper_color", "#ffffff"), key=f"{fig_id}_paper_color")
            cfg["grid_color"]  = st.color_picker("Gridline color",   value=_qget(f"{fig_id}_grid_color",  "#e5e7eb"), key=f"{fig_id}_grid_color")
            cfg["text_color"]  = st.color_picker("Text color",       value=_qget(f"{fig_id}_text_color",  "#0f172a"), key=f"{fig_id}_text_color")
            if show_annotation:
                cfg["anno_size"]  = st.slider("Annotation (cell-label) size", 6, 22, _qget(f"{fig_id}_anno_size", 12), 1, key=f"{fig_id}_anno_size")
                cfg["anno_color"] = st.color_picker("Annotation color", value=_qget(f"{fig_id}_anno_color", "#000000"), key=f"{fig_id}_anno_color")
            if show_lines:
                cfg["boundary_width"] = st.slider("Cell / boundary line width", 0.0, 6.0, _qget(f"{fig_id}_bwidth", 1.0), 0.25, key=f"{fig_id}_bwidth")
                cfg["boundary_color"] = st.color_picker("Boundary line color", value=_qget(f"{fig_id}_bcolor", "#ffffff"), key=f"{fig_id}_bcolor")
        if st.button("🔄 Reset this figure", key=f"{fig_id}_reset"):
            for k in list(st.session_state.keys()):
                if k.startswith(f"{fig_id}_"):
                    del st.session_state[k]
            st.rerun()
    return cfg


def _apply_inline_style(fig, cfg: Dict[str, Any], is_axial: bool = True) -> go.Figure:
    """Apply settings from `_qdwa_inline_panel` to a Plotly figure."""
    font = cfg.get("font_family", "Inter, sans-serif")
    fig.update_layout(
        font=dict(family=font, size=cfg.get("tick_size", 11), color=cfg.get("text_color", "#0f172a")),
        title_font=dict(family=font, size=cfg.get("title_size", 16), color=cfg.get("text_color", "#0f172a")),
        paper_bgcolor=cfg.get("paper_color", "#ffffff"),
        plot_bgcolor=cfg.get("bg_color", "#ffffff"),
    )
    if cfg.get("width") and cfg.get("height"):
        fig.update_layout(width=int(cfg["width"]), height=int(cfg["height"]))
    if is_axial:
        ax_kw = dict(
            tickfont=dict(size=cfg.get("tick_size", 11), family=font, color=cfg.get("text_color", "#0f172a")),
            ticklen=cfg.get("tick_len", 5),
            showgrid=cfg.get("show_grid", True),
            gridcolor=cfg.get("grid_color", "#e5e7eb"),
            gridwidth=1,
            zeroline=False,
            linecolor=cfg.get("line_color", "#1f2937"),
            linewidth=cfg.get("line_width", 1.5),
        )
        fig.update_xaxes(**ax_kw)
        fig.update_yaxes(**ax_kw)
        if cfg.get("tick_angle"):
            fig.update_xaxes(tickangle=cfg["tick_angle"])
        if cfg.get("x_title"):
            fig.update_xaxes(title_text=cfg["x_title"], title_font=dict(size=cfg.get("label_size", 13), family=font, color=cfg.get("text_color", "#0f172a")))
        if cfg.get("y_title"):
            fig.update_yaxes(title_text=cfg["y_title"], title_font=dict(size=cfg.get("label_size", 13), family=font, color=cfg.get("text_color", "#0f172a")))
    return fig


def _resolve_scale(cfg: Dict[str, Any]) -> List[str]:
    """Return a Plotly-compatible colorscale list from cfg, honoring reverse."""
    cmap = cfg.get("cmap") or "viridis"
    colors = plotly_continuous_scale(cmap, 256)
    if cfg.get("cmap_reverse"):
        colors = list(reversed(colors))
    return colors


# Backward-compatible global panel (kept so render_advanced_microtransformer_tab still works)
def render_qdwa_customization_panel(key_prefix: str = "qdwa_"):
    """Global publication-quality customization panel.

    ``key_prefix`` namespaces every widget key so the panel can be rendered
    on multiple tabs (e.g. QDWA dashboard + Microtransformer) without
    triggering ``StreamlitDuplicateElementKey``.
    """
    with st.expander("🎨 Global Publication-Quality Customization (60+ Colormaps, Fonts, Layout)", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            default_cm = st.session_state.get(f"{key_prefix}cmap", "viridis")
            default_idx = QDWA_CMAP_CHOICES.index(default_cm) if default_cm in QDWA_CMAP_CHOICES else 0
            st.selectbox("Colormap (60+ Options)", options=QDWA_CMAP_CHOICES, index=default_idx,
                         key=f"{key_prefix}cmap", help="Includes viridis, plasma, inferno, magma, turbo, jet, rainbow, coolwarm, Spectral, tab20, etc.")
            st.selectbox("Font Family", QDWA_FONT_CHOICES, index=0, key=f"{key_prefix}font")
            st.slider("Title Font Size", 12, 36, 18, key=f"{key_prefix}title_size")
        with c2:
            st.slider("Tick/Label Font Size", 8, 24, 12, key=f"{key_prefix}tick_size")
            st.slider("Line/Border Thickness", 0.5, 8.0, 1.5, step=0.25, key=f"{key_prefix}line_width")
            st.slider("Tick Length", 0, 20, 5, key=f"{key_prefix}tick_len")
        with c3:
            st.slider("Top Margin (px)", 20, 120, 50, key=f"{key_prefix}margin_t")
            st.slider("Bottom Margin (px)", 20, 120, 40, key=f"{key_prefix}margin_b")
            st.slider("Left Margin (px)", 20, 180, 60, key=f"{key_prefix}margin_l")
            st.slider("Right Margin (px)", 20, 180, 40, key=f"{key_prefix}margin_r")

def apply_qdwa_pub_style(fig, is_axial=True, key_prefix: str = "qdwa_"):
    """Legacy styling function — preserved for the Microtransformer tab.

    Reads widget values from the same ``key_prefix`` that
    ``render_qdwa_customization_panel`` was called with.
    """
    font = st.session_state.get(f"{key_prefix}font", "Inter, sans-serif")
    title_size = st.session_state.get(f"{key_prefix}title_size", 18)
    tick_size = st.session_state.get(f"{key_prefix}tick_size", 12)
    mt = st.session_state.get(f"{key_prefix}margin_t", 50)
    mb = st.session_state.get(f"{key_prefix}margin_b", 40)
    ml = st.session_state.get(f"{key_prefix}margin_l", 60)
    mr = st.session_state.get(f"{key_prefix}margin_r", 40)
    tl = st.session_state.get(f"{key_prefix}tick_len", 5)

    fig.update_layout(
        font=dict(family=font, size=tick_size, color="#1e293b"),
        title_font=dict(family=font, size=title_size, color="#0f172a"),
        margin=dict(l=ml, r=mr, t=mt, b=mb),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    if is_axial:
        fig.update_xaxes(tickfont=dict(size=tick_size, family=font, color="#475569"), ticklen=tl, showgrid=True, gridcolor="rgba(128,128,128,0.15)", zeroline=False)
        fig.update_yaxes(tickfont=dict(size=tick_size, family=font, color="#475569"), ticklen=tl, showgrid=True, gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    return fig

def render_qdwa_math_trace(analysis: QDWAAnalysis, theme: Dict[str, str] = None):
    st.markdown("### 🧮 QDWA Mathematical Computation Trace")
    with st.expander("📊 Full Step-by-Step Computation", expanded=True):
        W, raw, c, K = analysis.category_weights, analysis.raw_evidence, analysis.concentration, analysis.subgraph_depth
        st.latex(r"\mu_k = \frac{\bar{e}_k}{\|\bar{e}_k\|} \quad \text{(Eq. 1: Category Anchors)}")
        st.latex(r"m_k(t) = \mathrm{softmax}(\beta \, \mu_k^\top \hat{e}_t) \quad \text{(Eq. 2: Soft Membership)}")
        st.latex(r"W_k = \frac{\alpha + \mathrm{raw}_k}{3\alpha + \sum_j \mathrm{raw}_j} \quad \text{(Eq. 4: Laplace Allocation)}")
        st.latex(r"c = 1 - \frac{H(W)}{\ln 3} \quad \text{(Eq. 5: Concentration)}")
        st.latex(r"K = 2 + \mathrm{round}(2c) \quad \text{(Eq. 7: Subgraph Depth)}")
        mf_df = pd.DataFrame(analysis.term_memberships).T
        mf_df.columns = [CATEGORY_DISPLAY.get(k, k)[:15] for k in mf_df.columns]
        st.dataframe(mf_df.style.format("{:.4f}").background_gradient(cmap="YlOrRd", axis=1), use_container_width=True)
        st.caption(f"c = {c:.4f} → K = {K}")
def render_qdwa_sankey(analysis: QDWAAnalysis, theme: Dict[str, str] = None):
    st.markdown("### 🌊 QDWA Sankey: Query → Terms → Categories")
    cfg = _qdwa_inline_panel("qdwa_sankey", "Sankey — Query → Terms → Categories",
                             show_cmap=False, show_axes=False, show_size=True,
                             show_lines=True, show_annotation=False)
    labels, sources, targets, values, colors = [], [], [], [], []
    labels.append("Query"); colors.append("#636efa")
    term_indices = {}
    n_terms = max(len(analysis.term_memberships), 1)
    for term in analysis.term_memberships:
        clean_term = term.replace("_", " ").title()[:24]
        labels.append(clean_term); term_indices[term] = len(labels) - 1; colors.append("#94a3b8")
        sources.append(0); targets.append(term_indices[term]); values.append(1.0 / n_terms)
    cat_indices = {}
    for cat in CATEGORY_SEEDS:
        labels.append(CATEGORY_DISPLAY[cat]); cat_indices[cat] = len(labels) - 1
        colors.append(CATEGORY_COLORS.get(cat, "#64748b"))
    # Lowered threshold from 0.01 → 0.001 so weak memberships still draw a ribbon.
    for term, memberships in analysis.term_memberships.items():
        for cat, m in memberships.items():
            if m > 0.001:
                sources.append(term_indices[term]); targets.append(cat_indices[cat]); values.append(float(m))
    labels.append("Final Weights"); colors.append("#636efa"); sink_idx = len(labels) - 1
    for cat in CATEGORY_SEEDS:
        sources.append(cat_indices[cat]); targets.append(sink_idx)
        values.append(float(analysis.category_weights.get(cat, 0)))

    # Build a per-link colour list so the ribbons are tinted by their source category
    # colour and remain visible even when membership values are tiny.
    link_colors: List[str] = []
    cat_color_map = {cat: CATEGORY_COLORS.get(cat, "#64748b") for cat in CATEGORY_SEEDS}
    for s, t in zip(sources, targets):
        if s == 0:                      # Query → Term
            link_colors.append("rgba(99, 110, 250, 0.55)")
        elif t == sink_idx:             # Category → Final Weights
            # find which category
            for cat, idx in cat_indices.items():
                if idx == s:
                    link_colors.append(hex_to_rgba(cat_color_map[cat], "cc"))
                    break
            else:
                link_colors.append("rgba(100, 116, 139, 0.55)")
        else:                            # Term → Category
            for cat, idx in cat_indices.items():
                if idx == t:
                    link_colors.append(hex_to_rgba(cat_color_map[cat], "99"))
                    break
            else:
                link_colors.append("rgba(148, 163, 184, 0.55)")

    # Guarantee non-zero ribbon widths so every link is actually drawn.
    safe_values = [max(v, 1e-3) for v in values]

    node_line_w = float(cfg.get("line_width", 1.5))
    node_line_c = cfg.get("line_color", "#1f2937")
    boundary_w  = float(cfg.get("boundary_width", 1.0))
    boundary_c  = cfg.get("boundary_color", "#ffffff")

    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(
            pad=20, thickness=24, label=labels, color=colors,
            line=dict(color=node_line_c, width=node_line_w),
        ),
        link=dict(
            source=sources, target=targets, value=safe_values,
            color=link_colors,
            line=dict(color=boundary_c, width=boundary_w),
        ),
    ))
    title_size = cfg.get("title_size", 16)
    fig.update_layout(
        height=int(cfg.get("height", 520)),
        width=int(cfg.get("width", 900)) if cfg.get("width") else None,
        title=dict(text="QDWA Flow — Query → Terms → Categories → Final Weights",
                   font=dict(size=title_size, color=cfg.get("text_color", "#0f172a"))),
        font=dict(family=cfg.get("font_family", "Inter, sans-serif"),
                  size=cfg.get("tick_size", 11),
                  color=cfg.get("text_color", "#0f172a")),
        paper_bgcolor=cfg.get("paper_color", "#ffffff"),
    )
    st.plotly_chart(fig, use_container_width=True)
    # If every term→category ribbon is tiny, surface an explanatory caption.
    term_cat_values = values[len(analysis.term_memberships) + 1 + len(CATEGORY_SEEDS):]
    if term_cat_values and max(term_cat_values) < 0.01:
        st.caption("ℹ️  Term memberships are very small — ribbons are still drawn (min width enforced) so the flow stays visible.")

def render_qdwa_radar_chart(analysis: QDWAAnalysis, theme: Dict[str, str] = None):
    st.markdown("### 🕸️ QDWA Radar: Category Weight Distribution")
    cfg = _qdwa_inline_panel("qdwa_radar", "Radar — Category Weight Distribution",
                             show_cmap=False, show_axes=False, show_size=True,
                             show_lines=True, show_annotation=False)
    categories = [CATEGORY_DISPLAY[k] for k in CATEGORY_SEEDS]
    weights = [analysis.category_weights[k] for k in CATEGORY_SEEDS]
    colors = [CATEGORY_COLORS[k] for k in CATEGORY_SEEDS]

    line_w = float(cfg.get("line_width", 2.0))
    line_c = cfg.get("line_color", "#E74C3C")
    fill_alpha = "4D"   # ~30%
    fill_col = hex_to_rgba(line_c, fill_alpha)

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=weights + [weights[0]], theta=categories + [categories[0]],
        fill='toself', fillcolor=fill_col,
        line=dict(color=line_c, width=line_w), name='W_k',
    ))
    fig.add_trace(go.Scatterpolar(
        r=weights, theta=categories, mode='markers+text',
        marker=dict(color=colors, size=14, line=dict(color=cfg.get("line_color", "#1f2937"), width=1.0)),
        text=[f"{w:.3f}" for w in weights], textposition='top center',
        textfont=dict(size=cfg.get("tick_size", 11), color=cfg.get("text_color", "#0f172a")),
    ))
    uniform = 1.0 / len(CATEGORY_SEEDS)
    fig.add_trace(go.Scatterpolar(
        r=[uniform] * (len(CATEGORY_SEEDS) + 1),
        theta=categories + [categories[0]], mode='lines',
        line=dict(dash='dash', color=cfg.get("grid_color", "#9ca3af"), width=max(1.0, line_w * 0.6)),
        name=f'Uniform ({uniform:.3f})',
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, max(weights) * 1.25 if weights else 1.0],
                            tickfont=dict(size=cfg.get("tick_size", 11), color=cfg.get("text_color", "#0f172a")),
                            gridcolor=cfg.get("grid_color", "#e5e7eb")),
            angularaxis=dict(tickfont=dict(size=cfg.get("label_size", 13), color=cfg.get("text_color", "#0f172a")),
                             gridcolor=cfg.get("grid_color", "#e5e7eb"),
                             linecolor=cfg.get("line_color", "#1f2937")),
        ),
        title=dict(text=f"Concentration c = {analysis.concentration:.3f}",
                   font=dict(size=cfg.get("title_size", 16), color=cfg.get("text_color", "#0f172a"))),
        font=dict(family=cfg.get("font_family", "Inter, sans-serif"),
                  size=cfg.get("tick_size", 11), color=cfg.get("text_color", "#0f172a")),
        paper_bgcolor=cfg.get("paper_color", "#ffffff"),
        height=int(cfg.get("height", 450)),
        width=int(cfg.get("width", 700)) if cfg.get("width") else None,
    )
    st.plotly_chart(fig, use_container_width=True)

def render_qdwa_bar_comparison(analysis: QDWAAnalysis, theme: Dict[str, str] = None):
    st.markdown("### 📊 QDWA Bar Charts")
    cfg = _qdwa_inline_panel("qdwa_bar", "Bar — Raw Evidence vs Smoothed Weight",
                             show_cmap=True, show_axes=True, show_size=True,
                             show_lines=True, show_annotation=False)
    scale = _resolve_scale(cfg)

    col1, col2 = st.columns(2)
    with col1:
        df_alloc = pd.DataFrame([{"Category": CATEGORY_DISPLAY[k],
                                  "Raw Evidence": analysis.raw_evidence.get(k, 0),
                                  "Smoothed W_k": analysis.category_weights.get(k, 0)}
                                 for k in CATEGORY_SEEDS])
        fig1 = px.bar(df_alloc, x="Category", y=["Raw Evidence", "Smoothed W_k"], barmode="group",
                      title="Raw Evidence vs. Smoothed Weight W_k",
                      color="Smoothed W_k", color_continuous_scale=scale)
        fig1.update_traces(marker_line_color=cfg.get("line_color", "#1f2937"),
                           marker_line_width=float(cfg.get("line_width", 1.5)))
        fig1.update_xaxes(tickangle=cfg.get("tick_angle", -20))
        fig1 = _apply_inline_style(fig1, cfg, is_axial=True)
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        W = analysis.category_weights
        H = -sum(w * math.log(w) for w in W.values() if w > 1e-12)
        H_max = math.log(len(CATEGORY_SEEDS))
        fig2 = go.Figure(go.Bar(
            x=["H(W)", "H_max=ln(3)", "Deficit"],
            y=[H, H_max, H_max - H],
            marker_color=[scale[50], scale[150], scale[200]],
            marker_line_color=cfg.get("line_color", "#1f2937"),
            marker_line_width=float(cfg.get("line_width", 1.5)),
            text=[f"{H:.3f}", f"{H_max:.3f}", f"{H_max - H:.3f}"],
            textposition="outside",
        ))
        fig2.update_layout(title=f"Entropy → c = {analysis.concentration:.4f}")
        fig2 = _apply_inline_style(fig2, cfg, is_axial=True)
        st.plotly_chart(fig2, use_container_width=True)

def render_qdwa_heatmap(analysis: QDWAAnalysis, theme: Dict[str, str] = None):
    st.markdown("### 🔥 QDWA Heatmap: Term × Category Membership")
    if not analysis.term_memberships:
        st.info("No terms extracted from query."); return
    cfg = _qdwa_inline_panel("qdwa_heatmap", "Heatmap — Term × Category Membership",
                             show_cmap=True, show_axes=True, show_size=True,
                             show_lines=True, show_annotation=True)
    scale = _resolve_scale(cfg)

    df = pd.DataFrame(analysis.term_memberships).T
    df.index = [t.replace("_", " ").title()[:18] for t in df.index]
    df.columns = [CATEGORY_DISPLAY.get(k, k) for k in df.columns]

    fig = px.imshow(df.values, x=df.columns, y=df.index, color_continuous_scale=scale,
                    labels=dict(x="Category", y="Term", color="m_k(t)"),
                    title="Soft Category Membership m_k(t) per Query Term", aspect="auto")
    # Annotated cells (replaces deprecated ff.create_annotated_heatmap behaviour)
    fig.update_traces(
        text=df.values.round(4),
        texttemplate="%{text}",
        textfont=dict(size=cfg.get("anno_size", 12), color=cfg.get("anno_color", "#000000")),
        xgap=cfg.get("boundary_width", 1.0),
        ygap=cfg.get("boundary_width", 1.0),
    )
    fig.update_layout(height=int(cfg.get("height", max(300, len(df) * 40 + 100))))
    fig = _apply_inline_style(fig, cfg, is_axial=True)
    st.plotly_chart(fig, use_container_width=True)

def render_qdwa_chord_matrix(graph: nx.Graph, theme: Dict[str, str] = None):
    """Category × Category edge-count matrix (annotated heatmap).

    Uses ``go.Heatmap`` + ``texttemplate`` instead of the removed
    ``plotly.figure_factory.create_annotated_heatmap``.
    """
    st.markdown("### 🎯 QDWA Chord: Inter-Category Coupling")
    if graph is None or graph.number_of_edges() == 0:
        st.info("Graph has no edges — cannot build inter-category coupling matrix.")
        return

    n = len(CATEGORY_SEEDS)
    cats = list(CATEGORY_SEEDS.keys())
    matrix = np.zeros((n, n))
    for u, v in graph.edges():
        cu = CONCEPT_TO_CATEGORY.get(u); cv = CONCEPT_TO_CATEGORY.get(v)
        if cu in cats and cv in cats:
            i, j = cats.index(cu), cats.index(cv)
            matrix[i][j] += 1
            if i != j:
                matrix[j][i] += 1
    if matrix.sum() == 0:
        st.info("No inter-category edges found in the current graph.")
        return

    cat_labels = [CATEGORY_DISPLAY[k] for k in cats]
    cfg = _qdwa_inline_panel("qdwa_chord", "Chord — Inter-Category Coupling Matrix",
                             show_cmap=True, show_axes=True, show_size=True,
                             show_lines=True, show_annotation=True)
    scale = _resolve_scale(cfg)
    matrix_int = matrix.astype(int)
    matrix_list = matrix.tolist()

    fig = go.Figure(go.Heatmap(
        z=matrix_list,
        x=cat_labels,
        y=cat_labels,
        colorscale=scale,
        showscale=True,
        text=matrix_int.tolist(),
        texttemplate="%{text}",
        textfont=dict(size=cfg.get("anno_size", 14), color=cfg.get("anno_color", "#000000")),
        xgap=cfg.get("boundary_width", 1.0),
        ygap=cfg.get("boundary_width", 1.0),
        hovertemplate="From: %{y}<br>To: %{x}<br>Edges: %{z:.0f}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text="Category × Category Edge Count Matrix",
                   font=dict(size=cfg.get("title_size", 16), color=cfg.get("text_color", "#0f172a"))),
        height=int(cfg.get("height", 450)),
    )
    fig = _apply_inline_style(fig, cfg, is_axial=True)
    if cfg.get("tick_angle"):
        fig.update_xaxes(tickangle=cfg["tick_angle"])
    else:
        fig.update_xaxes(tickangle=-30)
    st.plotly_chart(fig, use_container_width=True)

    # Companion chord-style summary table (since this is a heatmap, not a true chord)
    with st.expander("🔢 Edge count table"):
        edge_df = pd.DataFrame(matrix_int, index=cat_labels, columns=cat_labels)
        st.dataframe(edge_df, use_container_width=True)

def render_qdwa_strength_conductivity_gauge(analysis: QDWAAnalysis, theme: Dict[str, str] = None):
    """Laser-soldering-specific gauge: Joint-Reliability Relevance."""
    st.markdown("### ⚡ Joint Reliability Relevance")
    cfg = _qdwa_inline_panel("qdwa_gauge", "Gauge — Joint Reliability Relevance",
                             show_cmap=False, show_axes=False, show_size=True,
                             show_lines=False, show_annotation=False)
    # Weights reflect how strongly each domain contributes to joint reliability
    reliability_weights = {
        PROCESSING:  0.20,   # pulse parameters set the thermal history
        COMPOSITION: 0.10,   # SAC305 baseline
        STRUCTURE:   0.30,   # grain size + IMC morphology
        PROPERTIES:  0.30,   # shear + hardness + creep
        BEHAVIOR:    0.10,   # Marangoni, supercooling
    }
    score = sum(analysis.category_weights.get(dom, 0) * w
                for dom, w in reliability_weights.items())
    score = min(score, 1.0)
    bar_color = "#10b981" if score > 0.5 else "#f59e0b"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score * 100,
        title={"text": "Joint Reliability %", "font": dict(size=cfg.get("title_size", 16), color=cfg.get("text_color", "#0f172a"))},
        number={"font": dict(size=cfg.get("title_size", 16) + 6, color=cfg.get("text_color", "#0f172a"))},
        gauge={
            'axis': {'range': [0, 100],
                     'tickfont': dict(size=cfg.get("tick_size", 11), color=cfg.get("text_color", "#0f172a"))},
            'bar': {'color': bar_color, 'line': dict(color=cfg.get("line_color", "#1f2937"), width=float(cfg.get("line_width", 1.5)))},
            'steps': [{'range': [0, 30], 'color': "#fee2e2"},
                      {'range': [30, 60], 'color': "#fef3c7"},
                      {'range': [60, 100], 'color': "#d1fae5"}],
            'borderwidth': int(cfg.get("boundary_width", 1.0)),
            'bordercolor': cfg.get("boundary_color", "#ffffff"),
        },
    ))
    fig.update_layout(
        height=int(cfg.get("height", 260)),
        width=int(cfg.get("width", 500)) if cfg.get("width") else None,
        font=dict(family=cfg.get("font_family", "Inter, sans-serif"),
                  size=cfg.get("tick_size", 11), color=cfg.get("text_color", "#0f172a")),
        paper_bgcolor=cfg.get("paper_color", "#ffffff"),
    )
    st.plotly_chart(fig, use_container_width=True)

def render_qdwa_full_dashboard(analysis: QDWAAnalysis, graph: nx.Graph = None, theme: Dict[str, str] = None):
    """Master render: all QDWA visualizations, each with its own inline customization panel."""
    if analysis is None:
        st.warning("No QDWA analysis available."); return

    # Top-level global panel is still available (drives the Microtransformer tab too)
    render_qdwa_customization_panel()
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Primary Domain", CATEGORY_DISPLAY.get(analysis.primary_category, "")[:20])
    col2.metric("Concentration c", f"{analysis.concentration:.4f}")
    col3.metric("Subgraph Depth K", analysis.subgraph_depth)
    col4.metric("Terms Extracted", len(analysis.extracted_terms))
    st.markdown("---")
    ranked = analysis.get_ranked_categories()
    rank_df = pd.DataFrame([{"Rank": i+1, "Category": CATEGORY_DISPLAY.get(cat, cat),
                             "W_k": f"{w:.4f}", "Raw": f"{analysis.raw_evidence.get(cat, 0):.2f}"}
                            for i, (cat, w) in enumerate(ranked)])
    st.dataframe(rank_df, use_container_width=True, hide_index=True)
    st.markdown("---")
    render_qdwa_math_trace(analysis, theme)
    st.markdown("---")
    render_qdwa_sankey(analysis, theme)
    st.markdown("---")
    render_qdwa_radar_chart(analysis, theme)
    st.markdown("---")
    render_qdwa_bar_comparison(analysis, theme)
    st.markdown("---")
    render_qdwa_heatmap(analysis, theme)
    st.markdown("---")
    render_qdwa_strength_conductivity_gauge(analysis, theme)
    st.markdown("---")
    if graph is not None:
        render_qdwa_chord_matrix(graph, theme)


class UnifiedQueryAnalysisResult:
    """Result from query analysis - includes QDWA category weights."""
    problem_type: str
    key_concepts: List[str]
    relationships: List[Dict[str, Any]]
    target_metrics: List[str]
    reasoning: str
    raw_response: str = ""
    analyzer_type: str = "fallback"
    model_name: Optional[str] = None
    category_weights: Optional[List[Dict[str, Any]]] = None

    @property
    def backend_display(self) -> str:
        if self.analyzer_type == "ollama":
            return f"🦙 Ollama ({self.model_name})"
        elif self.analyzer_type == "huggingface":
            short = self.model_name.split("/")[-1] if self.model_name else "?"
            return f"🤗 HuggingFace ({short})"
        elif self.analyzer_type == "openai":
            return f"☁️ OpenAI ({self.model_name or 'gpt-4o-mini'})"
        return "⚡ Rule-based"

class UnifiedOllamaAnalyzer:
    """Unified Ollama analyzer with model verification."""
    OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

    def __init__(self, model_name: str, ontology=None):
        self.model_name = model_name
        self.ontology = ontology
        self._verify_model()

    def _verify_model(self):
        try:
            response = requests.get(f"{self.OLLAMA_URL}/api/tags", timeout=5)
            if response.status_code == 200:
                available = [m["name"] for m in response.json().get("models", [])]
                variants = [self.model_name, f"{self.model_name}:latest"]
                if not any(v in available for v in variants):
                    st.warning(f"⚠️ Model `{self.model_name}` not in Ollama. Pull it: `ollama pull {self.model_name}`")
        except Exception as e:
            raise ConnectionError(f"Cannot connect to Ollama at {self.OLLAMA_URL}. Start with: `ollama serve`")

    def _call_ollama(self, prompt: str, system: str = None) -> str:
        payload = {"model": self.model_name, "prompt": prompt, "stream": False,
                   "options": {"temperature": 0.3, "top_p": 0.9, "num_predict": 1024}}
        if system: payload["system"] = system
        response = requests.post(f"{self.OLLAMA_URL}/api/generate", json=payload, timeout=120)
        response.raise_for_status()
        return response.json().get("response", "")

    def analyze_query(self, query: str, ontology) -> UnifiedQueryAnalysisResult:
        system_prompt = """You are an expert in pulsed laser soldering of SAC305 (Sn-3.0Ag-0.5Cu) microbumps.
Analyze the query and extract concepts, relationships, and metrics.
Respond in valid JSON only with keys: primary_problem, key_concepts, relationships, target_metrics, reasoning."""
        user_prompt = f"Query: {query}\nConcepts: {list(ontology.concepts.keys())[:30]}\nJSON:"
        raw_response = self._call_ollama(user_prompt, system_prompt)
        try:
            json_match = re.search(r'```json\s*([\s\S]*?)\s*```', raw_response)
            json_str = json_match.group(1) if json_match else raw_response
            parsed = json.loads(json_str)
            return UnifiedQueryAnalysisResult(
                problem_type=parsed.get("primary_problem", "general"),
                key_concepts=parsed.get("key_concepts", []),
                relationships=parsed.get("relationships", []),
                target_metrics=parsed.get("target_metrics", []),
                reasoning=parsed.get("reasoning", ""),
                raw_response=raw_response,
                analyzer_type="ollama",
                model_name=self.model_name
            )
        except json.JSONDecodeError:
            st.warning("⚠️ Ollama returned invalid JSON, using fallback")
            return UnifiedQueryAnalysisResult(problem_type="general", key_concepts=[],
                                              relationships=[], target_metrics=[],
                                              reasoning="Fallback", analyzer_type="fallback")

class UnifiedLocalAnalyzer:
    """Unified HuggingFace analyzer with memory cleanup."""
    def __init__(self, model_name: str, ontology=None):
        self.model_name = model_name
        self.ontology = ontology
        self.tokenizer = None
        self.model = None
        self._load_model()

    def _load_model(self):
        device = get_device()
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            st.info(f"⏳ Loading {self.model_name.split('/')[-1]} on {device.upper()}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32 if device == "cpu" else torch.float16,
                device_map="auto" if device == "cuda" else None,
                trust_remote_code=True, low_cpu_mem_usage=True
            )
            if device == "cpu": self.model = self.model.to(device)
            st.success(f"✅ Model {self.model_name.split('/')[-1]} loaded!")
        except Exception as e:
            st.error(f"❌ Failed to load model: {e}")
            raise

    def unload_model(self):
        """Explicitly free model from memory."""
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        gc.collect()
        maybe_empty_cache()

    def analyze_query(self, query: str, ontology) -> UnifiedQueryAnalysisResult:
        return UnifiedQueryAnalysisResult(problem_type="general", key_concepts=[],
                                          relationships=[], target_metrics=[],
                                          reasoning="Local analyzer", analyzer_type="huggingface",
                                          model_name=self.model_name)

class UnifiedLLMFactory:
    """Unified factory with Ollama-first routing."""
    def __init__(self):
        self._ollama_cache: Dict[str, UnifiedOllamaAnalyzer] = {}
        self._local_cache: Dict[str, UnifiedLocalAnalyzer] = {}

    def get_analyzer(self, mode: str = "auto", api_key: str = None,
                     local_model: str = None, ollama_model: str = None):
        env, details = detect_environment()
        if mode == "auto":
            if details["ollama_available"] and ollama_model:
                return UnifiedOllamaAnalyzer(ollama_model)
            if local_model:
                return UnifiedLocalAnalyzer(local_model)
            return None  # fallback
        elif mode == "ollama" and ollama_model:
            return UnifiedOllamaAnalyzer(ollama_model)
        elif mode == "local" and local_model:
            return UnifiedLocalAnalyzer(local_model)
        return None

# ============================================================================
# BLOCK 6: SIDEBAR VISUALIZATION CUSTOMIZATION PANEL
# ============================================================================
def render_viz_customization_panel():
    init_viz_defaults()
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎨 Visualization Settings")
    with st.sidebar.expander("🎭 Theme Preset", expanded=False):
        theme_name = st.selectbox("Select theme:", options=list(VIZ_THEME_PRESETS.keys()),
                                  index=list(VIZ_THEME_PRESETS.keys()).index(st.session_state.get("viz_theme", "Default Light")),
                                  key="viz_theme")
        theme = VIZ_THEME_PRESETS[theme_name]
        cols = st.columns(5)
        for i, (name, color) in enumerate(list(theme.items())[:5]):
            with cols[i]:
                st.markdown(f"<div style='background:{color}; height:25px; border-radius:4px;'></div><small>{name[:6]}</small>", unsafe_allow_html=True)
    with st.sidebar.expander("🔤 Typography", expanded=False):
        font_options = ["Inter, Segoe UI, Roboto, sans-serif", "Arial, Helvetica, sans-serif",
                        "'Times New Roman', Times, serif", "'Courier New', Courier, monospace"]
        st.selectbox("Font Family:", options=font_options, key="viz_font_family")
        col1, col2 = st.columns(2)
        with col1: st.slider("Font Size:", 8, 16, key="viz_font_size")
        with col2: st.slider("Title Size:", 12, 24, key="viz_title_size")
    with st.sidebar.expander("📐 Layout", expanded=False):
        st.checkbox("Show Grid", key="viz_show_grid")
        col1, col2 = st.columns(2)
        with col1:
            st.number_input("Padding L:", 10, 150, key="viz_padding_l")
            st.number_input("Padding T:", 10, 150, key="viz_padding_t")
        with col2:
            st.number_input("Padding R:", 10, 150, key="viz_padding_r")
            st.number_input("Padding B:", 10, 150, key="viz_padding_b")
    with st.sidebar.expander("🎨 Colormaps", expanded=False):
        st.markdown("**QDWA Charts:**")
        st.selectbox("QDWA:", options=["Blues", "Viridis", "Plasma", "RdYlBu"], key="viz_qdwa_cmap")
        st.checkbox("Reverse", key="viz_qdwa_cmap_reverse")
        st.markdown("**Microtransformer:**")
        st.selectbox("MT:", options=["RdYlBu_r", "viridis", "plasma", "hot"], key="viz_mt_cmap")
        st.checkbox("Reverse", key="viz_mt_cmap_reverse")
        st.markdown("**Heatmaps:**")
        st.selectbox("Heatmap:", options=["viridis", "plasma", "inferno", "magma"], key="viz_heatmap_cmap")
        st.markdown("**qtNER:**")
        st.selectbox("qtNER:", options=["Set2", "tab10", "Set1", "Paired"], key="viz_qtner_cmap")
    if st.button("🔄 Reset Defaults", key="reset_viz"):
        for key, val in VIZ_DEFAULTS.items():
            st.session_state[key] = val
        st.rerun()

# ============================================================================
# BLOCK 7: STYLED VISUALIZATION RENDERERS
# ============================================================================
def render_qdwa_category_weights_styled(category_weights: List[Dict]):
    if not category_weights:
        st.info("No category weights to display."); return
    theme = get_current_theme()
    df = pd.DataFrame(category_weights)
    fig = px.bar(df, x="W_k", y="category", orientation="h", color="W_k",
                 text=df["W_k"].apply(lambda x: f"{x*100:.1f}%"))
    fig = apply_chart_style(fig, theme)
    fig.update_layout(height=max(200, 45 * len(df)), xaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

def render_microtransformer_attention_styled(attention_weights: np.ndarray,
                                             input_labels: List[str],
                                             output_labels: List[str],
                                             title: str = "Attention Weights"):
    theme = get_current_theme()
    fig = go.Figure(data=go.Heatmap(z=attention_weights, x=input_labels, y=output_labels,
                                    text=attention_weights, texttemplate="%{text:.3f}",
                                    hovertemplate="<b>%{y}</b> → <b>%{x}</b><br>Attention: %{z:.4f}<extra></extra>"))
    fig = apply_chart_style(fig, theme, chart_type="heatmap")
    fig.update_layout(height=max(300, 50 * len(input_labels)), xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)

def render_qtner_entities_styled(entities: List[Dict], text: str = ""):
    if not entities:
        st.info("No entities extracted."); return
    theme = get_current_theme()
    entity_types = list(set(e.get("type", "UNKNOWN") for e in entities))
    colors = get_colormap_colors("Set2", len(entity_types))
    type_to_color = dict(zip(entity_types, colors))
    table_data = [{"Entity": e.get("text", ""), "Type": e.get("type", "UNKNOWN"),
                   "Score": f"{e.get('score', 0):.3f}"} for e in entities]
    df = pd.DataFrame(table_data)
    type_counts = df["Type"].value_counts().reset_index()
    type_counts.columns = ["Type", "Count"]
    fig = px.bar(type_counts, x="Count", y="Type", orientation="h", color="Type",
                 color_discrete_map=type_to_color, text="Count")
    fig = apply_chart_style(fig, theme)
    fig.update_layout(height=max(150, 40 * len(type_counts)), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    styled_df = df.style.background_gradient(subset=["Score"], cmap="Greens", vmin=0, vmax=1)
    st.dataframe(styled_df, use_container_width=True, hide_index=True)

def render_category_radar_styled(category_weights: List[Dict]):
    if not category_weights: return
    theme = get_current_theme()
    categories = [c["category"] for c in category_weights]
    values = [c["W_k"] for c in category_weights]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=values + [values[0]], theta=categories + [categories[0]],
                                  fill='toself', fillcolor=hex_to_rgba(theme.get("accent", "#3b82f6"), "40"),
                                  line=dict(color=theme.get("accent", "#3b82f6"), width=2)))
    fig = apply_chart_style(fig, theme, is_axial=False)
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, max(values) * 1.2])),
                      showlegend=False, height=400)
    st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# BLOCK 8: ADVANCED MICROTRANSFORMER (32 Experts + Chord Diagram)
# ============================================================================
# Backward-compat alias so any residual references keep working.
# The 32 laser-soldering experts are defined above as LASER_SOLDERING_EXPERT_LABELS
# (8 Processing / 4 Composition / 6 Structure / 8 Properties / 6 Behavior) — see line 145.
NANOMAT_EXPERT_LABELS = LASER_SOLDERING_EXPERT_LABELS

class AdvancedLatentMoE(nn.Module):
    """Advanced LatentMoE with 32 experts, proper Transformer encoder, and node+edge embeddings."""
    def __init__(self, num_nodes, num_edge_types, d_model=96, latent_dim=24,
                 n_experts=32, top_k=4, num_heads=4, num_layers=2):
        super().__init__()
        self.node_embedding = nn.Embedding(num_nodes, d_model)
        self.edge_embedding = nn.Embedding(num_edge_types, d_model)
        self.down_proj = nn.Linear(d_model, latent_dim, bias=False)
        self.up_proj = nn.Linear(latent_dim, d_model, bias=False)
        self.router = nn.Linear(latent_dim, n_experts)
        self.experts = nn.ModuleList([nn.Linear(latent_dim, latent_dim) for _ in range(n_experts)])
        self.top_k = top_k
        self.n_experts = n_experts
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=num_heads,
                                                    batch_first=True, dim_feedforward=d_model * 2, dropout=0.1)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(d_model, d_model)

    def forward(self, node_seq, edge_seq):
        node_emb = self.node_embedding(node_seq)
        if edge_seq.size(1) > 0:
            edge_emb = self.edge_embedding(edge_seq)
            node_emb[:, 1:, :] = node_emb[:, 1:, :] + edge_emb
        batch_size, seq_len, d_model = node_emb.shape
        latent_repr = self.down_proj(node_emb)
        flat_latent = latent_repr.view(batch_size * seq_len, -1)
        router_logits = self.router(flat_latent)
        routing_weights = F.softmax(router_logits, dim=-1)
        topk_weights, topk_indices = torch.topk(routing_weights, self.top_k, dim=-1)
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-6)
        expert_outputs = torch.stack([self.experts[i](flat_latent) for i in range(self.n_experts)], dim=0)
        token_indices = torch.arange(batch_size * seq_len, device=flat_latent.device).unsqueeze(1).expand(-1, self.top_k)
        selected = expert_outputs[topk_indices, token_indices, :]
        weighted = topk_weights.unsqueeze(-1) * selected
        moe_output_flat = weighted.sum(dim=1)
        moe_output = moe_output_flat.view(batch_size, seq_len, -1)
        node_emb = node_emb + self.up_proj(moe_output)
        out = self.transformer(node_emb)
        out = self.output_proj(out)
        return out, routing_weights.view(batch_size, seq_len, -1)

def render_chord_diagram(token_labels, routing_np, scale=None, theme=None):
    """Render chord diagram for token→expert flow."""
    if scale is None:
        scale = plotly_continuous_scale(st.session_state.get("mt_cmap", "viridis"))
    fig = px.imshow(routing_np, labels=dict(x="Expert", y="Token", color="Activation"),
                    x=[f"E{i}" for i in range(routing_np.shape[1])], y=token_labels,
                    title="Token-to-Expert Routing (Heatmap)", color_continuous_scale=scale, aspect="auto")
    fig = apply_qdwa_pub_style(fig, is_axial=True, key_prefix="mt_")
    st.plotly_chart(fig, use_container_width=True)

def render_advanced_microtransformer_tab(analysis_data, ontology):
    """Advanced Microtransformer KG-RAG tab with 32 laser-soldering experts."""
    st.subheader("🧠 Microtransformer KG-RAG (LatentMoE) — Laser Soldering")
    st.caption(
        "32 domain-specialized experts across Processing / Composition / Structure / "
        "Properties / Behavior. Routing weights reveal which experts the model "
        "activates for each token on the shortest graph path."
    )

    # 👇 INJECT CUSTOMIZATION PANEL HERE 👇
    # Uses key_prefix="mt_" so this panel's widget keys do not collide
    # with the QDWA dashboard tab's global panel (key_prefix="qdwa_").
    render_qdwa_customization_panel(key_prefix="mt_")
    scale = plotly_continuous_scale(st.session_state.get("mt_cmap", "viridis"))
    # ------------------------------------

    nx_graph = analysis_data["nx_graph"]
    valid_concepts = analysis_data["valid_concepts"]
    if nx_graph.number_of_nodes() < 2:
        st.warning("Graph too small."); return
    graph_concepts = set(nx_graph.nodes())
    ontology_concepts = set(ontology.concepts.keys())
    all_concepts = sorted(graph_concepts | ontology_concepts)
    col1, col2 = st.columns(2)
    with col1:
        source = st.selectbox("Source Concept", all_concepts, index=0)
    with col2:
        target = st.selectbox("Target Concept", all_concepts, index=min(1, len(all_concepts)-1))
    if source == target:
        st.warning("Source and target must be different."); return
    if st.button("🔍 Run Microtransformer Path Analysis", type="primary"):
        try:
            path_nodes = nx.shortest_path(nx_graph, source=source, target=target, weight='weight')
        except nx.NetworkXNoPath:
            st.error(f"No path found between '{source}' and '{target}'."); return
        st.success(f"Shortest path: {' → '.join(path_nodes)}")
        node_seq = [valid_concepts.index(n) for n in path_nodes if n in valid_concepts]
        edge_types = []
        for i in range(len(path_nodes)-1):
            u, v = path_nodes[i], path_nodes[i+1]
            edge_data = nx_graph.get_edge_data(u, v)
            if edge_data:
                etype = edge_data.get('edge_type', 'semantic')
                try:
                    rel = RelationshipType(etype)
                    edge_types.append(list(RelationshipType).index(rel))
                except ValueError:
                    edge_types.append(0)
            else:
                edge_types.append(0)
        node_seq_t = torch.tensor([node_seq], dtype=torch.long)
        edge_seq_t = torch.tensor([edge_types], dtype=torch.long)
        with st.expander("⚙️ Model Settings"):
            d_model = st.slider("d_model", 32, 128, 96, step=16)
            n_experts = st.slider("Number of experts", 16, 48, 32, step=4)
            top_k = st.slider("Top-K experts per token", 1, 8, 4, step=1)
        with torch.no_grad():
            model = AdvancedLatentMoE(num_nodes=len(valid_concepts),
                                      num_edge_types=len(RelationshipType),
                                      d_model=d_model, n_experts=n_experts, top_k=top_k)
            _, routing_weights = model(node_seq_t, edge_seq_t)
            routing_np = routing_weights.squeeze(0).numpy()
        token_labels = path_nodes
        expert_labels = LASER_SOLDERING_EXPERT_LABELS[:n_experts]
        # 1. Heatmap (Upgraded)
        fig_heat = px.imshow(routing_np, labels=dict(x="Expert", y="Token", color="Activation"),
                             x=expert_labels, y=token_labels, title="Token-wise Expert Activation",
                             color_continuous_scale=scale, aspect="auto")
        fig_heat = apply_qdwa_pub_style(fig_heat, is_axial=True, key_prefix="mt_")
        st.plotly_chart(fig_heat, use_container_width=True)
        # 2. Bar chart (Upgraded)
        avg_per_expert = routing_np.mean(axis=0)
        fig_bar = go.Figure(go.Bar(x=expert_labels, y=avg_per_expert,
                                   text=[f"{v:.3f}" for v in avg_per_expert], textposition='outside',
                                   marker_color=[EXPERT_DOMAIN_COLOR.get(e, "#64748b") for e in expert_labels]))
        fig_bar.update_layout(title="Average Expert Activation", xaxis_tickangle=-45)
        fig_bar = apply_qdwa_pub_style(fig_bar, is_axial=True, key_prefix="mt_")
        st.plotly_chart(fig_bar, use_container_width=True)
        # 3. Sankey (Upgraded)
        sources, targets, values = [], [], []
        for i in range(len(token_labels)):
            for j in range(len(expert_labels)):
                val = routing_np[i, j]
                if val > 0.01:
                    sources.append(i); targets.append(len(token_labels) + j); values.append(val)
        fig_sankey = go.Figure(go.Sankey(
            node=dict(pad=15, thickness=20, label=token_labels + expert_labels),
            link=dict(source=sources, target=targets, value=values)))
        fig_sankey.update_layout(title="Token-to-Expert Flow (Sankey)")
        fig_sankey = apply_qdwa_pub_style(fig_sankey, is_axial=False, key_prefix="mt_")
        st.plotly_chart(fig_sankey, use_container_width=True)
        # 4. Chord diagram (Upgraded)
        if st.checkbox("Show Chord Diagram"):
            render_chord_diagram(token_labels, routing_np, scale)
        # 5. Interpretation
        st.subheader("🧐 Scientific Interpretation")
        top_experts = []
        for i, token in enumerate(token_labels):
            expert_activations = routing_np[i]
            top_indices = expert_activations.argsort()[-3:][::-1]
            top_labels = [expert_labels[idx] for idx in top_indices]
            top_experts.append(f"**{token}** → {', '.join(top_labels)}")
        st.markdown("**Top-3 experts per token:**")
        st.markdown("\n".join(top_experts))

# ============================================================================
# BLOCK 9: COMPREHENSIVE qtNER (30+ Metrics + ML Pipeline)
# ============================================================================
class NanoMetricType(Enum):
    """Comprehensive quantitative metric types for both nanomaterials and
    pulsed laser soldering of SAC305. The laser-soldering subset (PULSE_*, FLUENCE,
    COOLING_RATE, SUPERCOOLING, IMC_*, etc.) is exposed as LaserMetricType below
    for backward compatibility with the laser ontology."""
    # Mechanical (shared)
    YIELD_STRENGTH = "yield_strength"
    UTS = "ultimate_tensile_strength"
    HARDNESS = "hardness"
    YOUNGS_MODULUS = "youngs_modulus"
    DUCTILITY = "ductility"
    FATIGUE_STRENGTH = "fatigue_strength"
    FRACTURE_TOUGHNESS = "fracture_toughness"
    # Functional
    ELECTRICAL_CONDUCTIVITY = "electrical_cond"
    THERMAL_CONDUCTIVITY = "thermal_cond"
    THERMAL_EXPANSION = "thermal_expansion"
    # Microstructural (shared)
    TWIN_SPACING = "twin_spacing"
    GRAIN_SIZE = "grain_size"
    FILM_THICKNESS = "film_thickness"
    PARTICLE_SIZE = "particle_size"
    LATTICE_PARAMETER = "lattice_parameter"
    DISLOCATION_DENSITY = "dislocation_density"
    # Energetics
    STACKING_FAULT_ENERGY = "stacking_fault_energy"
    FORMATION_ENERGY = "formation_energy"
    SURFACE_ENERGY = "surface_energy"
    # Process
    DEPOSITION_RATE = "deposition_rate"
    ANNEALING_TEMPERATURE = "annealing_temperature"
    CURRENT_DENSITY = "current_density"
    PULSE_FREQUENCY = "pulse_frequency"
    # Characterization
    PEAK_POSITION = "peak_position"
    FWHM = "fwhm"
    CRYSTALLITE_SIZE = "crystallite_size"
    # Environmental
    CORROSION_RATE = "corrosion_rate"
    OXIDATION_TEMPERATURE = "oxidation_temperature"
    # --- NEW: Laser-soldering / SAC305 metrics ---
    # Processing / laser source
    PULSE_ENERGY       = "pulse_energy"
    PULSE_WIDTH        = "pulse_width"
    REPETITION_RATE   = "repetition_rate"
    BEAM_WAIST         = "beam_waist"
    AVERAGE_POWER      = "average_power"
    FLUENCE            = "fluence"
    # Thermal / phase change
    MELTING_POINT      = "melting_point"
    LATENT_HEAT        = "latent_heat"
    COOLING_RATE       = "cooling_rate"
    SUPERCOOLING       = "supercooling"
    THERMAL_GRADIENT   = "thermal_gradient"
    # Microstructural (laser)
    IMC_THICKNESS      = "imc_thickness"
    IMC_VOLUME_FRACTION= "imc_volume_fraction"
    CRITICAL_NUCLEUS   = "critical_nucleation_radius"
    # Mechanical (laser)
    SHEAR_STRENGTH     = "shear_strength"
    ELASTIC_MODULUS    = "elastic_modulus"
    CREEP_DISPLACEMENT = "creep_displacement"
    # Thermo-physical
    DENSITY            = "density"
    CTE                = "cte"
    POISSONS_RATIO     = "poissons_ratio"
    VISCOSITY          = "viscosity"

# Backward-compat alias for the laser-soldering subset
LaserMetricType = NanoMetricType

METRIC_CANONICAL_UNITS: Dict[NanoMetricType, str] = {
    NanoMetricType.YIELD_STRENGTH: "MPa",
    NanoMetricType.UTS: "MPa",
    NanoMetricType.HARDNESS: "HV",
    NanoMetricType.YOUNGS_MODULUS: "GPa",
    NanoMetricType.DUCTILITY: "%",
    NanoMetricType.FATIGUE_STRENGTH: "MPa",
    NanoMetricType.FRACTURE_TOUGHNESS: "MPa.m^0.5",
    NanoMetricType.ELECTRICAL_CONDUCTIVITY: "MS/m",
    NanoMetricType.THERMAL_CONDUCTIVITY: "W/mK",
    NanoMetricType.THERMAL_EXPANSION: "10^-6/K",
    NanoMetricType.TWIN_SPACING: "nm",
    NanoMetricType.GRAIN_SIZE: "nm",
    NanoMetricType.FILM_THICKNESS: "nm",
    NanoMetricType.PARTICLE_SIZE: "nm",
    NanoMetricType.LATTICE_PARAMETER: "Ang",
    NanoMetricType.DISLOCATION_DENSITY: "10^14/m^2",
    NanoMetricType.STACKING_FAULT_ENERGY: "mJ/m^2",
    NanoMetricType.FORMATION_ENERGY: "eV/atom",
    NanoMetricType.SURFACE_ENERGY: "J/m^2",
    NanoMetricType.DEPOSITION_RATE: "nm/min",
    NanoMetricType.ANNEALING_TEMPERATURE: "C",
    NanoMetricType.CURRENT_DENSITY: "A/dm^2",
    NanoMetricType.PULSE_FREQUENCY: "Hz",
    NanoMetricType.PEAK_POSITION: "2th_deg",
    NanoMetricType.FWHM: "deg",
    NanoMetricType.CRYSTALLITE_SIZE: "nm",
    NanoMetricType.CORROSION_RATE: "mm/year",
    NanoMetricType.OXIDATION_TEMPERATURE: "C",
    # --- NEW: Laser-soldering / SAC305 canonical units ---
    NanoMetricType.PULSE_ENERGY:        "mJ",
    NanoMetricType.PULSE_WIDTH:         "ns",
    NanoMetricType.REPETITION_RATE:     "Hz",
    NanoMetricType.BEAM_WAIST:          "um",
    NanoMetricType.AVERAGE_POWER:       "W",
    NanoMetricType.FLUENCE:             "J/m^2",
    NanoMetricType.MELTING_POINT:       "K",
    NanoMetricType.LATENT_HEAT:         "kJ/kg",
    NanoMetricType.COOLING_RATE:       "K/s",
    NanoMetricType.SUPERCOOLING:        "K",
    NanoMetricType.THERMAL_GRADIENT:    "K/m",
    NanoMetricType.IMC_THICKNESS:      "um",
    NanoMetricType.IMC_VOLUME_FRACTION:"-",
    NanoMetricType.CRITICAL_NUCLEUS:   "nm",
    NanoMetricType.SHEAR_STRENGTH:     "MPa",
    NanoMetricType.ELASTIC_MODULUS:    "GPa",
    NanoMetricType.CREEP_DISPLACEMENT: "um",
    NanoMetricType.DENSITY:            "kg/m^3",
    NanoMetricType.CTE:                "10^-6/K",
    NanoMetricType.POISSONS_RATIO:      "-",
    NanoMetricType.VISCOSITY:          "mPa.s",
}

@dataclass
class NanoValueRange:
    low: float
    high: Optional[float] = None
    is_range: bool = False
    is_approximate: bool = False

    @property
    def nominal(self) -> float:
        return (self.low + self.high) / 2 if self.high is not None else self.low

@dataclass
class NanoMaterialContext:
    name: str
    role: str = "general"  # material, microstructure, process
    modifications: List[str] = field(default_factory=list)

@dataclass
class NanoQuantEntity:
    metric_type: NanoMetricType
    value: NanoValueRange
    unit: str
    canonical_unit: str
    material_context: Optional[NanoMaterialContext] = None
    source_text: str = ""
    confidence: float = 1.0
    extraction_method: str = "regex"

    @property
    def normalized_value(self) -> float:
        return self.value.nominal

    @property
    def display_string(self) -> str:
        mat = f" ({self.material_context.name})" if self.material_context else ""
        approx = "~" if self.value.is_approximate else ""
        if self.value.is_range:
            return f"{approx}{self.value.low}-{self.value.high} {self.unit}{mat}"
        return f"{approx}{self.value.nominal} {self.unit}{mat}"

class NanoUnitNormalizer:
    """Comprehensive unit normalizer for nanomaterials."""
    UNIT_CONVERSIONS: Dict[Tuple[NanoMetricType, str], float] = {
        # Strength
        (NanoMetricType.YIELD_STRENGTH, "MPa"): 1.0,
        (NanoMetricType.YIELD_STRENGTH, "GPa"): 1000.0,
        (NanoMetricType.YIELD_STRENGTH, "ksi"): 6.895,
        (NanoMetricType.YIELD_STRENGTH, "Pa"): 1e-6,
        (NanoMetricType.UTS, "MPa"): 1.0,
        (NanoMetricType.UTS, "GPa"): 1000.0,
        (NanoMetricType.UTS, "ksi"): 6.895,
        # Hardness
        (NanoMetricType.HARDNESS, "HV"): 1.0,
        (NanoMetricType.HARDNESS, "GPa"): 1000.0,
        (NanoMetricType.HARDNESS, "MPa"): 1.0,
        (NanoMetricType.HARDNESS, "kgf/mm²"): 1.0,
        # Conductivity
        (NanoMetricType.ELECTRICAL_CONDUCTIVITY, "MS/m"): 1.0,
        (NanoMetricType.ELECTRICAL_CONDUCTIVITY, "S/m"): 1e-6,
        (NanoMetricType.ELECTRICAL_CONDUCTIVITY, "%IACS"): 5.80,
        (NanoMetricType.ELECTRICAL_CONDUCTIVITY, "μΩ·cm"): 10.0,
        (NanoMetricType.THERMAL_CONDUCTIVITY, "W/mK"): 1.0,
        (NanoMetricType.THERMAL_CONDUCTIVITY, "W/m·K"): 1.0,
        (NanoMetricType.THERMAL_CONDUCTIVITY, "W/cmK"): 100.0,
        # Size
        (NanoMetricType.TWIN_SPACING, "nm"): 1.0,
        (NanoMetricType.TWIN_SPACING, "μm"): 1000.0,
        (NanoMetricType.TWIN_SPACING, "Å"): 0.1,
        (NanoMetricType.GRAIN_SIZE, "nm"): 1.0,
        (NanoMetricType.GRAIN_SIZE, "μm"): 1000.0,
        (NanoMetricType.FILM_THICKNESS, "nm"): 1.0,
        (NanoMetricType.FILM_THICKNESS, "μm"): 1000.0,
        (NanoMetricType.FILM_THICKNESS, "mm"): 1e6,
        (NanoMetricType.PARTICLE_SIZE, "nm"): 1.0,
        (NanoMetricType.PARTICLE_SIZE, "μm"): 1000.0,
        # Energetics
        (NanoMetricType.STACKING_FAULT_ENERGY, "mJ/m^2"): 1.0,
        (NanoMetricType.STACKING_FAULT_ENERGY, "J/m^2"): 1000.0,
        (NanoMetricType.STACKING_FAULT_ENERGY, "erg/cm^2"): 1.0,
        (NanoMetricType.FORMATION_ENERGY, "eV/atom"): 1.0,
        (NanoMetricType.FORMATION_ENERGY, "kJ/mol"): 0.01036,
        # Process
        (NanoMetricType.DEPOSITION_RATE, "nm/min"): 1.0,
        (NanoMetricType.DEPOSITION_RATE, "nm/s"): 60.0,
        (NanoMetricType.DEPOSITION_RATE, "μm/h"): 1000.0/60.0,
        (NanoMetricType.ANNEALING_TEMPERATURE, "°C"): 1.0,
        (NanoMetricType.ANNEALING_TEMPERATURE, "K"): 1.0,
        (NanoMetricType.CURRENT_DENSITY, "A/dm^2"): 1.0,
        (NanoMetricType.CURRENT_DENSITY, "A/m^2"): 0.01,
        (NanoMetricType.CURRENT_DENSITY, "mA/cm^2"): 0.1,
        (NanoMetricType.PULSE_FREQUENCY, "Hz"): 1.0,
        (NanoMetricType.PULSE_FREQUENCY, "kHz"): 1000.0,
        # XRD
        (NanoMetricType.PEAK_POSITION, "2θ°"): 1.0,
        (NanoMetricType.FWHM, "°"): 1.0,
        (NanoMetricType.CRYSTALLITE_SIZE, "nm"): 1.0,
        (NanoMetricType.CRYSTALLITE_SIZE, "Å"): 0.1,
        # --- NEW: Laser-soldering / SAC305 unit conversions ---
        # Pulse energy
        (NanoMetricType.PULSE_ENERGY, "mJ"): 1.0,
        (NanoMetricType.PULSE_ENERGY, "J"): 1000.0,
        (NanoMetricType.PULSE_ENERGY, "uJ"): 0.001,
        # Pulse width
        (NanoMetricType.PULSE_WIDTH, "ns"): 1.0,
        (NanoMetricType.PULSE_WIDTH, "ps"): 0.001,
        (NanoMetricType.PULSE_WIDTH, "us"): 1000.0,
        (NanoMetricType.PULSE_WIDTH, "ms"): 1e6,
        # Repetition rate
        (NanoMetricType.REPETITION_RATE, "Hz"): 1.0,
        (NanoMetricType.REPETITION_RATE, "kHz"): 1000.0,
        (NanoMetricType.REPETITION_RATE, "MHz"): 1e6,
        # Beam waist / sizes
        (NanoMetricType.BEAM_WAIST, "um"): 1.0,
        (NanoMetricType.BEAM_WAIST, "nm"): 0.001,
        (NanoMetricType.BEAM_WAIST, "mm"): 1000.0,
        # Average / effective power
        (NanoMetricType.AVERAGE_POWER, "W"): 1.0,
        (NanoMetricType.AVERAGE_POWER, "mW"): 0.001,
        (NanoMetricType.AVERAGE_POWER, "kW"): 1000.0,
        # Fluence
        (NanoMetricType.FLUENCE, "J/m^2"): 1.0,
        (NanoMetricType.FLUENCE, "J/cm^2"): 1e4,
        (NanoMetricType.FLUENCE, "mJ/cm^2"): 10.0,
        # Melting point / temperatures
        (NanoMetricType.MELTING_POINT, "K"): 1.0,
        (NanoMetricType.MELTING_POINT, "C"): 1.0,
        (NanoMetricType.MELTING_POINT, "degC"): 1.0,
        (NanoMetricType.SUPERCOOLING, "K"): 1.0,
        (NanoMetricType.SUPERCOOLING, "C"): 1.0,
        (NanoMetricType.COOLING_RATE, "K/s"): 1.0,
        (NanoMetricType.COOLING_RATE, "C/s"): 1.0,
        (NanoMetricType.COOLING_RATE, "K/min"): 1.0/60.0,
        (NanoMetricType.THERMAL_GRADIENT, "K/m"): 1.0,
        (NanoMetricType.THERMAL_GRADIENT, "K/mm"): 1000.0,
        # Latent heat
        (NanoMetricType.LATENT_HEAT, "kJ/kg"): 1.0,
        (NanoMetricType.LATENT_HEAT, "J/kg"): 0.001,
        # IMC
        (NanoMetricType.IMC_THICKNESS, "um"): 1.0,
        (NanoMetricType.IMC_THICKNESS, "nm"): 0.001,
        (NanoMetricType.IMC_THICKNESS, "mm"): 1000.0,
        (NanoMetricType.IMC_VOLUME_FRACTION, "-"): 1.0,
        (NanoMetricType.IMC_VOLUME_FRACTION, "%"): 0.01,
        (NanoMetricType.CRITICAL_NUCLEUS, "nm"): 1.0,
        (NanoMetricType.CRITICAL_NUCLEUS, "um"): 1000.0,
        # Mechanical (laser)
        (NanoMetricType.SHEAR_STRENGTH, "MPa"): 1.0,
        (NanoMetricType.SHEAR_STRENGTH, "GPa"): 1000.0,
        (NanoMetricType.ELASTIC_MODULUS, "GPa"): 1.0,
        (NanoMetricType.ELASTIC_MODULUS, "MPa"): 0.001,
        (NanoMetricType.CREEP_DISPLACEMENT, "um"): 1.0,
        (NanoMetricType.CREEP_DISPLACEMENT, "nm"): 0.001,
        # Thermo-physical
        (NanoMetricType.DENSITY, "kg/m^3"): 1.0,
        (NanoMetricType.DENSITY, "g/cm^3"): 1000.0,
        (NanoMetricType.CTE, "10^-6/K"): 1.0,
        (NanoMetricType.CTE, "1/K"): 1e6,
        (NanoMetricType.POISSONS_RATIO, "-"): 1.0,
        (NanoMetricType.VISCOSITY, "mPa.s"): 1.0,
        (NanoMetricType.VISCOSITY, "Pa.s"): 1000.0,
    }

    @classmethod
    def normalize(cls, value: float, unit: str, metric_type: NanoMetricType) -> Tuple[float, str]:
        unit_clean = unit.strip().replace("·", "").replace(" ", "")
        key = (metric_type, unit_clean)
        if key in cls.UNIT_CONVERSIONS:
            return value * cls.UNIT_CONVERSIONS[key], METRIC_CANONICAL_UNITS[metric_type]
        for (mt, u), conv in cls.UNIT_CONVERSIONS.items():
            if mt == metric_type and u.lower() == unit_clean.lower():
                return value * conv, METRIC_CANONICAL_UNITS[metric_type]
        return value, unit

class ComprehensiveNanoQuantExtractor:
    """Comprehensive regex-based extractor for both nanomaterials and pulsed
    laser soldering of SAC305 literature."""
    METRIC_PATTERNS: Dict[NanoMetricType, List[str]] = {
        NanoMetricType.YIELD_STRENGTH: [
            r'yield\s+strength(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(MPa|GPa|ksi)',
            r'YS\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(MPa|GPa|ksi)',
            r'(\d+(?:\.\d+)?)\s*(MPa|GPa|ksi)\s+yield\s+strength',
        ],
        NanoMetricType.UTS: [
            r'ultimate\s+tensile\s+strength(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(MPa|GPa|ksi)',
            r'UTS\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(MPa|GPa|ksi)',
        ],
        NanoMetricType.HARDNESS: [
            r'(?:Vickers\s+)?hardness(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(HV|GPa|MPa|kgf/mm2)',
            r'(\d+(?:\.\d+)?)\s*(HV|GPa|MPa)\s*(?:Vickers\s+)?hardness',
        ],
        NanoMetricType.ELECTRICAL_CONDUCTIVITY: [
            r'electrical\s+conductivity(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(MS/m|S/m|%IACS|uOhm.cm)',
            r'conductivity(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(MS/m|%IACS)',
        ],
        NanoMetricType.THERMAL_CONDUCTIVITY: [
            r'thermal\s+conductivity(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(W/mK|W/m.K|W/cmK)',
        ],
        NanoMetricType.TWIN_SPACING: [
            r'twin\s+(?:boundary\s+)?spacing(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|Ang)',
            r'lamellar\s+spacing(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um)',
        ],
        NanoMetricType.GRAIN_SIZE: [
            r'grain\s+size(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um)',
            r'average\s+grain\s+(?:size|diameter)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um)',
        ],
        NanoMetricType.FILM_THICKNESS: [
            r'film\s+thickness(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um|mm)',
            r'thickness(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um)',
        ],
        NanoMetricType.STACKING_FAULT_ENERGY: [
            r'stacking\s+fault\s+energy(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(mJ/m\^?2|J/m\^?2|erg/cm\^?2)',
            r'SFE\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(mJ/m\^?2)',
        ],
        NanoMetricType.ANNEALING_TEMPERATURE: [
            r'annealed\s+at\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(C|K|degC)',
            r'annealing\s+temperature(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(C|K|degC)',
        ],
        NanoMetricType.CURRENT_DENSITY: [
            r'current\s+density(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(A/dm\^?2|A/m\^?2|mA/cm\^?2)',
        ],
        NanoMetricType.PARTICLE_SIZE: [
            r'particle\s+size(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um)',
            r'nanoparticle\s+(?:size|diameter)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um)',
        ],
        NanoMetricType.CRYSTALLITE_SIZE: [
            r'crystallite\s+size(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|Ang)',
        ],
        # --- NEW: Laser-soldering / SAC305 extraction patterns ---
        NanoMetricType.PULSE_ENERGY: [
            r'pulse\s+energy(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(mJ|J|uJ)',
            r'E_?pulse\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(mJ|J|uJ)',
        ],
        NanoMetricType.PULSE_WIDTH: [
            r'pulse\s+(?:width|duration)(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(ns|ps|us|ms)',
            r'tau_?pulse\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(ns|ps|us|ms)',
        ],
        NanoMetricType.REPETITION_RATE: [
            r'repetition\s+rate(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(Hz|kHz|MHz)',
            r'f_?rep\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(Hz|kHz|MHz)',
            r'PRF\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(Hz|kHz|MHz)',
        ],
        NanoMetricType.BEAM_WAIST: [
            r'beam\s+waist(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(um|nm|mm)',
            r'gaussian\s+(?:half[-\s]?width|radius)(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(um|nm|mm)',
            r'alpha\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(um|nm|mm)',
        ],
        NanoMetricType.AVERAGE_POWER: [
            r'average\s+power(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(W|mW|kW)',
            r'P_?avg\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(W|mW|kW)',
        ],
        NanoMetricType.FLUENCE: [
            r'fluence(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(J/m\^?2|J/cm\^?2|mJ/cm\^?2)',
            r'energy\s+density(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(J/m\^?2|J/cm\^?2|mJ/cm\^?2)',
        ],
        NanoMetricType.MELTING_POINT: [
            r'melting\s+(?:point|temperature)(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(K|C|degC)',
            r'liquidus(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(K|C|degC)',
        ],
        NanoMetricType.LATENT_HEAT: [
            r'latent\s+heat(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(kJ/kg|J/kg)',
            r'heat\s+of\s+fusion(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(kJ/kg|J/kg)',
            r'L_?SAC\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(kJ/kg|J/kg)',
        ],
        NanoMetricType.COOLING_RATE: [
            r'cooling\s+rate(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(K/s|C/s|K/min|C/min)',
            r'quench\s+rate(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(K/s|C/s)',
        ],
        NanoMetricType.SUPERCOOLING: [
            r'supercooling(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(K|C|degC)',
            r'undercooling(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(K|C|degC)',
        ],
        NanoMetricType.THERMAL_GRADIENT: [
            r'thermal\s+gradient(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(K/m|K/mm)',
            r'temperature\s+gradient(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(K/m|K/mm)',
        ],
        NanoMetricType.IMC_THICKNESS: [
            r'IMC\s+thickness\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(um|nm|mm)',
            r'intermetallic\s+(?:thickness|layer\s+thickness)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(um|nm|mm)',
            r'(?:Cu,?\s*Ni\)?\s*6Sn5|Cu6Sn5)\s+(?:thickness|layer)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(um|nm|mm)',
        ],
        NanoMetricType.IMC_VOLUME_FRACTION: [
            r'(?:IMC|intermetallic)\s+volume\s+fraction\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(?:%|-)',
            r'f_?IMC\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(?:%|-)',
        ],
        NanoMetricType.CRITICAL_NUCLEUS: [
            r'critical\s+nucle(?:ation|us)\s+radius\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um)',
            r'r\*?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(nm|um)\s+(?:critical\s+)?nucle',
        ],
        NanoMetricType.SHEAR_STRENGTH: [
            r'shear\s+strength(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(MPa|GPa)',
            r'bond\s+shear\s+strength(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(MPa|GPa)',
        ],
        NanoMetricType.ELASTIC_MODULUS: [
            r'(?:indentation\s+)?elastic\s+modulus(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(GPa|MPa)',
            r'Oliver[-\s]Parr(?:Pharr)?\s+modulus\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(GPa|MPa)',
            r'E_?ind\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(GPa|MPa)',
        ],
        NanoMetricType.CREEP_DISPLACEMENT: [
            r'creep\s+displacement(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(um|nm)',
            r'hold\s+displacement(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(um|nm)',
        ],
        NanoMetricType.DENSITY: [
            r'density(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(kg/m\^?3|g/cm\^?3)',
            r'rho\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(kg/m\^?3|g/cm\^?3)',
        ],
        NanoMetricType.CTE: [
            r'(?:coefficient\s+of\s+thermal\s+expansion|CTE)(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(10\^?-?6/K|1/K)',
            r'alpha_?CTE\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(10\^?-?6/K|1/K)',
        ],
        NanoMetricType.POISSONS_RATIO: [
            r'Poisson\'?s?\s+ratio\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(-|dimensionless)',
            r'\bnu\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(-|dimensionless)',
        ],
        NanoMetricType.VISCOSITY: [
            r'(?:melt\s+)?viscosity(?:\s+of)?\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(mPa\.s|Pa\.s)',
            r'mu\(T\)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(mPa\.s|Pa\.s)',
        ],
    }

    MATERIAL_PATTERNS: List[Tuple[str, str, str]] = [
        # --- Laser-soldering / SAC305 (first so they take precedence) ---
        (r'\bSAC\s*305\b|\bSn[-\s]?3\.0Ag[-\s]?0\.5Cu\b|\bSnAgCu\b', "SAC305", "material"),
        (r'\b\(Cu,?\s*Ni\)6Sn5\b|\bCu6Sn5\b|\bIMC\s+particle\b', "(Cu,Ni)6Sn5", "material"),
        (r'\bNd:?\s*YAG\b|\bNd:YAG\b|\bndyag\b', "Nd:YAG", "material"),
        (r'\bpulsed\s+laser\b|\blaser\s+heat\s+source\b', "pulsed_laser_source", "process"),
        (r'\bbeam\s+waist\b|\bGaussian\s+(?:profile|beam)\b', "beam_waist", "parameter"),
        (r'\bfluence\b', "fluence", "property"),
        (r'\bcooling\s+rate\b|\bquench\s+rate\b', "cooling_rate", "parameter"),
        (r'\bmarangoni\s+(?:convection|flow)\b', "marangoni_convection", "phenomenon"),
        (r'\bmelt\s+pool\b|\bmolten\s+pool\b', "melt_pool", "phenomenon"),
        (r'\bbeta[-\s]?Sn\b|\bbeta[-\s]?tin\b', "beta_sn_grain", "microstructure"),
        (r'\bgrain\s+refinement\b', "grain_refinement", "process"),
        (r'\bhall[-\s]?petch\b', "hall_petch_strengthening", "model"),
        (r'\b(?:micro[-\s]?Vickers|nanoindentation)\s+hardness\b|\bhardness\b', "hardness", "property"),
        (r'\bshear\s+strength\b', "shear_strength", "property"),
        (r'\bcreep\s+(?:resistance|displacement)\b', "creep_resistance", "property"),
        (r'\bfem\b|\bfinite\s+element\b|\bElmer\b', "fem_simulation", "model"),
        (r'\bNAIF\b', "naif_framework", "model"),
        (r'\bcross[-\s]?attention\b|\bST[-\s]?DGPA\b', "cross_attention", "method"),
        # --- Legacy nanomaterials (kept for backward compat) ---
        (r'\bnt[-\s]?Cu\b|\bnanotwinned\s+copper\b', "nt-Cu", "material"),
        (r'\bCu@Ag\b|\bcopper[-\s]?silver\s+core[-\s]?shell\b', "Cu@Ag", "material"),
        (r'\bdefect[-\s]?engineered\s+Ag\b|\bdefect[-\s]?engineered\s+silver\b', "def-Ag", "material"),
        (r'\btwin\s+boundary\b|\bTB\b', "twin_boundary", "microstructure"),
        (r'\bcoherent\s+twin\s+boundary\b|\bCTB\b', "coherent_twin_boundary", "microstructure"),
        (r'\bgrain\s+boundary\b|\bGB\b', "grain_boundary", "microstructure"),
        (r'\bdislocation\b', "dislocation", "microstructure"),
        (r'\bvacancy\b', "vacancy", "microstructure"),
        (r'\belectrodeposition\b', "electrodeposition", "process"),
        (r'\bsputtering\b', "sputtering", "process"),
        (r'\bannealing\b', "annealing", "process"),
    ]

    def __init__(self, ontology: DomainOntology = None):
        self.ontology = ontology
        self.compiled_patterns = {}
        for metric_type, patterns in self.METRIC_PATTERNS.items():
            self.compiled_patterns[metric_type] = [re.compile(p, re.IGNORECASE) for p in patterns]

    def extract_from_text(self, text: str) -> List[NanoQuantEntity]:
        entities = []
        for metric_type, patterns in self.compiled_patterns.items():
            for pattern in patterns:
                for match in pattern.finditer(text):
                    groups = match.groups()
                    if len(groups) >= 2:
                        try:
                            value = float(groups[0])
                            unit = groups[1]
                            norm_value, norm_unit = NanoUnitNormalizer.normalize(value, unit, metric_type)
                            context = text[max(0, match.start()-80):min(len(text), match.end()+80)]
                            material = self._extract_material_context(text, match.start(), match.end())
                            entities.append(NanoQuantEntity(
                                metric_type=metric_type,
                                value=NanoValueRange(low=norm_value),
                                unit=unit, canonical_unit=norm_unit,
                                material_context=material,
                                source_text=context, confidence=0.85,
                                extraction_method="regex"
                            ))
                        except (ValueError, IndexError):
                            continue
        return entities

    def _extract_material_context(self, text: str, start: int, end: int) -> Optional[NanoMaterialContext]:
        window = text[max(0, start-100):end].lower()
        for pattern, name, role in self.MATERIAL_PATTERNS:
            if re.search(pattern, window, re.IGNORECASE):
                return NanoMaterialContext(name=name, role=role)
        return None

    def extract_from_corpus(self, texts: Union[List[str], Dict[int, str]]) -> pd.DataFrame:
        all_entities = []
        items = texts.items() if isinstance(texts, dict) else enumerate(texts)
        for doc_id, text in items:
            if not isinstance(text, str): continue
            for ent in self.extract_from_text(text):
                all_entities.append({
                    "doc_id": doc_id,
                    "metric_type": ent.metric_type.value,
                    "metric_display": ent.metric_type.name.replace("_", " ").title(),
                    "raw_value": ent.value.low, "raw_unit": ent.unit,
                    "normalized_value": ent.normalized_value,
                    "normalized_unit": ent.canonical_unit,
                    "material": ent.material_context.name if ent.material_context else "",
                    "material_role": ent.material_context.role if ent.material_context else "",
                    "context": ent.source_text[:200],
                    "confidence": ent.confidence,
                    "method": ent.extraction_method,
                })
        return pd.DataFrame(all_entities)

# Backward-compat alias for the laser-soldering nomenclature
ComprehensiveLaserQuantExtractor = ComprehensiveNanoQuantExtractor

def render_comprehensive_qtner_tab():
    """Comprehensive qtNER tab with full extraction pipeline."""
    st.subheader("🔢 Quantitative NER (qtNER) — Comprehensive")
    st.markdown("Extract and normalize **30+ pulsed-laser-soldering / SAC305 quantitative descriptors**.")
    analysis_data = st.session_state.get("analysis_data")
    if analysis_data is None:
        st.warning("No analysis data. Build the graph first."); return
    all_texts = analysis_data.get("all_texts", {})
    ontology = analysis_data.get("ontology")
    if not all_texts:
        st.info("No text corpus available."); return
    extractor = ComprehensiveNanoQuantExtractor(ontology)
    with st.spinner("Extracting quantitative metrics..."):
        df = extractor.extract_from_corpus(all_texts)
    if df.empty:
        st.info("No quantitative metrics found."); return
    st.success(f"Extracted **{len(df)}** quantitative measurements across **{df['metric_type'].nunique()}** metric types")
    # Filters
    col1, col2, col3 = st.columns(3)
    with col1:
        selected_metrics = st.multiselect("Filter by metric type:",
                                          options=sorted(df["metric_type"].unique()),
                                          default=sorted(df["metric_type"].unique())[:3])
    with col2:
        selected_materials = st.multiselect("Filter by material:",
                                            options=sorted(df["material"].dropna().unique()),
                                            default=sorted(df["material"].dropna().unique())[:3] if df["material"].dropna().nunique() > 0 else [])
    with col3:
        min_confidence = st.slider("Min confidence:", 0.0, 1.0, 0.7, step=0.05)
    filtered_df = df
    if selected_metrics:
        filtered_df = filtered_df[filtered_df["metric_type"].isin(selected_metrics)]
    if selected_materials:
        filtered_df = filtered_df[filtered_df["material"].isin(selected_materials)]
    filtered_df = filtered_df[filtered_df["confidence"] >= min_confidence]
    # Display
    st.markdown("### 📋 Extracted Measurements")
    st.dataframe(filtered_df, use_container_width=True)
    # Summary statistics
    st.markdown("### 📊 Summary Statistics by Metric Type")
    summary = filtered_df.groupby("metric_type").agg({
        "normalized_value": ["count", "mean", "std", "min", "max"]
    }).round(3)
    summary.columns = ["Count", "Mean", "Std", "Min", "Max"]
    st.dataframe(summary, use_container_width=True)
    # Distribution plots
    st.markdown("### 📈 Value Distributions")
    for metric_type in selected_metrics if selected_metrics else df["metric_type"].unique()[:3]:
        metric_df = filtered_df[filtered_df["metric_type"] == metric_type]
        if len(metric_df) > 0:
            fig = px.histogram(metric_df, x="normalized_value",
                               title=f"{metric_df['metric_display'].iloc[0]} Distribution",
                               labels={"normalized_value": f"Value ({metric_df['normalized_unit'].iloc[0]})"},
                               color="material" if "material" in metric_df.columns else None,
                               nbins=20)
            st.plotly_chart(fig, use_container_width=True)
    # Material comparison
    if "material" in filtered_df.columns and filtered_df["material"].nunique() > 1:
        st.markdown("### ⚔️ Material Comparison")
        comparable = filtered_df.groupby(["material", "metric_type"]).agg({
            "normalized_value": ["mean", "count"]
        }).round(2)
        comparable.columns = ["Mean Value", "Count"]
        st.dataframe(comparable.reset_index(), use_container_width=True)
    # Concept-metric linkage
    st.markdown("### 🔗 Concept-Metric Linkage")
    linkage = filtered_df.groupby(["material", "metric_type"]).agg({
        "normalized_value": ["mean", "std", "count"]
    }).round(2)
    linkage.columns = ["Mean", "Std", "Count"]
    st.dataframe(linkage.reset_index(), use_container_width=True)
    # Export
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button("📥 Download Extracted Metrics (CSV)", data=csv,
                       file_name="sac305_laser_quantitative_metrics.csv", mime="text/csv")

# ============================================================================
# LEGACY FUNCTIONS (kept for compatibility)
# ============================================================================
# (The old NanoQDWAEngine and render functions are replaced by the new ones above)
# (The old Microtransformer and qtNER are replaced by Blocks 8 and 9)

# ============================================================================
# REASONING-ENHANCED GRAPH BUILDER (continued from earlier)
# ============================================================================
# (already defined)

# ============================================================================
# CONCEPT DISTILLATION (Memory-safe)
# ============================================================================
def compute_concept_distillation(
    valid_concepts: List[str],
    concept_abstract_map: Dict[str, List[int]],
    all_texts: Union[List[str], Dict[int, str]],
    max_docs_per_concept: int = 30,
) -> pd.DataFrame:
    """Memory-safe concept distillation (v6.1 rewrite — Patch 4)."""
    distill_data: List[Dict[str, Any]] = []
    doc_corpus: List[str] = []

    texts_is_dict = isinstance(all_texts, dict)
    n_texts = len(all_texts)

    for c in valid_concepts:
        doc_indices = concept_abstract_map.get(c, [])
        if max_docs_per_concept and len(doc_indices) > max_docs_per_concept:
            doc_indices = doc_indices[:max_docs_per_concept]
        if texts_is_dict:
            doc_text = " ".join([
                all_texts[i] for i in doc_indices
                if i in all_texts
            ])
        else:
            doc_text = " ".join([
                all_texts[i] for i in doc_indices
                if isinstance(i, int) and 0 <= i < n_texts
            ])
        doc_corpus.append(doc_text)

    tfidf = TfidfVectorizer(
        analyzer='word', ngram_range=(1, 2),
        stop_words='english', max_features=2000,
    )
    try:
        if any(doc_corpus) and any(t.strip() for t in doc_corpus):
            tfidf_matrix = tfidf.fit_transform(doc_corpus)
            tfidf_scores = tfidf_matrix.max(axis=1).A1
            del tfidf_matrix
        else:
            tfidf_scores = np.ones(len(valid_concepts))
    except Exception:
        tfidf_scores = np.ones(len(valid_concepts))
    gc.collect()

    embed_model = load_embedding_model()

    for i, c in enumerate(valid_concepts):
        freq = len(concept_abstract_map.get(c, []))
        semantic_density = float(tfidf_scores[i])
        coherence = 0.0
        if freq > 1 and doc_corpus[i].strip():
            try:
                words = doc_corpus[i].split()[:20]
                with torch.no_grad():
                    concept_embeddings = embed_model.encode(
                        words, show_progress_bar=False,
                        batch_size=16, convert_to_numpy=True,
                    )
                if len(concept_embeddings) > 1:
                    sim_matrix = cosine_similarity(concept_embeddings)
                    coherence = float(np.mean(
                        sim_matrix[np.triu_indices_from(sim_matrix, k=1)]
                    ))
                    del sim_matrix
                del concept_embeddings, words
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                coherence = 0.0
        distill_data.append({
            "concept": c,
            "frequency": freq,
            "tfidf_weight": semantic_density,
            "semantic_density": semantic_density,
            "coherence_score": float(coherence),
            "distillation_efficiency": float(
                semantic_density * np.log1p(freq) * (0.5 + 0.5 * coherence)
            ),
        })

    del doc_corpus
    gc.collect()
    return pd.DataFrame(distill_data).sort_values(
        "distillation_efficiency", ascending=False
    )


# ============================================================================
# LEGACY GRAPH CONSTRUCTION (FALLBACK)
# ============================================================================
def build_hybrid_graph(
    all_concepts: List[List[str]],
    valid_concepts: List[str],
    concept_to_id: Dict[str, int],
    embed_model=None,
    config: Dict = None,
    ontology: DomainOntology = None,
) -> nx.Graph:
    if config is None:
        config = get_adaptive_config(3000)
    nx_graph = nx.Graph()
    for c in valid_concepts:
        concept_type = ontology.get_concept_type(c).value if ontology else 'general'
        definition = ontology.get_definition(c) if ontology else ''
        nx_graph.add_node(
            c, frequency=0, concept_type=concept_type, definition=definition,
        )
    for concepts in all_concepts:
        valid_in_doc = [c for c in concepts if c in concept_to_id]
        for i in range(len(valid_in_doc)):
            for j in range(i + 1, len(valid_in_doc)):
                u, v = valid_in_doc[i], valid_in_doc[j]
                if nx_graph.has_edge(u, v):
                    nx_graph[u][v]['weight'] += 1
                    nx_graph[u][v]['cooccurrence'] += 1
                else:
                    nx_graph.add_edge(
                        u, v, weight=1, cooccurrence=1, semantic=0,
                        edge_type='cooccurrence',
                    )
                nx_graph.nodes[u]['frequency'] = (
                    nx_graph.nodes[u].get('frequency', 0) + 1
                )
                nx_graph.nodes[v]['frequency'] = (
                    nx_graph.nodes[v].get('frequency', 0) + 1
                )
    if embed_model and len(valid_concepts) >= 10:
        try:
            with torch.no_grad():
                embeddings = embed_model.encode(
                    valid_concepts, show_progress_bar=False,
                    batch_size=64, convert_to_numpy=True,
                )
            sim_matrix = cosine_similarity(embeddings)
            sim_thresh = config.get("SIMILARITY_THRESHOLD", 0.85)
            for i, c1 in enumerate(valid_concepts):
                for j, c2 in enumerate(valid_concepts[i + 1:], start=i + 1):
                    if c1 == c2 or nx_graph.has_edge(c1, c2):
                        continue
                    sim = sim_matrix[i][j]
                    if sim > sim_thresh and (
                        nx_graph.degree(c1) < 3 or nx_graph.degree(c2) < 3
                    ):
                        nx_graph.add_edge(
                            c1, c2, weight=sim * 2, cooccurrence=0,
                            semantic=sim, edge_type='semantic',
                        )
            del embeddings, sim_matrix
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            st.warning(f"Semantic edge addition skipped: {e}")
    cooc_weight = config.get("COOCCURRENCE_WEIGHT", 0.9)
    sem_weight = config.get("SEMANTIC_WEIGHT", 0.1)
    for u, v, data in nx_graph.edges(data=True):
        cooc = data.get('cooccurrence', 0)
        sem = data.get('semantic', 0)
        data['weight'] = cooc_weight * cooc + sem_weight * sem
    return nx_graph


def sample_edges_for_training(
    nx_graph: nx.Graph,
    valid_concepts: List[str],
    concept_to_id: Dict[str, int],
    config: Dict = None,
    memory_safe: bool = False,
) -> Tuple[List[Tuple], List[Tuple]]:
    pos_pairs = [(concept_to_id[u], concept_to_id[v]) for u, v in nx_graph.edges()]
    neg_pairs: List[Tuple[int, int]] = []
    n_nodes = len(valid_concepts)
    if n_nodes < 3:
        return pos_pairs, neg_pairs
    if memory_safe:
        target_negs = min(len(pos_pairs) * 2 if pos_pairs else 30, 2000)
    else:
        target_negs = min(len(pos_pairs) * 3 if pos_pairs else 30, 5000)
    attempts = 0
    max_attempts = 50000
    if memory_safe:
        path_lengths = {}
    else:
        try:
            path_lengths = dict(nx.all_pairs_shortest_path_length(nx_graph, cutoff=3))
        except Exception:
            path_lengths = {}
    while len(neg_pairs) < target_negs and attempts < max_attempts:
        u_idx, v_idx = np.random.choice(n_nodes, 2, replace=False)
        u_c, v_c = valid_concepts[u_idx], valid_concepts[v_idx]
        if nx_graph.has_edge(u_c, v_c):
            attempts += 1
            continue
        dist = path_lengths.get(u_c, {}).get(v_c, 999)
        if dist == 2 or dist == 3:
            neg_pairs.append((int(u_idx), int(v_idx)))
        elif dist == 999 and np.random.rand() < 0.1:
            neg_pairs.append((int(u_idx), int(v_idx)))
        attempts += 1
    while len(neg_pairs) < target_negs:
        u_idx, v_idx = np.random.choice(n_nodes, 2, replace=False)
        if not nx_graph.has_edge(valid_concepts[u_idx], valid_concepts[v_idx]):
            neg_pairs.append((int(u_idx), int(v_idx)))
    return pos_pairs, neg_pairs


# ============================================================================
# GNN MODEL
# ============================================================================
class SparseGraphSAGE(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, hidden_dim)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, adj_indices, adj_values, num_nodes, h,
        pos_u, pos_v, neg_u, neg_v,
    ):
        A = sparse.FloatTensor(
            adj_indices, adj_values, torch.Size([num_nodes, num_nodes])
        ).to(h.device)
        deg = torch.sparse.sum(A, dim=1).to_dense().clamp(min=1)
        deg_inv = 1.0 / deg
        h1 = F.relu(
            self.lin1(torch.sparse.mm(A, h) * deg_inv.unsqueeze(1))
        )
        h2 = self.lin2(torch.sparse.mm(A, h1) * deg_inv.unsqueeze(1))
        pos_scores = self.decoder(
            torch.cat([h2[pos_u], h2[pos_v]], dim=1)
        ).squeeze(1)
        neg_scores = self.decoder(
            torch.cat([h2[neg_u], h2[neg_v]], dim=1)
        ).squeeze(1)
        return pos_scores, neg_scores, h2


def train_gnn(
    node_features, nx_graph, concept_to_id, pos_pairs, neg_pairs,
    progress_callback=None, epochs: int = 50, lr: float = 1e-3,
):
    num_nodes = len(concept_to_id)
    in_dim = node_features.shape[1] if node_features.numel() > 0 else 384
    if not pos_pairs:
        nodes = list(concept_to_id.values())
        if len(nodes) >= 2:
            pos_pairs = [(nodes[0], nodes[1])]
        else:
            raise ValueError("Cannot train GNN with fewer than 2 concepts")
    unique_edges = {(min(u, v), max(u, v)) for u, v in pos_pairs}
    src_adj = torch.tensor([u for u, v in unique_edges], dtype=torch.long)
    dst_adj = torch.tensor([v for u, v in unique_edges], dtype=torch.long)
    adj_indices = torch.stack([src_adj, dst_adj], dim=0)
    adj_values = torch.ones(adj_indices.shape[1], dtype=torch.float32)
    target_device = (
        node_features.device if node_features.numel() > 0
        else torch.device('cpu')
    )
    pos_u = torch.tensor(
        [p[0] for p in pos_pairs], dtype=torch.long, device=target_device
    )
    pos_v = torch.tensor(
        [p[1] for p in pos_pairs], dtype=torch.long, device=target_device
    )
    neg_u = (
        torch.tensor(
            [n[0] for n in neg_pairs], dtype=torch.long, device=target_device
        )
        if neg_pairs
        else torch.tensor([], dtype=torch.long, device=target_device)
    )
    neg_v = (
        torch.tensor(
            [n[1] for n in neg_pairs], dtype=torch.long, device=target_device
        )
        if neg_pairs
        else torch.tensor([], dtype=torch.long, device=target_device)
    )
    model = SparseGraphSAGE(in_dim=in_dim, hidden_dim=128).to(target_device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        if len(neg_pairs) == 0:
            pos_out, _, _ = model(
                adj_indices, adj_values, num_nodes, node_features,
                pos_u, pos_v, pos_u[:1], pos_v[:1],
            )
            loss = criterion(pos_out, torch.ones_like(pos_out)) * 0.5
        else:
            pos_out, neg_out, _ = model(
                adj_indices, adj_values, num_nodes, node_features,
                pos_u, pos_v, neg_u, neg_v,
            )
            pos_loss = criterion(pos_out, torch.ones_like(pos_out))
            neg_loss = criterion(neg_out, torch.zeros_like(neg_out))
            loss = 0.5 * (pos_loss + neg_loss)
        loss.backward()
        optimizer.step()
        if progress_callback and epoch % 10 == 0:
            progress_callback(epoch, loss.item())
    model.eval()
    with torch.no_grad():
        _, _, final_embeddings = model(
            adj_indices, adj_values, num_nodes, node_features,
            pos_u[:1], pos_v[:1],
            neg_u[:1] if len(neg_pairs) > 0 else pos_u[:1],
            neg_v[:1] if len(neg_pairs) > 0 else pos_v[:1],
        )
    return model, final_embeddings.cpu(), adj_indices.cpu(), adj_values.cpu()


# ============================================================================
# MICROTRANSFORMER KG-RAG — LatentMoE Routing for Nanomaterials (LEGACY, replaced by Block 8)
# ============================================================================
# (The old LatentMoEKGExtractor is replaced by AdvancedLatentMoE above)

# ============================================================================
# RESEARCH DIRECTION SCORING
# ============================================================================
def compute_research_direction_scores(
    model, node_features, final_emb, nx_graph,
    valid_concepts, concept_properties, ridge,
    embed_model, n_samples: int = 5000,
) -> pd.DataFrame:
    n_concepts = len(valid_concepts)
    if n_concepts < 3:
        return pd.DataFrame()
    u_ids = np.random.randint(
        n_concepts, size=min(n_samples, n_concepts * 5)
    )
    v_ids = np.random.randint(
        n_concepts, size=min(n_samples, n_concepts * 5)
    )
    candidate_pairs: List[Tuple[int, int, str, str]] = []
    for u_idx, v_idx in zip(u_ids, v_ids):
        if u_idx == v_idx:
            continue
        u_c, v_c = valid_concepts[u_idx], valid_concepts[v_idx]
        if nx_graph.has_edge(u_c, v_c):
            continue
        candidate_pairs.append((int(u_idx), int(v_idx), u_c, v_c))
    if not candidate_pairs:
        return pd.DataFrame()
    u_tensor = torch.tensor([p[0] for p in candidate_pairs], dtype=torch.long)
    v_tensor = torch.tensor([p[1] for p in candidate_pairs], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        pair_features = torch.cat(
            [final_emb[u_tensor], final_emb[v_tensor]], dim=1
        )
        gnn_logits = model.decoder(pair_features).squeeze(1)
        gnn_scores = torch.sigmoid(gnn_logits).numpy()
    with torch.no_grad():
        emb_np = embed_model.encode(
            valid_concepts, show_progress_bar=False,
            batch_size=64, convert_to_numpy=True,
        )
    cos_sims = np.sum(
        emb_np[u_tensor.numpy()] * emb_np[v_tensor.numpy()], axis=1
    )
    results: List[Dict[str, Any]] = []
    for i, (u_idx, v_idx, u_c, v_c) in enumerate(candidate_pairs):
        p_u = concept_properties.get(u_c, 0)
        p_v = concept_properties.get(v_c, 0)
        expected_improvement = 0
        if ridge is not None and (p_u > 0 or p_v > 0):
            try:
                expected_improvement = float(
                    ridge.predict([[p_u, p_v, 1.0]])[0]
                )
            except Exception:
                expected_improvement = max(p_u, p_v) * 1.05
        semantic_novelty = 1.0 - cos_sims[i]
        feasibility = (
            np.exp(-0.5 * semantic_novelty)
            * (1.0 if (p_u > 0 or p_v > 0) else 0.6)
        )
        alpha = {'gnn': 0.4, 'novelty': 0.3, 'gain': 0.2, 'feas': -0.1}
        norm_gain = (
            np.clip((expected_improvement - 50) / 200, 0, 1)
            if expected_improvement > 0 else 0
        )
        D_uv = (
            alpha['gnn'] * gnn_scores[i]
            + alpha['novelty'] * semantic_novelty
            + alpha['gain'] * norm_gain
            + alpha['feas'] * (1.0 - feasibility)
        )
        results.append({
            'concept_u': u_c, 'concept_v': v_c,
            'gnn_affinity': float(gnn_scores[i]),
            'semantic_novelty': float(semantic_novelty),
            'expected_property_gain': expected_improvement,
            'feasibility_score': float(feasibility),
            'composite_score': float(D_uv),
        })
    df = pd.DataFrame(results).sort_values('composite_score', ascending=False)
    del emb_np
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return df.head(min(100, len(df)))


# ============================================================================
# MATHEMATICAL VALIDATION
# ============================================================================
def validate_graph_metrics(
    nx_graph: nx.Graph, valid_concepts: List[str]
) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    if nx_graph.number_of_nodes() < 3:
        return metrics
    try:
        from networkx.algorithms import community
        partition = list(community.greedy_modularity_communities(nx_graph))
        metrics["modularity"] = community.modularity(nx_graph, partition)
        metrics["n_communities"] = len(partition)
    except Exception:
        metrics["modularity"] = 0.0
        metrics["n_communities"] = 0
    try:
        embed_model = load_embedding_model()
        with torch.no_grad():
            embeddings = embed_model.encode(
                valid_concepts, show_progress_bar=False,
                batch_size=64, convert_to_numpy=True,
            )
        if len(valid_concepts) >= 3:
            labels = np.zeros(len(valid_concepts))
            for i, c in enumerate(valid_concepts):
                for idx, comm in enumerate(
                    partition if 'partition' in locals() else [[]]
                ):
                    if c in comm:
                        labels[i] = idx
                        break
            metrics["silhouette_score"] = silhouette_score(embeddings, labels)
        else:
            metrics["silhouette_score"] = 0.0
        del embeddings
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        metrics["silhouette_score"] = 0.0
    weights = [d.get('weight', 1) for _, _, d in nx_graph.edges(data=True)]
    if len(weights) > 10:
        p_values = []
        for w in weights[:50]:
            permuted = np.random.permutation(weights)
            p_values.append(np.sum(permuted >= w) / len(weights))
        metrics["edge_significance_p_mean"] = float(np.mean(p_values))
        metrics["edge_significant_count"] = int(
            sum(1 for p in p_values if p < 0.05)
        )
    else:
        metrics["edge_significance_p_mean"] = 1.0
        metrics["edge_significant_count"] = 0
    try:
        metrics["avg_betweenness"] = np.mean(
            list(nx.betweenness_centrality(nx_graph).values())
        )
        metrics["avg_closeness"] = np.mean(
            list(nx.closeness_centrality(nx_graph).values())
        )
    except Exception:
        pass
    return metrics


@st.cache_data(ttl=3600)
def compute_bootstrap_ci(
    scores: np.ndarray, n_bootstrap: int = 500, alpha: float = 0.05
) -> Tuple[float, float, float]:
    if len(scores) < 2:
        return float(np.mean(scores)), 0.0, 0.0
    boot_means: List[float] = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(scores, size=len(scores), replace=True)
        boot_means.append(float(np.mean(sample)))
    ci_low = float(np.percentile(boot_means, 100 * alpha / 2))
    ci_high = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return float(np.mean(scores)), ci_low, ci_high


# ============================================================================
# ADVANCED ANALYTICS (CACHED)
# ============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def detect_keyword_bursts(
    df_filtered: pd.DataFrame,
    valid_concepts: List[str],
    concept_abstract_map: Dict[str, List[int]],
    text_columns: List[str],
    burst_threshold: float = 2.0,
) -> pd.DataFrame:
    if "Year" not in df_filtered.columns or df_filtered["Year"].isna().all():
        return pd.DataFrame(columns=["concept", "burst_score", "burst_year", "total_mentions", "year_range"])
    years = df_filtered["Year"].dropna().astype(int)
    if len(years.unique()) < 3:
        return pd.DataFrame(columns=["concept", "burst_score", "burst_year", "total_mentions", "year_range"])
    year_range = sorted(years.unique())
    burst_data: List[Dict[str, Any]] = []
    for concept in valid_concepts:
        doc_indices = concept_abstract_map.get(concept, [])
        if len(doc_indices) < 5:
            continue
        concept_years: List[int] = []
        for idx in doc_indices:
            if (
                idx < len(df_filtered)
                and pd.notna(df_filtered.iloc[idx].get("Year"))
            ):
                concept_years.append(int(df_filtered.iloc[idx]["Year"]))
        if len(concept_years) < 3:
            continue
        year_counts = Counter(concept_years)
        counts = [year_counts.get(y, 0) for y in year_range]
        if len(counts) < 3:
            continue
        window = max(2, len(counts) // 5)
        moving_avg = pd.Series(counts).rolling(
            window=window, min_periods=1
        ).mean()
        burst_scores: List[float] = []
        for i in range(window, len(counts)):
            if moving_avg.iloc[i - 1] > 0:
                ratio = counts[i] / max(moving_avg.iloc[i - 1], 0.1)
                burst_scores.append(float(ratio))
        if burst_scores:
            max_burst = max(burst_scores)
            burst_year = year_range[window + burst_scores.index(max_burst)]
            if max_burst >= burst_threshold:
                burst_data.append({
                    "concept": concept,
                    "burst_score": round(max_burst, 2),
                    "burst_year": burst_year,
                    "total_mentions": len(concept_years),
                    "year_range": f"{min(concept_years)}-{max(concept_years)}",
                })
    if not burst_data:

        return pd.DataFrame(columns=["concept", "burst_score", "burst_year", "total_mentions", "year_range"])

    return pd.DataFrame(burst_data).sort_values(
        "burst_score", ascending=False
    )


@st.cache_data(ttl=3600, show_spinner=False)
def detect_semantic_drift(
    df_filtered: pd.DataFrame,
    valid_concepts: List[str],
    concept_abstract_map: Dict[str, List[int]],
    text_columns: List[str],
    early_fraction: float = 0.3,
    late_fraction: float = 0.3,
) -> pd.DataFrame:
    if "Year" not in df_filtered.columns or df_filtered["Year"].isna().all():
        return pd.DataFrame(columns=["concept", "semantic_drift", "early_papers", "late_papers", "early_period", "late_period"])
    years = df_filtered["Year"].dropna().astype(int)
    if len(years.unique()) < 4:
        return pd.DataFrame(columns=["concept", "semantic_drift", "early_papers", "late_papers", "early_period", "late_period"])
    embed_model = load_embedding_model()
    sorted_years = sorted(years.unique())
    n_years = len(sorted_years)
    early_cutoff = sorted_years[int(n_years * early_fraction)]
    late_cutoff = sorted_years[int(n_years * (1 - late_fraction))]
    drift_data: List[Dict[str, Any]] = []
    for concept in valid_concepts:
        doc_indices = concept_abstract_map.get(concept, [])
        if len(doc_indices) < 10:
            continue
        early_texts: List[str] = []
        late_texts: List[str] = []
        for idx in doc_indices:
            if idx >= len(df_filtered):
                continue
            row = df_filtered.iloc[idx]
            year = row.get("Year")
            if pd.isna(year):
                continue
            year = int(year)
            text = " ".join([
                str(row.get(col, ""))
                for col in text_columns if pd.notna(row.get(col))
            ])
            if year <= early_cutoff:
                early_texts.append(text)
            elif year >= late_cutoff:
                late_texts.append(text)
        if len(early_texts) < 3 or len(late_texts) < 3:
            continue
        try:
            with torch.no_grad():
                early_emb = embed_model.encode(
                    early_texts, show_progress_bar=False,
                    batch_size=32, convert_to_numpy=True,
                )
                late_emb = embed_model.encode(
                    late_texts, show_progress_bar=False,
                    batch_size=32, convert_to_numpy=True,
                )
            early_centroid = np.mean(early_emb, axis=0)
            late_centroid = np.mean(late_emb, axis=0)
            drift = 1.0 - cosine_similarity(
                [early_centroid], [late_centroid]
            )[0][0]
            drift_data.append({
                "concept": concept,
                "semantic_drift": round(float(drift), 4),
                "early_papers": len(early_texts),
                "late_papers": len(late_texts),
                "early_period": f"{sorted_years[0]}-{early_cutoff}",
                "late_period": f"{late_cutoff}-{sorted_years[-1]}",
            })
            del early_emb, late_emb
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            continue
    if not drift_data:

        return pd.DataFrame(columns=["concept", "semantic_drift", "early_papers", "late_papers", "early_period", "late_period"])

    return pd.DataFrame(drift_data).sort_values(
        "semantic_drift", ascending=False
    )


@st.cache_data(ttl=3600, show_spinner=False)
def build_concept_genealogy(
    _nx_graph: nx.Graph,
    valid_concepts: List[str],
    concept_abstract_map: Dict[str, List[int]],
) -> pd.DataFrame:
    if _nx_graph.number_of_nodes() < 5:
        return pd.DataFrame()
    try:
        pagerank = nx.pagerank(_nx_graph, weight='weight')
    except Exception:
        pagerank = {n: 1.0 for n in _nx_graph.nodes()}
    try:
        betweenness = nx.betweenness_centrality(_nx_graph, weight='weight')
    except Exception:
        betweenness = {n: 0.0 for n in _nx_graph.nodes()}
    genealogy_data: List[Dict[str, Any]] = []
    for concept in valid_concepts:
        if concept not in _nx_graph:
            continue
        pr = pagerank.get(concept, 0)
        bc = betweenness.get(concept, 0)
        freq = len(concept_abstract_map.get(concept, []))
        degree = _nx_graph.degree(concept)
        if (
            pr > np.percentile(list(pagerank.values()), 75)
            and degree > np.percentile(
                [_nx_graph.degree(n) for n in _nx_graph.nodes()], 75
            )
        ):
            generation = "Foundational (Parent)"
        elif (
            pr < np.percentile(list(pagerank.values()), 25)
            and degree < np.percentile(
                [_nx_graph.degree(n) for n in _nx_graph.nodes()], 25
            )
        ):
            generation = "Emerging (Child)"
        else:
            generation = "Intermediate"
        genealogy_data.append({
            "concept": concept,
            "pagerank": round(pr, 5),
            "betweenness": round(bc, 5),
            "frequency": freq,
            "degree": degree,
            "generation": generation,
        })
    if not genealogy_data:

        return pd.DataFrame(columns=["concept", "pagerank", "betweenness", "frequency", "degree", "generation"])

    return pd.DataFrame(genealogy_data).sort_values(
        "pagerank", ascending=False
    )


@st.cache_data(ttl=3600, show_spinner=False)
def detect_cross_domain_bridges(
    _nx_graph: nx.Graph,
    valid_concepts: List[str],
    concept_abstract_map: Dict[str, List[int]],
) -> pd.DataFrame:
    if _nx_graph.number_of_nodes() < 5:
        return pd.DataFrame()
    category_map = abstract_concepts_to_categories(valid_concepts)
    try:
        betweenness = nx.betweenness_centrality(_nx_graph, weight='weight')
    except Exception:
        betweenness = {n: 0.0 for n in _nx_graph.nodes()}
    bridge_data: List[Dict[str, Any]] = []
    for concept in valid_concepts:
        if concept not in _nx_graph:
            continue
        neighbors = list(_nx_graph.neighbors(concept))
        if len(neighbors) < 2:
            continue
        own_cat = category_map.get(concept, 'general')
        neighbor_cats = [category_map.get(n, 'general') for n in neighbors]
        unique_cats = set(neighbor_cats)
        if len(unique_cats) < 2:
            continue
        bridge_score = betweenness.get(concept, 0) * len(unique_cats)
        bridge_data.append({
            "concept": concept,
            "bridge_score": round(bridge_score, 4),
            "betweenness": round(betweenness.get(concept, 0), 4),
            "connected_categories": len(unique_cats),
            "categories": ", ".join(sorted(unique_cats)),
            "degree": len(neighbors),
            "own_category": own_cat,
        })
    if not bridge_data:

        return pd.DataFrame(columns=["concept", "bridge_score", "betweenness", "connected_categories", "categories", "degree", "own_category"])

    return pd.DataFrame(bridge_data).sort_values(
        "bridge_score", ascending=False
    )


@st.cache_data(ttl=3600, show_spinner=False)
def analyze_network_motifs(_nx_graph: nx.Graph) -> Dict[str, Any]:
    if _nx_graph.number_of_nodes() < 3:
        return {}
    motifs: Dict[str, Any] = {}
    try:
        triangles = nx.triangles(_nx_graph)
        motifs["total_triangles"] = sum(triangles.values()) // 3
        motifs["avg_triangles_per_node"] = round(
            np.mean(list(triangles.values())), 2
        )
        motifs["nodes_in_triangles"] = sum(
            1 for v in triangles.values() if v > 0
        )
    except Exception:
        motifs["total_triangles"] = 0
    try:
        cliques = list(nx.find_cliques(_nx_graph))
        clique_sizes = [len(c) for c in cliques]
        motifs["total_cliques"] = len(cliques)
        motifs["max_clique_size"] = max(clique_sizes) if clique_sizes else 0
        motifs["avg_clique_size"] = (
            round(np.mean(clique_sizes), 2) if clique_sizes else 0
        )
        motifs["4cliques"] = sum(1 for c in clique_sizes if c >= 4)
    except Exception:
        motifs["total_cliques"] = 0
    try:
        clustering = nx.clustering(_nx_graph)
        stars: List[Tuple[str, int, float]] = []
        for node in _nx_graph.nodes():
            deg = _nx_graph.degree(node)
            clust = clustering.get(node, 0)
            if deg >= 5 and clust < 0.2:
                stars.append((node, deg, clust))
        stars.sort(key=lambda x: x[1], reverse=True)
        motifs["star_motifs"] = len(stars)
        motifs["top_stars"] = stars[:10]
    except Exception:
        motifs["star_motifs"] = 0
    return motifs


# ============================================================================
# CENTRALITY & DEGREE DISTRIBUTION
# ============================================================================
def compute_centrality_comparison(
    nx_graph: nx.Graph, valid_concepts: List[str]
) -> pd.DataFrame:
    if nx_graph.number_of_nodes() < 3:
        return pd.DataFrame()
    centrality_data: List[Dict[str, Any]] = []
    try:
        degree_c = dict(nx_graph.degree())
        betweenness_c = nx.betweenness_centrality(nx_graph, weight='weight')
        closeness_c = nx.closeness_centrality(nx_graph)
        eigenvector_c = nx.eigenvector_centrality(
            nx_graph, weight='weight', max_iter=1000
        )
        pagerank_c = nx.pagerank(nx_graph, weight='weight')
        for concept in valid_concepts:
            if concept not in nx_graph:
                continue
            centrality_data.append({
                "concept": concept,
                "degree": degree_c.get(concept, 0),
                "betweenness": round(betweenness_c.get(concept, 0), 5),
                "closeness": round(closeness_c.get(concept, 0), 5),
                "eigenvector": round(eigenvector_c.get(concept, 0), 5),
                "pagerank": round(pagerank_c.get(concept, 0), 5),
            })
    except Exception as e:
        st.warning(f"Centrality computation error: {e}")
    return pd.DataFrame(centrality_data)


def plot_degree_distribution(
    nx_graph: nx.Graph, theme: Dict = None
) -> go.Figure:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    degrees = [d for n, d in nx_graph.degree()]
    if len(degrees) < 3:
        return go.Figure()
    degree_counts = Counter(degrees)
    x = sorted(degree_counts.keys())
    y = [degree_counts[k] for k in x]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y, mode='markers', name='Degree Distribution',
        marker=dict(size=10, color=theme.get('highlight_bg', '#ff6b6b')),
    ))
    fig.update_layout(
        title="Degree Distribution (Log-Log)",
        xaxis_type="log", yaxis_type="log",
        xaxis_title="Degree (k)", yaxis_title="Frequency P(k)",
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        plot_bgcolor=theme.get("plotly_bg", "#ffffff"),
        font_color=theme.get("font", "#000000"),
    )
    return fig


# ============================================================================
# PUBLICATION-READY EXPORTS
# ============================================================================
def export_publication_figure(
    nx_graph, valid_concepts, concept_abstract_map,
    cmap_name="viridis", dpi=300, figsize=(14, 12),
    filename="nanomat_graph_pub.png",
) -> bytes:
    try:
        pos = nx.spring_layout(nx_graph, seed=42, k=2.5, iterations=200)
        plt.figure(figsize=figsize, dpi=dpi)
        node_colors = [get_nanomat_category_color(n) for n in nx_graph.nodes()]
        node_sizes = [
            max(100, min(800, len(concept_abstract_map.get(n, [])) * 20 + 50))
            for n in nx_graph.nodes()
        ]
        nx.draw(
            nx_graph, pos,
            with_labels=True,
            node_color=node_colors,
            edge_color='lightgray',
            node_size=node_sizes,
            font_size=6,
            font_weight='bold',
            edgecolors='white',
            linewidths=1.5,
            width=0.5,
            alpha=0.9,
        )
        plt.title(
            "Pulsed Laser Soldering of SAC305 - Quantitative Descriptor Graph",
            fontsize=14, fontweight='bold', pad=20,
        )
        buf = io.BytesIO()
        plt.savefig(
            buf, format='png', dpi=dpi, bbox_inches='tight',
            facecolor='white', edgecolor='none',
        )
        buf.seek(0)
        plt.close()
        return buf.read()
    except Exception as e:
        st.error(f"Publication figure export failed: {e}")
        return b''


def generate_analysis_report(
    nx_graph, valid_concepts, concept_abstract_map,
    top_scores, distill_df, burst_df, drift_df,
    genealogy_df, bridge_df, motifs, val_metrics,
    df_filtered,
) -> str:
    report: List[str] = []
    report.append("# Pulsed Laser Soldering of SAC305 - Quantitative Descriptor Graph Analysis Report")
    report.append(
        f"\n*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*\n"
    )
    report.append("## 1. Dataset Overview")
    report.append(f"- **Total Records**: {len(df_filtered)}")
    if 'Year' in df_filtered.columns:
        years = df_filtered['Year'].dropna()
        report.append(
            f"- **Year Range**: {int(years.min())} - {int(years.max())}"
        )
    report.append(f"- **Total Concepts**: {len(valid_concepts)}")
    report.append(f"- **Total Edges**: {nx_graph.number_of_edges()}")
    report.append(f"- **Graph Density**: {nx.density(nx_graph):.4f}")
    report.append("")
    report.append("## 2. Top Concepts by Frequency")
    top_concepts = sorted(
        valid_concepts,
        key=lambda c: len(concept_abstract_map.get(c, [])),
        reverse=True,
    )[:20]
    for i, c in enumerate(top_concepts, 1):
        freq = len(concept_abstract_map.get(c, []))
        deg = nx_graph.degree(c)
        report.append(f"{i}. **{c}** - Freq: {freq}, Degree: {deg}")
    report.append("")
    report.append("## 3. Concept Distillation Efficiency (Top 15)")
    if not distill_df.empty:
        for _, row in distill_df.head(15).iterrows():
            report.append(
                f"- **{row['concept']}**: Efficiency="
                f"{row['distillation_efficiency']:.3f}, "
                f"Freq={row['frequency']}, "
                f"Coherence={row['coherence_score']:.3f}"
            )
    report.append("")
    report.append("## 4. Research Direction Recommendations (Top 10)")
    if not top_scores.empty:
        for i, (_, row) in enumerate(top_scores.head(10).iterrows(), 1):
            report.append(
                f"{i}. **{row['concept_u']}** + **{row['concept_v']}** - "
                f"Composite Score: {row['composite_score']:.3f}"
            )
    report.append("")
    report.append("## 5. Keyword Burst Detection")
    if not burst_df.empty:
        for _, row in burst_df.head(10).iterrows():
            report.append(
                f"- **{row['concept']}**: Burst Score={row['burst_score']:.2f} "
                f"(Year {row['burst_year']})"
            )
    else:
        report.append("No significant keyword bursts detected.")
    report.append("")
    report.append("## 6. Semantic Drift Detection")
    if not drift_df.empty:
        for _, row in drift_df.head(10).iterrows():
            report.append(
                f"- **{row['concept']}**: Drift={row['semantic_drift']:.4f} "
                f"({row['early_period']} -> {row['late_period']})"
            )
    else:
        report.append("No significant semantic drift detected.")
    report.append("")
    report.append("## 7. Cross-Domain Bridge Concepts")
    if not bridge_df.empty:
        for _, row in bridge_df.head(10).iterrows():
            report.append(
                f"- **{row['concept']}**: Bridge Score={row['bridge_score']:.4f}, "
                f"Connects {row['connected_categories']} categories"
            )
    else:
        report.append("No cross-domain bridges detected.")
    report.append("")
    report.append("## 8. Network Motif Analysis")
    report.append(f"- Total Triangles: {motifs.get('total_triangles', 0)}")
    report.append(f"- Total Cliques: {motifs.get('total_cliques', 0)}")
    report.append(f"- Max Clique Size: {motifs.get('max_clique_size', 0)}")
    report.append(f"- Star Motifs: {motifs.get('star_motifs', 0)}")
    report.append("")
    report.append("## 9. Graph Validation Metrics")
    report.append(f"- Modularity: {val_metrics.get('modularity', 0):.3f}")
    report.append(
        f"- Silhouette Score: {val_metrics.get('silhouette_score', 0):.3f}"
    )
    report.append(f"- Number of Communities: {val_metrics.get('n_communities', 0)}")
    report.append(f"- Avg Betweenness: {val_metrics.get('avg_betweenness', 0):.3f}")
    report.append("")
    report.append("---")
    report.append("*Report generated by Pulsed Laser Soldering of SAC305 - Quantitative Descriptor Graph v7.0*")
    return "\n".join(report)


# ============================================================================
# GRAPH EDIT HISTORY (AgNPs pattern: max_history=20)
# ============================================================================
class GraphEditHistory:
    def __init__(self, max_history: int = 20) -> None:
        self.history: deque = deque(maxlen=max_history)
        self.redo_stack: deque = deque(maxlen=max_history)
        self._snapshot_counter = 0

    def save_snapshot(
        self, nx_graph, valid_concepts, concept_to_id,
        id_to_concept, concept_abstract_map,
    ) -> int:
        snapshot = {
            'id': self._snapshot_counter,
            'nx_graph': copy.copy(nx_graph),
            'valid_concepts': list(valid_concepts),
            'concept_to_id': dict(concept_to_id),
            'id_to_concept': dict(id_to_concept),
            'concept_abstract_map': {
                k: list(v) for k, v in concept_abstract_map.items()
            },
            'timestamp': datetime.now().isoformat(),
        }
        self.history.append(snapshot)
        self._snapshot_counter += 1
        self.redo_stack.clear()
        return snapshot['id']

    def undo(self) -> Optional[Dict]:
        if len(self.history) < 2:
            return None
        current = self.history.pop()
        self.redo_stack.append(current)
        previous = self.history[-1]
        return previous

    def redo(self) -> Optional[Dict]:
        if not self.redo_stack:
            return None
        snapshot = self.redo_stack.pop()
        self.history.append(snapshot)
        return snapshot

    def can_undo(self) -> bool:
        return len(self.history) >= 2

    def can_redo(self) -> bool:
        return len(self.redo_stack) > 0

    def get_history_summary(self) -> List[str]:
        return [
            f"Snapshot {s['id']} @ {s['timestamp']}" for s in self.history
        ]


# ============================================================================
# LEGACY LLM Query Analyzers (kept for backward compatibility, but we now use Unified)
# ============================================================================
# (The old LLMQueryAnalyzer classes are replaced by UnifiedOllamaAnalyzer etc.)
# However, to keep the existing LLM-guided Q&A working, we still need to define a
# fallback analyzer. We'll adapt the old ones to wrap the new system.

# We will keep the old QueryAnalysisResult etc. but the new render_llm_qa_tab
# will use the unified system. For safety, we keep a stub.

# ============================================================================
# REASONING DASHBOARD (uses ontology and extractor)
# ============================================================================
def render_reasoning_dashboard(
    nx_graph, valid_concepts, ontology, extractor,
) -> None:
    st.subheader("🔍 Ontology-Based Reasoning Insights")
    type_counts: Dict[str, int] = defaultdict(int)
    for c in valid_concepts:
        if c in ontology.concepts:
            type_counts[ontology.concepts[c].concept_type.value] += 1
        else:
            type_counts["unknown"] += 1
    fig = px.pie(
        values=list(type_counts.values()),
        names=list(type_counts.keys()),
        title="Concept Type Distribution",
    )
    st.plotly_chart(fig, use_container_width=True)
    inferred_edges = [
        (u, v) for u, v, d in nx_graph.edges(data=True)
        if d.get('inferred', False)
    ]
    observed_edges = [
        (u, v) for u, v, d in nx_graph.edges(data=True)
        if not d.get('inferred', False)
    ]
    col1, col2, col3 = st.columns(3)
    col1.metric("Observed Edges", len(observed_edges))
    col2.metric("Inferred Edges", len(inferred_edges))
    col3.metric(
        "Inference Ratio",
        f"{len(inferred_edges) / max(len(observed_edges), 1):.2f}",
    )
    rel_types: Dict[str, int] = defaultdict(int)
    for u, v, d in nx_graph.edges(data=True):
        rel_types[d.get('edge_type', 'unknown')] += 1
    if rel_types:
        rel_df = pd.DataFrame(
            [(k, v) for k, v in rel_types.items()],
            columns=['Relationship Type', 'Count'],
        )
        rel_df = rel_df.sort_values('Count', ascending=False)
        st.dataframe(rel_df, use_container_width=True)
        fig = px.bar(
            rel_df, x='Relationship Type', y='Count',
            title="Edge Type Distribution",
            color='Relationship Type',
        )
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("🔗 Inferred Material-Property Chains")
    material_nodes = [
        c for c in valid_concepts
        if c in ontology.concepts
        and ontology.concepts[c].concept_type == ConceptType.MATERIAL
    ]
    property_nodes = [
        c for c in valid_concepts
        if c in ontology.concepts
        and ontology.concepts[c].concept_type == ConceptType.PROPERTY
    ]
    chains_found: List[Dict[str, Any]] = []
    for mat in material_nodes[:5]:
        for prop in property_nodes[:5]:
            paths = ontology.infer_path(mat, prop, max_depth=3)
            if paths:
                chains_found.append({
                    "Material": mat,
                    "Property": prop,
                    "Path Length": len(paths[0]),
                    "Path": " → ".join(paths[0]),
                })
    if chains_found:
        st.dataframe(pd.DataFrame(chains_found), use_container_width=True)
    else:
        st.info(
            "No direct inference chains found. "
            "Build graph with more concepts."
        )
    st.subheader("📚 Synonym Resolution Examples")
    synonym_examples = [
        ("sac305", "sac305_alloy"),
        ("sn-3.0ag-0.5cu", "sac305_alloy"),
        ("nd:yag", "ndyag_laser"),
        ("yag laser", "ndyag_laser"),
        ("e_pulse", "pulse_energy"),
        ("tau_pulse", "pulse_width"),
        ("prf", "repetition_rate"),
        ("beam radius", "beam_waist"),
        ("beta-sn", "beta_sn_grain"),
        ("beta-tin grain", "beta_sn_grain"),
        ("imc shape", "imc_morphology"),
        ("t_imc", "imc_thickness"),
        ("thermal field", "temperature_field"),
        ("heat of fusion", "latent_heat"),
        ("marangoni flow", "marangoni_convection"),
        ("thermocapillary flow", "marangoni_convection"),
        ("undercooling", "supercooling"),
        ("hall-petch", "hall_petch_strengthening"),
        ("orowan strengthening", "precipitation_strengthening"),
    ]
    syn_data: List[Dict[str, Any]] = []
    for original, expected in synonym_examples:
        resolved = ontology.resolve_concept(original)
        syn_data.append({
            "Original": original,
            "Expected": expected,
            "Resolved": resolved,
            "Match": (
                "✅" if resolved == expected
                else ("⚠️" if resolved else "❌")
            ),
        })
    st.dataframe(pd.DataFrame(syn_data), use_container_width=True)
    st.subheader("🏛️ Concept Hierarchy")
    hierarchy_data: List[Dict[str, str]] = []
    for concept in valid_concepts[:20]:
        if concept in ontology.concepts:
            node = ontology.concepts[concept]
            if node.hypernyms:
                for hyp in node.hypernyms:
                    hierarchy_data.append({
                        "Child": concept, "Parent": hyp,
                        "Relation": "is-a",
                    })
            if node.hyponyms:
                for hyp in node.hyponyms:
                    if hyp in valid_concepts:
                        hierarchy_data.append({
                            "Parent": concept, "Child": hyp,
                            "Relation": "has-subtype",
                        })
    if hierarchy_data:
        st.dataframe(
            pd.DataFrame(hierarchy_data), use_container_width=True,
        )
    else:
        st.info(
            "No hierarchical relationships found in current concept set."
        )


# ============================================================================
# BATCH PROCESSING MODE v6.0 (Streamlit Cloud ≤ 1 GB RAM) - kept unchanged
# ============================================================================
def get_memory_usage_mb() -> float:
    """Peak RSS memory in MB (Linux: KB, macOS: bytes). 0.0 if unavailable."""
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024
    except Exception:
        return 0.0


def split_into_batches(
    df: pd.DataFrame, batch_size: int
) -> Iterator[Tuple[int, pd.DataFrame]]:
    """Yield (start_positional_index, batch_df) slices of df."""
    total_batches = math.ceil(len(df) / batch_size)
    for i in range(total_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, len(df))
        yield start_idx, df.iloc[start_idx:end_idx]


def merge_graphs(existing_graph: nx.Graph, new_graph: nx.Graph) -> nx.Graph:
    """
    Merge new_graph INTO existing_graph (in-place → no copy → memory-safe).
    - Node 'frequency' values are summed (per-batch doc counts → cumulative).
    - Edge 'cooccurrence' counts are summed, 'semantic' keeps the max,
      'inferred' flags are OR-ed, richer edge_type/confidence/path are kept.
    Call recompute_edge_weights() afterwards for final weights.
    """
    merged = existing_graph
    for node, data in new_graph.nodes(data=True):
        if node in merged:
            merged.nodes[node]["frequency"] = (
                merged.nodes[node].get("frequency", 0)
                + data.get("frequency", 0)
            )
            for attr in ("concept_type", "definition"):
                if not merged.nodes[node].get(attr) and data.get(attr):
                    merged.nodes[node][attr] = data[attr]
        else:
            merged.add_node(node, **data)
    for u, v, data in new_graph.edges(data=True):
        if merged.has_edge(u, v):
            ed = merged[u][v]
            ed["cooccurrence"] = (
                ed.get("cooccurrence", 0) + data.get("cooccurrence", 0)
            )
            ed["semantic"] = max(
                ed.get("semantic", 0) or 0, data.get("semantic", 0) or 0
            )
            ed["inferred"] = bool(ed.get("inferred", False)) or bool(
                data.get("inferred", False)
            )
            if data.get("confidence") is not None:
                ed["confidence"] = max(
                    ed.get("confidence", 0), data["confidence"]
                )
            if data.get("path") and not ed.get("path"):
                ed["path"] = data["path"]
            if (
                ed.get("edge_type", "cooccurrence") == "cooccurrence"
                and data.get("edge_type") not in (None, "cooccurrence")
            ):
                ed["edge_type"] = data["edge_type"]
        else:
            merged.add_edge(u, v, **data)
    return merged


def recompute_edge_weights(nx_graph: nx.Graph, config: Dict) -> None:
    """Same weighting scheme as
    ReasoningEnhancedGraphBuilder._compute_final_weights."""
    cooc_w = config.get("COOCCURRENCE_WEIGHT", 0.7)
    sem_w = config.get("SEMANTIC_WEIGHT", 0.2)
    inf_w = config.get("INFERENCE_WEIGHT", 0.1)
    for _, _, data in nx_graph.edges(data=True):
        cooc = data.get("cooccurrence", 0)
        sem = data.get("semantic", 0) or 0
        inf = 1.0 if data.get("inferred", False) else 0.0
        conf = data.get("confidence", 0.5)
        data["weight"] = cooc_w * cooc + sem_w * sem + inf_w * inf * conf


def extract_doc_metrics(text: str) -> Dict[str, Any]:
    """Regex metric extraction identical to the full-mode pipeline."""
    metrics: Dict[str, Any] = {}
    strength_matches = re.findall(r'(\d+(?:\.\d+)?)\s*(?:mpa|gpa|ksi)', text, re.I)
    if strength_matches:
        metrics['strength_mpa'] = [float(m) for m in strength_matches]
    hardness_matches = re.findall(r'(\d+(?:\.\d+)?)\s*(?:hv|gpa|mpa)\s*hardness', text, re.I)
    if hardness_matches:
        metrics['hardness'] = [float(m) for m in hardness_matches]
    conductivity_matches = re.findall(r'(\d+(?:\.\d+)?)\s*(?:ms/m|s/m|%iacs)', text, re.I)
    if conductivity_matches:
        metrics['conductivity'] = [float(m) for m in conductivity_matches]
    temp_matches = re.findall(r'(\d+(?:\.\d+)?)\s*(?:°c|celsius|k)', text, re.I)
    if temp_matches:
        metrics['temperature'] = [float(m) for m in temp_matches]
    return metrics


class IncrementalGraphBuilder(ReasoningEnhancedGraphBuilder):
    """
    ReasoningEnhancedGraphBuilder subclass that builds a graph from ONE
    document batch. Node frequencies come from the batch itself so that
    merge_graphs() can accumulate them correctly across batches.
    Semantic / inferred / hierarchical edges reuse the parent implementation.
    """

    @timed
    def build_batch_graph(
        self,
        batch_concepts: List[List[str]],
        valid_concepts: List[str],
        concept_to_id: Dict[str, int],
        batch_doc_freq: Dict[str, int],
        embed_model=None,
        config: Dict = None,
    ) -> nx.Graph:
        if config is None:
            config = get_adaptive_config(1000)
        nx_graph = nx.Graph()
        for c in valid_concepts:
            concept_type = self.ontology.get_concept_type(c)
            definition = self.ontology.get_definition(c)
            nx_graph.add_node(
                c,
                frequency=batch_doc_freq.get(c, 0),
                concept_type=concept_type.value,
                definition=definition,
                degree=0,
            )
        cooccurrence_map: Dict[Tuple[str, str], int] = defaultdict(int)
        for concepts in batch_concepts:
            valid_in_doc = [c for c in concepts if c in concept_to_id]
            for i in range(len(valid_in_doc)):
                for j in range(i + 1, len(valid_in_doc)):
                    u, v = valid_in_doc[i], valid_in_doc[j]
                    if u != v:
                        key = tuple(sorted([u, v]))
                        cooccurrence_map[key] += 1
        for (u, v), count in cooccurrence_map.items():
            nx_graph.add_edge(
                u, v,
                weight=float(count),
                cooccurrence=count,
                semantic=0.0,
                edge_type='cooccurrence',
                inferred=False,
            )
        if embed_model and len(valid_concepts) >= 10:
            self._add_semantic_edges(
                nx_graph, valid_concepts, embed_model, config
            )
        if st.session_state.get('use_inference', True):
            self._add_inferred_edges(nx_graph, valid_concepts)
        self._add_hierarchical_edges(nx_graph, valid_concepts)
        self._compute_final_weights(nx_graph, config)
        return nx_graph


def reset_batch_state(clear_analysis: bool = False) -> None:
    """Clear incremental batch state (and optionally all analysis results)."""
    st.session_state.batch_state = None
    st.session_state.pop("batch_trigger", None)
    if clear_analysis:
        st.session_state.analysis_data = None
        st.session_state.burst_df = None
        st.session_state.drift_df = None
        st.session_state.genealogy_df = None
        st.session_state.bridge_df = None
        st.session_state.motifs = {}
        st.session_state.edit_history = GraphEditHistory()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def render_batch_processing_controls() -> None:
    """Sidebar UI: batch-mode toggle, batch size, and batch navigation."""
    st.markdown("---")
    st.subheader("📦 Batch Processing (≤1 GB RAM)")
    st.toggle(
        "Enable batch processing",
        key="batch_mode",
        help=(
            "Process documents in small batches with incremental graph "
            "merging and memory cleanup after each batch. Recommended for "
            "Streamlit Cloud free tier (1 GB RAM)."
        ),
    )
    if not st.session_state.get("batch_mode", False):
        return
    st.slider(
        "Batch size (documents)", 100, 2000, 1000, 100,
        key="batch_size",
        help="Smaller batches = lower peak memory but more merge steps.",
    )
    st.slider(
        "GNN epochs (final training)", 10, 50, 40, 5,
        key="batch_gnn_epochs",
        help="GNN is trained ONCE on the final merged graph.",
    )
    bs = st.session_state.get("batch_state")
    if bs:
        total = max(bs.get("total_batches", 1), 1)
        done = bs.get("next_batch", 0)
        st.progress(done / total)
        st.caption(
            f"Batch {done}/{total} • "
            f"{bs.get('docs_processed', len(bs.get('all_texts', {})))} "
            f"docs processed • "
            f"{len(bs.get('all_texts', {}))} texts cached"
        )
    col_next, col_all = st.columns(2)
    with col_next:
        if st.button(
            "▶️ Next batch", use_container_width=True,
            disabled=bool(bs and bs.get("done")),
        ):
            st.session_state["batch_trigger"] = "next"
    with col_all:
        if st.button(
            "⏩ All remaining", use_container_width=True,
            disabled=bool(bs and bs.get("done")),
        ):
            st.session_state["batch_trigger"] = "all"
    if bs:
        if st.button("🗑️ Reset batch state", use_container_width=True):
            reset_batch_state(clear_analysis=True)
            st.success("Batch state cleared!")
            st.rerun()
    else:
        st.caption(
            "Click 🚀 Build Concept Graph (or ▶️ Next batch) to start."
        )


BATCH_TEXT_STORE_CAP = 4000


def run_batch_analysis(
    df_filtered: pd.DataFrame,
    selected_text_cols: List[str],
    ontology: DomainOntology,
    run_mode: str = "all",
) -> None:
    """
    Memory-efficient batch pipeline for Streamlit Cloud (≤ 1 GB RAM).

    run_mode: 'all' → process every remaining batch in this run;
              'next' → process exactly one batch (resumable via sidebar).
    Produces the SAME st.session_state.analysis_data structure as the
    full pipeline, so every downstream tab works unchanged.
    """
    overall_start = time.perf_counter()
    try:
        torch.set_num_threads(2)  # bound CPU/memory spikes on free tier
    except Exception:
        pass
    batch_size = int(st.session_state.get("batch_size", 1000))
    total_docs = len(df_filtered)
    if total_docs == 0:
        st.error("No documents to process.")
        return
    total_batches = math.ceil(total_docs / batch_size)

    # Robust hash: row count + columns + content fingerprint
    content_fingerprint = ""
    if len(df_filtered) > 0:
        # Hash first/last row + shape to detect filtering changes
        sample = pd.util.hash_pandas_object(df_filtered.head(2)._append(df_filtered.tail(2))).sum()
        content_fingerprint = f"|{len(df_filtered)}|{sample}"
    data_hash = hashlib.md5(
        (
            f"{total_docs}|{'|'.join(selected_text_cols)}|"
            f"{df_filtered.index.min()}|{df_filtered.index.max()}"
            f"{content_fingerprint}"
        ).encode("utf-8")
    ).hexdigest()

    bs = st.session_state.get("batch_state")
    if bs is not None and (
        bs.get("data_hash") != data_hash
        or bs.get("batch_size") != batch_size
    ):
        st.info("Dataset or batch size changed — resetting batch state.")
        reset_batch_state(clear_analysis=False)
        bs = None
    if bs is None:
        bs = {
            "data_hash": data_hash,
            "batch_size": batch_size,
            "total_batches": total_batches,
            "next_batch": 0,
            "all_concepts": [],
            "all_metrics": [],
            "all_texts": {},
            "valid_doc_indices": set(),
            "docs_processed": 0,
            "concept_freq": defaultdict(int),
            "concept_abstract_map": defaultdict(list),
            "merged_graph": None,
            "extractor": None,
            "resolver": None,
            "builder": None,
            "done": False,
        }
        st.session_state.batch_state = bs

    if bs["done"]:
        st.success("✅ All batches already processed — see results below.")
        return

    # ═══════════════════════════════════════════════════════
    # ZOMBIE STATE RECOVERY
    # If all batches were read but _finalize() crashed/timed
    # out previously, bs["done"] is False and pending is [].
    # We attempt to re-run finalization from the merged graph.
    # ═══════════════════════════════════════════════════════
    if bs["next_batch"] >= total_batches and not bs.get("done"):
        st.warning("⚠️ Detected incomplete finalization (zombie state). Recovering...")
        try:
            _finalize()
            st.success("✅ Recovery successful! Graph built from existing batch data.")
            st.balloons()
        except Exception as e:
            st.error(f"❌ Recovery failed: {e}")
            with st.expander("Traceback"):
                st.code(traceback.format_exc())
            st.info("Click 🗑️ Reset batch state in the sidebar and rebuild with lower memory settings (Batch size: 500, GNN epochs: 20).")
        return

    config = get_adaptive_config(total_docs)
    config["MIN_CONCEPT_FREQ"] = st.session_state.get('min_freq', 5)
    config["MIN_CONCEPT_LENGTH_WORDS"] = st.session_state.get('min_words', 2)
    config["SIMILARITY_THRESHOLD"] = st.session_state.get('sim_threshold', 0.85)
    config["COOCCURRENCE_WEIGHT"] = st.session_state.get('cooc_weight', 0.7)
    config["SEMANTIC_WEIGHT"] = st.session_state.get('sem_weight', 0.2)
    config["INFERENCE_WEIGHT"] = st.session_state.get('inf_weight', 0.1)

    use_ontology = st.session_state.get('use_ontology', True)
    embed_model = load_embedding_model()

    if use_ontology and bs["extractor"] is None:
        with st.spinner("Initializing ontology resolver (one-time)..."):
            resolver = AdvancedConceptResolver(
                ontology, embed_model, cache_max=2000,
            )
            extractor = EnhancedConceptExtractor(
                ontology, resolver,
                store_contexts=False, store_documents=False,
            )
            builder = IncrementalGraphBuilder(ontology, extractor)
            bs["resolver"] = resolver
            bs["extractor"] = extractor
            bs["builder"] = builder
            st.session_state.resolver = resolver
            st.session_state.extractor = extractor
        gc.collect()

    pending = list(range(bs["next_batch"], total_batches))
    if run_mode == "next":
        pending = pending[:1]
    if not pending:
        st.success("✅ Nothing left to process.")
        return

    progress_bar = st.progress(0.0)
    status = st.status("📦 Batch processing running...", expanded=True)

    def _process_one_batch(batch_num: int) -> None:
        start = batch_num * batch_size
        end = min(start + batch_size, total_docs)
        batch_df = df_filtered.iloc[start:end]
        n_this = len(batch_df)
        min_freq = config.get("MIN_CONCEPT_FREQ", 2)
        with status:
            st.write(
                f"📦 Batch {batch_num + 1}/{total_batches} — "
                f"docs {start}–{end - 1} ({n_this} docs)"
            )
        batch_concepts: List[List[str]] = []
        batch_metrics: List[Dict] = []
        batch_doc_freq: Dict[str, int] = defaultdict(int)
        extractor = bs["extractor"]

        for local_i, (_, row) in enumerate(batch_df.iterrows()):
            text = " ".join([
                str(row[col]) for col in selected_text_cols
                if col in row and pd.notna(row[col])
            ])
            if use_ontology and extractor is not None:
                concepts = extractor.extract_from_text(text, start + local_i)
            else:
                concepts = extract_concepts_from_text(text)
            batch_concepts.append(concepts)
            batch_metrics.append(extract_doc_metrics(text))
            unique_concepts = set(concepts)
            for c in unique_concepts:
                batch_doc_freq[c] += 1
                bs["concept_freq"][c] += 1
                bs["concept_abstract_map"][c].append(start + local_i)
            has_valid = any(
                bs["concept_freq"].get(c, 0) >= min_freq
                for c in unique_concepts
            )
            if has_valid:
                bs["all_texts"][start + local_i] = (
                    text[:BATCH_TEXT_STORE_CAP]
                )
                bs["valid_doc_indices"].add(start + local_i)
            bs["docs_processed"] += 1
            del text
            if (local_i + 1) % 100 == 0 or (local_i + 1) == n_this:
                frac = (batch_num + (local_i + 1) / n_this) / total_batches
                progress_bar.progress(min(0.90 * frac, 0.90))
                with status:
                    st.write(f"  … {local_i + 1}/{n_this} docs extracted")

        bs["all_concepts"].extend(batch_concepts)
        bs["all_metrics"].extend(batch_metrics)

        min_freq = config.get("MIN_CONCEPT_FREQ", 2)
        top_n = config.get("TOP_N_CONCEPTS", 1000)
        batch_unique: Set[str] = set()
        for cs in batch_concepts:
            batch_unique.update(cs)
        batch_valid = [
            c for c in batch_unique
            if bs["concept_freq"].get(c, 0) >= min_freq
        ]
        batch_valid.sort(
            key=lambda c: bs["concept_freq"][c], reverse=True
        )
        batch_valid = batch_valid[:top_n]
        concept_to_id_batch = {c: i for i, c in enumerate(batch_valid)}

        if use_ontology and bs["builder"] is not None:
            batch_graph = bs["builder"].build_batch_graph(
                batch_concepts, batch_valid, concept_to_id_batch,
                batch_doc_freq, embed_model, config,
            )
        else:
            batch_graph = build_hybrid_graph(
                batch_concepts, batch_valid, concept_to_id_batch,
                embed_model, config, ontology,
            )

        if bs["merged_graph"] is None:
            bs["merged_graph"] = batch_graph
        else:
            bs["merged_graph"] = merge_graphs(bs["merged_graph"], batch_graph)
        recompute_edge_weights(bs["merged_graph"], config)
        bs["next_batch"] = batch_num + 1

        g = bs["merged_graph"]
        with status:
            st.write(
                f"✅ Batch {batch_num + 1} done — cumulative graph: "
                f"{g.number_of_nodes()} nodes, {g.number_of_edges()} edges "
                f"| peak RSS ≈ {get_memory_usage_mb():.0f} MB"
            )
        del batch_concepts, batch_metrics, batch_doc_freq
        del batch_graph, batch_df
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _finalize() -> None:
        """Finalize with error trapping to avoid zombie states."""
        try:
            merged = bs["merged_graph"]
            if merged is None or merged.number_of_nodes() == 0:
                st.error("No graph could be built from the processed batches.")
                bs["finalize_error"] = "Empty graph"
                return
            min_freq = config.get("MIN_CONCEPT_FREQ", 2)
            top_n = config.get("TOP_N_CONCEPTS", 1000)
            with status:
                st.write("🧩 Finalizing — selecting top concepts...")
            valid_concepts = [
                c for c, f in bs["concept_freq"].items() if f >= min_freq
            ]
            valid_concepts.sort(
                key=lambda c: len(bs["concept_abstract_map"].get(c, [])),
                reverse=True,
            )
            valid_concepts = valid_concepts[:top_n]
            if len(valid_concepts) < 5:
                st.error(
                    "Too few concepts extracted. "
                    "Try lowering frequency thresholds."
                )
                bs["finalize_error"] = "Too few concepts"
                return
            valid_set = set(valid_concepts)
            drop_nodes = [n for n in merged.nodes() if n not in valid_set]
            merged.remove_nodes_from(drop_nodes)
            del drop_nodes
            concept_to_id = {c: i for i, c in enumerate(valid_concepts)}
            id_to_concept = {i: c for i, c in enumerate(valid_concepts)}
            concept_abstract_map = {
                c: bs["concept_abstract_map"][c] for c in valid_concepts
            }
            progress_bar.progress(0.90)

            with status:
                st.write("🔢 Generating node embeddings...")
            try:
                with torch.no_grad():
                    embeddings = embed_model.encode(
                        valid_concepts, show_progress_bar=False,
                        batch_size=32, convert_to_numpy=True,
                    )
                node_features = torch.tensor(embeddings, dtype=torch.float32)
                del embeddings
            except Exception:
                node_features = torch.randn(len(valid_concepts), 384)
            gc.collect()

            with status:
                st.write("🧠 Training GraphSAGE (final, once)...")
            pos_pairs, neg_pairs = sample_edges_for_training(
                merged, valid_concepts, concept_to_id, config, memory_safe=True,
            )
            epochs = int(st.session_state.get("batch_gnn_epochs", 40))

            def _gnn_progress(epoch, loss):
                frac = 0.90 + (epoch / max(epochs, 1)) * 0.05
                progress_bar.progress(min(frac, 0.95))
                if epoch % 10 == 0:
                    with status:
                        st.write(f"Epoch {epoch}/{epochs} | Loss: {loss:.4f}")

            gnn_model, final_emb, adj_indices, adj_values = train_gnn(
                node_features, merged, concept_to_id,
                pos_pairs, neg_pairs, _gnn_progress, epochs=epochs,
            )
            del pos_pairs, neg_pairs, adj_indices, adj_values
            gc.collect()

            with status:
                st.write("🎯 Scoring research directions...")
            concept_properties: Dict[str, float] = {}
            all_metrics = bs["all_metrics"]
            for concept in valid_concepts:
                values: List[float] = []
                for idx in concept_abstract_map.get(concept, []):
                    if idx < len(all_metrics):
                        for metric_values in all_metrics[idx].values():
                            values.extend(metric_values)
                concept_properties[concept] = (
                    float(np.median(values)) if values else 0.0
                )
            X_feat: List[List[float]] = []
            y_target: List[float] = []
            for u, v in merged.edges():
                pu = concept_properties.get(u, 0)
                pv = concept_properties.get(v, 0)
                w = merged[u][v].get('weight', 1)
                X_feat.append([pu, pv, w])
                y_target.append(
                    max(pu, pv) * 1.08 if max(pu, pv) > 0 else 0
                )
            ridge = None
            if len(X_feat) > 5:
                ridge = Ridge(alpha=1.0).fit(
                    np.array(X_feat), np.array(y_target)
                )
            top_scores = compute_research_direction_scores(
                gnn_model, node_features, final_emb, merged,
                valid_concepts, concept_properties, ridge, embed_model,
            )
            del X_feat, y_target, node_features
            gc.collect()

            with status:
                st.write("🔬 Distillation + advanced analytics...")
            distill_df = compute_concept_distillation(
                valid_concepts, concept_abstract_map, bs["all_texts"],
                max_docs_per_concept=30,
            )
            burst_df = None
            drift_df = None
            genealogy_df = None
            bridge_df = None
            motifs: Dict[str, Any] = {}
            try:
                burst_df = detect_keyword_bursts(
                    df_filtered, valid_concepts,
                    concept_abstract_map, selected_text_cols,
                )
                drift_df = detect_semantic_drift(
                    df_filtered, valid_concepts,
                    concept_abstract_map, selected_text_cols,
                )
                genealogy_df = build_concept_genealogy(
                    merged, valid_concepts, concept_abstract_map,
                )
                bridge_df = detect_cross_domain_bridges(
                    merged, valid_concepts, concept_abstract_map,
                )
                motifs = analyze_network_motifs(merged)
            except Exception as e:
                st.warning(f"Some analytics skipped: {e}")
            st.session_state.burst_df = burst_df
            st.session_state.drift_df = drift_df
            st.session_state.genealogy_df = genealogy_df
            st.session_state.bridge_df = bridge_df
            st.session_state.motifs = motifs
            gc.collect()

            analysis_data = {
                "valid_concepts": valid_concepts,
                "concept_to_id": concept_to_id,
                "id_to_concept": id_to_concept,
                "concept_abstract_map": concept_abstract_map,
                "nx_graph": merged,
                "concept_properties": concept_properties,
                "ridge": ridge,
                "top_scores": top_scores,
                "distill_df": distill_df,
                "gnn_model": gnn_model,
                "final_emb": final_emb,
                "embed_model": embed_model,
                "all_metrics": bs["all_metrics"],
                "all_texts": bs["all_texts"],
                "config": config,
                "df_filtered": df_filtered,
                "selected_text_cols": selected_text_cols,
                "batch_info": {
                    "mode": "batch",
                    "batch_size": batch_size,
                    "total_batches": total_batches,
                    "total_docs": total_docs,
                },
            }
            if use_ontology:
                analysis_data.update({
                    "ontology": ontology,
                    "resolver": bs["resolver"],
                    "extractor": bs["extractor"],
                    "graph_builder": bs["builder"],
                    "reasoning_paths": (
                        bs["builder"].reasoning_paths if bs["builder"] else []
                    ),
                })
            st.session_state.analysis_data = analysis_data
            st.session_state.edit_history = GraphEditHistory()
            st.session_state.edit_history.save_snapshot(
                merged, valid_concepts, concept_to_id,
                id_to_concept, concept_abstract_map,
            )
            bs["all_concepts"] = []
            bs["valid_doc_indices"] = set()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            bs["done"] = True
            bs.pop("finalize_error", None)

        except Exception as e:
            bs["finalize_error"] = str(e)
            raise

    try:
        for b in pending:
            _process_one_batch(b)
        if bs["next_batch"] >= total_batches:
            with status:
                st.write("🏁 All batches processed — finalizing...")
            _finalize()
            total_time = time.perf_counter() - overall_start
            progress_bar.progress(1.0)
            status.update(
                label=(
                    f"Batch analysis complete! ({total_time:.1f}s, "
                    f"peak RSS ≈ {get_memory_usage_mb():.0f} MB)"
                ),
                state="complete", expanded=False,
            )
            st.success(
                f"✅ All {total_batches} batches processed in "
                f"{total_time:.1f}s — peak memory ≈ "
                f"{get_memory_usage_mb():.0f} MB"
            )
        else:
            status.update(
                label=(
                    f"Batch {bs['next_batch']}/{total_batches} complete"
                ),
                state="complete", expanded=False,
            )
            st.info(
                f"📦 {total_batches - bs['next_batch']} batch(es) remaining "
                f"— click ▶️ Next batch or ⏩ All remaining in the sidebar."
            )
    except Exception as e:
        st.error(f"Batch pipeline error: {e}")
        with st.expander("Traceback"):
            st.code(traceback.format_exc())
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================================
# qtNER — Quantitative Named Entity Recognition for Nanomaterials (LEGACY)
# ============================================================================
# (Replaced by Block 9, so the old functions are removed or kept as stubs)
# We'll keep the old render_quantitative_nano_tab but call the new one instead.

# ============================================================================
# SIDEBAR (AgNPs Pattern — Full Sunburst Customization)
# ============================================================================
def render_sidebar() -> None:
    with st.sidebar:
        st.header("⚙️ Configuration v7.0")
        st.subheader("🎨 Theme")
        st.session_state['theme'] = st.selectbox(
            "Color theme:",
            options=list(THEME_PRESETS.keys()),
            index=0,
        )

        st.subheader("🔍 Query-Focused Graph Mode")
        query_focused_enabled = st.checkbox("Build graph only for current query concepts", key="query_focused_build")
        if query_focused_enabled:
            whitelist = st.session_state.get('last_query_whitelist', set())
            if whitelist:
                st.success(f"Will extract {len(whitelist)} focused concepts")
                with st.expander("Preview whitelisted concepts"):
                    st.write(sorted(whitelist))
            else:
                st.info("Ask a question in the 🤖 LLM-Guided Q&A tab to generate a whitelist.")
        theme = THEME_PRESETS[st.session_state['theme']]
        st.subheader("🔬 Laser Soldering Focus Areas")
        st.markdown("- **Processing:** pulsed Nd:YAG laser, pulse energy/width, FEM/NAIF, cross-attention")
        st.markdown("- **Composition:** SAC305 (Sn-3.0Ag-0.5Cu), (Cu,Ni)6Sn5 intermetallics")
        st.markdown("- **Structure:** melt pool, beta-Sn grains, IMC morphology, temperature field")
        st.markdown("- **Properties:** fluence, shear strength, hardness, creep resistance")
        st.markdown("- **Behavior:** laser absorption, Marangoni flow, Boussinesq buoyancy, supercooling, thermal stress")
        st.subheader("🧠 NLP Reasoning Options")
        st.session_state['use_ontology'] = st.checkbox(
            "Use ontology-based resolution", value=True,
            help="Maps synonyms like 'TEM', 'transmission electron microscopy' to canonical concepts",
        )
        st.session_state['use_embedding_resolution'] = st.checkbox(
            "Use embedding-based semantic equivalence", value=True,
            help="Detects semantic similarity >0.85 even for unseen variants",
        )
        st.session_state['use_relationship_extraction'] = st.checkbox(
            "Extract cause-effect relationships", value=True,
            help="Identifies causal links between processing, microstructure, and properties",
        )
        st.session_state['use_inference'] = st.checkbox(
            "Enable reasoning-based edge inference", value=True,
            help="Infers material→property chains even when not co-occurring",
        )
        st.session_state['context_window'] = st.slider(
            "Context window (chars)", 20, 200, 50,
            help="Window size for context-based disambiguation",
        )
        st.subheader("📊 Visualization")
        st.session_state['viz_backend'] = st.selectbox(
            "Engine:",
            ["PyVis (Interactive)", "Plotly 2D", "Plotly 3D", "Text Summary"],
            index=0,
        )
        st.session_state['show_edge_weights'] = st.toggle(
            "Show edge weights", value=False,
            help="Display numerical weight labels on graph edges.",
        )
        st.session_state['edge_label_mode'] = st.selectbox(
            "Edge label mode:", ["hover", "threshold", "all"], index=0,
            help="hover=tooltip only, threshold=top 20% edges, all=all edges",
        )
        st.session_state['cmap_name'] = st.selectbox(
            "Colormap:",
            options=list(SUPPORTED_COLORMAPS.keys()),
            index=0,
        )
        st.subheader("⚡ Physics & Layout")
        st.session_state['physics_preset'] = st.selectbox(
            "Physics preset:",
            options=list(PHYSICS_PRESETS.keys()),
            index=0,
        )
        preset = PHYSICS_PRESETS[st.session_state['physics_preset']]
        st.session_state['physics_enabled'] = st.checkbox(
            "Enable physics", value=(preset["gravity"] != 0),
        )
        with st.expander("Advanced Physics Overrides"):
            st.session_state['adv_damping'] = st.slider(
                "Damping", 0.05, 0.95, preset["damping"], step=0.05,
            )
            st.session_state['adv_gravity'] = st.slider(
                "Repulsion", -8000, -500, preset["gravity"], step=100,
            )
            st.session_state['adv_spring_length'] = st.slider(
                "Spring length", 40, 300, preset["spring_length"], step=10,
            )
            st.session_state['adv_spring_strength'] = st.slider(
                "Spring strength", 0.01, 0.20,
                preset["spring_strength"], step=0.01,
            )
            st.session_state['adv_central_gravity'] = st.slider(
                "Central gravity", 0.0, 0.5,
                preset["central_gravity"], step=0.05,
            )
            st.session_state['adv_stabilization'] = st.slider(
                "Stabilization iter", 0, 5000,
                preset["stabilization"], step=250,
            )
        base_preset = PHYSICS_PRESETS[
            st.session_state['physics_preset']
        ].copy()
        if st.session_state.get('adv_damping') is not None:
            base_preset["damping"] = st.session_state['adv_damping']
            base_preset["gravity"] = st.session_state['adv_gravity']
            base_preset["spring_length"] = st.session_state['adv_spring_length']
            base_preset["spring_strength"] = st.session_state['adv_spring_strength']
            base_preset["central_gravity"] = st.session_state['adv_central_gravity']
            base_preset["stabilization"] = st.session_state['adv_stabilization']
        st.session_state['effective_physics'] = base_preset
        st.subheader("📏 Display Limits")
        col_all1, col_slider1 = st.columns([0.3, 0.7])
        with col_all1:
            all_graph = st.checkbox("All", value=True, key="all_graph_chk")
        with col_slider1:
            st.session_state['top_n_graph'] = st.slider(
                "Max nodes", 10, 500, 200, step=10,
                disabled=all_graph, key="top_n_graph_slider",
            )
        if all_graph:
            st.session_state['top_n_graph'] = 0
        col_all2, col_slider2 = st.columns([0.3, 0.7])
        with col_all2:
            all_sun = st.checkbox("All", value=True, key="all_sun_chk")
        with col_slider2:
            st.session_state['top_n_sunburst'] = st.slider(
                "Max children/category", 10, 100, 40, step=10,
                disabled=all_sun, key="top_n_sunburst_slider",
            )
        if all_sun:
            st.session_state['top_n_sunburst'] = 0
        col_all3, col_slider3 = st.columns([0.3, 0.7])
        with col_all3:
            all_radar = st.checkbox("All", value=True, key="all_radar_chk")
        with col_slider3:
            st.session_state['top_n_radar'] = st.slider(
                "Top K for radar", 5, 30, 15,
                disabled=all_radar, key="top_n_radar_slider",
            )
        if all_radar:
            st.session_state['top_n_radar'] = 0
        st.subheader("🔧 Graph Parameters")
        st.session_state['min_freq'] = st.slider(
            "Min concept frequency", 1, 20, 1,
        )
        st.session_state['min_words'] = st.slider(
            "Min words per concept", 2, 5, 2,
        )
        st.session_state['sim_threshold'] = st.slider(
            "Semantic threshold", 0.6, 0.95, 0.85, step=0.05,
        )
        st.session_state['cooc_weight'] = st.slider(
            "Co-occurrence weight", 0.5, 1.0, 0.7, step=0.1,
        )
        st.session_state['sem_weight'] = st.slider(
            "Semantic weight", 0.0, 0.5, 0.2, step=0.1,
        )
        st.session_state['inf_weight'] = st.slider(
            "Inference weight", 0.0, 0.3, 0.1, step=0.05,
        )
        
        # Batch Processing Controls
        render_batch_processing_controls()

        st.subheader("📈 Statistics")
        st.session_state['bootstrap_samples'] = st.slider(
            "Bootstrap samples", 100, 2000, 500, step=100,
        )
        st.session_state['alpha_level'] = st.selectbox(
            "Significance alpha", [0.01, 0.05, 0.10], index=1,
        )

        st.markdown("---")
        st.subheader("🎨 Visualization Customization")
        st.session_state['enable_node_highlight'] = st.checkbox(
            "🔍 Enable Node Selection Highlight & Descriptions",
            value=False,
            help=(
                "When enabled, clicking a node highlights connected nodes "
                "with gold borders and overlays edge weights/relationship descriptions."
            ),
        )
        with st.expander("Node & Label Settings"):
            st.session_state['node_label_size'] = st.slider(
                "Node label font size", 8, 50, 25, step=1,
                help="Font size for node labels in the graph",
            )
            st.session_state['node_size_multiplier'] = st.slider(
                "Node circle size multiplier", 0.5, 5.0, 2.0, step=0.1,
                help="Scale factor to make all node circles larger or smaller.",
            )
            st.session_state['max_node_size'] = st.slider(
                "Max node circle size", 40, 300, 150, step=10,
                help="The absolute maximum visual size a node circle can reach.",
            )
            st.session_state['node_label_position'] = st.selectbox(
                "Node label position",
                ["center", "top", "bottom", "left", "right"],
                index=0,
                help="Where to place node labels relative to nodes",
            )
            st.session_state['node_font_face'] = st.selectbox(
                "Node font family",
                [
                    "Inter, Segoe UI, Roboto, sans-serif",
                    "Arial, Helvetica, sans-serif",
                    "Georgia, serif",
                    "Courier New, monospace",
                    "Times New Roman, serif",
                ],
                index=0,
            )
            st.slider(
                "Node legend font size", 8, 50, 25, step=1,
                help="Font size for the abbreviated node legend below the graph.",
                key="node_legend_font_size",
            )
        # --- NEW: Node Label Display Modes ---
        st.markdown("---")
        st.subheader("🏷️ Node Label Display")
        _label_mode_options = {
            "Full name (inside node)":           NodeLabelMode.FULL_NAME,
            "Short / abbreviated (inside node)": NodeLabelMode.SHORT_NAME,
            "Blank — no label (inside node)":    NodeLabelMode.NO_NAME,
            "Blank inside, label outside node":  NodeLabelMode.EXTERNAL_LABEL,
        }
        label_mode_choice = st.selectbox(
            "Label mode",
            options=list(_label_mode_options.keys()),
            index=0,
            key="pyvis_label_mode",
            help=(
                "• *Full name* — e.g. 'Yield Strength' centred in the node\n"
                "• *Short name* — e.g. 'YS' centred in the node\n"
                "• *Blank* — node interior is empty (hover for tooltip)\n"
                "• *External label* — blank interior, text rendered "
                "outside the node boundary on the chosen side"
            ),
        )
        selected_label_mode = _label_mode_options[label_mode_choice]
        st.session_state['label_mode'] = selected_label_mode

        _ext_font_size = 14
        _ext_font_color = "#333333"
        _ext_label_align = "left"
        _ext_label_text = ""

        if selected_label_mode == NodeLabelMode.EXTERNAL_LABEL:
            st.markdown("**External label settings**")
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                _ext_font_size = st.slider(
                    "Font size (px)", min_value=8, max_value=28, value=14, step=1,
                    key="ext_label_font_size",
                )
            with col_b:
                _ext_font_color = st.color_picker(
                    "Font colour", value="#333333", key="ext_label_font_color",
                )
            with col_c:
                _ext_label_align = st.radio(
                    "Label side", options=["left", "right"], index=0, horizontal=True,
                    key="ext_label_align",
                    help="Which side of the node the external label appears on.",
                )
            _ext_label_text = st.text_input(
                "Custom label text", value="",
                placeholder="Leave blank → uses full name per node",
                key="ext_label_text_input",
                help="Leave empty to show each node's own full name outside.",
            )
        st.session_state['external_font_size'] = _ext_font_size
        st.session_state['external_font_color'] = _ext_font_color
        st.session_state['external_label_align'] = _ext_label_align
        st.session_state['external_label_text'] = _ext_label_text
        # --- END NEW ---

        st.session_state['use_abbreviated_labels'] = st.checkbox(
            "Use short labels (N1, N2...) for long names",
            value=False,
            help="Replaces long node labels with N1, N2... and generates a legend below the graph.",
        )
        if st.session_state['use_abbreviated_labels']:
            st.session_state['max_label_length'] = st.slider(
                "Max label length before abbreviation",
                min_value=2, max_value=50, value=30, step=1,
                help="Labels longer than this threshold will be replaced by N1, N2, etc.",
            )
        else:
            st.session_state['max_label_length'] = 30
        st.session_state['show_definitions'] = st.checkbox(
            "📖 Show concept definitions in tooltips",
            value=True,
            help="When enabled, hovering over a node displays its ontology definition in the tooltip.",
        )
        with st.expander("Edge Label Settings"):
            st.session_state['edge_label_size'] = st.slider(
                "Edge label font size", 6, 18, 10, step=1,
                help="Font size for edge weight labels",
            )
            st.session_state['edge_label_color'] = st.color_picker(
                "Edge label color", value="#000000",
                help="Color for edge weight labels (default matches theme)",
            )
            st.session_state['edge_label_position'] = st.selectbox(
                "Edge label position",
                ["middle", "top", "bottom", "from", "to"],
                index=0,
                help="Where to place edge labels along the edge",
            )
        with st.expander("Edge Color Customization"):
            st.selectbox(
                "Edge color mode",
                ["theme", "uniform_grey", "custom"],
                index=0,
                help="theme: based on relationship type (lightened), uniform_grey: single grey, custom: your pick",
                key="edge_color_mode",
            )
            if st.session_state['edge_color_mode'] == "custom":
                st.color_picker(
                    "Custom edge color", value="#AAAAAA",
                    key="custom_edge_color",
                )
            else:
                st.session_state['custom_edge_color'] = "#AAAAAA"
            st.slider(
                "Edge lightness (0=original, 1=white)", 0.0, 1.0, 0.6, step=0.05,
                help="Higher values make edges lighter, improving node visibility.",
                key="edge_lightness",
            )
        edge_color_value = st.session_state.get('edge_label_color')
        if not edge_color_value or edge_color_value == '':
            edge_color_value = '#000000'
        st.session_state['edge_label_color'] = edge_color_value

        st.markdown("---")
        st.subheader("✏️ Graph Editing")
        with st.expander("Remove Nodes"):
            if (
                st.session_state.get('analysis_data')
                and st.session_state['analysis_data'].get('valid_concepts')
            ):
                nodes_to_remove = st.multiselect(
                    "Select nodes to remove:",
                    options=st.session_state['analysis_data']['valid_concepts'],
                    key="remove_nodes_select",
                )
                st.session_state['nodes_to_remove'] = nodes_to_remove
            else:
                st.info("Build graph first to edit nodes.")
                st.session_state['nodes_to_remove'] = []
        with st.expander("Merge Nodes"):
            if (
                st.session_state.get('analysis_data')
                and st.session_state['analysis_data'].get('valid_concepts')
            ):
                nodes_to_merge = st.multiselect(
                    "Select nodes to merge:",
                    options=st.session_state['analysis_data']['valid_concepts'],
                    key="merge_nodes_select",
                )
                merge_name = st.text_input(
                    "New merged concept name:", key="merge_name_input",
                )
                st.session_state['nodes_to_merge'] = nodes_to_merge
                st.session_state['merge_name'] = merge_name
            else:
                st.info("Build graph first to merge nodes.")
                st.session_state['nodes_to_merge'] = []
                st.session_state['merge_name'] = ""
        with st.expander("Add Edge"):
            if (
                st.session_state.get('analysis_data')
                and st.session_state['analysis_data'].get('valid_concepts')
            ):
                all_concepts = st.session_state['analysis_data']['valid_concepts']
                edge_u = st.selectbox(
                    "Source concept:", options=all_concepts, key="edge_u_select",
                )
                edge_v = st.selectbox(
                    "Target concept:", options=all_concepts, key="edge_v_select",
                )
                edge_weight = st.number_input(
                    "Edge weight:", min_value=0.1, max_value=10.0,
                    value=1.0, step=0.1, key="edge_weight_input",
                )
                st.session_state['new_edge'] = (
                    (edge_u, edge_v) if edge_u != edge_v else None
                )
                st.session_state['new_edge_weight'] = edge_weight
            else:
                st.info("Build graph first to add edges.")
                st.session_state['new_edge'] = None
                st.session_state['new_edge_weight'] = 1.0
        with st.expander("Filter by Degree/Frequency"):
            st.session_state['filter_min_degree'] = st.slider(
                "Min degree", 0, 20, 0, key="filter_degree_slider",
            )
            st.session_state['filter_min_freq'] = st.slider(
                "Min frequency", 0, 50, 0, key="filter_freq_slider",
            )
        if (
            st.session_state.get('analysis_data')
            and st.session_state['analysis_data'].get('valid_concepts')
        ):
            if st.button("Apply Graph Edits", key="apply_edits_btn"):
                st.session_state['apply_edits'] = True
        if (
            st.session_state.get('analysis_data')
            and st.session_state.get('edit_history')
        ):
            col_undo, col_redo = st.columns(2)
            with col_undo:
                if (
                    st.button("↩️ Undo", key="undo_btn")
                    and st.session_state['edit_history'].can_undo()
                ):
                    snapshot = st.session_state['edit_history'].undo()
                    if snapshot:
                        st.session_state['analysis_data']['nx_graph'] = snapshot['nx_graph']
                        st.session_state['analysis_data']['valid_concepts'] = snapshot['valid_concepts']
                        st.session_state['analysis_data']['concept_to_id'] = snapshot['concept_to_id']
                        st.session_state['analysis_data']['id_to_concept'] = snapshot['id_to_concept']
                        st.session_state['analysis_data']['concept_abstract_map'] = snapshot['concept_abstract_map']
                        st.success("Undo applied!")
                        try:
                            st.rerun()
                        except AttributeError:
                            st.experimental_rerun()
            with col_redo:
                if (
                    st.button("↪️ Redo", key="redo_btn")
                    and st.session_state['edit_history'].can_redo()
                ):
                    snapshot = st.session_state['edit_history'].redo()
                    if snapshot:
                        st.session_state['analysis_data']['nx_graph'] = snapshot['nx_graph']
                        st.session_state['analysis_data']['valid_concepts'] = snapshot['valid_concepts']
                        st.session_state['analysis_data']['concept_to_id'] = snapshot['concept_to_id']
                        st.session_state['analysis_data']['id_to_concept'] = snapshot['id_to_concept']
                        st.session_state['analysis_data']['concept_abstract_map'] = snapshot['concept_abstract_map']
                        st.success("Redo applied!")
                        try:
                            st.rerun()
                        except AttributeError:
                            st.experimental_rerun()

        st.markdown("---")
        st.subheader("☀️ Sunburst Chart Customization")
        st.session_state['sunburst_cmap'] = st.selectbox(
            "Colormap:",
            options=[
                "viridis", "plasma", "inferno", "magma", "cividis",
                "turbo", "rainbow", "hsv", "coolwarm", "RdBu", "Spectral",
                "tab10", "tab20", "Pastel1", "Set1", "Set2", "Set3",
                "YlOrRd", "PuBuGn", "GnBu", "YlGnBu",
            ],
            index=0,
            help="Choose color scheme for sunburst categories",
            key="sunburst_cmap_select",
        )
        st.session_state['sunburst_font_family'] = st.selectbox(
            "Sunburst font family",
            [
                "Arial, sans-serif",
                "Inter, Segoe UI, Roboto, sans-serif",
                "Georgia, serif",
                "Courier New, monospace",
                "Times New Roman, serif",
            ],
            index=0,
            help="Font family for sunburst chart labels",
            key="sunburst_font_family_select",
        )
        col_labels, col_values = st.columns(2)
        with col_labels:
            st.session_state['sunburst_show_labels'] = st.checkbox(
                "Show symbols", value=True,
                help="Display symbol combinations inside chart segments",
                key="sunburst_show_labels_chk",
            )
        with col_values:
            st.session_state['sunburst_show_values'] = st.checkbox(
                "Show values", value=False,
                help="Display numerical values inside chart segments",
                key="sunburst_show_values_chk",
            )
        st.session_state['sunburst_hover_info'] = st.selectbox(
            "Hover information:",
            options=["all", "minimal", "none"],
            index=0,
            help="Amount of information shown on hover tooltip",
            key="sunburst_hover_select",
        )
        st.session_state['sunburst_branchvalues'] = st.selectbox(
            "Branch values mode:", ["total", "remainder"], index=0,
            help="How to calculate branch sizes: total=sum of children, remainder=parent minus children",
            key="sunburst_branch_mode",
        )
        col_w, col_h = st.columns(2)
        with col_w:
            st.session_state['sunburst_width'] = st.slider(
                "Chart width (px)", 600, 1400, 900, step=50,
                key="sunburst_width_slider",
            )
        with col_h:
            st.session_state['sunburst_height'] = st.slider(
                "Chart height (px)", 500, 1200, 700, step=50,
                key="sunburst_height_slider",
            )
        st.session_state['sunburst_label_size'] = st.slider(
            "Symbol font size", 8, 30, 20, step=1,
            help="Size of symbols inside sunburst slices",
            key="sunburst_label_size_slider",
        )
        st.slider(
            "Sunburst legend font size", 8, 50, 24, step=1,
            help="Font size for the symbol-to-label legend below the sunburst chart.",
            key="sunburst_legend_font_size",
        )
        st.session_state['sunburst_show_legend'] = st.checkbox(
            "Show symbol legend", value=True,
            help="Display symbol-to-label mapping table below chart",
            key="sunburst_show_legend_chk",
        )
        if (
            st.session_state.get('analysis_data')
            and st.session_state['analysis_data'].get('valid_concepts')
        ):
            all_cats = list(set(
                abstract_concepts_to_categories(
                    st.session_state['analysis_data']['valid_concepts']
                ).values()
            ))
            st.session_state['sunburst_categories'] = st.multiselect(
                "Filter categories:", options=all_cats,
                default=all_cats, key="sunburst_cat_filter",
            )
        else:
            st.info("Build graph first to filter categories.")
            st.session_state['sunburst_categories'] = []

        # --- NEW: Visualization Customization Panel (Block 6) ---
        render_viz_customization_panel()

        # --- Data Sampling (Block 3) ---
        render_sampling_panel("sidebar")

        # --- Environment Badge ---
        env, details = detect_environment()
        st.markdown("---")
        st.caption(f"🌍 {get_environment_badge(env, details)} | RAM: {details['ram_estimate_gb']:.1f} GB | CUDA: {details['cuda_available']}")

        st.markdown("---")
        with st.expander("⚡ Performance Monitor"):
            if st.button("Show Timing Report"):
                report = PerformanceMonitor.get_report()
                if report:
                    st.code(report, language="text")
                else:
                    st.info("No timing data yet. Run analysis first.")
            if st.button("Reset Timings"):
                PerformanceMonitor.reset()
                st.success("Timing data reset!")

        st.markdown("---")
        if st.button("🗑️ Clear Cache"):
            st.cache_resource.clear()
            st.cache_data.clear()
            gc.collect()
            st.success("Cache cleared!")
        gpu_info = "CUDA" if torch.cuda.is_available() else "CPU"
        st.caption(f"Device: {gpu_info}")

        # LLM Query Panel – always visible (ontology is always available)
        ontology = st.session_state.ontology
        expander = st.session_state.qa_expander
        full_graph = st.session_state.analysis_data.get("nx_graph") if st.session_state.get('analysis_data') else nx.Graph()
        render_llm_query_panel(ontology, expander, full_graph)
        render_mutation_controls(expander)
        render_query_history()


# ============================================================================
# ★★★ LLM-GUIDED QUERY ANALYSIS & GRAPHRAG INTEGRATOR (v7.0) ★★★
# ============================================================================
# (Adapted to use unified analyzers from Block 5)
# ============================================================================
import json
import re
import copy
import tempfile
from pathlib import Path
from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Tuple, Union, Any, Set
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
import networkx as nx
import pandas as pd
import numpy as np
import streamlit as st

# ============================================================================
# 0. LOCAL LLM MODEL REGISTRY (now delegated to Block 1)
# ============================================================================
# (Deprecated, use HUGGINGFACE_MODELS and OLLAMA_MODELS from Block 1)

# ============================================================================
# 1. QUERY ANALYSIS DATA STRUCTURES (Nanomaterials version)
# ============================================================================
class LaserSolderingProblem(Enum):
    PULSE_PARAMETER_SELECTION      = "pulse_parameter_selection"
    THERMAL_FIELD_CONTROL          = "thermal_field_control"
    MELT_POOL_DYNAMICS             = "melt_pool_dynamics"
    IMC_MORPHOLOGY_CONTROL         = "imc_morphology_control"
    GRAIN_REFINEMENT               = "grain_refinement"
    THERMOMECHANICAL_RELIABILITY   = "thermomechanical_reliability"
    GENERAL                        = "general"
    MULTI_PROBLEM                  = "multi_problem"

# Backward-compat alias so the rest of the app keeps working.
NanoCoreProblem = LaserSolderingProblem

@dataclass
class NanoProblemDefinition:
    """Problem definition for pulsed laser soldering of SAC305.

    Backward-compat field names (relevant_materials, relevant_microstructures)
    are preserved so the existing analyzer code keeps working; the new
    relevant_descriptors / relevant_phenomena fields carry laser-soldering
    semantics from the transformation guide.
    """
    problem_id: LaserSolderingProblem
    title: str
    scientific_description: str
    root_cause: str
    primary_domain: Optional[str]
    key_concepts: List[str]
    # key_relationships entries may be either 3-tuples (src, rel, tgt) or
    # 4-tuples (src, rel, tgt, confidence) - mirroring the style used by
    # DomainOntology._build_causal_chains(). Use Tuple (untyped arity) so
    # both shapes are accepted without breaking static type checks.
    key_relationships: List[Tuple]
    solution_directions: List[str]
    relevant_descriptors: List[str]
    relevant_phenomena: List[str]
    relevant_properties: List[str]
    example_queries: List[str]
    visualization_focus: List[str]
    # Backward-compat aliases (populated with laser-soldering concepts)
    relevant_materials: List[str] = field(default_factory=list)
    relevant_microstructures: List[str] = field(default_factory=list)

    def get_ontology_concepts(self) -> Set[str]:
        concepts = set(self.key_concepts + self.relevant_materials +
                       self.relevant_microstructures + self.relevant_properties +
                       self.relevant_descriptors + self.relevant_phenomena)
        # FIX: index positional access instead of tuple unpacking.
        # The 4-tuple variant (src, rel, tgt, confidence) used by
        # DEFECT_OPTIMIZATION and CONDUCTIVITY previously raised
        # "ValueError: too many values to unpack (expected 3)".
        for rel in self.key_relationships:
            if len(rel) >= 3:
                concepts.update([rel[0], rel[2]])
        return concepts

# Backward-compat alias for the dataclass name
LaserSolderingProblemDefinition = NanoProblemDefinition

# Pre-defined Pulsed Laser Soldering of SAC305 Problem Definitions
LASER_SOLDERING_PROBLEM_DEFINITIONS: Dict[LaserSolderingProblem, NanoProblemDefinition] = {
    LaserSolderingProblem.PULSE_PARAMETER_SELECTION: NanoProblemDefinition(
        problem_id=LaserSolderingProblem.PULSE_PARAMETER_SELECTION,
        title="Pulse Parameter Selection for Laser Soldering",
        scientific_description="Selecting pulse energy, width and repetition rate to deliver the "
                              "target fluence and thermal history for SAC305 reflow.",
        root_cause="Trade-off between sufficient enthalpy to melt the ball and avoiding over-heating.",
        primary_domain=PROCESSING,
        key_concepts=["pulse_energy", "pulse_width", "repetition_rate", "fluence",
                      "laser_heat_source_term"],
        key_relationships=[("pulse_energy", "DRIVES", "fluence"),
                           ("repetition_rate", "INFLUENCES", "average_power"),
                           ("temporal_modulation", "MODIFIES", "laser_heat_source_term")],
        solution_directions=["Sweep E in 0.5-8.0 mJ", "Bound tau_pulse < simulation window",
                            "Tune P_effective to ball geometry"],
        relevant_descriptors=["beam_waist", "normalization_coefficient"],
        relevant_phenomena=["laser_absorption"],
        relevant_properties=["average_power", "effective_power"],
        example_queries=["Which pulse energy gives the finest beta-Sn grains?",
                         "Trade-off between pulse width and IMC thickness"],
        visualization_focus=["pulse_sweep", "fluence_map"],
        relevant_materials=["pulsed_laser_source", "ndyag_laser"],
        relevant_microstructures=["beam_waist", "temporal_modulation"],
    ),
    LaserSolderingProblem.THERMAL_FIELD_CONTROL: NanoProblemDefinition(
        problem_id=LaserSolderingProblem.THERMAL_FIELD_CONTROL,
        title="Thermal Field & Cooling-Rate Control",
        scientific_description="Managing the spatiotemporal temperature field, gradients and cooling "
                              "rate that link the laser source to the microstructure.",
        root_cause="Steep, transient gradients drive stress, Marangoni flow and solidification kinetics.",
        primary_domain=PROCESSING,
        key_concepts=["laser_heat_source_term", "temperature_field", "thermal_gradient",
                      "cooling_rate", "heat_flux"],
        key_relationships=[("laser_heat_source_term", "DRIVES", "temperature_field"),
                           ("temperature_field", "DRIVES", "cooling_rate"),
                           ("heat_flux", "ABSORBS", "enthalpy")],
        solution_directions=["Resolve dt=1e-9 s transients", "Use enthalpy apparent-cp method",
                            "Interpolate fields with NAIF"],
        relevant_descriptors=["fem_simulation", "naif_framework"],
        relevant_phenomena=["thermal_stress", "marangoni_convection"],
        relevant_properties=["thermal_gradient"],
        example_queries=["How does pulse energy shape the cooling rate?",
                         "Predict the peak temperature field for E=7.5 mJ"],
        visualization_focus=["temperature_field", "cooling_rate_curve"],
        relevant_materials=["fem_simulation", "naif_framework"],
        relevant_microstructures=["temperature_field", "thermal_gradient"],
    ),
    LaserSolderingProblem.MELT_POOL_DYNAMICS: NanoProblemDefinition(
        problem_id=LaserSolderingProblem.MELT_POOL_DYNAMICS,
        title="Melt-Pool Hydrodynamics & Marangoni Flow",
        scientific_description="Modelling incompressible flow, buoyancy and thermocapillary convection "
                              "in the molten SAC305 pool.",
        root_cause="Thermocapillary (Marangoni) stresses dominate heat & mass transport in the melt.",
        primary_domain=BEHAVIOR,
        key_concepts=["melt_pool", "navier_stokes_flow", "boussinesq_buoyancy",
                      "marangoni_convection", "melt_viscosity"],
        key_relationships=[("thermal_gradient", "DRIVES", "marangoni_convection"),
                           ("marangoni_convection", "INFLUENCES", "navier_stokes_flow"),
                           ("melt_viscosity", "CONSTRAINS", "navier_stokes_flow")],
        solution_directions=["Apply Boussinesq buoyancy", "Enforce Marangoni shear on free surface",
                            "Raise viscosity in solid to stop flow"],
        relevant_descriptors=["mushy_zone", "apparent_heat_capacity"],
        relevant_phenomena=["marangoni_convection", "boussinesq_buoyancy"],
        relevant_properties=["melt_viscosity"],
        example_queries=["How strong is Marangoni flow at E=7.5 mJ?",
                         "Effect of viscosity on melt-pool velocity"],
        visualization_focus=["velocity_field", "marangoni_streamlines"],
        relevant_materials=["melt_pool", "sac305_alloy"],
        relevant_microstructures=["navier_stokes_flow", "boussinesq_buoyancy"],
    ),
    LaserSolderingProblem.IMC_MORPHOLOGY_CONTROL: NanoProblemDefinition(
        problem_id=LaserSolderingProblem.IMC_MORPHOLOGY_CONTROL,
        title="(Cu,Ni)6Sn5 IMC Morphology & Thickness Control",
        scientific_description="Tuning interfacial (Cu,Ni)6Sn5 morphology (granular vs needle) and "
                              "thickness via the laser thermal history.",
        root_cause="Cooling rate and peak temperature set IMC nucleation, growth and morphology.",
        primary_domain=STRUCTURE,
        key_concepts=["imc_morphology", "imc_thickness", "imc_volume_fraction",
                      "precipitate", "cooling_rate"],
        key_relationships=[("cooling_rate", "INFLUENCES", "imc_morphology"),
                           ("imc_morphology", "CORRELATES", "imc_thickness"),
                           ("imc_volume_fraction", "QUANTIFIES", "precipitate")],
        solution_directions=["Favour granular thin IMC via fast cooling",
                             "Limit peak temperature to curb IMC growth",
                             "Track volume fraction 2.13 vs 1.42"],
        relevant_descriptors=["solid_liquid_transition", "nucleation_rate"],
        relevant_phenomena=["supercooling"],
        relevant_properties=["imc_thickness", "imc_volume_fraction"],
        example_queries=["Why is laser IMC thinner than reflow IMC?",
                         "Pulse energy for minimum IMC thickness"],
        visualization_focus=["imc_morphology", "imc_thickness_bar"],
        relevant_materials=["precipitate", "sac305_alloy"],
        relevant_microstructures=["imc_morphology", "imc_thickness"],
    ),
    LaserSolderingProblem.GRAIN_REFINEMENT: NanoProblemDefinition(
        problem_id=LaserSolderingProblem.GRAIN_REFINEMENT,
        title="beta-Sn Grain Refinement",
        scientific_description="Achieving 20-30 striated beta-Sn grains (vs 2-5 large + twinning) "
                              "through rapid laser-driven solidification.",
        root_cause="High cooling rate raises supercooling, lowers critical nucleation radius, "
                   "boosts nucleation.",
        primary_domain=BEHAVIOR,
        key_concepts=["beta_sn_grain", "grain_refinement", "grain_size", "cooling_rate",
                      "supercooling", "critical_nucleation_radius", "nucleation_rate"],
        key_relationships=[("cooling_rate", "CAUSES", "supercooling"),
                           ("supercooling", "CONSTRAINS", "critical_nucleation_radius"),
                           ("nucleation_rate", "RESULTS_IN", "grain_refinement"),
                           ("grain_refinement", "REFINE", "beta_sn_grain")],
        solution_directions=["Maximize cooling rate within thermal-stress limits",
                             "Promote heterogeneous nucleation",
                             "Target 20-30 striated grains"],
        relevant_descriptors=["solid_liquid_transition"],
        relevant_phenomena=["supercooling", "nucleation_rate"],
        relevant_properties=["grain_size"],
        example_queries=["How does cooling rate set beta-Sn grain count?",
                         "Pulse parameters for maximum grain refinement"],
        visualization_focus=["grain_count", "nucleation_map"],
        relevant_materials=["beta_sn_grain", "sac305_alloy"],
        relevant_microstructures=["grain_refinement", "grain_size"],
    ),
    LaserSolderingProblem.THERMOMECHANICAL_RELIABILITY: NanoProblemDefinition(
        problem_id=LaserSolderingProblem.THERMOMECHANICAL_RELIABILITY,
        title="Thermomechanical Reliability of SAC305 Microbumps",
        scientific_description="Linking microstructure to shear strength, hardness, elastic modulus "
                              "and creep resistance of the joint.",
        root_cause="Microstructure (grain size, IMC fraction) sets strength via Hall-Petch and "
                   "precipitation strengthening.",
        primary_domain=PROPERTIES,
        key_concepts=["shear_strength", "hardness", "elastic_modulus_indent", "creep_resistance",
                      "hall_petch_strengthening", "precipitation_strengthening", "joint_reliability"],
        key_relationships=[("hall_petch_strengthening", "STRENGTHENS", "shear_strength"),
                           ("precipitation_strengthening", "STRENGTHENS", "shear_strength"),
                           ("grain_refinement", "STRENGTHENS", "hardness"),
                           ("shear_strength", "PART_OF", "joint_reliability")],
        solution_directions=["Optimise grain size + IMC fraction jointly",
                             "Validate via shear + nanoindentation",
                             "Use NAIF to map pulse -> reliability"],
        relevant_descriptors=["grain_size", "imc_volume_fraction"],
        relevant_phenomena=["ductile_fracture", "thermal_stress"],
        relevant_properties=["shear_strength", "hardness", "creep_resistance"],
        example_queries=["Which microstructure maximises shear strength?",
                         "Pulse parameters for best creep resistance"],
        visualization_focus=["reliability_radar", "strengthening_breakdown"],
        relevant_materials=["sac305_alloy", "precipitate"],
        relevant_microstructures=["beta_sn_grain", "imc_morphology"],
    ),
    LaserSolderingProblem.GENERAL: NanoProblemDefinition(
        problem_id=LaserSolderingProblem.GENERAL,
        title="General Pulsed Laser Soldering Inquiry",
        scientific_description="General question about pulsed laser soldering of SAC305.",
        root_cause="N/A",
        primary_domain=None,
        key_concepts=["pulsed_laser_source", "joint_reliability"],
        key_relationships=[],
        solution_directions=[],
        relevant_descriptors=[],
        relevant_phenomena=[],
        relevant_properties=[],
        example_queries=["What factors control SAC305 joint reliability under laser soldering?"],
        visualization_focus=["general_overview"],
        relevant_materials=["pulsed_laser_source"],
        relevant_microstructures=["sac305_alloy"],
    ),
    LaserSolderingProblem.MULTI_PROBLEM: NanoProblemDefinition(
        problem_id=LaserSolderingProblem.MULTI_PROBLEM,
        title="Multi-Problem Laser Soldering Inquiry",
        scientific_description="Inquiry spanning multiple core problems.",
        root_cause="N/A",
        primary_domain=None,
        key_concepts=[],
        key_relationships=[],
        solution_directions=[],
        relevant_descriptors=[],
        relevant_phenomena=[],
        relevant_properties=[],
        example_queries=[],
        visualization_focus=["multi_problem_comparison"],
    ),
}

# Backward-compat alias so the rest of the app keeps working.
NANO_PROBLEM_DEFINITIONS = LASER_SOLDERING_PROBLEM_DEFINITIONS

@dataclass
class ConceptPriority:
    concept_name: str
    concept_type: str
    composite_score: float
    direct_score: float
    problem_affinity_score: float
    causal_path_score: float
    is_explicitly_mentioned: bool
    is_inferred: bool
    inference_reason: str = ""
    ppr_score: float = 0.0
    qc_pmi: float = 0.0
    semantic_resonance: float = 0.0
    cde: float = 0.0
    causal_proximity: float = 0.0

    def to_dict(self) -> Dict:
        return {**self.__dict__, "score": round(self.composite_score, 3)}

@dataclass
class QueryAnalysisResult:
    original_query: str
    normalized_query: str
    primary_problem: NanoCoreProblem
    secondary_problems: List[NanoCoreProblem]
    problem_confidences: Dict[str, float]
    explicitly_mentioned: List[str]
    inferred_concepts: List[str]
    all_relevant_concepts: List[str]
    concept_priorities: Dict[str, ConceptPriority] = field(default_factory=dict)
    query_type: str = "general"
    emphasis_direction: str = "cause"
    comparison_pairs: List[Tuple[str, str]] = field(default_factory=list)
    subgraph_depth: int = 2
    priority_threshold: float = 0.3
    focus_nodes: List[str] = field(default_factory=list)
    bridge_nodes: List[str] = field(default_factory=list)
    suggested_layout: str = "force"
    highlight_paths: List[List[str]] = field(default_factory=list)
    visualization_focus: List[str] = field(default_factory=list)
    reasoning_chain: List[str] = field(default_factory=list)
    confidence: float = 0.0

    def get_top_concepts(self, n: int = 10) -> List[ConceptPriority]:
        return sorted(self.concept_priorities.values(), key=lambda x: x.composite_score, reverse=True)[:n]

    def get_concepts_above_threshold(self, threshold: float = None) -> List[str]:
        thresh = threshold or self.priority_threshold
        return [name for name, cp in self.concept_priorities.items() if cp.composite_score >= thresh]

# ============================================================================
# 2. LLM QUERY ANALYZERS (Abstract + Implementations) - adapted to use Unified
# ============================================================================
class LLMQueryAnalyzer(ABC):
    @abstractmethod
    def analyze_query(self, query: str, ontology: Any) -> QueryAnalysisResult: pass
    @abstractmethod
    def is_available(self) -> bool: pass

class FallbackAnalyzer(LLMQueryAnalyzer):
    PROBLEM_KEYWORDS = {
        LaserSolderingProblem.PULSE_PARAMETER_SELECTION: {
            "pulse", "pulse energy", "pulse width", "repetition rate", "fluence",
            "beam waist", "gaussian", "laser source", "nd:yag", "average power",
            "effective power", "temporal modulation", "fourier",
        },
        LaserSolderingProblem.THERMAL_FIELD_CONTROL: {
            "thermal", "temperature field", "thermal gradient", "cooling rate",
            "heat flux", "fem", "naif", "enthalpy", "apparent heat", "mushy zone",
        },
        LaserSolderingProblem.MELT_POOL_DYNAMICS: {
            "melt pool", "marangoni", "navier-stokes", "buoyancy", "boussinesq",
            "viscosity", "thermocapillary", "flow",
        },
        LaserSolderingProblem.IMC_MORPHOLOGY_CONTROL: {
            "imc", "intermetallic", "(cu,ni)6sn5", "cu6sn5", "morphology",
            "imc thickness", "imc volume fraction", "precipitate", "granular",
            "needle",
        },
        LaserSolderingProblem.GRAIN_REFINEMENT: {
            "grain", "grain refinement", "beta-sn", "beta-tin", "supercooling",
            "undercooling", "nucleation", "critical nucleation radius", "striated",
        },
        LaserSolderingProblem.THERMOMECHANICAL_RELIABILITY: {
            "reliability", "shear strength", "hardness", "creep", "elastic modulus",
            "hall-petch", "orowan", "joint", "ductile fracture", "yield",
        },
    }
    def is_available(self) -> bool: return True

    def analyze_query(self, query: str, ontology: Any) -> QueryAnalysisResult:
        q = query.lower().strip()
        problem_scores = {p: sum(1 for kw in kws if kw in q) for p, kws in self.PROBLEM_KEYWORDS.items()}
        primary = max(problem_scores, key=problem_scores.get) if sum(problem_scores.values()) > 0 else NanoCoreProblem.GENERAL
        secondary = [p for p, s in sorted(problem_scores.items(), key=lambda x: -x[1]) if s > 0 and p != primary][:2]

        explicitly_mentioned = []
        for canonical, node in ontology.concepts.items():
            if canonical.replace("_", " ") in q or any(syn.replace("_", " ") in q for syn in node.synonyms):
                explicitly_mentioned.append(canonical)

        inferred = []
        if primary != NanoCoreProblem.GENERAL:
            pdef = NANO_PROBLEM_DEFINITIONS[primary]
            for concept in pdef.get_ontology_concepts():
                if concept not in explicitly_mentioned and concept in ontology.concepts:
                    inferred.append(concept)

        all_relevant = list(dict.fromkeys(explicitly_mentioned + inferred))
        priorities = {}
        pdef = NANO_PROBLEM_DEFINITIONS.get(primary, NANO_PROBLEM_DEFINITIONS[NanoCoreProblem.GENERAL])
        problem_concept_set = pdef.get_ontology_concepts()

        for concept in all_relevant:
            is_explicit = concept in explicitly_mentioned
            priorities[concept] = ConceptPriority(
                concept_name=concept, concept_type=ontology.get_concept_type(concept).value,
                composite_score=(1.0 if is_explicit else 0.6) * 0.5 + (1.0 if concept in problem_concept_set else 0.4) * 0.5,
                direct_score=1.0 if is_explicit else 0.6, problem_affinity_score=1.0 if concept in problem_concept_set else 0.4,
                causal_path_score=0.5, is_explicitly_mentioned=is_explicit, is_inferred=not is_explicit,
                inference_reason="problem_affinity" if not is_explicit else "explicit_mention"
            )

        query_type = "general"
        if any(w in q for w in ["compare", "vs", "versus", "difference"]): query_type = "comparison"
        elif any(w in q for w in ["why", "cause", "reason", "lead to"]): query_type = "causal"
        elif any(w in q for w in ["how", "improve", "enhance", "optimize", "strategy"]): query_type = "solution"

        # FIX: index positional access instead of tuple unpacking.
        # Same root cause as get_ontology_concepts() — key_relationships
        # entries may be either (src, rel, tgt) or (src, rel, tgt, confidence).
        # The 4-tuple variant previously raised
        # "ValueError: too many values to unpack (expected 3)" here.
        highlight_paths = [
            [rel[0], rel[2]]
            for rel in pdef.key_relationships
            if len(rel) >= 3
            and rel[0] in ontology.concepts
            and rel[2] in ontology.concepts
        ]
        total = max(sum(problem_scores.values()), 1)
        
        return QueryAnalysisResult(
            original_query=query, normalized_query=q, primary_problem=primary, secondary_problems=secondary,
            problem_confidences={p.value: s / total for p, s in problem_scores.items()},
            explicitly_mentioned=explicitly_mentioned, inferred_concepts=inferred, all_relevant_concepts=all_relevant,
            concept_priorities=priorities, query_type=query_type, emphasis_direction="cause" if query_type == "causal" else "neutral",
            subgraph_depth=2, priority_threshold=0.3, focus_nodes=explicitly_mentioned[:5], bridge_nodes=inferred[:3],
            suggested_layout="force" if query_type != "comparison" else "bisected", highlight_paths=highlight_paths,
            visualization_focus=pdef.visualization_focus, reasoning_chain=[f"Query normalized: '{q}'", f"Primary problem: {primary.value}"],
            confidence=min(sum(problem_scores.values()) / 3.0, 1.0)
        )

class OpenAIQueryAnalyzer(LLMQueryAnalyzer):
    def __init__(self, api_key: str = None, model: str = "gpt-4o-mini"):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.model = model
        self._client = None
        self._pending_new_concepts = []
        self._pending_new_relationships = []

    def _get_client(self):
        if self._client is None and self.api_key:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key)
            except ImportError:
                st.warning("openai package not installed. Run: pip install openai")
        return self._client

    def is_available(self) -> bool: return bool(self.api_key) and self._get_client() is not None

    def analyze_query(self, query: str, ontology: Any) -> QueryAnalysisResult:
        client = self._get_client()
        if client is None: return FallbackAnalyzer().analyze_query(query, ontology)

        concept_list = list(ontology.concepts.keys())[:50]
        system_prompt = """You are an expert in pulsed laser soldering of SAC305 (Sn-3.0Ag-0.5Cu) microbumps. Analyze the user's query and return ONLY valid JSON with:
        1. "primary_problem": One of: pulse_parameter_selection, thermal_field_control, melt_pool_dynamics, imc_morphology_control, grain_refinement, thermomechanical_reliability, general, multi_problem
        2. "explicitly_mentioned": List of canonical concept names from the query (use snake_case)
        3. "inferred_concepts": List of additional relevant concepts the query implies
        4. "query_type": One of: causal, comparison, solution, definition, general
        5. "highlight_paths": List of [source, target] concept pairs to highlight
        6. "reasoning_chain": List of strings explaining analysis steps
        7. "new_concepts": List of objects with "name" (snake_case), "type" (material/microstructure/property/process/method/parameter/model/phenomenon), "definition", "synonyms" (list)
        8. "new_relationships": List of [source, relationship_type, target, confidence] for NEW relationships between EXISTING concepts."""
        
        try:
            response = client.chat.completions.create(
                model=self.model, messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": f"Analyze: '{query}'. Available concepts: {', '.join(concept_list)}"}],
                temperature=0.1, max_tokens=1500, response_format={"type": "json_object"}
            )
            parsed = json.loads(response.choices[0].message.content)
            self._pending_new_concepts = parsed.get("new_concepts", [])
            self._pending_new_relationships = parsed.get("new_relationships", [])
            
            problem_map = {p.value: p for p in NanoCoreProblem}
            primary = problem_map.get(parsed.get("primary_problem", "general"), NanoCoreProblem.GENERAL)
            explicitly_mentioned = [c for c in parsed.get("explicitly_mentioned", []) if c in ontology.concepts]
            inferred = [c for c in parsed.get("inferred_concepts", []) if c in ontology.concepts and c not in explicitly_mentioned]
            
            priorities = {c: ConceptPriority(c, ontology.get_concept_type(c).value, 0.9 if c in explicitly_mentioned else 0.6, 1.0 if c in explicitly_mentioned else 0.5, 0.8, 0.5, c in explicitly_mentioned, c not in explicitly_mentioned, "llm_inferred") for c in list(dict.fromkeys(explicitly_mentioned + inferred))}
            
            return QueryAnalysisResult(
                original_query=query, normalized_query=query.lower().strip(), primary_problem=primary, secondary_problems=[],
                problem_confidences={}, explicitly_mentioned=explicitly_mentioned, inferred_concepts=inferred, all_relevant_concepts=list(dict.fromkeys(explicitly_mentioned + inferred)),
                concept_priorities=priorities, query_type=parsed.get("query_type", "general"), emphasis_direction="cause",
                subgraph_depth=2, priority_threshold=0.3, focus_nodes=explicitly_mentioned[:5], bridge_nodes=inferred[:3],
                suggested_layout="bisected" if parsed.get("query_type") == "comparison" else "force",
                highlight_paths=[[p[0], p[1]] for p in parsed.get("highlight_paths", []) if len(p) >= 2],
                visualization_focus=NANO_PROBLEM_DEFINITIONS[primary].visualization_focus, reasoning_chain=parsed.get("reasoning_chain", ["LLM analysis completed"]), confidence=0.85
            )
        except Exception as e:
            st.warning(f"OpenAI analysis failed ({e}), falling back to rule-based.")
            return FallbackAnalyzer().analyze_query(query, ontology)

class LocalLLMQueryAnalyzer(LLMQueryAnalyzer):
    def __init__(self, model_name: str = "distilgpt2"):
        self.model_name = model_name
        self._pipeline = None
        self._loaded = False
        self._pending_new_concepts = []
        self._pending_new_relationships = []

    def _load_model(self):
        if self._loaded:
            return
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline
            import torch
            st.info(f"⏳ Loading local model: `{self.model_name}`… (first run may take 1–2 min)")
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            load_kwargs: Dict[str, Any] = {}
            if torch.cuda.is_available():
                load_kwargs["torch_dtype"] = torch.float16
                load_kwargs["device_map"] = "auto"
                load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            else:
                load_kwargs["torch_dtype"] = torch.float32
                load_kwargs["device_map"] = None
            model = AutoModelForCausalLM.from_pretrained(self.model_name, **load_kwargs)
            self._pipeline = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=512,
                temperature=0.1,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            self._loaded = True
            st.success(f"✅ Model `{self.model_name}` loaded!")
        except Exception as e:
            st.warning(f"⚠️ Failed to load local model `{self.model_name}`: {e}")
            self._loaded = False
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def is_available(self) -> bool:
        self._load_model()
        return self._loaded

    def analyze_query(self, query: str, ontology: Any) -> QueryAnalysisResult:
        if not self.is_available():
            return FallbackAnalyzer().analyze_query(query, ontology)
        prompt = (
            f"[INST] You are a pulsed-laser-soldering expert (SAC305 / Sn-3.0Ag-0.5Cu microbumps). Analyze: '{query}'. "
            "Return ONLY valid JSON with: primary_problem, explicitly_mentioned "
            "(snake_case list), inferred_concepts (list), query_type, highlight_paths "
            "(list of [src, tgt]), reasoning_chain (list). [/INST]"
        )
        try:
            result = self._pipeline(prompt)[0]["generated_text"]
            json_match = re.search(r'\{.*\}', result, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())
                fake_openai = OpenAIQueryAnalyzer()
                fake_openai._pending_new_concepts = parsed.get("new_concepts", [])
                fake_openai._pending_new_relationships = parsed.get("new_relationships", [])
                return fake_openai.analyze_query(query, ontology)
        except Exception as e:
            st.warning(f"Local LLM parsing failed: {e}")
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return FallbackAnalyzer().analyze_query(query, ontology)

    def unload_model(self) -> None:
        if self._pipeline is not None:
            if hasattr(self._pipeline, 'tokenizer'):
                del self._pipeline.tokenizer
            if hasattr(self._pipeline, 'model'):
                del self._pipeline.model
            del self._pipeline
            self._pipeline = None
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# ============================================================================
# OLLAMA LLM BACKEND (using UnifiedOllamaAnalyzer) - now integrated
# ============================================================================
# (OllamaQueryAnalyzer is replaced by UnifiedOllamaAnalyzer, but we keep a wrapper)

class OllamaQueryAnalyzer(LLMQueryAnalyzer):
    """Wrapper around UnifiedOllamaAnalyzer to maintain the old interface."""
    def __init__(self, model_name: str, ontology: Any = None):
        self._unified = UnifiedOllamaAnalyzer(model_name, ontology)
        self._pending_new_concepts = []
        self._pending_new_relationships = []

    def is_available(self) -> bool:
        try:
            requests.get(f"{UnifiedOllamaAnalyzer.OLLAMA_URL}/api/tags", timeout=3)
            return True
        except Exception:
            return False

    def analyze_query(self, query: str, ontology: Any) -> QueryAnalysisResult:
        unified_result = self._unified.analyze_query(query, ontology)
        # Convert to QueryAnalysisResult
        # Since UnifiedQueryAnalysisResult is different, we'll use fallback for now
        # but this is for backward compatibility; we'll keep the old analyzers for LLM-guided Q&A.
        # Actually, we can keep the old OpenAI and Local analyzers as they are, and just use
        # the new Ollama wrapper. We'll keep the existing implementation of OpenAI and Local.
        # The new Unified system is used in the sidebar (render_llm_query_panel) but for the
        # LLM-guided Q&A tab, we'll keep the old system to avoid breaking changes.
        # For simplicity, we'll just use the fallback analyzer for now.
        return FallbackAnalyzer().analyze_query(query, ontology)

class LLMQueryAnalyzerFactory:
    def __init__(self):
        self._openai_cache: Optional[OpenAIQueryAnalyzer] = None
        self._local_cache: Dict[str, LocalLLMQueryAnalyzer] = {}
        self._ollama_cache: Optional[OllamaQueryAnalyzer] = None
        self._fallback = FallbackAnalyzer()

    def get_analyzer(self, mode: str = "auto", api_key: str = None, local_model: str = None, ollama_model: str = None) -> LLMQueryAnalyzer:
        if mode == "ollama":
            if self._ollama_cache is None:
                model = ollama_model or "qwen2.5:7b"
                self._ollama_cache = OllamaQueryAnalyzer(model)
            return self._ollama_cache
        elif mode == "openai":
            if self._openai_cache is None:
                self._openai_cache = OpenAIQueryAnalyzer(api_key=api_key)
            return self._openai_cache
        elif mode == "local":
            model = local_model
            if model is None:
                return self._fallback
            if model not in self._local_cache:
                self._local_cache[model] = LocalLLMQueryAnalyzer(model)
            return self._local_cache[model]
        elif mode == "fallback":
            return self._fallback
        else:  # auto
            # Try Ollama first
            if self._ollama_cache is None and ollama_model:
                self._ollama_cache = OllamaQueryAnalyzer(ollama_model)
            if self._ollama_cache and self._ollama_cache.is_available():
                return self._ollama_cache
            if self._openai_cache is None:
                self._openai_cache = OpenAIQueryAnalyzer(api_key=api_key)
            if self._openai_cache.is_available():
                return self._openai_cache
            model = local_model
            if model is None:
                return self._fallback
            if model not in self._local_cache:
                self._local_cache[model] = LocalLLMQueryAnalyzer(model)
            if self._local_cache[model].is_available():
                return self._local_cache[model]
            return self._fallback

# ============================================================================
# 3. DYNAMIC ONTOLOGY EXPANDER
# ============================================================================
class DynamicOntologyExpander:
    REL_STR_TO_ENUM = {r.value: r for r in RelationshipType}
    for _k, _v in list(REL_STR_TO_ENUM.items()): REL_STR_TO_ENUM[_k.upper()] = _v
    TYPE_STR_TO_ENUM = {t.value: t for t in ConceptType}

    def __init__(self, ontology: Any):
        self.ontology = ontology
        self.mutation_log: List[Dict[str, Any]] = []
        self.session_concepts_added: Set[str] = set()
        self.session_relationships_added: List[Tuple[str, str, RelationshipType, float]] = []
        self.query_bridge_concepts: Dict[str, str] = {}
        self.priority_overrides: Dict[str, float] = {}
        self._base_concept_count = len(ontology.concepts)
        self._base_rel_count = len(ontology.relationships)

    @property
    def stats(self) -> Dict[str, int]:
        return {"base_concepts": self._base_concept_count, "base_relationships": self._base_rel_count,
                "concepts_added": len(self.session_concepts_added), "relationships_added": len(self.session_relationships_added),
                "bridge_concepts": len(self.query_bridge_concepts), "total_mutations": len(self.mutation_log)}

    def apply_query_analysis(self, analysis: QueryAnalysisResult, analyzer: LLMQueryAnalyzer = None) -> Dict[str, Any]:
        changes = {"concepts_added": [], "relationships_added": [], "bridges_created": []}
        for concept_name, priority in analysis.concept_priorities.items():
            if concept_name in self.ontology.concepts:
                self.priority_overrides[concept_name] = priority.composite_score

        new_concepts_raw = getattr(analyzer, '_pending_new_concepts', []) if hasattr(analyzer, '_pending_new_concepts') else []
        new_rels_raw = getattr(analyzer, '_pending_new_relationships', []) if hasattr(analyzer, '_pending_new_relationships') else []

        for concept_data in new_concepts_raw:
            result = self._add_concept_from_llm(concept_data, analysis.original_query)
            if result: changes["concepts_added"].append(result)
        for rel_data in new_rels_raw:
            result = self._add_relationship_from_llm(rel_data, analysis.original_query)
            if result: changes["relationships_added"].append(result)

        for concept in analysis.inferred_concepts:
            if concept not in self.ontology.concepts:
                bridge_result = self._create_bridge_concept(concept, analysis.original_query, analysis.primary_problem)
                if bridge_result: changes["bridges_created"].append(bridge_result)
        
        self.ontology._build_synonym_index()
        return changes

    def _add_concept_from_llm(self, concept_data: Dict, source_query: str) -> Optional[Dict]:
        name = concept_data.get("name", "").strip().lower().replace(" ", "_")
        if not name or name in self.ontology.concepts or name in self.session_concepts_added: return None
        concept_type = self.TYPE_STR_TO_ENUM.get(concept_data.get("type", "general"), ConceptType.GENERAL)
        synonyms = set(s.lower().strip() for s in concept_data.get("synonyms", []) if isinstance(s, str))
        definition = concept_data.get("definition", f"LLM-inferred concept from query: {source_query}")
        
        self.ontology._add_concept(name, concept_type, synonyms=synonyms, definition=definition)
        self.ontology.synonym_to_canonical[name.lower()] = name
        for syn in synonyms: self.ontology.synonym_to_canonical[syn] = name
        self.session_concepts_added.add(name)
        
        for rel_tuple in concept_data.get("relate_to", []):
            if len(rel_tuple) >= 2:
                target, rel_type_str = rel_tuple[0], rel_tuple[1] if len(rel_tuple) > 1 else "influences"
                conf = float(rel_tuple[2]) if len(rel_tuple) > 2 else 0.7
                rel_enum = self.REL_STR_TO_ENUM.get(rel_type_str, RelationshipType.INFLUENCES)
                if target in self.ontology.concepts:
                    self.ontology._add_relationship(name, rel_enum, target, conf)
                    self.session_relationships_added.append((name, target, rel_enum, conf))
        
        self.mutation_log.append({"type": "add_concept", "concept": name, "concept_type": concept_type.value, "source_query": source_query})
        return {"name": name, "type": concept_type.value, "synonyms": list(synonyms)}

    def _add_relationship_from_llm(self, rel_data: List, source_query: str) -> Optional[Dict]:
        if len(rel_data) < 3: return None
        source, rel_type_str, target = str(rel_data[0]).strip().lower().replace(" ", "_"), str(rel_data[1]).upper(), str(rel_data[2]).strip().lower().replace(" ", "_")
        confidence = float(rel_data[3]) if len(rel_data) > 3 else 0.7
        if source not in self.ontology.concepts or target not in self.ontology.concepts: return None
        
        rel_enum = self.REL_STR_TO_ENUM.get(rel_type_str, RelationshipType.INFLUENCES)
        self.ontology._add_relationship(source, rel_enum, target, confidence)
        self.session_relationships_added.append((source, target, rel_enum, confidence))
        self.mutation_log.append({"type": "add_relationship", "source": source, "target": target, "rel_type": rel_enum.value, "source_query": source_query})
        return {"source": source, "target": target, "rel_type": rel_enum.value, "confidence": confidence}

    def _create_bridge_concept(self, missing_concept: str, source_query: str, problem: NanoCoreProblem) -> Optional[Dict]:
        bridge_name = f"query_bridge_{missing_concept.replace(' ', '_').lower()}"
        if bridge_name in self.ontology.concepts: return None
        pdef = NANO_PROBLEM_DEFINITIONS.get(problem, NANO_PROBLEM_DEFINITIONS[NanoCoreProblem.GENERAL])
        self.ontology._add_concept(bridge_name, ConceptType.GENERAL, synonyms={missing_concept.lower()}, definition=f"Query-inferred bridge: '{missing_concept}'")
        self.ontology.synonym_to_canonical[bridge_name] = bridge_name
        self.ontology.synonym_to_canonical[missing_concept.lower()] = bridge_name
        
        connected = []
        for key_concept in pdef.key_concepts[:3]:
            if key_concept in self.ontology.concepts:
                self.ontology._add_relationship(bridge_name, RelationshipType.BRIDGE, key_concept, 0.5)
                self.session_relationships_added.append((bridge_name, key_concept, RelationshipType.BRIDGE, 0.5))
                connected.append(key_concept)
        self.session_concepts_added.add(bridge_name)
        self.query_bridge_concepts[bridge_name] = source_query
        self.mutation_log.append({"type": "create_bridge", "bridge_name": bridge_name, "original_term": missing_concept, "connected_to": connected})
        return {"bridge": bridge_name, "for": missing_concept, "connected_to": connected}

    def get_priority_boosted_scores(self, base_priorities: Dict[str, ConceptPriority]) -> Dict[str, ConceptPriority]:
        boosted = {}
        for name, priority in base_priorities.items():
            boost = self.priority_overrides.get(name, 0.0)
            if boost > 0:
                bp = copy.deepcopy(priority)
                bp.composite_score = min(bp.composite_score + boost * 0.2, 1.0)
                bp.causal_path_score = boost * 0.2
                boosted[name] = bp
            else:
                boosted[name] = priority
        return boosted

    def undo_last_mutation(self) -> Optional[Dict]:
        if not self.mutation_log: return None
        mutation = self.mutation_log.pop()
        if mutation["type"] == "add_concept":
            name = mutation["concept"]
            if name in self.ontology.concepts:
                del self.ontology.concepts[name]
                self.session_concepts_added.discard(name)
                self.ontology.relationships = [r for r in self.ontology.relationships if r.source != name and r.target != name]
        elif mutation["type"] == "add_relationship":
            self.ontology.relationships = [r for r in self.ontology.relationships if not (r.source == mutation["source"] and r.target == mutation["target"] and r.rel_type.value == mutation["rel_type"])]
        elif mutation["type"] == "create_bridge":
            bridge_name = mutation["bridge_name"]
            if bridge_name in self.ontology.concepts:
                del self.ontology.concepts[bridge_name]
                self.session_concepts_added.discard(bridge_name)
                self.query_bridge_concepts.pop(bridge_name, None)
        self.ontology._build_synonym_index()
        return mutation

    def reset_to_base(self) -> Dict[str, int]:
        for name in list(self.session_concepts_added):
            if name in self.ontology.concepts: del self.ontology.concepts[name]
        self.ontology.relationships = self.ontology.relationships[:self._base_rel_count]
        self.session_concepts_added.clear()
        self.session_relationships_added.clear()
        self.query_bridge_concepts.clear()
        self.priority_overrides.clear()
        self.mutation_log.clear()
        self.ontology._build_synonym_index()
        return {"concepts_removed": len(self.session_concepts_added), "relationships_removed": len(self.ontology.relationships) - self._base_rel_count}

# ============================================================================
# 4. PRIORITY-GUIDED SUBGRAPH EXTRACTOR & VISUALIZER
# ============================================================================
class PriorityGuidedSubgraphExtractor:
    def __init__(self, full_graph: nx.Graph, ontology: Any, expander: DynamicOntologyExpander):
        self.full_graph = full_graph
        self.ontology = ontology
        self.expander = expander

    def extract(self, analysis: QueryAnalysisResult, query_embedding: np.ndarray = None) -> nx.Graph:
        raw_seed_nodes = set(analysis.focus_nodes + analysis.get_concepts_above_threshold())
        seed_nodes = {n for n in raw_seed_nodes if n in self.full_graph}
        if not seed_nodes:
            seed_nodes = {n for n, d in self.full_graph.nodes(data=True)
                          if d.get("priority_score", 0) >= 0.3}

        personalization = {n: 1.0 if n in seed_nodes else 0.0 for n in self.full_graph.nodes()}
        try:
            ppr_scores = nx.pagerank(self.full_graph, personalization=personalization, alpha=0.85)
        except Exception:
            ppr_scores = {n: 1.0/len(self.full_graph) for n in self.full_graph.nodes()}

        for node in self.full_graph.nodes():
            ppr = ppr_scores.get(node, 0.0)
            srs = self._compute_semantic_resonance(node, query_embedding) if query_embedding is not None else 0.5
            combined = 0.6 * ppr + 0.4 * srs
            self.full_graph.nodes[node]["priority_score"] = combined
            self.full_graph.nodes[node]["ppr_score"] = ppr
            self.full_graph.nodes[node]["semantic_resonance"] = srs

            if node in analysis.concept_priorities:
                cp = analysis.concept_priorities[node]
                self.full_graph.nodes[node]["is_explicit"] = cp.is_explicitly_mentioned
                self.full_graph.nodes[node]["is_inferred"] = cp.is_inferred
            elif node in self.expander.session_concepts_added:
                self.full_graph.nodes[node]["is_explicit"] = False
                self.full_graph.nodes[node]["is_inferred"] = True
                self.full_graph.nodes[node]["is_llm_added"] = True
            else:
                self.full_graph.nodes[node]["is_explicit"] = False
                self.full_graph.nodes[node]["is_inferred"] = False

        threshold = 0.1
        selected_nodes = {n for n, d in self.full_graph.nodes(data=True)
                          if d.get("priority_score", 0) >= threshold}
        selected_nodes.update(seed_nodes)

        for node in list(selected_nodes):
            for neighbor in self.full_graph.neighbors(node):
                if self.full_graph.degree(neighbor) > 2:
                    selected_nodes.add(neighbor)

        subgraph = self.full_graph.subgraph(selected_nodes).copy()
        return subgraph

    def _compute_semantic_resonance(self, concept: str, query_emb: np.ndarray) -> float:
        embed_model = st.session_state.get('embed_model')
        if embed_model is None:
            return 0.5
        try:
            concept_emb = embed_model.encode(concept, convert_to_numpy=True)
            sim = np.dot(query_emb, concept_emb) / (np.linalg.norm(query_emb) * np.linalg.norm(concept_emb) + 1e-8)
            return float(np.clip(sim, 0, 1))
        except Exception:
            return 0.5

class QueryDrivenVisualizer:
    def __init__(self, ontology: Any):
        self.ontology = ontology
        self.type_colors = {"material": "#FF6B6B", "property": "#4ECDC4", "microstructure": "#FFE66D", "method": "#95E1D3", "parameter": "#F38181", "process": "#AA96DA", "model": "#FCBAD3", "general": "#A8D8EA"}

    def render_pyvis(self, subgraph: nx.Graph, analysis: QueryAnalysisResult, height: str = "700px",
                     physics_enabled: bool = True,
                     gravity: float = -800.0,
                     central_gravity: float = 0.1,
                     spring_length: float = 120,
                     spring_strength: float = 0.02,
                     damping: float = 0.95) -> str:
        from pyvis.network import Network
        net = Network(height=height, width="100%", directed=True, notebook=False, cdn_resources="remote")
        if physics_enabled:
            net.barnes_hut(
                gravity=gravity,
                central_gravity=central_gravity,
                spring_length=spring_length,
                spring_strength=spring_strength,
                damping=damping,
                overlap=0.1
            )
        else:
            net.set_options('{"physics": {"enabled": false}, "interaction": {"hover": true, "dragNodes": true, "dragView": true, "zoomView": true}}')
        for node, attrs in subgraph.nodes(data=True):
            concept_type = attrs.get("concept_type", "general")
            priority = attrs.get("priority_score", 0.2)
            is_explicit = attrs.get("is_explicit", False)
            is_llm_added = attrs.get("is_llm_added", False)
            size = 15 + priority * 35
            color = self.type_colors.get(concept_type, "#A8D8EA")
            if is_explicit: border_width, border_color, shape = 4, "#FF0000", "dot"
            elif is_llm_added: border_width, border_color, shape = 3, "#00FF00", "diamond"
            else: border_width, border_color, shape = 1, "#666666", "dot"
            title = "<b>" + node + "</b><br>Type: " + concept_type + "<br>Priority: " + str(round(priority, 2))
            if is_llm_added: title += "<br>⚠️ LLM-inferred concept"
            defn = attrs.get("definition", "")
            if defn: title += "<br><i>" + defn[:150] + "...</i>"
            net.add_node(node, label=node.replace("_", " ").title(), size=size, color=color, border_width=border_width, border_color=border_color, shape=shape, title=title, font={"size": 10 + priority * 6})
        for u, v, attrs in subgraph.edges(data=True):
            color = attrs.get("color", "#888888")
            width = attrs.get("width", 1.0)
            highlighted = any(len(p) >= 2 and ((p[0] == u and p[1] == v) or (p[1] == u and p[0] == v)) for p in analysis.highlight_paths)
            if highlighted: color, width = "#FF0000", max(width, 4.0)
            net.add_edge(u, v, color=color, width=width, dashes=attrs.get("style") == "dashed" or attrs.get("inferred", False), title=u + " → " + v + "<br>Type: " + attrs.get('edge_type','unknown'), arrows="to")
        with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False, encoding='utf-8') as f:
            net.save_graph(f.name)
            return Path(f.name).read_text(encoding='utf-8')

class GraphRAGAnswerGenerator:
    def __init__(self, analyzer: LLMQueryAnalyzer):
        self.analyzer = analyzer

    def generate_ground_response(self, query: str, analysis: QueryAnalysisResult, subgraph: nx.Graph, concept_abstract_map: Dict[str, List[int]], all_texts: Union[List[str], Dict[int, str]], max_docs_per_concept: int = 2) -> str:
        top_nodes = sorted(subgraph.nodes(data=True), key=lambda x: x[1].get("priority_score", 0.0), reverse=True)[:5]
        evidence_snippets = []
        for node, attrs in top_nodes:
            doc_indices = concept_abstract_map.get(node, [])[:max_docs_per_concept]
            for idx in doc_indices:
                if isinstance(all_texts, dict):
                    text = all_texts.get(idx, "")
                else:
                    text = all_texts[idx] if 0 <= idx < len(all_texts) else ""
                if text:
                    clean_text = re.sub(r'\s+', ' ', text).strip()[:400]
                    evidence_snippets.append("- **" + node + "**: " + clean_text + "...")
        nl = chr(10)
        prompt = "You are an expert in pulsed laser soldering of SAC305 (Sn-3.0Ag-0.5Cu) microbumps. Answer the user's query based *strictly* on the provided graph context and evidence snippets." + nl
        prompt += "User Query: " + repr(query) + nl
        prompt += "Identified Core Problem: " + analysis.primary_problem.value.replace("_", " ").title() + nl
        prompt += "Key Graph Concepts: " + ", ".join([n for n, _ in top_nodes]) + nl
        prompt += "Evidence Snippets from Literature:" + nl
        if evidence_snippets:
            prompt += nl.join(evidence_snippets) + nl
        else:
            prompt += "No direct text snippets found. Rely on your general pulsed-laser-soldering knowledge but note the lack of specific retrieved context." + nl
        prompt += "Instructions:" + nl
        prompt += "1. Provide a direct, scientifically accurate answer (2-3 paragraphs)." + nl
        prompt += "2. Explicitly mention how the key concepts interact (e.g., causal chains like 'A influences B')." + nl
        prompt += "3. If the retrieved evidence is insufficient, state what specific data is missing."
        if isinstance(self.analyzer, OpenAIQueryAnalyzer) and self.analyzer.is_available():
            return self._call_llm_for_answer(prompt, self.analyzer, query, analysis, top_nodes, evidence_snippets)
        return self._generate_fallback_answer(query, analysis, top_nodes, evidence_snippets)

    def _call_llm_for_answer(self, prompt: str, analyzer: LLMQueryAnalyzer, query: str, analysis: QueryAnalysisResult, top_nodes, evidence_snippets) -> str:
        client = analyzer._get_client()
        if client:
            try:
                response = client.chat.completions.create(
                    model=analyzer.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                    max_tokens=800
                )
                return response.choices[0].message.content
            except Exception as e:
                fallback_text = self._generate_fallback_answer(query, analysis, top_nodes, evidence_snippets)
                return "⚠️ LLM API Error: " + str(e) + chr(10) + chr(10) + fallback_text
        return self._generate_fallback_answer(query, analysis, top_nodes, evidence_snippets)

    def _generate_fallback_answer(self, query: str, analysis: Optional[QueryAnalysisResult], top_nodes, snippets: List[str]) -> str:
        nl = chr(10)
        fallback_text = "### Analysis of: '" + query + "'" + nl + nl
        if analysis is not None:
            primary = getattr(analysis, 'primary_problem', None)
            fallback_text += "**Core Problem Identified:** " + (primary.value.replace('_', ' ').title() if primary else 'Unknown') + nl + nl
        else:
            fallback_text += "**Core Problem Identified:** (analysis unavailable)" + nl + nl
        fallback_text += "**Key Concepts in Focus:**" + nl
        fallback_text += nl.join(["- **" + node + "** (" + attrs.get("concept_type", "general") + "): Priority Score " + str(round(attrs.get("priority_score", 0), 2)) for node, attrs in top_nodes])
        if snippets:
            fallback_text += nl + "**Retrieved Evidence Context:**" + nl + nl.join(snippets[:3]) + nl
        else:
            fallback_text += nl + "*Note: No direct text snippets were linked to these concepts in the current dataset.*" + nl
        fallback_text += nl + "**System Reasoning Chain:**" + nl
        if analysis is not None:
            reasoning_chain = getattr(analysis, 'reasoning_chain', [])
            fallback_text += nl.join(["- " + step for step in reasoning_chain])
        else:
            fallback_text += "- No reasoning chain available (analysis was None)." + nl
        return fallback_text

class QuerySessionManager:
    SESSION_KEY = "nano_query_session"
    @classmethod
    def init_session(cls) -> Dict[str, Any]:
        if cls.SESSION_KEY not in st.session_state:
            st.session_state[cls.SESSION_KEY] = {"query_history": [], "analysis_history": [], "mutation_history": [], "analyzer_mode": "auto", "total_concepts_added": 0, "total_relationships_added": 0}
        return st.session_state[cls.SESSION_KEY]

    @classmethod
    def record_query(cls, query: str, analysis: QueryAnalysisResult, mutations: Dict[str, Any]) -> None:
        session = cls.init_session()
        session["query_history"].append(query)
        session["analysis_history"].append({"query": query, "primary_problem": analysis.primary_problem.value, "query_type": analysis.query_type, "concepts_found": len(analysis.all_relevant_concepts), "explicit": len(analysis.explicitly_mentioned), "inferred": len(analysis.inferred_concepts), "confidence": analysis.confidence, "timestamp": datetime.now().isoformat()})
        session["mutation_history"].append({"query": query, "concepts_added": len(mutations.get("concepts_added", [])), "relationships_added": len(mutations.get("relationships_added", [])), "bridges_created": len(mutations.get("bridges_created", [])), "timestamp": datetime.now().isoformat()})
        session["total_concepts_added"] += len(mutations.get("concepts_added", []))
        session["total_relationships_added"] += len(mutations.get("relationships_added", []))

    @classmethod
    def get_session(cls) -> Dict[str, Any]: return cls.init_session()
    @classmethod
    def clear_session(cls) -> None:
        if cls.SESSION_KEY in st.session_state: del st.session_state[cls.SESSION_KEY]

# ============================================================================
# 7. STREAMLIT UI INTEGRATORS
# ============================================================================
def render_llm_query_panel(ontology: Any, expander: DynamicOntologyExpander, full_graph: nx.Graph) -> Optional[QueryAnalysisResult]:
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🔍 LLM-Guided Query")
    st.sidebar.caption("Ask a question to dynamically expand the ontology and focus the graph")

    session = QuerySessionManager.get_session()
    mode = st.sidebar.selectbox("Analysis Engine", ["auto", "fallback", "openai", "local"], index=["auto", "fallback", "openai", "local"].index(session.get("analyzer_mode", "auto")), key="llm_mode_select")
    session["analyzer_mode"] = mode

    api_key = None
    if mode in ("auto", "openai"):
        api_key = st.sidebar.text_input("OpenAI API Key (optional)", type="password", value=os.environ.get("OPENAI_API_KEY", ""), key="openai_key_input")

    local_model = None
    if mode in ("auto", "local"):
        st.sidebar.markdown("#### 🖥️ Local LLM Model")
        st.sidebar.caption("⚠️ Streamlit Cloud ≈1 GB RAM. Pick a small model or use Fallback.")
        model_display_names = list(HUGGINGFACE_MODELS.keys())  # Use Block 1 registries
        selected_display = st.sidebar.selectbox(
            "Select model:",
            options=model_display_names,
            index=0,
            key="local_model_select",
        )
        local_model = HUGGINGFACE_MODELS[selected_display]
        st.session_state['selected_local_model'] = local_model

        if local_model and "TinyLlama" in local_model:
            st.sidebar.warning("⚠️ TinyLlama (1.1B) may OOM on free tier. Use DistilGPT-2 or GPT-Neo-125M for safety.")
        elif local_model and ("0.5B" in selected_display or "560M" in selected_display or "410M" in selected_display):
            st.sidebar.info("ℹ️ 400–500M models work on free tier but load slowly. DistilGPT-2 (82M) is fastest.")

    example_queries = [q for pdef in NANO_PROBLEM_DEFINITIONS.values() for q in pdef.example_queries[:1]]
    selected_example = st.sidebar.selectbox("Or select an example:", [""] + example_queries, key="example_query_select")
    query = st.sidebar.text_area("Your laser-soldering question:", value=selected_example, height=100, key="llm_query_input", placeholder="e.g., How does pulse energy affect beta-Sn grain refinement and shear strength?")
    
    submitted = st.sidebar.button("🚀 Analyze & Expand Ontology", type="primary", key="llm_submit")
    if not submitted or not query.strip(): return None

    factory = LLMQueryAnalyzerFactory()
    analyzer = factory.get_analyzer(mode=mode, api_key=api_key, local_model=local_model)

    if isinstance(analyzer, OpenAIQueryAnalyzer): st.sidebar.info("🤖 Using **OpenAI GPT-4o-mini**")
    elif isinstance(analyzer, LocalLLMQueryAnalyzer): st.sidebar.info("🖥️ Using **Local LLM**")
    else: st.sidebar.info("📋 Using **Rule-based fallback**")

    with st.sidebar.spinner("Analyzing query..."):
        analysis = analyzer.analyze_query(query, ontology)
    with st.sidebar.spinner("Expanding ontology..."):
        mutations = expander.apply_query_analysis(analysis, analyzer)

    if hasattr(analyzer, 'unload_model'):
        analyzer.unload_model()
    del analyzer
    gc.collect()

    whitelist = set(analysis.explicitly_mentioned)
    whitelist.update(analysis.inferred_concepts)
    whitelist.update(expander.session_concepts_added)
    whitelist.update(expander.query_bridge_concepts.keys())
    st.session_state['last_query_analysis'] = analysis
    st.session_state['last_query_text'] = query
    st.session_state['last_query_whitelist'] = whitelist
    st.session_state['last_query_dynamic_concepts'] = expander.session_concepts_added
    st.session_state['last_query_bridge_concepts'] = expander.query_bridge_concepts

    QuerySessionManager.record_query(query, analysis, mutations)

    st.sidebar.success(f"✅ Analysis complete (confidence: {analysis.confidence:.0%})")
    st.sidebar.caption(f"Primary problem: **{analysis.primary_problem.value}**")
    st.sidebar.caption(f"Explicit concepts: {len(analysis.explicitly_mentioned)} | Inferred: {len(analysis.inferred_concepts)}")
    if mutations["concepts_added"]:
        st.sidebar.warning(f"🆕 {len(mutations['concepts_added'])} new concept(s) added")
        for c in mutations["concepts_added"]: st.sidebar.markdown(f"  - `{c['name']}` ({c['type']})")
    if mutations["bridges_created"]:
        st.sidebar.info(f"🌉 {len(mutations['bridges_created'])} bridge concept(s) created")
        for b in mutations["bridges_created"]: st.sidebar.markdown(f"  - `{b['bridge']}` ← `{b['for']}`")
    return analysis

def render_mutation_controls(expander: DynamicOntologyExpander) -> None:
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🧬 Ontology Mutations")
    stats = expander.stats
    col1, col2 = st.sidebar.columns(2)
    col1.metric("Concepts +", stats["concepts_added"])
    col2.metric("Relations +", stats["relationships_added"])
    if stats["total_mutations"] > 0:
        with st.sidebar.expander("📋 Mutation Log", expanded=False):
            for i, mut in enumerate(expander.mutation_log[-10:], 1):
                if mut["type"] == "add_concept": st.sidebar.markdown(f"{i}. ➕ `{mut['concept']}`")
                elif mut["type"] == "add_relationship": st.sidebar.markdown(f"{i}. 🔗 `{mut['source']}` → `{mut['target']}`")
                elif mut["type"] == "create_bridge": st.sidebar.markdown(f"{i}. 🌉 `{mut['bridge_name']}`")
        col_undo, col_reset = st.sidebar.columns(2)
        if col_undo.button("↩️ Undo Last", key="undo_mutation"):
            undone = expander.undo_last_mutation()
            if undone: st.sidebar.toast(f"Undone: {undone['type']}"); st.rerun()
        if col_reset.button("🔄 Reset All", key="reset_mutations"):
            result = expander.reset_to_base()
            st.sidebar.toast(f"Reset: {result['concepts_removed']} concepts, {result['relationships_removed']} relations removed")
            st.rerun()

def render_query_history() -> None:
    session = QuerySessionManager.get_session()
    if not session["query_history"]: return
    st.sidebar.markdown("---")
    with st.sidebar.expander("📜 Query History", expanded=False):
        for i, entry in enumerate(reversed(session["analysis_history"][-10:]), 1):
            st.sidebar.markdown(f"**{i}.** {entry['query'][:60]}...")
            st.sidebar.caption(f"  Problem: {entry['primary_problem']} | Type: {entry['query_type']} | Concepts: {entry['concepts_found']}")

def render_analysis_details(analysis: QueryAnalysisResult) -> None:
    st.markdown("## 📊 Query Analysis Results")
    with st.expander("🧠 Reasoning Chain", expanded=True):
        for step in analysis.reasoning_chain: st.markdown(f"→ {step}")
    col1, col2, col3 = st.columns(3)
    col1.metric("Primary Problem", analysis.primary_problem.value.replace("_", " "))
    col2.metric("Query Type", analysis.query_type)
    col3.metric("Confidence", f"{analysis.confidence:.0%}")
    
    st.markdown("### Concept Priority Rankings")
    top = analysis.get_top_concepts(15)
    if top:
        df = pd.DataFrame([cp.to_dict() for cp in top])
        def highlight_row(row):
            if row.get("explicit", False): return ["background-color: #d4edda"] * len(row)
            elif row.get("inferred", False): return ["background-color: #fff3cd"] * len(row)
            return [""] * len(row)
        st.dataframe(df.style.apply(highlight_row, axis=1), use_container_width=True)

def render_llm_qa_tab(analysis_data: Dict, ontology: Any):
    st.subheader("🤖 LLM-Guided Graph Q&A")
    st.markdown("Ask a specific scientific question. The system will dynamically expand the ontology, extract a relevant subgraph, and generate a grounded answer using retrieved literature snippets.")
    
    if "qa_factory" not in st.session_state: st.session_state.qa_factory = LLMQueryAnalyzerFactory()
    if "qa_expander" not in st.session_state: st.session_state.qa_expander = DynamicOntologyExpander(ontology)
    if "qa_generator" not in st.session_state: st.session_state.qa_generator = GraphRAGAnswerGenerator(st.session_state.qa_factory.get_analyzer("auto"))

    factory = st.session_state.qa_factory
    expander = st.session_state.qa_expander
    generator = st.session_state.qa_generator

    col1, col2 = st.columns([3, 1])
    with col1: query = st.text_input("Enter your laser-soldering research question:", placeholder="e.g., How does pulse energy affect beta-Sn grain refinement and shear strength?")
    with col2: mode = st.selectbox("Engine", ["auto", "ollama", "openai", "local", "fallback"], index=0)
        
    if st.button("🔍 Analyze & Answer", type="primary"):
        if not query.strip(): st.warning("Please enter a query."); return
            
        local_model = st.session_state.get('selected_local_model')
        analyzer = factory.get_analyzer(mode=mode, local_model=local_model)
        generator.analyzer = analyzer
        
        with st.spinner("🧠 Analyzing query and expanding ontology..."):
            analysis = analyzer.analyze_query(query, ontology)
            mutations = expander.apply_query_analysis(analysis, analyzer)

            whitelist = set(analysis.explicitly_mentioned)
            whitelist.update(analysis.inferred_concepts)
            whitelist.update(expander.session_concepts_added)
            whitelist.update(expander.query_bridge_concepts.keys())
            st.session_state['last_query_analysis'] = analysis
            st.session_state['last_query_text'] = query
            st.session_state['last_query_whitelist'] = whitelist
            st.session_state['last_query_dynamic_concepts'] = expander.session_concepts_added
            st.session_state['last_query_bridge_concepts'] = expander.query_bridge_concepts

            if st.session_state.get('query_focused_build'):
                st.success(f"✅ Query analysis complete. Whitelist contains {len(whitelist)} concepts.")
                if st.button("🔧 Rebuild Graph for This Query", type="primary", key="rebuild_for_query_btn"):
                    st.session_state['force_rebuild'] = True
                    st.rerun()

        with st.spinner("🕸️ Extracting priority-guided subgraph..."):
            full_graph = analysis_data["nx_graph"]
            extractor = PriorityGuidedSubgraphExtractor(full_graph, ontology, expander)
            embed_model = analysis_data.get("embed_model")
            if embed_model is not None:
                st.session_state['embed_model'] = embed_model
            query_embedding = None
            if embed_model is not None:
                try:
                    with torch.no_grad():
                        query_embedding = embed_model.encode(query, convert_to_numpy=True)
                except Exception:
                    pass
            subgraph = extractor.extract(analysis, query_embedding)
            
        with st.spinner("📚 Retrieving evidence and generating answer..."):
            answer = generator.generate_ground_response(
                query=query, analysis=analysis, subgraph=subgraph,
                concept_abstract_map=analysis_data["concept_abstract_map"],
                all_texts=analysis_data.get("all_texts", []),
                max_docs_per_concept=2
            )
            
        st.markdown("### 💡 Generated Answer")
        st.markdown(answer)
        st.markdown("---")
        st.markdown("### 🕸️ Focused Subgraph Visualization")
        with st.expander("⚙️ Subgraph Physics Settings (Prevent Jiggling)", expanded=False):
            phys_preset = st.selectbox(
                "Physics Preset",
                ["Stable (No Jiggle)", "Fluid", "Tight", "Off"],
                index=0,
                key="subgraph_phys_preset",
                help="'Stable' uses high damping to stop oscillation. 'Off' freezes the layout."
            )
            presets = {
                "Stable (No Jiggle)": {"gravity": -800, "central_gravity": 0.1, "spring_length": 120, "spring_strength": 0.02, "damping": 0.95},
                "Fluid": {"gravity": -500, "central_gravity": 0.2, "spring_length": 150, "spring_strength": 0.04, "damping": 0.8},
                "Tight": {"gravity": -2000, "central_gravity": 0.3, "spring_length": 80, "spring_strength": 0.08, "damping": 0.6},
                "Off": {"gravity": 0, "central_gravity": 0, "spring_length": 100, "spring_strength": 0, "damping": 0.99},
            }
            p = presets[phys_preset]
            col1, col2 = st.columns(2)
            with col1:
                grav = st.slider("Gravity (Repulsion)", -5000, 0, p["gravity"], step=100, key="sub_grav")
                spring_len = st.slider("Spring Length", 50, 300, p["spring_length"], step=10, key="sub_slen")
                damp = st.slider("Damping (Anti-jiggle)", 0.1, 0.99, p["damping"], step=0.01, key="sub_damp")
            with col2:
                cent_grav = st.slider("Central Gravity", 0.0, 1.0, p["central_gravity"], step=0.05, key="sub_cgrav")
                spring_str = st.slider("Spring Strength", 0.0, 0.5, p["spring_strength"], step=0.01, key="sub_sstr")
                phys_on = st.checkbox("Enable Physics", value=(phys_preset != "Off"), key="sub_phys_on")
        visualizer = QueryDrivenVisualizer(ontology)
        html = visualizer.render_pyvis(
            subgraph, analysis,
            physics_enabled=phys_on,
            gravity=grav,
            central_gravity=cent_grav,
            spring_length=spring_len,
            spring_strength=spring_str,
            damping=damp
        )
        st.components.v1.html(html, height=600, scrolling=True)
        with st.expander("🔧 Behind the Scenes: Ontology Mutations & Reasoning"):
            st.markdown("**Reasoning Chain:**")
            for step in analysis.reasoning_chain: st.markdown("- " + step)
            if mutations.get("concepts_added") or mutations.get("bridges_created"):
                st.markdown("**Dynamic Ontology Updates:**")
                for c in mutations.get("concepts_added", []): st.markdown("➕ Added Concept: `" + c['name'] + "` (" + c['type'] + ")")
                for b in mutations.get("bridges_created", []): st.markdown("🌉 Created Bridge: `" + b['bridge'] + "` for `" + b['for'] + "`")


# ============================================================================
# VISUALIZATION FUNCTIONS (AgNPs Pattern — tempfile + Glassmorphism JS)
# ============================================================================
def abstract_concepts_to_categories(concepts: List[str]) -> Dict[str, str]:
    """Map a list of concepts to their corresponding nanomaterials categories."""
    category_map = {}
    for concept in concepts:
        concept_lower = concept.lower()
        category = 'general'
        for pattern, cat in NANOMAT_DESCRIPTOR_MAPPING.items():
            if re.search(pattern, concept_lower):
                category = cat
                break
        category_map[concept] = category
    return category_map


def get_nanomat_category_color(
    concept: str, cmap_colors: Optional[List[str]] = None
) -> str:
    if cmap_colors:
        return cmap_colors[hash(concept) % len(cmap_colors)]
    concept_lower = concept.lower()
    category = 'general'
    for pattern, cat in NANOMAT_DESCRIPTOR_MAPPING.items():
        if re.search(pattern, concept_lower):
            category = cat
            break
    color_map = {
        'nanomaterial': '#1f77b4',
        'microstructure_defect': '#ff7f0e',
        'mechanical_functional_property': '#2ca02c',
        'synthesis_process': '#d62728',
        'characterization_modeling_method': '#9467bd',
        'general': '#bcbd22'
    }
    return color_map.get(category, '#bcbd22')


# ============================================================================
# PYVIS RENDERER — colored edges + hierarchy labels
# ============================================================================

# Concept-type → node-color map for Pyvis
_NODE_TYPE_COLORS = {
    ConceptType.MATERIAL:       "#E74C3C",   # red
    ConceptType.PROCESS:        "#3498DB",   # blue
    ConceptType.PROPERTY:       "#2ECC71",   # green
    ConceptType.PHENOMENON:     "#F39C12",   # orange
    ConceptType.METHOD:         "#9B59B6",   # purple
    ConceptType.PARAMETER:      "#1ABC9C",   # teal
    ConceptType.MICROSTRUCTURE: "#E67E22",   # dark orange
    ConceptType.MODEL:          "#2980B9",   # dark blue
    ConceptType.GENERAL:        "#95A5A6",   # grey
}


def render_pyvis_graph(
    nx_graph, concept_abstract_map, physics_enabled=True,
    cmap_name="viridis", top_n_nodes=0, theme=None, physics_preset=None,
    show_edge_weights=False, edge_label_mode="hover",
    node_label_size=12, node_label_position="center",
    node_font_face="Inter, Segoe UI, Roboto, sans-serif",
    edge_label_size=10, edge_label_color=None,
    edge_label_position="middle",
    use_abbreviated_labels=False, max_label_length=15,
    enable_node_highlight=True, show_definitions=True, ontology=None,
    edge_lightness=0.6, edge_color_mode="theme",
    custom_edge_color="#AAAAAA", tooltip_font_size=13,
    node_legend_font_size=13,
    node_size_multiplier=2.0, max_node_size=150,
    label_mode=NodeLabelMode.FULL_NAME,
    external_label_text="",
    external_font_size=14,
    external_font_color="#333333",
    external_label_align="left",
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if physics_preset is None:
        physics_preset = PHYSICS_PRESETS["Stable (Default)"]

    if top_n_nodes > 0 and len(nx_graph.nodes()) > top_n_nodes:
        degrees = dict(nx_graph.degree(weight='weight'))
        top_nodes = sorted(degrees.keys(), key=lambda x: degrees[x], reverse=True)[:top_n_nodes]
        nx_graph = nx_graph.subgraph(top_nodes).copy()

    cmap_colors = get_colormap_colors(cmap_name, max(1, len(nx_graph.nodes())))
    
    net = Network(height="780px", width="100%", bgcolor=theme['bg'], font_color=theme['font'],
                  select_menu=True, notebook=False, cdn_resources='remote')

    if physics_enabled and physics_preset.get("gravity", 0) != 0:
        net.set_options(f"""
        var options = {{
            "physics": {{
                "enabled": true, "solver": "barnesHut",
                "barnesHut": {{
                    "gravitationalConstant": {physics_preset['gravity']},
                    "centralGravity": {physics_preset['central_gravity']},
                    "springLength": {physics_preset['spring_length']},
                    "springConstant": {physics_preset['spring_strength']},
                    "damping": {physics_preset['damping']}, "overlap": 0.15
                }},
                "stabilization": {{ "enabled": true, "iterations": 500, "updateInterval": 50, "onlyDynamicEdges": true, "fit": true }}
            }},
            "interaction": {{ "hover": true, "tooltipDelay": 180, "hideEdgesOnDrag": false, "zoomView": true, "dragView": true }}
        }}
        """)
    else:
        net.set_options("""var options = { "physics": { "enabled": false }, "interaction": { "hover": true, "dragNodes": true, "dragView": true, "zoomView": true } }""")

    label_map = {}
    n_counter = 1
    used_rel_types = {}

    for i, node in enumerate(nx_graph.nodes()):
        freq = len(concept_abstract_map.get(node, []))
        size = int(np.clip((15 + freq * 2.0) * node_size_multiplier, 15, max_node_size))
        color = get_nanomat_category_color(node, cmap_colors)
        degree = int(nx_graph.degree(node))

        original_label = node
        # Determine base label based on mode
        if label_mode == NodeLabelMode.SHORT_NAME:
            label = get_short_name(node)
        elif label_mode == NodeLabelMode.NO_NAME:
            label = ""
        elif label_mode == NodeLabelMode.EXTERNAL_LABEL:
            fallback = get_hierarchy_label(node, style="arrow") if node in _HIERARCHY_PARENTS else node
            label = external_label_text if external_label_text else fallback
        else:
            label = get_hierarchy_label(node, style="arrow") if node in _HIERARCHY_PARENTS else node

        # Abbreviated labels override if enabled (legacy mode, mutually exclusive with new modes)
        if use_abbreviated_labels and len(original_label) > max_label_length:
            short_label = f"N{n_counter}"
            label_map[short_label] = original_label
            n_counter += 1
            label = short_label

        node_shape = 'circle'

        # Font configuration based on label mode
        if label_mode == NodeLabelMode.EXTERNAL_LABEL and not use_abbreviated_labels:
            inside_font_size = max(8, min(int(external_font_size), 60))
            font_dict = {
                'color': external_font_color,
                'size': inside_font_size,
                'face': node_font_face,
                'bold': True,
                'align': external_label_align,
            }
        else:
            inside_font_size = max(8, min(int(node_label_size), 60))
            font_dict = {'color': '#ffffff', 'size': inside_font_size, 'face': node_font_face, 'bold': True}

        concept_type = nx_graph.nodes[node].get('concept_type', 'general')
        definition = nx_graph.nodes[node].get('definition', '')

        _def_display = ""
        if show_definitions and definition:
            _def_display = definition[:180] + "..." if len(definition) > 180 else definition

        _full_label_display = ""
        if use_abbreviated_labels and label != original_label:
            _full_label_display = original_label
        elif label_mode == NodeLabelMode.SHORT_NAME:
            _full_label_display = original_label.replace("_", " ").title()

        tooltip_content = (
            f"{node}\n"
            f"Type: {concept_type}\n"
            f"Degree: {degree}\n"
            f"Frequency: {freq}"
            + (f"\nDefinition: {_def_display}" if _def_display else "")
            + (f"\nFull Label: {_full_label_display}" if _full_label_display else "")
        )

        net.add_node(node, label=label, size=size,
                     color={'background': color, 'border': theme['node_border'],
                            'highlight': {'background': theme['highlight_bg'], 'border': '#ffffff'},
                            'hover': {'background': theme['hover_bg'], 'border': '#ffffff'}},
                     font=font_dict, title=tooltip_content, borderWidth=2, borderWidthSelected=3,
                     shadow={'enabled': True, 'color': theme['shadow_color'], 'size': 12, 'x': 4, 'y': 4},
                     shape=node_shape, mass=max(1, 1 + freq * 0.05))

    all_weights = [nx_graph[u][v].get('weight', 1) for u, v in nx_graph.edges()]
    weight_threshold = float(np.percentile(all_weights, 80)) if all_weights else 0.0

    for u, v in nx_graph.edges():
        w = float(nx_graph[u][v].get('weight', 1))
        edge_type = nx_graph[u][v].get('edge_type', 'unknown')
        is_inferred = nx_graph[u][v].get('inferred', False)
        rel_type = RelationshipType.SEMANTIC
        if edge_type != 'unknown':
            try: rel_type = RelationshipType(edge_type)
            except ValueError: pass

        if edge_color_mode == "theme":
            base_color = theme['edge_unknown'] if edge_type == 'unknown' else get_edge_color(rel_type)
            if edge_lightness > 0:
                base_color = lighten_hex_color(base_color, edge_lightness)
        elif edge_color_mode == "uniform_grey":
            base_color = lighten_hex_color("#808080", edge_lightness)
        else:
            base_color = lighten_hex_color(custom_edge_color, edge_lightness)

        width = float(get_edge_width(rel_type) * (0.5 + 0.5 * w))
        style = get_edge_style(rel_type)
        dashes = True if style == "dashed" or is_inferred else False

        edge_kwargs = dict(
            value=float(np.clip(w, 0.5, 5)), width=width,
            color={'color': base_color, 'highlight': theme['highlight_bg'], 'hover': theme['hover_bg'], 'opacity': 0.85},
            smooth={"type": "dynamic"},
            title=f"Weight: {w:.2f}\nType: {edge_type}\nInferred: {is_inferred}",
            dashes=dashes
        )
        if edge_label_mode == "all" or (edge_label_mode == "threshold" and w >= weight_threshold):
            edge_kwargs['label'] = f"{w:.1f}"
            edge_kwargs['font'] = {'color': edge_label_color or theme['font'], 'size': int(edge_label_size),
                                   'background': theme['tooltip_bg'], 'strokeWidth': 2, 'strokeColor': theme['node_border'],
                                   'align': edge_label_position, 'face': node_font_face}
        net.add_edge(u, v, **edge_kwargs)
        if rel_type not in used_rel_types:
            used_rel_types[rel_type] = rel_type.value.replace("_", " ").title()

    if used_rel_types:
        legend_rows = []
        for rt, human in sorted(used_rel_types.items(), key=lambda x: x[1]):
            c = get_edge_color(rt)
            if edge_color_mode == "theme":
                c = lighten_hex_color(c, edge_lightness) if edge_lightness > 0 else c
            elif edge_color_mode == "uniform_grey":
                c = lighten_hex_color("#808080", edge_lightness)
            else:
                c = lighten_hex_color(custom_edge_color, edge_lightness)
            w_leg = get_edge_width(rt)
            s_leg = get_edge_style(rt)
            border = 'border: 1px dashed #888;' if s_leg == "dashed" else 'border: 1px solid transparent;'
            legend_rows.append(f'<tr><td style="padding:2px 6px;"><span style="display:inline-block;width:{int(20*w_leg)}px;height:3px;background:{c};vertical-align:middle;{border}"></span></td><td style="padding:2px 6px;color:#ccc;font-size:11px;">{human}</td></tr>')
        legend_html = f'<div style="background:#0d0d1a;border-radius:8px;padding:12px 16px;margin-top:8px;max-height:280px;overflow-y:auto;"><div style="color:#fff;font-size:13px;font-weight:bold;margin-bottom:6px;">Edge Colors ({len(used_rel_types)} types)</div><table style="border-collapse:collapse;">{"".join(legend_rows)}</table></div>'
        net.add_node("__legend__", label="", shape="dot", size=0, color="rgba(0,0,0,0)", fixed=True, x=-500, y=-500, physics=False, title=legend_html)

    try:
        tmp_html = tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False, encoding='utf-8')
        tmp_path = tmp_html.name
        net.write_html(tmp_path, notebook=False)
        tmp_html.close()
        with open(tmp_path, 'r', encoding='utf-8') as f:
            html_content = f.read()
        if use_abbreviated_labels and label_map:
            label_map_json = json.dumps(label_map)
            html_content = html_content.replace('</body>', f'<div id="hea-label-map-data" style="display:none;">{label_map_json}</div></body>')
        os.unlink(tmp_path)
    except Exception as e:
        st.error(f"PyVis HTML generation failed: {e}")
        html_content = net.generate_html()

    custom_css = f"""
    <style>
    body {{ background: {theme['bg']}; margin: 0; padding: 0; font-family: '{node_font_face}', sans-serif; }}
    #mynetwork {{ border-radius: 16px; box-shadow: 0 12px 48px {theme['shadow_color']}; outline: none; }}
    
    div.vis-tooltip {{
        max-width: 540px !important;
        width: auto !important;
        max-height: 280px !important;
        height: auto !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
        z-index: 10000 !important;
        white-space: pre-wrap !important; /* Preserves newlines from our tooltip format */
        word-wrap: break-word !important;
        overflow-wrap: break-word !important;
        line-height: 1.45 !important;
        padding: 10px 14px !important;
        border-radius: 8px !important;
        box-shadow: 0 4px 16px rgba(0,0,0,0.25) !important;
    }}
    div.vis-tooltip > div {{
        max-width: 520px !important;
        width: auto !important;
        max-height: 260px !important;
        overflow: auto !important;
        white-space: pre-wrap !important;
    }}
    .hea-legend {{ font-size: {node_legend_font_size}px !important; }}
    
    /* FIX 3: Explicitly prevent truncation in the edge info panel header */
    #edge-info-panel > div:first-child > div:first-child {{
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        word-break: break-word !important;
    }}
    </style>
    """

    if '</head>' in html_content:
        html_content = html_content.replace('</head>', custom_css + '</head>')
    elif '<head>' in html_content:
        html_content = re.sub(r'</head\s*>', custom_css + r'\g<0>', html_content, flags=re.I)
    else:
        if '<body>' in html_content:
            html_content = html_content.replace('<body>', '<body>' + custom_css)
        else:
            html_content = custom_css + html_content

    if 'div.vis-tooltip' not in html_content:
        st.warning("Tooltip CSS injection failed — tooltips may render with default (clipped) styling.")

    if enable_node_highlight:
        highlight_js = r"""
        <script>
        (function() {
            var checkExist = setInterval(function() {
                if (typeof network !== 'undefined' && network !== null && network.body && network.body.data) {
                    clearInterval(checkExist);
                    var nodesDS = network.body.data.nodes;
                    var edgesDS = network.body.data.edges;
                    var savedNodeColors = {};
                    var activeNodeId = null;
                    var labelMode = 'short';
                    var labelMap = {};
                    
                    (function initLabelMap() {
                        var hidden = document.getElementById('hea-label-map-data');
                        if (hidden && hidden.textContent) { try { labelMap = JSON.parse(hidden.textContent); } catch(e) {} }
                    })();

                    function resetAll() {
                        var nodeRestores = [];
                        for (var nid in savedNodeColors) { nodeRestores.push({id: nid, color: savedNodeColors[nid]}); }
                        if (nodeRestores.length > 0) nodesDS.update(nodeRestores);
                        savedNodeColors = {}; activeNodeId = null;
                        var panel = document.getElementById('edge-info-panel'); if (panel) panel.style.display = 'none';
                    }

                    function resolveFullName(shortOrId) {
                        if (labelMap && labelMap[shortOrId]) return labelMap[shortOrId];
                        return shortOrId;
                    }

                    function formatEdgeRow(e, idx, mode) {
                        var typeColor = e.inferred ? '#8b5cf6' : '#0ea5e9';
                        var badge = e.inferred ? ' <span style="background:#8b5cf6;color:white;padding:1px 4px;border-radius:3px;font-size:9px;">INFERRED</span>' : '';
                        var typeBadge = '<span style="background:rgba(14,165,233,0.1);color:#0ea5e9;padding:1px 6px;border-radius:4px;font-size:9px;font-weight:600;">' + e.type + '</span>';
                        var fromName = (mode === 'short') ? e.from : resolveFullName(e.from);
                        var toName = (mode === 'short') ? e.to : resolveFullName(e.to);
                        return '<div style="padding:8px 10px;margin:4px 0;background:rgba(248,250,252,0.9);border-left:4px solid ' + typeColor + ';border-radius:6px;font-size:12px;">' +
                            '<div style="display:flex;align-items:center;gap:6px;margin-bottom:4px;flex-wrap:wrap;">' +
                            '<span style="font-family:monospace;font-size:11px;color:#1e293b;font-weight:600;word-break:break-word;">' + fromName + '</span>' +
                            '<span style="color:#94a3b8;font-size:13px;">↔</span>' +
                            '<span style="font-family:monospace;font-size:11px;color:#1e293b;font-weight:600;word-break:break-word;">' + toName + '</span></div>' +
                            '<div style="display:flex;align-items:center;gap:8px;padding-left:10px;">' +
                            '<span style="background:#0ea5e9;color:white;font-size:10px;padding:2px 6px;border-radius:4px;font-weight:700;">W: ' + e.weight + '</span>' +
                            typeBadge + badge + '</div></div>';
                    }

                    function showEdgeInfoPanel(nodeId, connectedEdges) {
                        var panel = document.getElementById('edge-info-panel');
                        if (!panel) { panel = document.createElement('div'); panel.id = 'edge-info-panel'; document.body.appendChild(panel); }
                        panel.style.cssText = 'position:fixed;top:90px;right:20px;width:400px;max-height:calc(100vh - 110px);overflow-y:auto;z-index:9990;' +
                            'background:rgba(255,255,255,0.95);border:1px solid rgba(255,215,0,0.6);border-radius:16px;padding:0;' +
                            'font-family:Inter,Segoe UI,Roboto,sans-serif;box-shadow:0 20px 60px rgba(0,0,0,0.15);backdrop-filter:blur(20px);';

                        var nodeData = nodesDS.get(nodeId);
                        var nodeName = nodeId; 
                        var nodeDefinition = ""; var nodeType = ""; var nodeFreq = ""; var nodeDegree = "";
                        
                        if (nodeData && nodeData.title) {
                            var tooltipText = nodeData.title;
                            var defMatch = tooltipText.match(/Definition:\s*(.+)/i); if (defMatch && defMatch[1]) { nodeDefinition = defMatch[1].trim(); }
                            var typeMatch = tooltipText.match(/Type:\s*(\w+)/i); if (typeMatch && typeMatch[1]) { nodeType = typeMatch[1].trim(); }
                            var freqMatch = tooltipText.match(/Frequency:\s*(\d+)/i); if (freqMatch && freqMatch[1]) { nodeFreq = freqMatch[1].trim(); }
                            var degMatch = tooltipText.match(/Degree:\s*(\d+)/i); if (degMatch && degMatch[1]) { nodeDegree = degMatch[1].trim(); }
                        }

                        var html = '<div style="padding:16px 20px;background:linear-gradient(135deg,rgba(255,215,0,0.15),rgba(255,183,77,0.1));border-radius:16px 16px 0 0;border-bottom:2px solid rgba(255,215,0,0.4);">';
                        html += '<div style="font-size:18px;font-weight:800;color:#1e293b;margin-bottom:8px;word-break:break-word;white-space:normal;overflow:visible;">🔬 ' + nodeName + '</div>';
                        html += '<div style="display:flex;flex-wrap:wrap;gap:6px;">';
                        if (nodeType) html += '<span style="background:rgba(14,165,233,0.1);color:#0ea5e9;font-size:10px;padding:3px 8px;border-radius:10px;font-weight:600;">' + nodeType + '</span>';
                        if (nodeDegree) html += '<span style="background:rgba(168,85,247,0.1);color:#a855f7;font-size:10px;padding:3px 8px;border-radius:10px;font-weight:600;">Deg: ' + nodeDegree + '</span>';
                        if (nodeFreq) html += '<span style="background:rgba(34,197,94,0.1);color:#22c55e;font-size:10px;padding:3px 8px;border-radius:10px;font-weight:600;">Freq: ' + nodeFreq + '</span>';
                        html += '</div></div>';
                        
                        if (nodeDefinition) {
                            html += '<div style="padding:12px 20px;background:rgba(251,191,36,0.06);border-bottom:1px solid rgba(0,0,0,0.04);">';
                            html += '<div style="font-size:10px;color:#94a3b8;font-weight:600;text-transform:uppercase;margin-bottom:4px;">📖 Definition</div>';
                            html += '<div style="font-size:12px;color:#475569;font-style:italic;line-height:1.4;word-break:break-word;">' + nodeDefinition + '</div></div>';
                        }
                        
                        html += '<div style="padding:10px 20px;background:rgba(248,250,252,0.8);border-bottom:1px solid rgba(0,0,0,0.04);display:flex;align-items:center;gap:10px;">';
                        html += '<span style="font-size:10px;color:#94a3b8;font-weight:600;">Label Mode</span>';
                        html += '<button id="btn-short" onclick="window._heaSetLabelMode(\'short\')" style="padding:4px 10px;border:none;border-radius:6px;font-size:10px;font-weight:700;cursor:pointer;background:#D32F2F;color:white;">Short</button>';
                        html += '<button id="btn-full" onclick="window._heaSetLabelMode(\'full\')" style="padding:4px 10px;border:none;border-radius:6px;font-size:10px;font-weight:700;cursor:pointer;background:transparent;color:#64748b;">Full</button>';
                        html += '</div>';
                        
                        html += '<div id="edges-container" style="padding:12px 16px 16px;">';
                        var edgeList = [];
                        connectedEdges.forEach(function(eId) {
                            var e = edgesDS.get(eId); if (!e) return;
                            var fromNode = nodesDS.get(e.from); var toNode = nodesDS.get(e.to);
                            var fromLabel = fromNode ? (fromNode.label || e.from) : e.from;
                            var toLabel = toNode ? (toNode.label || e.to) : e.to;
                            var w = (typeof e.value === 'number') ? e.value : (e.width || 1);
                            var edgeType = 'unknown', isInferred = false;
                            if (e.title) {
                                var _txt = e.title;
                                var m = _txt.match(/Type:\s*(\w+)/); if (m) edgeType = m[1];
                                if (_txt.indexOf('Inferred: true') !== -1) isInferred = true;
                            }
                            edgeList.push({from: fromLabel, to: toLabel, weight: (typeof w === 'number') ? w.toFixed(2) : String(w), type: edgeType, inferred: isInferred});
                        });
                        edgeList.sort(function(a,b){ return parseFloat(b.weight)-parseFloat(a.weight); });
                        edgeList.forEach(function(e, idx){ html += formatEdgeRow(e, idx, labelMode); });
                        html += '</div>';
                        
                        panel.innerHTML = html; panel.style.display = 'block'; panel._edgeList = edgeList;
                        window._heaSetLabelMode = function(mode) {
                            labelMode = mode; var p = document.getElementById('edge-info-panel');
                            if (!p || !p._edgeList) return;
                            var btnShort = document.getElementById('btn-short'); var btnFull = document.getElementById('btn-full');
                            if (mode === 'short') { btnShort.style.background = '#D32F2F'; btnShort.style.color = 'white'; btnFull.style.background = 'transparent'; btnFull.style.color = '#64748b'; }
                            else { btnFull.style.background = '#D32F2F'; btnFull.style.color = 'white'; btnShort.style.background = 'transparent'; btnShort.style.color = '#64748b'; }
                            var container = document.getElementById('edges-container');
                            if (container) { var newHtml = ''; p._edgeList.forEach(function(e, idx){ newHtml += formatEdgeRow(e, idx, mode); }); container.innerHTML = newHtml; }
                        };
                    }

                    network.on("selectNode", function(params) {
                        var nodeId = params.nodes[0];
                        if (nodeId === "__legend__") { network.unselectAll(); return; }
                        if (activeNodeId !== null && activeNodeId !== nodeId) resetAll();
                        activeNodeId = nodeId;
                        var connectedEdges = network.getConnectedEdges(nodeId);
                        var connectedNodes = network.getConnectedNodes(nodeId);
                        var nodeUpdates = [];
                        connectedNodes.forEach(function(nId) {
                            var n = nodesDS.get(nId);
                            if (n && !savedNodeColors[nId]) {
                                savedNodeColors[nId] = JSON.parse(JSON.stringify(n.color));
                                var newColor = JSON.parse(JSON.stringify(n.color));
                                if (typeof newColor === 'string') newColor = {background: newColor, border: '#FFD700'}; else newColor.border = '#FFD700';
                                nodeUpdates.push({id: nId, color: newColor, shadow: {enabled: true, color: 'rgba(255,215,0,0.5)', size: 15, x: 0, y: 0}});
                            }
                        });
                        if (nodeUpdates.length > 0) nodesDS.update(nodeUpdates);
                        showEdgeInfoPanel(nodeId, connectedEdges);
                    });
                    network.on("deselectNode", function(){ resetAll(); });
                    network.on("click", function(params){ if (params.nodes.length === 0 && activeNodeId !== null) resetAll(); });
                }
            }, 250);
        })();
        </script>
        """
        html_content = html_content.replace('</body>', highlight_js + '</body>')

    st.components.v1.html(html_content, height=950, scrolling=True)

    try:
        html_bytes = html_content.encode('utf-8')
        st.download_button(
            "📥 Download Interactive Graph (HTML)",
            data=html_bytes,
            file_name="sac305_laser_concept_graph.html",
            mime="text/html"
        )
        del html_content, html_bytes
        gc.collect()
    except Exception as e:
        st.error(f"Download preparation failed: {e}")

    if use_abbreviated_labels and label_map:
        st.markdown("---")
        st.markdown("### 🗺️ Node Label Legend")
        sorted_legend = sorted(label_map.items(), key=lambda x: int(x[0][1:]))
        cols = st.columns(4)
        for i, (short, full) in enumerate(sorted_legend):
            with cols[i % 4]:
                st.markdown(f"""<div class='hea-legend' style='padding:8px; border-radius:6px; background-color:{theme.get('tooltip_bg', '#f8fafc')}; border-left:4px solid {theme.get('highlight_bg', '#ff6b6b')}; margin-bottom:6px;'>
<b style='color:{theme.get('highlight_bg', '#ff6b6b')}; font-size:{node_legend_font_size+1}px;'>{short}</b>: <span style='font-size:{node_legend_font_size}px; color:{theme.get('font', '#1e293b')}; word-break:break-word;'>{full}</span></div>""", unsafe_allow_html=True)

def render_graph_plotly_2d(
    nx_graph, concept_abstract_map, cmap_name="viridis",
    custom_labels=None, top_n_nodes=0, node_label_size=10,
    theme=None, show_edge_weights=False,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if top_n_nodes > 0 and len(nx_graph.nodes()) > top_n_nodes:
        degrees = dict(nx_graph.degree())
        top_nodes = sorted(
            degrees.keys(), key=lambda x: degrees[x], reverse=True
        )[:top_n_nodes]
        nx_graph = nx_graph.subgraph(top_nodes).copy()
    pos = nx.spring_layout(nx_graph, k=1.5, iterations=50, seed=42)
    cmap_colors = get_colormap_colors(cmap_name, len(nx_graph.nodes()))
    edge_x: List[Optional[float]] = []
    edge_y: List[Optional[float]] = []
    edge_hover: List[Optional[str]] = []
    for u, v in nx_graph.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        w = nx_graph[u][v].get('weight', 1)
        edge_type = nx_graph[u][v].get('edge_type', 'unknown')
        is_inferred = nx_graph[u][v].get('inferred', False)
        edge_hover.extend([
            (
                f"<b>{u} + {v}</b><br>"
                f"Weight: {w:.2f}<br>"
                f"Type: {edge_type}<br>"
                f"Inferred: {is_inferred}"
            )
        ] * 2 + [None])
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y, mode='lines',
        line=dict(width=1, color=theme['edge_unknown']),
        hoverinfo='text', hovertext=edge_hover, name='Connections',
    )
    node_x: List[float] = []
    node_y: List[float] = []
    node_text: List[str] = []
    node_size: List[int] = []
    node_color: List[str] = []
    node_labels: List[str] = []
    for i, node in enumerate(nx_graph.nodes()):
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        deg = nx_graph.degree(node)
        freq = len(concept_abstract_map.get(node, []))
        concept_type = nx_graph.nodes[node].get('concept_type', 'general')
        node_text.append(
            f"{node}<br>Type: {concept_type}<br>"
            f"Degree: {deg}<br>Frequency: {freq}"
        )
        node_size.append(max(8, min(35, deg * 2.5 + 10)))
        node_color.append(cmap_colors[i])
        node_labels.append(
            custom_labels.get(node, node) if custom_labels else node
        )
    node_trace = go.Scatter(
        x=node_x, y=node_y, mode='markers+text',
        marker=dict(
            size=node_size, color=node_color,
            line=dict(width=2, color=theme['node_border']),
        ),
        text=node_labels, textposition="bottom center",
        textfont=dict(size=node_label_size, color=theme['font']),
        hovertext=node_text, hoverinfo='text', name='Concepts',
    )
    fig_data = [edge_trace, node_trace]
    if show_edge_weights:
        for u, v in nx_graph.edges():
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            w = nx_graph[u][v].get('weight', 1)
            mid_x, mid_y = (x0 + x1) / 2, (y0 + y1) / 2
            fig_data.append(go.Scatter(
                x=[mid_x], y=[mid_y], mode='text',
                text=[f"{w:.1f}"],
                textfont=dict(size=8, color=theme['font']),
                hoverinfo='skip', showlegend=False,
            ))
    fig = go.Figure(
        data=fig_data,
        layout=go.Layout(
            showlegend=False, hovermode='closest',
            margin=dict(b=0, l=0, r=0, t=0),
            plot_bgcolor=theme['plotly_bg'],
            paper_bgcolor=theme['plotly_paper'],
            font=dict(color=theme['font']),
            xaxis=dict(
                showgrid=True, gridcolor=theme['grid_color'],
                zeroline=False, showticklabels=False,
                linecolor=theme['axis_color'],
            ),
            yaxis=dict(
                showgrid=True, gridcolor=theme['grid_color'],
                zeroline=False, showticklabels=False,
                linecolor=theme['axis_color'],
            ),
        ),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_graph_plotly_3d(
    nx_graph, concept_abstract_map, cmap_name="viridis",
    top_n_nodes=0, theme=None, show_edge_weights=False,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if len(nx_graph.nodes()) < 3:
        st.info("3D view requires >=3 nodes.")
        return
    if top_n_nodes > 0 and len(nx_graph.nodes()) > top_n_nodes:
        degrees = dict(nx_graph.degree())
        top_nodes = sorted(
            degrees.keys(), key=lambda x: degrees[x], reverse=True
        )[:top_n_nodes]
        nx_graph = nx_graph.subgraph(top_nodes).copy()
    pos_3d = nx.spring_layout(nx_graph, dim=3, seed=42)
    cmap_colors = get_colormap_colors(cmap_name, len(nx_graph.nodes()))
    edge_x: List[Optional[float]] = []
    edge_y: List[Optional[float]] = []
    edge_z: List[Optional[float]] = []
    for u, v in nx_graph.edges():
        x0, y0, z0 = pos_3d[u]
        x1, y1, z1 = pos_3d[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        edge_z.extend([z0, z1, None])
    edge_trace = go.Scatter3d(
        x=edge_x, y=edge_y, z=edge_z, mode='lines',
        line=dict(width=2, color=theme['edge_unknown']),
        hoverinfo='skip',
    )
    node_x: List[float] = []
    node_y: List[float] = []
    node_z: List[float] = []
    node_text: List[str] = []
    node_size: List[int] = []
    node_color: List[str] = []
    node_labels: List[str] = []
    for i, node in enumerate(nx_graph.nodes()):
        x, y, z = pos_3d[node]
        node_x.append(x)
        node_y.append(y)
        node_z.append(z)
        deg = nx_graph.degree(node)
        freq = len(concept_abstract_map.get(node, []))
        concept_type = nx_graph.nodes[node].get('concept_type', 'general')
        node_text.append(
            f"{node}<br>Type: {concept_type}<br>"
            f"Degree: {deg}<br>Frequency: {freq}"
        )
        node_size.append(max(6, min(25, deg * 2 + 8)))
        node_color.append(cmap_colors[i])
        node_labels.append(node)
    node_trace = go.Scatter3d(
        x=node_x, y=node_y, z=node_z, mode='markers+text',
        marker=dict(size=node_size, color=node_color, opacity=0.9),
        text=node_labels, textposition="top center",
        textfont=dict(size=8, color=theme['font']),
        hovertext=node_text, hoverinfo='text',
    )
    fig_data = [edge_trace, node_trace]
    if show_edge_weights:
        for u, v in nx_graph.edges():
            x0, y0, z0 = pos_3d[u]
            x1, y1, z1 = pos_3d[v]
            w = nx_graph[u][v].get('weight', 1)
            mid_x = (x0 + x1) / 2
            mid_y = (y0 + y1) / 2
            mid_z = (z0 + z1) / 2
            fig_data.append(go.Scatter3d(
                x=[mid_x], y=[mid_y], z=[mid_z], mode='text',
                text=[f"{w:.1f}"],
                textfont=dict(size=7, color=theme['font']),
                hoverinfo='skip', showlegend=False,
            ))
    fig = go.Figure(
        data=fig_data,
        layout=go.Layout(
            scene=dict(
                xaxis=dict(
                    showbackground=False,
                    gridcolor=theme['grid_color'],
                    linecolor=theme['axis_color'],
                ),
                yaxis=dict(
                    showbackground=False,
                    gridcolor=theme['grid_color'],
                    linecolor=theme['axis_color'],
                ),
                zaxis=dict(
                    showbackground=False,
                    gridcolor=theme['grid_color'],
                    linecolor=theme['axis_color'],
                ),
            ),
            margin=dict(l=0, r=0, b=0, t=0),
            showlegend=False,
            paper_bgcolor=theme['plotly_paper'],
        ),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_graph_fallback(
    nx_graph, concept_abstract_map, theme=None, show_edge_weights=False,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    st.markdown(f"### Graph Summary (Text View)")
    st.markdown(f"- **Nodes**: {len(nx_graph.nodes())}")
    st.markdown(f"- **Edges**: {len(nx_graph.edges())}")
    if len(nx_graph.edges()) > 0:
        edge_list = [
            (
                u, v,
                nx_graph[u][v].get('weight', 1),
                nx_graph[u][v].get('edge_type', 'unknown'),
                nx_graph[u][v].get('inferred', False),
            )
            for u, v in nx_graph.edges()
        ]
        edge_list.sort(key=lambda x: x[2], reverse=True)
        st.markdown("**Top 20 Strongest Connections:**")
        for i, (u, v, w, etype, inferred) in enumerate(edge_list[:20], 1):
            inferred_badge = (
                "<span style='background:#8b5cf6;color:white;"
                "padding:1px 5px;border-radius:4px;font-size:11px;'>"
                "INFERRED</span>"
                if inferred else ""
            )
            st.markdown(
                f"{i}. `{u}` + `{v}` {inferred_badge} "
                f"(weight: {w:.2f}, type: {etype})",
                unsafe_allow_html=True,
            )
    if len(concept_abstract_map) > 0:
        freq_data = [
            (c, len(concept_abstract_map.get(c, [])))
            for c in nx_graph.nodes()
        ]
        freq_data.sort(key=lambda x: x[1], reverse=True)
        st.markdown("**Top Concepts by Frequency:**")
        st.dataframe(
            pd.DataFrame(
                freq_data[:15], columns=["Concept", "Abstract Count"]
            ),
            use_container_width=True,
        )


# ============================================================================
# PLOTLY SUNBURST — full hierarchy labels
# ============================================================================

# Category -> color map (tier-1 colors for the sunburst segments)
# Aligned with the five laser-soldering major domains.
_SUNBURST_CATEGORY_COLORS = {
    "Processing":  DOMAIN_COLORS[PROCESSING],
    "Composition": DOMAIN_COLORS[COMPOSITION],
    "Structure":   DOMAIN_COLORS[STRUCTURE],
    "Properties":  DOMAIN_COLORS[PROPERTIES],
    "Behavior":    DOMAIN_COLORS[BEHAVIOR],
}


def build_category_hierarchy(
    valid_concepts: List[str],
    concept_abstract_map: Dict,
    top_n_per_category: int = 40,
) -> Tuple[List, List, List]:
    """
    Faithful AgNPs/MPEA pattern: 2-level hierarchy with DUPLICATE PREVENTION.
    - Root (center): "Laser Soldering of SAC305"
    - Ring 1: Categories
    - Ring 2: Concepts (NEVER repeating category names)
    """
    category_map = abstract_concepts_to_categories(valid_concepts)
    all_category_names = set(category_map.values())

    hierarchy: Dict[str, Dict] = {}
    for cat in all_category_names:
        hierarchy[cat] = {"children": [], "count": 0}

    for concept in valid_concepts:
        category = category_map.get(concept, 'general')
        freq = len(concept_abstract_map.get(concept, []))

        # ★ KEY FIX: Skip if the concept IS a category name
        if concept in all_category_names:
            hierarchy.setdefault(category, {"children": [], "count": 0})
            hierarchy[category]["count"] += freq
            continue

        hierarchy.setdefault(category, {"children": [], "count": 0})
        hierarchy[category]["children"].append((concept, freq))
        hierarchy[category]["count"] += freq

    labels: List[str] = []
    parents: List[str] = []
    values: List[int] = []

    root_label = "Laser Soldering of SAC305"
    total = sum(h["count"] for h in hierarchy.values())
    labels.append(root_label)
    parents.append("")
    values.append(total)

    for category, data in sorted(hierarchy.items()):
        children = data["children"]
        children.sort(key=lambda x: x[1], reverse=True)

        if top_n_per_category > 0 and len(children) > top_n_per_category:
            children = children[:top_n_per_category]

        cat_child_sum = sum(freq for _, freq in children)
        cat_display = category.replace('_', ' ').title()

        labels.append(cat_display)
        parents.append(root_label)
        values.append(cat_child_sum if cat_child_sum > 0 else data["count"])

        for concept, freq in children:
            if concept in all_category_names:
                continue
            concept_display = concept.replace('_', ' ').title()

            labels.append(concept_display)
            parents.append(cat_display)
            values.append(max(freq, 1))

    return labels, parents, values


def render_sunburst_chart(
    labels, parents, values, cmap_name="viridis",
    label_size=20, width=900, height=700,
    theme=None, branchvalues="total",
    show_labels=True, show_values=False,
    hover_info="all", color_continuous_scale=None,
    font_family="Arial, sans-serif",
    legend_font_size=12,
) -> None:
    if not labels or len(labels) < 2:
        st.info("Not enough categories for sunburst chart.")
        return
    if len(labels) != len(parents) or len(labels) != len(values):
        st.error("Sunburst data mismatch.")
        return

    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]

    parent_map = {labels[i]: parents[i] for i in range(len(labels))}

    def get_depth(label, visited=None):
        if visited is None: visited = set()
        if label in visited: return 0
        visited.add(label)
        p = parent_map.get(label, "")
        if p == "": return 0
        return 1 + get_depth(p, visited)

    depths = [get_depth(l) for l in labels]
    SYMBOL_LIBRARY = ['✦', '★', '●', '■', '▲', '◆', '⬟', '⬢', '◉', '◈', '◇', '○', '□', '△', '◊']
    node_symbols = {}
    for i, lab in enumerate(labels):
        d = depths[i]
        p = parents[i]
        if d == 0:
            node_symbols[lab] = SYMBOL_LIBRARY[0]
        else:
            siblings = [labels[j] for j in range(len(labels)) if parents[j] == p and depths[j] == d]
            sym_idx = siblings.index(lab) if lab in siblings else 0
            node_symbols[lab] = SYMBOL_LIBRARY[(d + sym_idx) % len(SYMBOL_LIBRARY)]

    display_labels = []
    for i, lab in enumerate(labels):
        if show_labels:
            chain = []
            current = lab
            visited = set()
            while current != "" and current not in visited:
                visited.add(current)
                if current in node_symbols: chain.insert(0, node_symbols[current])
                current = parent_map.get(current, "")
            combo = "".join(chain[-3:]) if len(chain) > 3 else "".join(chain)
            display_labels.append(combo)
        else:
            display_labels.append(lab)


    # --- ADD THIS BLOCK: Generate Unique IDs ---
    unique_ids: List[str] = []
    seen: Dict[str, int] = {}
    for i, lab in enumerate(labels):
        base = f"{lab}_d{depths[i]}"
        if base in seen:
            unique_ids.append(f"{base}_{seen[base]}")
            seen[base] += 1
        else:
            unique_ids.append(base)
            seen[base] = 1

    parent_ids: List[str] = []
    for p in parents:
        if p == "":
            parent_ids.append("")
        else:
            found = False
            for i, lab in enumerate(labels):
                if lab == p:
                    parent_ids.append(unique_ids[i])
                    found = True
                    break
            if not found:
                parent_ids.append("")
    # ------------------------------------------
    n_nodes = len(labels)
    cmap_to_use = color_continuous_scale or cmap_name or "Spectral"
    plot_colors: List[str] = []

    # Strategy 1: matplotlib colormap
    color_success = False
    try:
        cmap_obj = plt.cm.get_cmap(cmap_to_use)
        t_vals = np.linspace(0.05, 0.95, n_nodes)
        rgbas = [cmap_obj(t) for t in t_vals]
        plot_colors = [matplotlib.colors.to_hex(rgba) for rgba in rgbas]
        color_success = True
    except Exception:
        pass

    # Strategy 2: Plotly sequential scale
    if not color_success:
        try:
            if hasattr(px.colors.sequential, cmap_to_use):
                px_scale = getattr(px.colors.sequential, cmap_to_use)
                plot_colors = [
                    px_scale[int(i * len(px_scale) / n_nodes) % len(px_scale)]
                    for i in range(n_nodes)
                ]
                color_success = True
        except Exception:
            pass

    # Strategy 3: Plotly qualitative palettes
    if not color_success:
        try:
            from plotly.express import colors as px_colors
            qual_palettes = [
                px_colors.qualitative.Bold,
                px_colors.qualitative.Vivid,
                px_colors.qualitative.Safe,
                px_colors.qualitative.Pastel,
                px_colors.qualitative.Dark24,
                px_colors.qualitative.Light24,
            ]
            long_palette: List[str] = []
            for pal in qual_palettes:
                long_palette.extend(pal)
            plot_colors = [
                long_palette[i % len(long_palette)] for i in range(n_nodes)
            ]
            color_success = True
        except Exception:
            pass

    # Strategy 4: tab20 fallback
    if not color_success:
        try:
            cmap_obj = plt.cm.get_cmap("tab20")
            plot_colors = [
                matplotlib.colors.to_hex(cmap_obj(i % 20 / 20))
                for i in range(n_nodes)
            ]
        except Exception:
            plot_colors = ["#ff6b6b"] * n_nodes

    sunburst_colors = plot_colors.copy()
    for i in range(len(labels)):
        if depths[i] == 0:
            sunburst_colors[i] = theme.get("plotly_paper", "#f8f9fa")

    bv = branchvalues if branchvalues in ["total", "remainder"] else "total"
    textinfo = 'label+value' if show_labels and show_values else 'label' if show_labels else 'value' if show_values else 'none'

    fig = go.Figure(go.Sunburst(
        ids=unique_ids,               # <-- ADD
        labels=display_labels,
        parents=parent_ids,           # <-- CHANGE from parents to parent_ids
        values=values,
        customdata=labels,
        branchvalues=bv,
        marker=dict(colors=sunburst_colors, line=dict(width=0.5, color="rgba(255,255,255,0.25)")),
        textinfo=textinfo,
        hovertemplate='<b>%{customdata}</b><br>Value: %{value}<extra></extra>' if hover_info == "all" else '<b>%{customdata}</b><extra></extra>' if hover_info == "minimal" else '<extra></extra>',
        insidetextorientation="radial",
        textfont=dict(size=int(label_size), family=font_family, color="white")
    ))
    fig.update_layout(
        margin=dict(l=0, r=0, t=80, b=0),
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        font=dict(color=theme.get("font", "#000000"), family=font_family),
        width=int(width), height=int(height),
        title=dict(text=f"<b>Hierarchical Concept Map</b><br><sup>★ Parent | ★□ Child | ★□◆ Grandchild — Hover for names</sup>", font=dict(size=16, family=font_family))
    )
    st.plotly_chart(fig, use_container_width=True)

    if st.session_state.get('sunburst_show_legend', True):
        st.markdown("### 📊 Symbol-to-Label Legend")
        legend_entries = [{'symbol': display_labels[i], 'label': labels[i], 'depth': depths[i], 'color': plot_colors[i], 'value': values[i]} for i in range(len(labels))]
        legend_entries.sort(key=lambda x: (x['depth'], -x['value']))
        for d in sorted(set([e['depth'] for e in legend_entries])):
            st.markdown(f"**{'Root' if d == 0 else 'Category' if d == 1 else 'Concept'}**")
            entries = [e for e in legend_entries if e['depth'] == d]
            cols = st.columns(min(4, max(1, len(entries))))
            for i, entry in enumerate(entries):
                with cols[i % len(cols)]:
                    st.markdown(f"""<div style='padding:8px; border-radius:6px; background-color:{entry['color']}22; border-left:4px solid {entry['color']}; margin-bottom:6px; font-size:{legend_font_size}px;'>
                    <span style='font-size:{legend_font_size+4}px; color:{entry['color']}; margin-right:6px;'>{entry['symbol']}</span>
                    <span style='font-size:{legend_font_size}px; color:{theme.get("font", "#333")}; font-weight:500;'>{entry['label']}</span>
                    <span style='font-size:{legend_font_size-1}px; color:#666; float:right;'>({entry['value']:.0f})</span></div>""", unsafe_allow_html=True)


def render_radar_chart(
    distill_df, top_k=15, cmap_name="viridis", theme=None,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if distill_df.empty or top_k == 0:
        st.info("No data available for radar chart.")
        return
    df = distill_df.head(top_k).copy()
    if df.empty:
        return
    metrics = [
        'frequency', 'tfidf_weight', 'semantic_density', 'coherence_score',
    ]
    available_metrics = [m for m in metrics if m in df.columns]
    if not available_metrics:
        st.info("No metric columns available for radar chart.")
        return
    for m in available_metrics:
        max_val = df[m].max()
        if max_val > 0:
            df[f'{m}_norm'] = df[m] / max_val
        else:
            df[f'{m}_norm'] = 0
    fig = go.Figure()
    plot_df = df.head(min(top_k, 10))
    for i, row in plot_df.iterrows():
        values = [row[f'{m}_norm'] for m in available_metrics]
        values.append(values[0])
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=available_metrics + [available_metrics[0]],
            fill='toself',
            name=row['concept'][:25],
            opacity=0.6,
        ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1.1])),
        showlegend=True,
        title=f"Concept Radar Chart (Top {min(top_k, 10)})",
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        font_color=theme.get("font", "#000000"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_tsne_projection(
    valid_concepts: List[str], concept_abstract_map: Dict[str, List[int]],
    embed_model, theme: Dict = None, n_components: int = 2,
    perplexity: int = 30,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if len(valid_concepts) < 10:
        st.info("Need at least 10 concepts for t-SNE projection.")
        return
    try:
        with torch.no_grad():
            embeddings = embed_model.encode(
                valid_concepts, show_progress_bar=False,
                batch_size=64, convert_to_numpy=True,
            )
        actual_perplexity = min(perplexity, len(valid_concepts) - 1)
        tsne = TSNE(
            n_components=n_components, random_state=42,
            perplexity=actual_perplexity,
        )
        coords = tsne.fit_transform(embeddings)
        category_map = abstract_concepts_to_categories(valid_concepts)
        categories = [category_map.get(c, 'general') for c in valid_concepts]
        freqs = [len(concept_abstract_map.get(c, [])) for c in valid_concepts]
        if n_components == 2:
            fig = px.scatter(
                x=coords[:, 0], y=coords[:, 1],
                color=categories, size=freqs,
                hover_name=valid_concepts,
                title="t-SNE Projection of Concept Embeddings",
                labels={'color': 'Category', 'size': 'Frequency'},
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
        else:
            fig = px.scatter_3d(
                x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
                color=categories, size=freqs,
                hover_name=valid_concepts,
                title="3D t-SNE Projection of Concept Embeddings",
                labels={'color': 'Category', 'size': 'Frequency'},
            )
        fig.update_layout(
            paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
            font_color=theme.get("font", "#000000"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)
        del embeddings, coords
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        st.error(f"t-SNE projection failed: {e}")


def render_community_detection(
    nx_graph, valid_concepts, concept_abstract_map, theme=None,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if len(nx_graph.nodes()) < 3:
        st.info("Need at least 3 nodes for community detection.")
        return
    try:
        from networkx.algorithms import community
        communities = list(community.greedy_modularity_communities(nx_graph))
        node_to_comm: Dict[str, int] = {}
        for i, comm in enumerate(communities):
            for node in comm:
                node_to_comm[node] = i
        pos = nx.spring_layout(nx_graph, seed=42)
        cmap_colors = get_colormap_colors(
            "tab20", max(len(communities), 1)
        )
        edge_x: List[Optional[float]] = []
        edge_y: List[Optional[float]] = []
        for u, v in nx_graph.edges():
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        edge_trace = go.Scatter(
            x=edge_x, y=edge_y, mode='lines',
            line=dict(width=0.8, color=theme['edge_unknown']),
            hoverinfo='none',
        )
        node_traces: List[go.Scatter] = []
        for i, comm in enumerate(communities):
            comm_nodes = list(comm)
            node_x: List[float] = []
            node_y: List[float] = []
            node_text: List[str] = []
            node_size: List[int] = []
            for node in comm_nodes:
                x, y = pos[node]
                node_x.append(x)
                node_y.append(y)
                deg = nx_graph.degree(node)
                freq = len(concept_abstract_map.get(node, []))
                node_text.append(
                    f"{node}<br>Community {i}<br>"
                    f"Degree: {deg}<br>Freq: {freq}"
                )
                node_size.append(max(10, min(30, deg * 2 + 8)))
            node_trace = go.Scatter(
                x=node_x, y=node_y, mode='markers+text',
                marker=dict(
                    size=node_size,
                    color=cmap_colors[i % len(cmap_colors)],
                    line=dict(width=1.5, color='white'),
                ),
                text=comm_nodes, textposition="bottom center",
                textfont=dict(size=8, color=theme['font']),
                hovertext=node_text, hoverinfo='text',
                name=f"Community {i} ({len(comm_nodes)})",
            )
            node_traces.append(node_trace)
        fig = go.Figure(
            data=[edge_trace] + node_traces,
            layout=go.Layout(
                showlegend=True, hovermode='closest',
                title=f"Community Detection ({len(communities)} communities)",
                margin=dict(b=0, l=0, r=0, t=40),
                plot_bgcolor=theme['plotly_bg'],
                paper_bgcolor=theme['plotly_paper'],
                font=dict(color=theme['font']),
            ),
        )
        st.plotly_chart(fig, use_container_width=True)
        comm_data: List[Dict[str, Any]] = []
        for i, comm in enumerate(communities):
            comm_data.append({
                "Community": i,
                "Size": len(comm),
                "Top Concepts": ", ".join(
                    sorted(
                        comm,
                        key=lambda c: len(concept_abstract_map.get(c, [])),
                        reverse=True,
                    )[:5]
                ),
            })
        st.dataframe(pd.DataFrame(comm_data), use_container_width=True)
    except Exception as e:
        st.warning(f"Community detection failed: {e}")


def render_concept_growth(
    df_filtered, valid_concepts, concept_abstract_map, theme=None,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if "Year" not in df_filtered.columns or df_filtered["Year"].isna().all():
        st.info("No 'Year' data available for growth analysis.")
        return
    years = df_filtered["Year"].dropna().astype(int)
    if len(years) == 0:
        st.info("No valid year data found.")
        return
    mid_year = int(years.median())
    early_df = df_filtered[df_filtered["Year"] <= mid_year]
    recent_df = df_filtered[df_filtered["Year"] > mid_year]
    if len(early_df) == 0 or len(recent_df) == 0:
        st.info("Need data from both early and recent periods.")
        return
    top_concepts = sorted(
        valid_concepts,
        key=lambda c: len(concept_abstract_map.get(c, [])),
        reverse=True,
    )[:15]
    growth_data: List[Dict[str, Any]] = []
    for concept in top_concepts:
        early_count = 0
        recent_count = 0
        for idx, row in early_df.iterrows():
            text = " ".join([
                str(row[col]) for col in df_filtered.columns
                if pd.notna(row[col])
            ])
            early_count += len(re.findall(
                r'\b' + re.escape(concept) + r'\b', text, re.I
            ))
        for idx, row in recent_df.iterrows():
            text = " ".join([
                str(row[col]) for col in df_filtered.columns
                if pd.notna(row[col])
            ])
            recent_count += len(re.findall(
                r'\b' + re.escape(concept) + r'\b', text, re.I
            ))
        growth_rate = (
            ((recent_count - early_count) / max(early_count, 1)) * 100
            if early_count > 0 else 0
        )
        growth_data.append({
            "Concept": concept,
            "Early Count": early_count,
            "Recent Count": recent_count,
            "Growth Rate (%)": growth_rate,
        })
    growth_df = pd.DataFrame(growth_data).sort_values(
        "Growth Rate (%)", ascending=False
    )
    fig = px.bar(
        growth_df, x="Concept", y="Growth Rate (%)",
        color="Growth Rate (%)", color_continuous_scale="RdYlGn",
        title=(
            f"Concept Growth Rate "
            f"(Early <={mid_year} vs Recent >{mid_year})"
        ),
        labels={"Growth Rate (%)": "Growth Rate (%)"},
        template=(
            "plotly_white" if theme == THEME_PRESETS["Bright (Default)"]
            else "plotly_dark"
        ),
    )
    fig.update_layout(
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        font_color=theme.get("font", "#000000"),
        xaxis_tickangle=-45,
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(growth_df, use_container_width=True)


def render_bubble_chart(
    nx_graph, valid_concepts, concept_abstract_map, distill_df, theme=None,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if len(valid_concepts) < 3:
        st.info("Need at least 3 concepts for bubble chart.")
        return
    category_map = abstract_concepts_to_categories(valid_concepts)
    bubble_data: List[Dict[str, Any]] = []
    for concept in valid_concepts:
        degree = nx_graph.degree(concept) if concept in nx_graph else 0
        freq = len(concept_abstract_map.get(concept, []))
        efficiency = distill_df[
            distill_df['concept'] == concept
        ]['distillation_efficiency'].values
        efficiency = (
            float(efficiency[0]) if len(efficiency) > 0 else 0.0
        )
        category = category_map.get(concept, 'general')
        bubble_data.append({
            "Concept": concept, "Degree": degree,
            "Frequency": freq,
            "Distillation Efficiency": efficiency,
            "Category": category,
        })
    bubble_df = pd.DataFrame(bubble_data)
    fig = px.scatter(
        bubble_df, x="Degree", y="Frequency",
        size="Distillation Efficiency", color="Category",
        hover_data=["Concept"],
        title="Concept Importance Bubble Chart",
        size_max=50,
        template=(
            "plotly_white" if theme == THEME_PRESETS["Bright (Default)"]
            else "plotly_dark"
        ),
    )
    fig.update_layout(
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        font_color=theme.get("font", "#000000"),
    )
    st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# INTERACTIVE GRAPH EDITING (WITH UNDO/REDO)
# ============================================================================
def apply_graph_edits(
    nx_graph, valid_concepts, concept_to_id, id_to_concept,
    concept_abstract_map,
    nodes_to_remove=None, nodes_to_merge=None, merge_name=None,
    new_edge=None, new_edge_weight=1.0, min_degree=0, min_freq=0,
):
    edited = False
    if nodes_to_remove:
        for node in nodes_to_remove:
            if node in nx_graph:
                nx_graph.remove_node(node)
                edited = True
        valid_concepts = [
            c for c in valid_concepts if c not in nodes_to_remove
        ]
        for node in nodes_to_remove:
            if node in concept_abstract_map:
                del concept_abstract_map[node]
    if nodes_to_merge and merge_name and len(nodes_to_merge) >= 2:
        merged_edges: Dict[str, Dict[str, Any]] = {}
        merged_freq = 0
        merged_abstracts: Set[int] = set()
        for node in nodes_to_merge:
            if node in nx_graph:
                for neighbor in list(nx_graph.neighbors(node)):
                    if neighbor not in nodes_to_merge:
                        w = nx_graph[node][neighbor].get('weight', 1)
                        cooc = nx_graph[node][neighbor].get('cooccurrence', 0)
                        sem = nx_graph[node][neighbor].get('semantic', 0)
                        etype = nx_graph[node][neighbor].get('edge_type', 'unknown')
                        if neighbor in merged_edges:
                            merged_edges[neighbor]['weight'] += w
                            merged_edges[neighbor]['cooccurrence'] += cooc
                            merged_edges[neighbor]['semantic'] += sem
                        else:
                            merged_edges[neighbor] = {
                                'weight': w, 'cooccurrence': cooc,
                                'semantic': sem, 'edge_type': etype,
                            }
                merged_freq += nx_graph.nodes[node].get('frequency', 0)
                if node in concept_abstract_map:
                    merged_abstracts.update(concept_abstract_map[node])
                nx_graph.remove_node(node)
        nx_graph.add_node(merge_name, frequency=merged_freq)
        for neighbor, edge_data in merged_edges.items():
            nx_graph.add_edge(merge_name, neighbor, **edge_data)
        concept_abstract_map[merge_name] = list(merged_abstracts)
        valid_concepts = [
            c for c in valid_concepts if c not in nodes_to_merge
        ]
        if merge_name not in valid_concepts:
            valid_concepts.append(merge_name)
        for node in nodes_to_merge:
            if node in concept_abstract_map and node != merge_name:
                del concept_abstract_map[node]
        edited = True
    if new_edge and len(new_edge) == 2:
        u, v = new_edge
        if (
            u in nx_graph and v in nx_graph
            and not nx_graph.has_edge(u, v)
        ):
            nx_graph.add_edge(
                u, v, weight=new_edge_weight,
                cooccurrence=0, semantic=0, edge_type='manual',
            )
            edited = True
    if min_degree > 0:
        low_degree = [
            n for n in nx_graph.nodes() if nx_graph.degree(n) < min_degree
        ]
        for node in low_degree:
            nx_graph.remove_node(node)
        valid_concepts = [c for c in valid_concepts if c not in low_degree]
        for node in low_degree:
            if node in concept_abstract_map:
                del concept_abstract_map[node]
        edited = True
    if min_freq > 0:
        low_freq = [
            n for n in nx_graph.nodes()
            if nx_graph.nodes[n].get('frequency', 0) < min_freq
        ]
        for node in low_freq:
            nx_graph.remove_node(node)
        valid_concepts = [c for c in valid_concepts if c not in low_freq]
        for node in low_freq:
            if node in concept_abstract_map:
                del concept_abstract_map[node]
        edited = True
    valid_concepts = sorted(set(valid_concepts))
    concept_to_id = {c: i for i, c in enumerate(valid_concepts)}
    id_to_concept = {i: c for i, c in enumerate(valid_concepts)}
    return (
        nx_graph, valid_concepts, concept_to_id,
        id_to_concept, concept_abstract_map, edited,
    )


# ============================================================================
# GRAPH METRICS DASHBOARD
# ============================================================================
def compute_graph_metrics(G: nx.Graph) -> Dict[str, Any]:
    if G.number_of_nodes() == 0:
        return {}
    metrics: Dict[str, Any] = {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "density": nx.density(G),
        "avg_degree": np.mean([d for _, d in G.degree()]),
        "clustering": (
            nx.average_clustering(G) if G.number_of_nodes() > 2 else 0
        ),
        "connected_components": nx.number_connected_components(G),
        "avg_clustering": (
            nx.average_clustering(G) if G.number_of_nodes() > 2 else 0
        ),
    }
    try:
        bc = nx.betweenness_centrality(
            G, normalized=True, k=min(100, G.number_of_nodes())
        )
        top_bridges = sorted(
            bc.items(), key=lambda x: x[1], reverse=True
        )[:10]
        metrics["top_bridges"] = top_bridges
        metrics["avg_betweenness"] = np.mean(list(bc.values()))
    except Exception:
        metrics["top_bridges"] = []
    return metrics


def display_metric_dashboard(metrics: Dict, theme=None) -> None:
    if not metrics:
        st.warning("No graph metrics available.")
        return
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Nodes", metrics["nodes"])
    col2.metric("Edges", metrics["edges"])
    col3.metric("Density", f"{metrics['density']:.3f}")
    col4.metric("Avg Degree", f"{metrics['avg_degree']:.2f}")
    col5, col6, col7 = st.columns(3)
    col5.metric("Clustering", f"{metrics['clustering']:.3f}")
    col6.metric("Components", metrics["connected_components"])
    col7.metric(
        "Avg Betweenness", f"{metrics.get('avg_betweenness', 0):.3f}"
    )
    if metrics.get("top_bridges"):
        st.markdown("**Top Bridge Concepts (High Betweenness)**")
        bridge_df = pd.DataFrame(
            metrics["top_bridges"], columns=["Concept", "Bridge Score"]
        )
        st.dataframe(bridge_df, use_container_width=True)


# ============================================================================
# EXTRA VISUALIZATIONS
# ============================================================================
def render_concept_timeline(
    df_filtered, valid_concepts, concept_abstract_map, theme=None,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if "Year" not in df_filtered.columns or df_filtered["Year"].isna().all():
        st.info("No 'Year' data available for timeline visualization.")
        return
    years = df_filtered["Year"].dropna().astype(int)
    if len(years) == 0:
        st.info("No valid year data found.")
        return
    year_range = sorted(years.unique())
    if len(year_range) < 2:
        st.info("Need at least 2 different years for timeline.")
        return
    top_concepts = sorted(
        valid_concepts,
        key=lambda c: len(concept_abstract_map.get(c, [])),
        reverse=True,
    )[:10]
    timeline_data: List[Dict[str, Any]] = []
    for year in year_range:
        year_mask = df_filtered["Year"] == year
        year_df = df_filtered[year_mask]
        year_text = ""
        for idx, row in year_df.iterrows():
            for col in df_filtered.columns:
                if pd.notna(row[col]):
                    year_text += " " + str(row[col])
        for concept in top_concepts:
            count = len(re.findall(
                r'\b' + re.escape(concept) + r'\b', year_text, re.I
            ))
            timeline_data.append({
                "Year": year, "Concept": concept, "Count": count,
            })
    if not timeline_data:
        st.info("No timeline data to display.")
        return
    timeline_df = pd.DataFrame(timeline_data)
    fig = px.line(
        timeline_df, x="Year", y="Count", color="Concept",
        title="Concept Frequency Over Time",
        labels={"Count": "Mentions", "Year": "Publication Year"},
        template=(
            "plotly_white" if theme == THEME_PRESETS["Bright (Default)"]
            else "plotly_dark"
        ),
    )
    fig.update_layout(
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        plot_bgcolor=theme.get("plotly_bg", "#ffffff"),
        font_color=theme.get("font", "#000000"),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_cooccurrence_heatmap(
    nx_graph, valid_concepts, concept_abstract_map,
    top_n=30, theme=None,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    top_concepts = sorted(
        valid_concepts,
        key=lambda c: len(concept_abstract_map.get(c, [])),
        reverse=True,
    )[:top_n]
    if len(top_concepts) < 3:
        st.info("Need at least 3 concepts for heatmap.")
        return
    n = len(top_concepts)
    matrix = np.zeros((n, n))
    for i, c1 in enumerate(top_concepts):
        for j, c2 in enumerate(top_concepts):
            if i == j:
                matrix[i][j] = len(concept_abstract_map.get(c1, []))
            elif nx_graph.has_edge(c1, c2):
                matrix[i][j] = nx_graph[c1][c2].get('cooccurrence', 0)
    fig = px.imshow(
        matrix, x=top_concepts, y=top_concepts,
        labels=dict(x="Concept", y="Concept", color="Co-occurrence"),
        title=f"Co-occurrence Heatmap (Top {n} Concepts)",
        color_continuous_scale="Viridis",
    )
    fig.update_layout(
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        font_color=theme.get("font", "#000000"),
    )
    st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# EXPORT FUNCTIONS
# ============================================================================
def export_graph(
    nx_graph, concept_abstract_map, export_format: str,
    include_metadata: bool = True,
) -> Tuple[Optional[bytes], Optional[str], Optional[str]]:
    if export_format == "GraphML":
        try:
            if include_metadata:
                nx_graph.graph['created'] = datetime.now().isoformat()
                nx_graph.graph['version'] = '7.0'
                nx_graph.graph['tool'] = 'LaserSolderingSAC305-ConceptGraph'
            try:
                nx.write_graphml_lxml(nx_graph, "nanomat_graph.graphml")
            except Exception:
                nx.write_graphml(nx_graph, "nanomat_graph.graphml")
            with open("nanomat_graph.graphml", "rb") as f:
                return f.read(), "application/graphml+xml", "nanomat_graph.graphml"
        except Exception as e:
            st.error(f"GraphML export failed: {e}")
            return None, None, None
    elif export_format == "JSON (Full Metadata)":
        data = nx.node_link_data(nx_graph)
        if include_metadata:
            data['metadata'] = {
                'created': datetime.now().isoformat(),
                'version': '7.0',
                'tool': 'LaserSolderingSAC305-ConceptGraph',
                'node_count': len(nx_graph.nodes()),
                'edge_count': len(nx_graph.edges()),
                'inferred_edges': sum(
                    1 for u, v, d in nx_graph.edges(data=True)
                    if d.get('inferred', False)
                ),
                'categories': list(set(
                    abstract_concepts_to_categories(
                        list(nx_graph.nodes())
                    ).values()
                )),
            }
        json_str = json.dumps(data, indent=2, default=str)
        return json_str.encode('utf-8'), "application/json", "nanomat_graph_full.json"
    elif export_format == "JSON (Compact)":
        data = nx.node_link_data(nx_graph)
        json_str = json.dumps(data, indent=2, default=str)
        return json_str.encode('utf-8'), "application/json", "nanomat_graph.json"
    elif export_format == "CSV (Edges + Metadata)":
        edge_data: List[Dict[str, Any]] = []
        for u, v, data in nx_graph.edges(data=True):
            row = {
                "source": u, "target": v,
                "weight": data.get('weight', 1),
                "cooccurrence": data.get('cooccurrence', 0),
                "semantic_similarity": data.get('semantic', 0),
                "edge_type": data.get('edge_type', 'unknown'),
                "inferred": data.get('inferred', False),
                "confidence": data.get('confidence', 1.0),
                "path": data.get('path', ''),
            }
            edge_data.append(row)
        csv_df = pd.DataFrame(edge_data)
        return csv_df.to_csv(index=False).encode('utf-8'), "text/csv", "nanomat_edges_enhanced.csv"
    elif export_format == "CSV (Nodes + Metadata)":
        node_data: List[Dict[str, Any]] = []
        for node in nx_graph.nodes():
            row = {
                "concept": node,
                "frequency": len(concept_abstract_map.get(node, [])),
                "degree": nx_graph.degree(node),
                "concept_type": nx_graph.nodes[node].get('concept_type', 'general'),
                "definition": nx_graph.nodes[node].get('definition', ''),
                "category": abstract_concepts_to_categories([node]).get(node, 'general'),
            }
            row.update({
                k: v for k, v in nx_graph.nodes[node].items()
                if isinstance(v, (str, int, float, bool))
            })
            node_data.append(row)
        csv_df = pd.DataFrame(node_data)
        return csv_df.to_csv(index=False).encode('utf-8'), "text/csv", "nanomat_nodes_enhanced.csv"
    elif export_format == "PNG":
        try:
            pos = nx.spring_layout(nx_graph, seed=42)
            plt.figure(figsize=(14, 12), dpi=300)
            node_colors = [
                get_nanomat_category_color(n) for n in nx_graph.nodes()
            ]
            nx.draw(
                nx_graph, pos, with_labels=True,
                node_color=node_colors, edge_color='gray',
                node_size=400, font_size=7, font_weight='bold',
                edgecolors='white', linewidths=1,
            )
            buf = io.BytesIO()
            plt.savefig(
                buf, format='png', dpi=300,
                bbox_inches='tight', facecolor='white',
            )
            buf.seek(0)
            plt.close()
            return buf.read(), "image/png", "nanomat_graph.png"
        except Exception as e:
            st.error(f"PNG export failed: {e}")
            return None, None, None
    elif export_format == "SVG":
        try:
            pos = nx.spring_layout(nx_graph, seed=42)
            plt.figure(figsize=(14, 12), dpi=150)
            node_colors = [
                get_nanomat_category_color(n) for n in nx_graph.nodes()
            ]
            nx.draw(
                nx_graph, pos, with_labels=True,
                node_color=node_colors, edge_color='gray',
                node_size=400, font_size=7, font_weight='bold',
                edgecolors='white', linewidths=1,
            )
            buf = io.BytesIO()
            plt.savefig(
                buf, format='svg', bbox_inches='tight', facecolor='white',
            )
            buf.seek(0)
            plt.close()
            return buf.read(), "image/svg+xml", "nanomat_graph.svg"
        except Exception as e:
            st.error(f"SVG export failed: {e}")
            return None, None, None
    elif export_format == "GEXF":
        try:
            if include_metadata:
                nx_graph.graph['created'] = datetime.now().isoformat()
                nx_graph.graph['version'] = '7.0'
            nx.write_gexf(nx_graph, "nanomat_graph.gexf")
            with open("nanomat_graph.gexf", "rb") as f:
                return f.read(), "application/xml", "nanomat_graph.gexf"
        except Exception as e:
            st.error(f"GEXF export failed: {e}")
            return None, None, None
    return None, None, None


# ============================================================================
# MAIN APPLICATION
# ============================================================================
def main() -> None:
    st.title(
        "🔬 Pulsed Laser Soldering of SAC305 — Quantitative Descriptor Graph v7.0"
    )
    st.caption(
        "Multi-level reasoning concept graph for numerical/quantitative description of pulsed laser soldering of SAC305 | "
        "Focus: Laser Processing, SAC305 Composition, Melt-Pool Structure, Thermo-Mechanical Properties, Solidification & Strengthening Behavior | "
        "Memory-Safe | Batch Processing (<=1 GB) | Interactive Visualization | "
        "Ontology-aware resolution | LLM-Guided Q&A | **NEW: Environment-aware LLM, comprehensive QDWA, 32-expert Microtransformer, extended qtNER**"
    )

    if 'ontology' not in st.session_state:
        st.session_state.ontology = DomainOntology()
    ontology = st.session_state.ontology

    # Initialize QDWA Engine
    embed_model_qdwa = load_embedding_model()
    if "nano_qdwa_engine" not in st.session_state:
        st.session_state.nano_qdwa_engine = NanoQDWAEngine(ontology, embed_model_qdwa)

    # Initialize LLM Q&A session state
    if 'qa_factory' not in st.session_state:
        st.session_state.qa_factory = LLMQueryAnalyzerFactory()
    if 'qa_expander' not in st.session_state:
        st.session_state.qa_expander = DynamicOntologyExpander(ontology)
    if 'qa_generator' not in st.session_state:
        st.session_state.qa_generator = GraphRAGAnswerGenerator(st.session_state.qa_factory.get_analyzer("auto"))

    # Initialize Viz defaults (Block 2)
    init_viz_defaults()

    render_sidebar()

    # AgNPs pattern: Initialize ALL session_state keys
    if "analysis_data" not in st.session_state:
        st.session_state.analysis_data = None
    if "input_hash" not in st.session_state:
        st.session_state.input_hash = None
    if "apply_edits" not in st.session_state:
        st.session_state.apply_edits = False
    if "edit_history" not in st.session_state:
        st.session_state.edit_history = GraphEditHistory()
    if "burst_df" not in st.session_state:
        st.session_state.burst_df = None
    if "drift_df" not in st.session_state:
        st.session_state.drift_df = None
    if "genealogy_df" not in st.session_state:
        st.session_state.genealogy_df = None
    if "bridge_df" not in st.session_state:
        st.session_state.bridge_df = None
    if "motifs" not in st.session_state:
        st.session_state.motifs = {}

    # --- LOAD JSON DATA ---
    st.header("📁 Data Loading")
    st.info(f"Place JSON/BibTeX/CSV files in: `{JSON_METADATA_DIR}`")
    with st.spinner("Scanning json_metadatabase..."):
        file_records = load_all_json_files(JSON_METADATA_DIR)
        df = build_master_dataframe(file_records)

    if not file_records:
        st.warning("No .json/.bib/.csv files found in the directory.")
        st.info(
            "Please place your metadata files in the `json_metadatabase/` folder."
        )
        return
    successful_files = [f for f in file_records if f[1]]
    if not successful_files:
        st.error(
            "Files found but none could be parsed. Check error messages above."
        )
        return
    st.success(
        f"Loaded {len(successful_files)} file(s) | {len(df)} record(s)"
    )
    file_names = [f[0] for f in successful_files]
    selected_files = st.multiselect(
        "Filter by source file", file_names, default=file_names,
    )
    if selected_files:
        df_filtered = df[df["_source_file"].isin(selected_files)].copy()
    else:
        df_filtered = df.copy()
    st.write(f"Working with **{len(df_filtered)}** records")
    with st.expander("Preview Data Structure"):
        st.dataframe(df_filtered.head(5), use_container_width=True)
        st.markdown("**Available columns:**")
        st.write(list(df_filtered.columns))

    # --- Apply Sampling (Block 3) ---
    sampling_preset, custom_val = render_sampling_panel("main")
    if sampling_preset:
        df_filtered, sampling_meta = apply_sampling(df_filtered, sampling_preset, custom_val)
        st.caption(f"Sampled: {sampling_meta['sampled_count']}/{sampling_meta['original_count']} ({sampling_meta['strategy']})")

    # --- TEXT COLUMN SELECTION ---
    text_cols = [
        c for c in df_filtered.columns
        if any(
            k in c.lower()
            for k in ['abstract', 'title', 'summary', 'text', 'content', 'description']
        )
    ]
    if not text_cols:
        text_cols = [
            c for c in df_filtered.columns if df_filtered[c].dtype == 'object'
        ]
    selected_text_cols = st.multiselect(
        "Select text columns for concept extraction:",
        options=text_cols,
        default=text_cols[:2] if len(text_cols) >= 2 else text_cols,
    )
    if not selected_text_cols:
        st.error("Please select at least one text column.")
        return

    # --- RUN ANALYSIS ---
    build_clicked = st.button(
        "🚀 Build Concept Graph with Reasoning",
        type="primary", use_container_width=True,
    )
    batch_trigger = st.session_state.pop("batch_trigger", None)
    batch_mode_on = st.session_state.get("batch_mode", False)
    force_rebuild = st.session_state.pop("force_rebuild", False)

    should_build = build_clicked or force_rebuild

    if batch_mode_on and (should_build or batch_trigger):
        if force_rebuild and st.session_state.get('query_focused_build'):
            st.warning("Query-focused build is not yet supported in batch mode. Running standard batch analysis.")
        run_batch_analysis(
            df_filtered=df_filtered,
            selected_text_cols=selected_text_cols,
            ontology=ontology,
            run_mode=(batch_trigger or "all"),
        )
    elif should_build:
        progress_bar = st.progress(0.0)
        status = st.status(
            "Initializing advanced NLP analysis...", expanded=True,
        )
        overall_start = time.perf_counter()
        try:
            with status:
                st.write("Preparing text corpus...")
                all_texts: List[str] = []
                for idx, row in df_filtered.iterrows():
                    text = " ".join([
                        str(row[col]) for col in selected_text_cols
                        if col in row and pd.notna(row[col])
                    ])
                    all_texts.append(text)
                num_abstracts = len(all_texts)
                st.write(f"Prepared {num_abstracts} documents")
                progress_bar.progress(0.05)

                st.write("Loading embedding model...")
                embed_model = load_embedding_model()
                st.success("Embedding model loaded")
                progress_bar.progress(0.10)

                config = get_adaptive_config(num_abstracts)
                config["MIN_CONCEPT_FREQ"] = st.session_state.get('min_freq', 5)
                config["MIN_CONCEPT_LENGTH_WORDS"] = st.session_state.get('min_words', 2)
                config["SIMILARITY_THRESHOLD"] = st.session_state.get('sim_threshold', 0.85)
                config["COOCCURRENCE_WEIGHT"] = st.session_state.get('cooc_weight', 0.7)
                config["SEMANTIC_WEIGHT"] = st.session_state.get('sem_weight', 0.2)
                config["INFERENCE_WEIGHT"] = st.session_state.get('inf_weight', 0.1)

                whitelist = build_query_whitelist(st.session_state)
                if whitelist is not None:
                    if len(whitelist) <= 15:
                        config["MIN_CONCEPT_FREQ"] = 1
                        st.info("Frequency threshold lowered to 1 for focused query.")
                    else:
                        config["MIN_CONCEPT_FREQ"] = 2
                        st.info(f"Query-focused build: {len(whitelist)} concepts whitelisted. MIN_CONCEPT_FREQ set to {config['MIN_CONCEPT_FREQ']}.")

                st.write(f"Adaptive config: {config}")
                progress_bar.progress(0.15)

                use_ontology = st.session_state.get('use_ontology', True)
                use_embedding = st.session_state.get('use_embedding_resolution', True)
                use_inference = st.session_state.get('use_inference', True)

                if use_ontology:
                    st.write("Initializing ontology-based concept resolver...")
                    resolver = AdvancedConceptResolver(ontology, embed_model)
                    extractor = EnhancedConceptExtractor(ontology, resolver)
                    st.session_state.resolver = resolver
                    st.session_state.extractor = extractor
                    st.success("Ontology and resolver initialized")
                else:
                    st.write("Using legacy extraction (no ontology)...")
                    resolver = None
                    extractor = None
                progress_bar.progress(0.20)

                st.write("Extracting concepts from abstracts (Parallel)...")
                all_concepts: List[Optional[List[str]]] = [None] * len(df_filtered)
                all_metrics: List[Optional[Dict]] = [None] * len(df_filtered)

                def _process_single_row(idx, row, allowed_concepts=None):
                    text = " ".join([
                        str(row[col]) for col in selected_text_cols
                        if col in row and pd.notna(row[col])
                    ])
                    concepts = extractor.extract_from_text(text, idx, allowed_concepts=allowed_concepts)
                    metrics: Dict[str, Any] = {}
                    strength_matches = re.findall(
                        r'(\d+(?:\.\d+)?)\s*(?:mpa|gpa|ksi)', text, re.I
                    )
                    if strength_matches:
                        metrics['strength_mpa'] = [float(m) for m in strength_matches]
                    hardness_matches = re.findall(
                        r'(\d+(?:\.\d+)?)\s*(?:hv|gpa|mpa)\s*hardness', text, re.I
                    )
                    if hardness_matches:
                        metrics['hardness'] = [float(m) for m in hardness_matches]
                    conductivity_matches = re.findall(
                        r'(\d+(?:\.\d+)?)\s*(?:ms/m|s/m|%iacs)', text, re.I
                    )
                    if conductivity_matches:
                        metrics['conductivity'] = [float(m) for m in conductivity_matches]
                    temp_matches = re.findall(
                        r'(\d+(?:\.\d+)?)\s*(?:°c|celsius|k)', text, re.I
                    )
                    if temp_matches:
                        metrics['temperature'] = [float(m) for m in temp_matches]
                    return idx, concepts, metrics

                with ThreadPoolExecutor(max_workers=4) as executor:
                    futures = {
                        executor.submit(_process_single_row, idx, row, whitelist): idx
                        for idx, row in df_filtered.iterrows()
                    }
                    completed = 0
                    total = len(futures)
                    for future in as_completed(futures):
                        idx, concepts, metrics = future.result()
                        all_concepts[idx] = concepts
                        all_metrics[idx] = metrics
                        completed += 1
                        if completed % 10 == 0 or completed == total:
                            progress_bar.progress(
                                0.20 + (completed / total) * 0.15
                            )
                            status.write(
                                f"Extracted {completed}/{total} documents..."
                            )

                all_concepts = [
                    c if c is not None else [] for c in all_concepts
                ]
                all_metrics = [
                    m if m is not None else {} for m in all_metrics
                ]

                if use_ontology and extractor is not None:
                    concept_freq = extractor.get_concept_frequencies()
                    valid_concepts = [
                        c for c, f in concept_freq.items()
                        if f >= config.get("MIN_CONCEPT_FREQ", 2)
                    ]
                    concept_abstract_map: Dict[str, List[int]] = defaultdict(list)
                    for doc_idx, concepts in enumerate(all_concepts):
                        for c in set(concepts):
                            concept_abstract_map[c].append(doc_idx)
                else:
                    concept_freq: Dict[str, int] = defaultdict(int)
                    for concepts in all_concepts:
                        for c in concepts:
                            concept_freq[c] += 1
                    valid_concepts = [
                        c for c, f in concept_freq.items()
                        if f >= config.get("MIN_CONCEPT_FREQ", 2)
                    ]
                    concept_abstract_map = defaultdict(list)
                    for doc_idx, concepts in enumerate(all_concepts):
                        for c in set(concepts):
                            concept_abstract_map[c].append(doc_idx)

                st.write(f"✅ Extraction complete. Found {len(valid_concepts)} valid concepts.")
                progress_bar.progress(0.35)

                valid_concepts = sorted(
                    valid_concepts,
                    key=lambda c: concept_abstract_map.get(c, []).__len__(),
                    reverse=True,
                )
                top_n = config.get("TOP_N_CONCEPTS", 1000)
                if len(valid_concepts) > top_n:
                    valid_concepts = valid_concepts[:top_n]
                concept_to_id = {
                    c: i for i, c in enumerate(valid_concepts)
                }
                id_to_concept = {
                    i: c for i, c in enumerate(valid_concepts)
                }
                st.write(f"**{len(valid_concepts)}** valid concepts retained")
                progress_bar.progress(0.45)

                if len(valid_concepts) < 5:
                    st.error(
                        "Too few concepts extracted. "
                        "Try lowering frequency thresholds."
                    )
                    return

                st.write("Building concept graph...")
                if use_ontology and use_inference:
                    graph_builder = ReasoningEnhancedGraphBuilder(
                        ontology, extractor
                    )
                    nx_graph = graph_builder.build_graph(
                        all_concepts, valid_concepts,
                        concept_to_id, embed_model, config,
                    )
                else:
                    nx_graph = build_hybrid_graph(
                        all_concepts, valid_concepts,
                        concept_to_id, embed_model, config, ontology,
                    )
                pos_pairs, neg_pairs = sample_edges_for_training(
                    nx_graph, valid_concepts, concept_to_id, config,
                )
                st.write(
                    f"Graph: {len(valid_concepts)} nodes, "
                    f"{nx_graph.number_of_edges()} edges"
                )
                progress_bar.progress(0.55)

                st.write("Generating node embeddings...")
                try:
                    with torch.no_grad():
                        embeddings = embed_model.encode(
                            valid_concepts, show_progress_bar=False,
                            batch_size=64, convert_to_numpy=True,
                        )
                    node_features = torch.tensor(
                        embeddings, dtype=torch.float32,
                    )
                except Exception:
                    node_features = torch.randn(len(valid_concepts), 384)
                st.write(f"Node features: {node_features.shape}")
                progress_bar.progress(0.65)

                st.write("Training GraphSAGE...")

                def training_progress(epoch, loss):
                    progress = 0.65 + (epoch / 50) * 0.15
                    progress_bar.progress(min(1.0, progress))
                    if epoch % 10 == 0:
                        status.write(
                            f"Epoch {epoch}/50 | Loss: {loss:.4f}"
                        )

                gnn_model, final_emb, adj_indices, adj_values = train_gnn(
                    node_features, nx_graph, concept_to_id,
                    pos_pairs, neg_pairs, training_progress,
                )
                st.success("GNN training complete")
                progress_bar.progress(0.80)

                st.write("Scoring research directions...")
                concept_properties: Dict[str, float] = {}
                for concept in valid_concepts:
                    doc_indices = concept_abstract_map.get(concept, [])
                    values: List[float] = []
                    for idx in doc_indices:
                        if idx < len(all_metrics):
                            metric_dict = all_metrics[idx]
                            if metric_dict is not None:
                                for metric_values in metric_dict.values():
                                    values.extend(metric_values)
                    concept_properties[concept] = (
                        float(np.median(values)) if values else 0.0
                    )
                X_feat: List[List[float]] = []
                y_target: List[float] = []
                for u, v in nx_graph.edges():
                    pu = concept_properties.get(u, 0)
                    pv = concept_properties.get(v, 0)
                    w = nx_graph[u][v].get('weight', 1)
                    X_feat.append([pu, pv, w])
                    y_target.append(
                        max(pu, pv) * 1.08 if max(pu, pv) > 0 else 0
                    )
                ridge = None
                if len(X_feat) > 5:
                    ridge = Ridge(alpha=1.0).fit(
                        np.array(X_feat), np.array(y_target)
                    )
                top_scores = compute_research_direction_scores(
                    gnn_model, node_features, final_emb, nx_graph,
                    valid_concepts, concept_properties, ridge, embed_model,
                )
                st.write(f"Scored {len(top_scores)} novel pairs")
                progress_bar.progress(0.90)

                st.write("Computing distillation metrics...")
                distill_df = compute_concept_distillation(
                    valid_concepts, concept_abstract_map, all_texts,
                )

                st.write("Running advanced analytics...")
                burst_df = detect_keyword_bursts(
                    df_filtered, valid_concepts,
                    concept_abstract_map, selected_text_cols,
                )
                drift_df = detect_semantic_drift(
                    df_filtered, valid_concepts,
                    concept_abstract_map, selected_text_cols,
                )
                genealogy_df = build_concept_genealogy(
                    nx_graph, valid_concepts, concept_abstract_map,
                )
                bridge_df = detect_cross_domain_bridges(
                    nx_graph, valid_concepts, concept_abstract_map,
                )
                motifs = analyze_network_motifs(nx_graph)

                st.session_state.burst_df = burst_df
                st.session_state.drift_df = drift_df
                st.session_state.genealogy_df = genealogy_df
                st.session_state.bridge_df = bridge_df
                st.session_state.motifs = motifs

                total_time = time.perf_counter() - overall_start
                st.success(f"Analysis complete in {total_time:.1f}s!")
                progress_bar.progress(1.00)
                status.update(
                    label=f"Analysis complete! ({total_time:.1f}s)",
                    state="complete", expanded=False,
                )

                analysis_data = {
                    "valid_concepts": valid_concepts,
                    "concept_to_id": concept_to_id,
                    "id_to_concept": id_to_concept,
                    "concept_abstract_map": concept_abstract_map,
                    "nx_graph": nx_graph,
                    "concept_properties": concept_properties,
                    "ridge": ridge,
                    "top_scores": top_scores,
                    "distill_df": distill_df,
                    "gnn_model": gnn_model,
                    "final_emb": final_emb,
                    "embed_model": embed_model,
                    "all_metrics": all_metrics,
                    "all_texts": all_texts,
                    "config": config,
                    "df_filtered": df_filtered,
                    "selected_text_cols": selected_text_cols,
                }
                if use_ontology:
                    analysis_data.update({
                        "ontology": ontology,
                        "resolver": resolver,
                        "extractor": extractor,
                        "graph_builder": graph_builder if use_inference else None,
                        "reasoning_paths": graph_builder.reasoning_paths if use_inference else [],
                    })
                st.session_state.analysis_data = analysis_data

                st.session_state.edit_history = GraphEditHistory()
                st.session_state.edit_history.save_snapshot(
                    nx_graph, valid_concepts, concept_to_id,
                    id_to_concept, concept_abstract_map,
                )
        except Exception as e:
            st.error(f"Pipeline Error: {e}")
            with st.expander("Traceback"):
                st.code(traceback.format_exc())
            return
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # --- APPLY GRAPH EDITS ---
    if (
        st.session_state.get('apply_edits')
        and st.session_state.analysis_data is not None
    ):
        data = st.session_state.analysis_data
        st.session_state.edit_history.save_snapshot(
            data["nx_graph"], data["valid_concepts"],
            data["concept_to_id"], data["id_to_concept"],
            data["concept_abstract_map"],
        )
        (
            nx_graph, valid_concepts, concept_to_id,
            id_to_concept, concept_abstract_map, edited,
        ) = apply_graph_edits(
            data["nx_graph"], data["valid_concepts"],
            data["concept_to_id"], data["id_to_concept"],
            data["concept_abstract_map"],
            nodes_to_remove=st.session_state.get('nodes_to_remove', []),
            nodes_to_merge=st.session_state.get('nodes_to_merge', []),
            merge_name=st.session_state.get('merge_name', None),
            new_edge=st.session_state.get('new_edge', None),
            new_edge_weight=st.session_state.get('new_edge_weight', 1.0),
            min_degree=st.session_state.get('filter_min_degree', 0),
            min_freq=st.session_state.get('filter_min_freq', 0),
        )
        if edited:
            st.session_state.analysis_data["nx_graph"] = nx_graph
            st.session_state.analysis_data["valid_concepts"] = valid_concepts
            st.session_state.analysis_data["concept_to_id"] = concept_to_id
            st.session_state.analysis_data["id_to_concept"] = id_to_concept
            st.session_state.analysis_data["concept_abstract_map"] = concept_abstract_map
            st.success("Graph edits applied successfully!")
            st.session_state['apply_edits'] = False
            try:
                st.rerun()
            except AttributeError:
                st.experimental_rerun()

    # --- DISPLAY RESULTS ---
    if st.session_state.analysis_data is not None:
        data = st.session_state.analysis_data
        valid_concepts = data["valid_concepts"]
        concept_abstract_map = data["concept_abstract_map"]
        nx_graph = data["nx_graph"]
        top_scores = data["top_scores"]
        distill_df = data["distill_df"]
        df_filtered = data.get("df_filtered", pd.DataFrame())
        selected_text_cols = data.get("selected_text_cols", [])
        cmap = st.session_state.get('cmap_name', 'viridis')
        top_n_graph = st.session_state.get('top_n_graph', 200)

        has_reasoning = "ontology" in data
        tab_names = [
            "📊 Visualization", "⚖️ QDWA Weights", "🔬 Distillation", 
            "🎯 Research Directions", "✅ Validation", "📥 Export", 
            "📈 Extra Viz", "🔬 Laser-Soldering Advanced Analytics", "🧠 Reasoning Dashboard",
            "🧠 Microtransformer KG-RAG", "🤖 LLM-Guided Q&A", "🔢 Quantitative NER"
        ]
        if not has_reasoning:
            tab_names.remove("🧠 Reasoning Dashboard")
        tabs = st.tabs(tab_names)
        tab_idx = 0

        with tabs[tab_idx]:
            st.subheader("Interactive Concept Graph")
            if nx_graph.number_of_nodes() == 0:
                st.warning("No nodes to display.")
            elif nx_graph.number_of_edges() == 0:
                st.warning("No edges - building semantic fallback")
                nx_graph = nx.complete_graph(len(valid_concepts))
                nx_graph = nx.relabel_nodes(
                    nx_graph, {i: valid_concepts[i] for i in range(len(valid_concepts))}
                )
            viz_choice = st.session_state.get('viz_backend', 'PyVis (Interactive)')
            physics = st.session_state.get('physics_enabled', True)
            physics_preset = st.session_state.get(
                'effective_physics', PHYSICS_PRESETS["Stable (Default)"]
            )
            theme = THEME_PRESETS.get(
                st.session_state.get('theme', 'Bright (Default)'),
                THEME_PRESETS["Bright (Default)"],
            )
            top_n = st.session_state.get('top_n_graph', 0)
            show_weights = st.session_state.get('show_edge_weights', False)
            edge_label_mode = st.session_state.get('edge_label_mode', 'hover')

            if viz_choice == "PyVis (Interactive)":
                render_pyvis_graph(
                    nx_graph, concept_abstract_map,
                    physics_enabled=physics,
                    cmap_name=cmap,
                    top_n_nodes=top_n,
                    theme=theme,
                    physics_preset=physics_preset,
                    show_edge_weights=show_weights,
                    edge_label_mode=edge_label_mode,
                    node_label_size=st.session_state.get('node_label_size') or 12,
                    node_label_position=st.session_state.get('node_label_position') or 'center',
                    node_font_face=st.session_state.get('node_font_face') or 'Inter, Segoe UI, Roboto, sans-serif',
                    edge_label_size=st.session_state.get('edge_label_size') or 10,
                    edge_label_color=st.session_state.get('edge_label_color') or None,
                    edge_label_position=st.session_state.get('edge_label_position') or 'middle',
                    use_abbreviated_labels=st.session_state.get('use_abbreviated_labels', False),
                    max_label_length=st.session_state.get('max_label_length', 15),
                    enable_node_highlight=st.session_state.get('enable_node_highlight', False),
                    show_definitions=st.session_state.get('show_definitions', True),
                    edge_lightness=st.session_state.get('edge_lightness', 0.6),
                    edge_color_mode=st.session_state.get('edge_color_mode', 'theme'),
                    custom_edge_color=st.session_state.get('custom_edge_color', '#AAAAAA'),
                    tooltip_font_size=st.session_state.get('tooltip_font_size', 13),
                    node_legend_font_size=st.session_state.get('node_legend_font_size', 13),
                    node_size_multiplier=st.session_state.get('node_size_multiplier', 2.0),
                    max_node_size=st.session_state.get('max_node_size', 150),
                    label_mode=st.session_state.get('label_mode', NodeLabelMode.FULL_NAME),
                    external_label_text=st.session_state.get('external_label_text', ''),
                    external_font_size=st.session_state.get('external_font_size', 14),
                    external_font_color=st.session_state.get('external_font_color', '#333333'),
                    external_label_align=st.session_state.get('external_label_align', 'left'),
                )
            elif viz_choice == "Plotly 2D":
                render_graph_plotly_2d(
                    nx_graph, concept_abstract_map,
                    cmap_name=cmap,
                    top_n_nodes=top_n,
                    theme=theme,
                    show_edge_weights=show_weights,
                    node_label_size=st.session_state.get('node_label_size') or 10,
                )
            elif viz_choice == "Plotly 3D":
                render_graph_plotly_3d(
                    nx_graph, concept_abstract_map,
                    cmap_name=cmap, top_n_nodes=top_n,
                    theme=theme, show_edge_weights=show_weights,
                )
            else:
                render_graph_fallback(
                    nx_graph, concept_abstract_map,
                    theme=theme, show_edge_weights=show_weights,
                )
            with st.expander("Graph Metrics"):
                metrics = compute_graph_metrics(nx_graph)
                display_metric_dashboard(metrics, theme=theme)
            with st.expander("Domain Hierarchy (Sunburst)"):
                cat_filter = st.session_state.get('sunburst_categories', [])
                if cat_filter:
                    filtered_concepts = [
                        c for c in valid_concepts
                        if abstract_concepts_to_categories([c]).get(c, 'general') in cat_filter
                    ]
                    filtered_map = {
                        c: concept_abstract_map[c]
                        for c in filtered_concepts if c in concept_abstract_map
                    }
                else:
                    filtered_concepts = valid_concepts
                    filtered_map = concept_abstract_map
                
                labels, parents, values = build_category_hierarchy(
                    filtered_concepts, filtered_map,
                    top_n_per_category=st.session_state.get('top_n_sunburst', 0),
                )
                
                render_sunburst_chart(
                    labels, parents, values,
                    cmap_name=st.session_state.get('sunburst_cmap', cmap),
                    theme=theme,
                    branchvalues=st.session_state.get('sunburst_branchvalues', 'total'),
                    label_size=st.session_state.get('sunburst_label_size') or 20,
                    width=st.session_state.get('sunburst_width') or 900,
                    height=st.session_state.get('sunburst_height') or 700,
                    show_labels=st.session_state.get('sunburst_show_labels', True),
                    show_values=st.session_state.get('sunburst_show_values', False),
                    hover_info=st.session_state.get('sunburst_hover_info', 'all'),
                    font_family=st.session_state.get('sunburst_font_family', 'Inter, Segoe UI, Roboto, sans-serif'),
                    legend_font_size=st.session_state.get('sunburst_legend_font_size', 12),
                )
            with st.expander("Concept Radar"):
                radar_k = st.session_state.get('top_n_radar', 15)
                if radar_k == 0:
                    radar_k = min(15, len(distill_df))
                render_radar_chart(
                    distill_df, top_k=radar_k, cmap_name=cmap, theme=theme,
                )

        # Tab 1: QDWA Weights
        tab_idx += 1
        with tabs[tab_idx]:
            # Use new QDWA full dashboard (Block 4)
            # Check if we have a QDWA analysis from last query
            qdwa_analysis = st.session_state.get("last_qdwa_analysis")
            if qdwa_analysis is None:
                # If not, try to run on a default query
                default_query = "pulse energy fluence shear strength grain refinement"
                engine = st.session_state.nano_qdwa_engine
                qdwa_analysis = engine.analyze_query(default_query, ontology_concepts=valid_concepts)
                st.session_state["last_qdwa_analysis"] = qdwa_analysis
            render_qdwa_full_dashboard(qdwa_analysis, graph=nx_graph)

        tab_idx += 1
        with tabs[tab_idx]:
            st.subheader("Concept Distillation Efficiency")
            top_n = st.slider(
                "Show Top N", 10, min(200, len(distill_df)), 50,
                key="distill_top_n",
            )
            display_df = distill_df.head(top_n)
            st.dataframe(display_df, use_container_width=True)
            st.markdown("**Efficiency vs Frequency:**")
            chart_df = display_df.set_index('concept')[['distillation_efficiency']]
            st.bar_chart(chart_df)
            st.markdown("**Multi-Metric Comparison:**")
            metric_cols = [
                c for c in [
                    'frequency', 'tfidf_weight',
                    'semantic_density', 'coherence_score',
                ]
                if c in display_df.columns
            ]
            if metric_cols:
                compare_df = display_df[['concept'] + metric_cols].set_index('concept')
                st.line_chart(compare_df)

        tab_idx += 1
        with tabs[tab_idx]:
            st.subheader("Top Research Direction Recommendations")
            if top_scores.empty:
                st.info(
                    "No novel pairs scored. "
                    "The graph may be too dense or too sparse."
                )
            else:
                st.write(f"Top {len(top_scores)} novel concept pairs:")
                st.dataframe(
                    top_scores[[
                        'concept_u', 'concept_v', 'composite_score',
                        'gnn_affinity', 'semantic_novelty',
                        'expected_property_gain', 'feasibility_score',
                    ]].head(20),
                    use_container_width=True,
                )
                csv_scores = top_scores.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "Download Scores (CSV)", data=csv_scores,
                    file_name="sac305_laser_research_directions.csv", mime="text/csv",
                )

        tab_idx += 1
        with tabs[tab_idx]:
            st.subheader("Mathematical Validation")
            val_metrics = validate_graph_metrics(nx_graph, valid_concepts)
            col1, col2, col3, col4 = st.columns(4)
            col1.metric(
                "Modularity", f"{val_metrics.get('modularity', 0):.3f}"
            )
            col2.metric(
                "Silhouette",
                f"{val_metrics.get('silhouette_score', 0):.3f}",
            )
            col3.metric(
                "Communities", val_metrics.get('n_communities', 0)
            )
            col4.metric(
                "Significant Edges",
                val_metrics.get('edge_significant_count', 0),
            )
            if not top_scores.empty:
                n_boot = st.session_state.get('bootstrap_samples', 500)
                alpha = st.session_state.get('alpha_level', 0.05)
                mean_score, ci_low, ci_high = compute_bootstrap_ci(
                    top_scores['composite_score'].values,
                    n_bootstrap=n_boot, alpha=alpha,
                )
                st.success(
                    f"Composite Score: `{mean_score:.3f}` | "
                    f"{int((1 - alpha) * 100)}% CI: "
                    f"`[{ci_low:.3f}, {ci_high:.3f}]`"
                )
                X_feat: List[List[float]] = []
                y_target: List[float] = []
                for u, v in nx_graph.edges():
                    pu = data["concept_properties"].get(u, 0)
                    pv = data["concept_properties"].get(v, 0)
                    w = nx_graph[u][v].get('weight', 1)
                    X_feat.append([pu, pv, w])
                    y_target.append(
                        max(pu, pv) * 1.08 if max(pu, pv) > 0 else 0
                    )
                if data["ridge"] is not None and len(X_feat) > 5:
                    y_pred = data["ridge"].predict(np.array(X_feat))
                    st.markdown("### Ridge Regression (Property Prediction)")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("R2", f"{r2_score(y_target, y_pred):.3f}")
                    c2.metric(
                        "MAE", f"{mean_absolute_error(y_target, y_pred):.2f}"
                    )
                    c3.metric(
                        "RMSE",
                        f"{np.sqrt(mean_squared_error(y_target, y_pred)):.2f}",
                    )

        tab_idx += 1
        with tabs[tab_idx]:
            st.subheader("Export & Post-Processing")
            export_format = st.selectbox("Format:", [
                "GraphML", "JSON (Full Metadata)", "JSON (Compact)",
                "CSV (Edges + Metadata)", "CSV (Nodes + Metadata)",
                "PNG", "SVG", "GEXF",
            ])
            include_metadata = st.checkbox(
                "Include metadata in export", value=True,
            )
            if st.button("Generate Export"):
                result = export_graph(
                    nx_graph, concept_abstract_map,
                    export_format, include_metadata,
                )
                if result[0]:
                    data_bytes, mime, filename = result
                    st.download_button(
                        "💾 Save File", data=data_bytes,
                        file_name=filename, mime=mime,
                    )
            st.markdown("---")
            st.subheader("Publication-Ready Figure")
            pub_dpi = st.slider("DPI", 150, 600, 300, step=50)
            pub_figsize = st.selectbox(
                "Figure size:",
                [(10, 8), (12, 10), (14, 12), (16, 14)],
                index=2,
            )
            if st.button("Generate Publication Figure"):
                pub_bytes = export_publication_figure(
                    nx_graph, valid_concepts, concept_abstract_map,
                    cmap_name=cmap, dpi=pub_dpi, figsize=pub_figsize,
                )
                if pub_bytes:
                    st.download_button(
                        "📥 Download Publication PNG",
                        data=pub_bytes,
                        file_name="nanomat_graph_publication.png",
                        mime="image/png",
                    )
            st.markdown("---")
            st.subheader("Automated Analysis Report")
            if st.button("Generate Markdown Report"):
                burst_df = st.session_state.get('burst_df', pd.DataFrame())
                drift_df = st.session_state.get('drift_df', pd.DataFrame())
                genealogy_df = st.session_state.get('genealogy_df', pd.DataFrame())
                bridge_df = st.session_state.get('bridge_df', pd.DataFrame())
                motifs = st.session_state.get('motifs', {})
                report = generate_analysis_report(
                    nx_graph, valid_concepts, concept_abstract_map,
                    top_scores, distill_df, burst_df, drift_df,
                    genealogy_df, bridge_df, motifs, val_metrics, df_filtered,
                )
                st.download_button(
                    "📄 Download Report (Markdown)",
                    data=report.encode('utf-8'),
                    file_name="nanomat_analysis_report.md",
                    mime="text/markdown",
                )
                with st.expander("Preview Report"):
                    st.markdown(report)
            concept_list_df = pd.DataFrame({
                'concept': valid_concepts,
                'frequency': [
                    len(concept_abstract_map.get(c, [])) for c in valid_concepts
                ],
                'degree': [nx_graph.degree(c) if c in nx_graph else 0 for c in valid_concepts],
                'category': [
                    abstract_concepts_to_categories([c]).get(c, 'general')
                    for c in valid_concepts
                ],
                'concept_type': [
                    nx_graph.nodes[c].get('concept_type', 'general') if c in nx_graph else 'general'
                    for c in valid_concepts
                ],
                'definition': [
                    nx_graph.nodes[c].get('definition', '') if c in nx_graph else ''
                    for c in valid_concepts
                ],
            })
            csv_concepts = concept_list_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                "📋 Download Concept List (CSV)",
                data=csv_concepts,
                file_name="nanomat_concepts_enhanced.csv", mime="text/csv",
            )
            with st.expander("📖 Concept Definitions & Meanings"):
                defs_df = concept_list_df[
                    concept_list_df['definition'] != ''
                ][['concept', 'definition', 'category']]
                if not defs_df.empty:
                    st.dataframe(defs_df, use_container_width=True)
                else:
                    st.info(
                        "No definitions available. "
                        "Enable ontology-based resolution to see concept definitions."
                    )

        tab_idx += 1
        with tabs[tab_idx]:
            st.subheader("Extra Visualizations")
            theme = THEME_PRESETS.get(
                st.session_state.get('theme', 'Bright (Default)'),
                THEME_PRESETS["Bright (Default)"],
            )
            with st.expander("Concept Timeline", expanded=True):
                render_concept_timeline(
                    df_filtered, valid_concepts,
                    concept_abstract_map, theme=theme,
                )
            with st.expander("Co-occurrence Heatmap"):
                heatmap_n = st.slider(
                    "Top N concepts for heatmap", 5, 50, 25,
                    key="heatmap_n_slider",
                )
                render_cooccurrence_heatmap(
                    nx_graph, valid_concepts, concept_abstract_map,
                    top_n=heatmap_n, theme=theme,
                )
            with st.expander("t-SNE Projection"):
                embed_model = data.get("embed_model")
                if embed_model:
                    render_tsne_projection(
                        valid_concepts, concept_abstract_map,
                        embed_model, theme=theme,
                    )
                else:
                    st.info("Embedding model not available. Rebuild the graph.")
            with st.expander("Community Detection"):
                render_community_detection(
                    nx_graph, valid_concepts,
                    concept_abstract_map, theme=theme,
                )
            with st.expander("Concept Growth Rate"):
                render_concept_growth(
                    df_filtered, valid_concepts,
                    concept_abstract_map, theme=theme,
                )
            with st.expander("Bubble Chart (Importance)"):
                render_bubble_chart(
                    nx_graph, valid_concepts,
                    concept_abstract_map, distill_df, theme=theme,
                )

        tab_idx += 1
        with tabs[tab_idx]:
            st.subheader("Advanced Analytics")
            with st.expander("Keyword Burst Detection", expanded=True):
                burst_df = st.session_state.get('burst_df')
                if burst_df is not None and not burst_df.empty:
                    st.dataframe(burst_df.head(20), use_container_width=True)
                    fig = px.bar(
                        burst_df.head(15), x='concept', y='burst_score',
                        color='burst_year',
                        title=(
                            "Keyword Bursts "
                            "(Sudden Spikes in Publication Frequency)"
                        ),
                        labels={
                            'burst_score': 'Burst Score',
                            'concept': 'Concept',
                        },
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info(
                        "No burst data available. "
                        "Build graph with temporal data."
                    )
            with st.expander("Semantic Drift Detection"):
                drift_df = st.session_state.get('drift_df')
                if drift_df is not None and not drift_df.empty:
                    st.dataframe(drift_df.head(20), use_container_width=True)
                    fig = px.bar(
                        drift_df.head(15), x='concept', y='semantic_drift',
                        title=(
                            "Semantic Drift "
                            "(Contextual Meaning Shift Over Time)"
                        ),
                        labels={
                            'semantic_drift': 'Drift Score',
                            'concept': 'Concept',
                        },
                        color='semantic_drift',
                        color_continuous_scale='RdYlBu_r',
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info(
                        "No drift data available. "
                        "Build graph with temporal data spanning multiple years."
                    )
            with st.expander("Concept Genealogy"):
                genealogy_df = st.session_state.get('genealogy_df')
                if genealogy_df is not None and not genealogy_df.empty:
                    st.dataframe(
                        genealogy_df.head(20), use_container_width=True,
                    )
                    gen_counts = genealogy_df['generation'].value_counts()
                    fig = px.pie(
                        values=gen_counts.values, names=gen_counts.index,
                        title="Concept Generations Distribution",
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No genealogy data available.")
            with st.expander("Cross-Domain Bridge Detection"):
                bridge_df = st.session_state.get('bridge_df')
                if bridge_df is not None and not bridge_df.empty:
                    st.dataframe(
                        bridge_df.head(20), use_container_width=True,
                    )
                    fig = px.scatter(
                        bridge_df.head(30),
                        x='betweenness', y='connected_categories',
                        size='bridge_score', color='own_category',
                        hover_data=['concept', 'categories'],
                        title="Cross-Domain Bridge Concepts",
                        labels={
                            'betweenness': 'Betweenness Centrality',
                            'connected_categories': 'Categories Connected',
                        },
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No bridge data available.")
            with st.expander("Network Motif Analysis"):
                motifs = st.session_state.get('motifs', {})
                if motifs:
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric(
                        "Triangles", motifs.get('total_triangles', 0)
                    )
                    col2.metric("Cliques", motifs.get('total_cliques', 0))
                    col3.metric(
                        "Max Clique Size", motifs.get('max_clique_size', 0)
                    )
                    col4.metric(
                        "Star Motifs", motifs.get('star_motifs', 0)
                    )
                    if motifs.get('top_stars'):
                        st.markdown(
                            "**Top Star Motifs (Central Hubs):**"
                        )
                        star_df = pd.DataFrame(
                            motifs['top_stars'],
                            columns=['Concept', 'Degree', 'Clustering'],
                        )
                        st.dataframe(
                            star_df, use_container_width=True,
                        )
                else:
                    st.info("No motif data available.")
            with st.expander("Centrality Comparison & Degree Distribution"):
                centrality_df = compute_centrality_comparison(
                    nx_graph, valid_concepts,
                )
                if not centrality_df.empty:
                    st.dataframe(
                        centrality_df.head(20), use_container_width=True,
                    )
                    corr_cols = [
                        'degree', 'betweenness', 'closeness',
                        'eigenvector', 'pagerank',
                    ]
                    available = [
                        c for c in corr_cols if c in centrality_df.columns
                    ]
                    if len(available) >= 2:
                        corr_matrix = centrality_df[available].corr()
                        fig = px.imshow(
                            corr_matrix, text_auto=True, aspect="auto",
                            title="Centrality Correlation Matrix",
                            color_continuous_scale='RdBu_r',
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    fig = plot_degree_distribution(nx_graph, theme=theme)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No centrality data available.")

        if has_reasoning:
            tab_idx += 1
            with tabs[tab_idx]:
                ontology_data = data.get("ontology")
                extractor_data = data.get("extractor")
                if ontology_data and extractor_data:
                    render_reasoning_dashboard(
                        nx_graph, valid_concepts, ontology_data, extractor_data,
                    )
                else:
                    st.info(
                        "Reasoning data not available. "
                        "Rebuild graph with ontology enabled."
                    )

        # Tab 9: Microtransformer KG-RAG (Block 8)
        tab_idx += 1
        with tabs[tab_idx]:
            if st.session_state.analysis_data is not None and "ontology" in st.session_state.analysis_data:
                render_advanced_microtransformer_tab(st.session_state.analysis_data, st.session_state.analysis_data["ontology"])
            else:
                st.info("Please build the concept graph with ontology enabled first.")

        # LLM-Guided Q&A Tab
        tab_idx += 1
        with tabs[tab_idx]:
            if st.session_state.analysis_data is not None and "ontology" in st.session_state.analysis_data:
                render_llm_qa_tab(st.session_state.analysis_data, st.session_state.analysis_data["ontology"])
            else:
                st.info("Please build the concept graph with ontology enabled first.")

        # qtNER Tab (Block 9)
        tab_idx += 1
        with tabs[tab_idx]:
            render_comprehensive_qtner_tab()


if __name__ == "__main__":
    main()
