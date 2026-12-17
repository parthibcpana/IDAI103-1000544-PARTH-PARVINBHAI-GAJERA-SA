import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import base64
import html
import io
import json
import math
import time
from datetime import datetime
from pathlib import Path

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from PIL import Image

try:
    import google.generativeai as genai
    HAS_GENAI = True
except Exception:
    genai = None
    HAS_GENAI = False

load_dotenv()

APP_DIR = Path(__file__).resolve().parent
MASCOT_DIR = APP_DIR / "assets" / "mascot"
FRAMES_DIR = MASCOT_DIR / "frames"
BG_DIR = APP_DIR / "assets" / "bg"
ASSETS_3D_DIR = APP_DIR / "assets" / "3d"

st.set_page_config(
    page_title="CoachBot AI — NextGen Sports Lab",
    page_icon="CB",
    layout="wide",
    initial_sidebar_state="auto",
)


def render_html(markup: str) -> None:
    """Strip indentation so st.markdown never renders HTML/SVG blocks as raw code."""
    st.markdown("\n".join(line.strip() for line in markup.splitlines() if line.strip()), unsafe_allow_html=True)


# ------------------------------------------------------------------------------
# DOMAIN CATALOG: SPORTS, POSITIONS, INJURIES, PRESETS & 10 PROMPTS
# ------------------------------------------------------------------------------

SPORTS_POSITIONS = {
    "Cricket": ["Right-Arm Fast Bowler", "Spin Bowler", "Top-Order Batter", "Wicketkeeper", "All-Rounder"],
    "Football": ["Midfielder", "Striker", "Defender", "Goalkeeper"],
    "Basketball": ["Point Guard", "Wing / Forward", "Center"],
    "Athletics": ["Sprinter (100-400m)", "Distance Runner", "Jumper / Hurdler"],
    "Badminton": ["Singles All-Court", "Doubles Attack / Net"],
}

POSITION_COORDS = {
    "Right-Arm Fast Bowler": (110, 48),
    "Spin Bowler": (110, 62),
    "Top-Order Batter": (110, 146),
    "Wicketkeeper": (110, 166),
    "All-Rounder": (134, 108),
    "Midfielder": (110, 100),
    "Striker": (110, 52),
    "Defender": (110, 142),
    "Goalkeeper": (110, 168),
    "Point Guard": (110, 64),
    "Wing / Forward": (56, 98),
    "Center": (110, 132),
    "Sprinter (100-400m)": (82, 118),
    "Distance Runner": (136, 94),
    "Jumper / Hurdler": (110, 74),
    "Singles All-Court": (110, 106),
    "Doubles Attack / Net": (110, 76),
}

INJURY_OPTIONS = [
    "Knee Strain",
    "Ankle Sprain",
    "Shoulder Impingement",
    "Hamstring Tightness",
    "Lower Back / Lumbar Stress",
    "Shin Splints",
    "Wrist / Finger Caution",
]

ALLERGY_OPTIONS = ["Dairy / Lactose", "Peanuts / Tree Nuts", "Gluten", "Soy", "Eggs / Shellfish"]

GOALS_LIST = [
    "Build Stamina & Match Fitness",
    "Post-Injury Safe Recovery",
    "Tactical IQ & Game Strategy",
    "Youth Sports Nutrition & Hydration",
    "Explosive Speed & Agility",
    "Tournament Mental Readiness",
]

RESOURCE_TIERS = [
    "Zero-Equipment Grassroots (Pitch / Home)",
    "School Field + Cones / Resistance Bands",
    "Full Gym + Pool Access",
]

DIET_TYPES = ["Balanced Traditional", "Vegetarian", "Non-Vegetarian", "Eggetarian", "Vegan"]
CALORIE_GOALS = [
    "Recovery Maintenance (~1,900-2,200 kcal)",
    "Match Stamina Fueling (~2,300-2,600 kcal)",
    "Active Growth & Strength (~2,700-3,100 kcal)",
]
INTENSITIES = ["Low / Recovery", "Moderate Skill Build", "High / Tournament Prep"]
COACH_TONES = ["Supportive Youth Mentor", "Match-Day Tactician", "Structured Rehab Specialist"]
ACTIVE_MODELS = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"]

COACH_PROMPTS = [
    {"id": "P01", "tag": "Conditioning", "title": "Position Full-Body Workout Plan", "temp": 0.30, "top_p": 0.88, "chart": "intensity", "icon": "workout_3d.png", "instruction": "Design a 7-day position-specific full-body strength, stamina, and agility schedule tailored strictly to the athlete's sport biomechanics and available equipment tier."},
    {"id": "P02", "tag": "Recovery", "title": "Multi-Injury Safe Recovery Schedule", "temp": 0.25, "top_p": 0.85, "chart": "intensity", "icon": "rehab_3d.png", "instruction": "Build a conservative, pain-free 7-day adapted recovery routine honoring every active injury simultaneously, listing banned high-impact movements and safe substitutes."},
    {"id": "P03", "tag": "Tactics IQ", "title": "Positional Tactical Coaching & Skill Tips", "temp": 0.70, "top_p": 0.92, "chart": "intensity", "icon": "tactics_3d.png", "instruction": "Provide 3 match-winning positional tactical principles, spatial scanning cues, off-ball decision triggers, and solo/partner drills to sharpen match IQ."},
    {"id": "P04", "tag": "Fueling", "title": "7-Day Athlete Nutrition Guide", "temp": 0.65, "top_p": 0.92, "chart": "macros", "icon": "nutrition_3d.png", "instruction": "Build a wholesome, affordable 7-day breakfast/lunch/snack/dinner fueling plan honoring the athlete's exact diet type, calorie target, and excluded allergens with macro % split."},
    {"id": "P05", "tag": "Prep & Reset", "title": "Personalized Warm-Up & Cooldown", "temp": 0.30, "top_p": 0.88, "chart": "intensity", "icon": "mindset_3d.png", "instruction": "Create a timed 15-minute dynamic warm-up (joint mobility, neuromuscular activation, movement prep) and 10-minute cooldown tailored to positional joint loads."},
    {"id": "P06", "tag": "Mindset", "title": "Tournament Mental Focus Routine", "temp": 0.75, "top_p": 0.95, "chart": "intensity", "icon": "mindset_3d.png", "instruction": "Design a practical 3-stage tournament composure system: night-before wind-down, pre-whistle breathing reset, and a 10-second bounce-back anchor after mistakes."},
    {"id": "P07", "tag": "Hydration", "title": "Match Hydration & Electrolyte Plan", "temp": 0.40, "top_p": 0.90, "chart": "macros", "icon": "nutrition_3d.png", "instruction": "Prescribe a pre-match, halftime/breaks, and post-match fluid + affordable whole-food/home electrolyte timeline calibrated to the local training weather context."},
    {"id": "P08", "tag": "Imagery", "title": "Pre-Match Sensory Visualization Script", "temp": 0.80, "top_p": 0.95, "chart": "intensity", "icon": "mindset_3d.png", "instruction": "Write an immersive 90-second first-person pre-match sensory rehearsal placing the athlete inside 3 decisive position moments to build calm muscle-memory confidence."},
    {"id": "P09", "tag": "Decisions", "title": "Positional Decision-Making Drills", "temp": 0.60, "top_p": 0.92, "chart": "intensity", "icon": "tactics_3d.png", "instruction": "Create 4 perception-action scanning and split-second decision drills doable alone or with 1 partner, specifying visual triggers and progression rules."},
    {"id": "P10", "tag": "Mobility", "title": "Post-Injury ROM & Mobility Progression", "temp": 0.25, "top_p": 0.85, "chart": "intensity", "icon": "rehab_3d.png", "instruction": "Outline a gentle controlled-articular-rotation (CARs) and slow eccentric mobility sequence capped at <= 2/10 discomfort for every listed injury or risk joint."},
]

QUICK_3D_PILLARS = [
    {"id": "P01", "label": "Strength & Power", "sub": "7-Day Split", "img": "workout_3d.png"},
    {"id": "P02", "label": "Injury Safe Rehab", "sub": "Joint Guard", "img": "rehab_3d.png"},
    {"id": "P03", "label": "Tactical IQ", "sub": "Game Reads", "img": "tactics_3d.png"},
    {"id": "P04", "label": "Youth Fueling", "sub": "7-Day Meals", "img": "nutrition_3d.png"},
    {"id": "P06", "label": "Match Mindset", "sub": "Focus & Tempo", "img": "mindset_3d.png"},
]

EVAL_PRESETS = {
    "Cricket Fast Bowler (Brief Example)": {
        "name": "Aarav", "age": 17, "sport": "Cricket", "position": "Right-Arm Fast Bowler",
        "injuries": ["Knee Strain"], "intensity": "Low / Recovery",
        "resource": "School Field + Cones / Resistance Bands", "diet": "Vegetarian",
        "calories": "Match Stamina Fueling (~2,300-2,600 kcal)", "allergies": [],
        "goal": "Post-Injury Safe Recovery", "prompt_id": "P02",
        "note": "Needs low-impact pool/band conditioning and hamstring flexibility without heavy lunges.",
    },
    "14yo Female Midfielder (Student Example)": {
        "name": "Maya", "age": 14, "sport": "Football", "position": "Midfielder",
        "injuries": [], "intensity": "High / Tournament Prep",
        "resource": "Zero-Equipment Grassroots (Pitch / Home)", "diet": "Non-Vegetarian",
        "calories": "Match Stamina Fueling (~2,300-2,600 kcal)", "allergies": [],
        "goal": "Build Stamina & Match Fitness", "prompt_id": "P01",
        "note": "Preparing for a 3-day school tournament; needs repeat stamina, match mindset, and hydration.",
    },
    "Multi-Injury Guard (Edge Case)": {
        "name": "Jordan", "age": 16, "sport": "Basketball", "position": "Point Guard",
        "injuries": ["Ankle Sprain", "Shoulder Impingement"], "intensity": "Low / Recovery",
        "resource": "Zero-Equipment Grassroots (Pitch / Home)", "diet": "Vegan",
        "calories": "Recovery Maintenance (~1,900-2,200 kcal)", "allergies": ["Dairy / Lactose", "Peanuts / Tree Nuts"],
        "goal": "Post-Injury Safe Recovery", "prompt_id": "P02",
        "note": "Simultaneous ankle sprain + shoulder impingement + strict dairy and nut allergy.",
    },
    "Grassroots Goalkeeper (Position Contrast)": {
        "name": "Kwame", "age": 15, "sport": "Football", "position": "Goalkeeper",
        "injuries": ["Wrist / Finger Caution"], "intensity": "Moderate Skill Build",
        "resource": "Zero-Equipment Grassroots (Pitch / Home)", "diet": "Balanced Traditional",
        "calories": "Active Growth & Strength (~2,700-3,100 kcal)", "allergies": [],
        "goal": "Explosive Speed & Agility", "prompt_id": "P03",
        "note": "Lateral diving footwork, reaction distribution, and finger-safe ball handling on local turf.",
    },
}

SAMPLE_COACH_PREVIEW = {
    "summary": "Balanced football midfielder match-stamina block engineered for school-field execution with progressive aerobic intervals and zero joint overload.",
    "avoid_movements": [
        "Heavy back squats on fatigued match legs — shifts shear toward knee & lower lumbar discs",
        "Unpaced full-distance shuttle sprints without dynamic ankle priming",
    ],
    "warmup": [
        "4 min brisk ball-dribble weaving at low RPE 4/10",
        "Hip flexor & ankle CARs (5 slow controlled circles per side)",
        "Low-amplitude A-skips & decelerations (2 x 20 m)",
    ],
    "main_drills": [
        "15-30m Box-to-Box Shuttle Waves — Builds intermittent football recovery stamina cleanly",
        "Triangle Scan-Turn-Pass Drill — Trains head-up awareness before first touch under pressure",
        "Single-Leg Balance + Pallof Band Holds — Stabilizes plant knee & pelvis during sharp cuts",
        "Tempo Passing Pyramids (3 x 3 min) — Keeps weak-foot passing crisp when heart rate spikes",
    ],
    "cooldown_fuel": [
        "3 min slow nasal breathing walk + calf & hamstring lengthening (2 x 30s)",
        "500 ml cool water + pinch of salt & citrus within 20 min post-session",
        "Whole-grain rice/roti bowl with lentils/paneer/eggs + banana recovery plate",
    ],
    "weekly_plan": [
        {"Day": "Mon", "Session": "Field Stamina Waves + Scan Drill", "Duration_Focus": "45 min · Aerobic Power", "Safety_Cue": "Keep deceleration steps short"},
        {"Day": "Tue", "Session": "Core Stability & Mobility CARs", "Duration_Focus": "30 min · Joint Reset", "Safety_Cue": "Pain <= 2/10 only"},
        {"Day": "Wed", "Session": "Ball Tempo & Weak-Foot Passing", "Duration_Focus": "40 min · Technical IQ", "Safety_Cue": "No maximal contact duels"},
        {"Day": "Thu", "Session": "Active Pool / Easy Bike Flush", "Duration_Focus": "25 min · Recovery", "Safety_Cue": "RPE 3-4/10 conversational"},
        {"Day": "Fri", "Session": "Pre-Match Activation & Set Pieces", "Duration_Focus": "35 min · Sharpness", "Safety_Cue": "Full 90s rest between sprints"},
        {"Day": "Sat", "Session": "Match Play / Scrimmage Focus", "Duration_Focus": "60 min · Live IQ", "Safety_Cue": "Pre-hydrate 400 ml 90m prior"},
        {"Day": "Sun", "Session": "Rest & Whole-Food Meal Prep", "Duration_Focus": "Full Recovery", "Safety_Cue": "8.5 hrs youth sleep target"},
    ],
    "chart_data": [
        {"label": "Mon · Stamina", "value": 7, "focus": "Shuttle Intervals"},
        {"label": "Tue · Core", "value": 4, "focus": "Stability"},
        {"label": "Wed · Tempo", "value": 6, "focus": "Passing IQ"},
        {"label": "Thu · Flush", "value": 3, "focus": "Recovery"},
        {"label": "Fri · Crisp", "value": 5, "focus": "Activation"},
        {"label": "Sat · Match", "value": 9, "focus": "Game Load"},
        {"label": "Sun · Rest", "value": 2, "focus": "Sleep & Fuel"},
    ],
    "safety_note": "Stop any drill immediately if sharp joint discomfort >= 3/10 appears and consult a coach or physiotherapist.",
}

DEFAULTS = {
    "onboarded": False,
    "dark_theme": False,
    "nav_view": "Coaching Studio",
    "sidebar_nav_radio": "Coaching Studio",
    "athlete": {
        "name": "", "age": 15, "sport": "Football", "position": "Midfielder",
        "injuries": [], "intensity": "Moderate Skill Build", "resource": RESOURCE_TIERS[0],
        "diet": DIET_TYPES[0], "calories": CALORIE_GOALS[1], "allergies": [],
        "goal": GOALS_LIST[0], "tone": COACH_TONES[0],
    },
    "selected_prompt_id": "P01",
    "run_logs": [],
    "last_result": None,
    "last_compiled_prompt": "",
    "last_meta": {},
    "weather_ctx": None,
    "api_key_override": "",
}
for _k, _v in DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v.copy() if isinstance(_v, (dict, list)) else _v


# ------------------------------------------------------------------------------
# ASSET LOADERS (@st.cache_data) & INTERACTIVE ANIMATED SVG VISUALIZERS
# ------------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_welcome_backdrop_uri() -> str:
    for cand in (BG_DIR / "welcome_backdrop.webp", BG_DIR / "welcome_backdrop.png", BG_DIR / "welcome_backdrop.jpg"):
        if cand.is_file():
            mime = "image/webp" if cand.suffix == ".webp" else "image/png" if cand.suffix == ".png" else "image/jpeg"
            return f"data:{mime};base64,{base64.b64encode(cand.read_bytes()).decode('ascii')}"
    return ""


@st.cache_data(show_spinner=False)
def load_3d_icon_uri(filename: str) -> str:
    path = ASSETS_3D_DIR / filename
    if not path.is_file():
        return ""
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        rgba.thumbnail((132, 132), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgba.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_3d_icon_img(filename: str, alt_text: str, size: int = 68) -> str:
    uri = load_3d_icon_uri(filename)
    if uri:
        return f'<img src="{uri}" class="asset-3d" alt="{html.escape(alt_text)}" style="width:{size}px; height:{size}px; object-fit:contain; display:inline-block;"/>'
    return '<span style="font-weight:800; font-size:1.1rem;">CB</span>'


@st.cache_data(show_spinner=False)
def load_coach_png_fallback_uri(max_h: int = 840) -> str:
    """Explicit transparent PNG fallback (coach_3d.png) compressed cleanly in memory."""
    png_path = MASCOT_DIR / "coach_3d.png"
    if not png_path.is_file():
        return ""
    with Image.open(png_path) as im:
        rgba = im.convert("RGBA")
        rgba.thumbnail((int(max_h * 0.68), max_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgba.save(buf, format="WEBP", quality=88, alpha_quality=100, method=4)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@st.cache_data(show_spinner=False)
def load_mascot_media_html() -> tuple[str, str]:
    """Play crisp transparent animated WebP frames from coach_wave.mp4 with explicit coach_3d.png fallback."""
    fallback_uri = load_coach_png_fallback_uri(840)
    onerror_attr = f' onerror="this.onerror=null;this.src=\'{fallback_uri}\';"' if fallback_uri else ""

    webp_file = MASCOT_DIR / "mascot_wave.webp"
    if webp_file.is_file():
        b64 = base64.b64encode(webp_file.read_bytes()).decode("ascii")
        return f'<img src="data:image/webp;base64,{b64}"{onerror_attr} class="mascot-cutout" alt="CoachBot 3D Coach waving"/>', "webp"

    if FRAMES_DIR.is_dir():
        frame_paths = sorted(p for p in FRAMES_DIR.iterdir() if p.suffix.lower() in {".png", ".webp", ".jpg"})
        if frame_paths:
            imgs = []
            for fp in frame_paths[:44]:
                with Image.open(fp) as im:
                    rgba = im.convert("RGBA")
                    rgba.thumbnail((480, 720), Image.Resampling.LANCZOS)
                    imgs.append(rgba)
            buf = io.BytesIO()
            imgs[0].save(buf, format="WEBP", save_all=True, append_images=imgs[1:], duration=62, loop=0, quality=86, alpha_quality=95)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f'<img src="data:image/webp;base64,{b64}"{onerror_attr} class="mascot-cutout" alt="CoachBot 3D frames"/>', "frames"

    if fallback_uri:
        return f'<img src="{fallback_uri}" class="mascot-cutout mascot-breathe" alt="CoachBot 3D Coach"/>', "png"

    return '<div style="font-weight:800; color:#103A4A;">CoachBot 3D</div>', "svg"


@st.cache_data(show_spinner=False)
def render_welcome_arena_fx_svg() -> str:
    """Subtle drifting sky motes + stadium horizon beacon sweep for welcome depth."""
    raw = "\n".join(l.strip() for l in """
    <svg viewBox="0 0 1200 180" xmlns="http://www.w3.org/2000/svg" style="position:fixed; top:0; left:0; width:100vw; height:180px; pointer-events:none; z-index:1;">
      <style>
        @keyframes moteA { 0%,100%{transform:translateY(0);opacity:0.35;} 50%{transform:translateY(-14px);opacity:0.75;} }
        .m1 { animation: moteA 4.2s ease-in-out infinite; }
        .m2 { animation: moteA 5.6s ease-in-out infinite 1.2s; }
      </style>
      <circle cx="140" cy="70" r="4" fill="#FFFDF7" class="m1"/>
      <circle cx="980" cy="54" r="5" fill="#f7e7be" class="m2"/>
      <circle cx="1090" cy="112" r="3.5" fill="#FFFDF7" class="m1"/>
    </svg>""".splitlines() if l.strip())
    return raw


@st.cache_data(show_spinner=False)
def render_animated_pitch_svg(sport: str, position: str, injuries: tuple[str, ...], dark: bool) -> str:
    """Living Animated Tactical Field Dome reacting in real time to Sport, Position & Injuries."""
    px, py = POSITION_COORDS.get(position, (110, 100))
    turf_top = "#183C36" if dark else "#499183"
    turf_bot = "#102824" if dark else "#36786B"
    line_col = "#7BC4F6" if dark else "#f7e7be"
    beacon = "#EF4444" if injuries else "#7BC4F6"
    status_txt = f"{len(injuries)} JOINT GUARD" if injuries else "FULL GREEN LOAD"
    badge_bg = "#D92D20" if injuries else "#5DA698"

    if sport == "Cricket":
        field_lines = f'<ellipse cx="110" cy="100" rx="76" ry="76" fill="none" stroke="{line_col}" stroke-width="1.6" opacity="0.65"/><rect x="96" y="54" width="28" height="92" rx="4" fill="rgba(247,231,190,0.22)" stroke="{line_col}" stroke-width="1.4"/><line x1="92" y1="68" x2="128" y2="68" stroke="{line_col}" stroke-width="1.2"/><line x1="92" y1="132" x2="128" y2="132" stroke="{line_col}" stroke-width="1.2"/>'
    elif sport == "Basketball":
        field_lines = f'<rect x="38" y="34" width="144" height="132" rx="10" fill="none" stroke="{line_col}" stroke-width="1.6" opacity="0.72"/><circle cx="110" cy="100" r="22" fill="none" stroke="{line_col}" stroke-width="1.5"/><path d="M 68 34 A 42 42 0 0 0 152 34" fill="none" stroke="{line_col}" stroke-width="1.4"/><path d="M 68 166 A 42 42 0 0 1 152 166" fill="none" stroke="{line_col}" stroke-width="1.4"/>'
    else:
        field_lines = f'<rect x="36" y="32" width="148" height="136" rx="10" fill="none" stroke="{line_col}" stroke-width="1.6" opacity="0.72"/><line x1="36" y1="100" x2="184" y2="100" stroke="{line_col}" stroke-width="1.4"/><circle cx="110" cy="100" r="22" fill="none" stroke="{line_col}" stroke-width="1.4"/><rect x="74" y="32" width="72" height="24" fill="none" stroke="{line_col}" stroke-width="1.3"/><rect x="74" y="144" width="72" height="24" fill="none" stroke="{line_col}" stroke-width="1.3"/>'

    svg = "\n".join(l.strip() for l in f"""
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 220 245" width="190" height="212" style="display:block; margin:0 auto;">
      <defs>
        <linearGradient id="pf" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="{turf_top}"/><stop offset="100%" stop-color="{turf_bot}"/>
        </linearGradient>
        <clipPath id="pc"><circle cx="110" cy="100" r="82"/></clipPath>
      </defs>
      <style>
        @keyframes pr {{ 0% {{ r: 6; opacity: 0.9; }} 100% {{ r: 22; opacity: 0; }} }}
        @keyframes pt {{ to {{ stroke-dashoffset: -36; }} }}
        .pulse-ring {{ animation: pr 2.2s ease-out infinite; }}
        .t-arc {{ stroke-dasharray: 6 6; animation: pt 1.8s linear infinite; }}
      </style>
      <g clip-path="url(#pc)">
        <rect x="24" y="16" width="172" height="172" fill="url(#pf)"/>
        {field_lines}
        <path d="M {px} {py} Q 152 80 110 48" fill="none" stroke="#FFFDF7" stroke-width="1.8" opacity="0.75" class="t-arc"/>
        <circle cx="{px}" cy="{py}" r="12" fill="none" stroke="{beacon}" stroke-width="2.2" class="pulse-ring"/>
        <circle cx="{px}" cy="{py}" r="6.5" fill="{beacon}" stroke="#FFFDF7" stroke-width="2"/>
      </g>
      <circle cx="110" cy="100" r="82" fill="none" stroke="{badge_bg}" stroke-width="3"/>
      <path d="M 54 62 A 74 74 0 0 1 98 30" fill="none" stroke="#FFFFFF" stroke-width="3" stroke-linecap="round" opacity="0.45"/>
      <rect x="44" y="192" width="132" height="24" rx="12" fill="{badge_bg}"/>
      <text x="110" y="208" text-anchor="middle" fill="#FFFDF7" font-size="10" font-weight="800" font-family="sans-serif">{status_txt}</text>
      <text x="110" y="232" text-anchor="middle" fill="{'#9FB0C0' if dark else '#4B6572'}" font-size="10.5" font-weight="700" font-family="sans-serif">{html.escape(sport)} • {html.escape(position)}</text>
    </svg>""".splitlines() if l.strip())
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img src="data:image/svg+xml;base64,{b64}" alt="Animated Tactical Pitch" style="width:186px; height:auto; display:block; margin:0 auto;"/>'


@st.cache_data(show_spinner=False)
def render_animated_radar_svg(safety: int, power: int, stamina: int, iq: int, fuel: int, dark: bool) -> str:
    """Animated 5-Axis Athletic Readiness Pentagon Radar."""
    cx, cy, r_max = 110, 102, 68
    vals = [safety, power, stamina, iq, fuel]
    labels = ["Safety", "Power", "Stamina", "Tactics", "Fuel"]
    pts_poly = []
    pts_dots = []
    axes_lines = []
    lbl_tags = []
    for idx, (val, lbl) in enumerate(zip(vals, labels)):
        ang = math.radians(-90 + idx * 72)
        ox, oy = cx + r_max * math.cos(ang), cy + r_max * math.sin(ang)
        axes_lines.append(f'<line x1="{cx}" y1="{cy}" x2="{ox:.1f}" y2="{oy:.1f}" stroke="rgba(123,196,246,0.35)" stroke-width="1.2"/>')
        lx, ly = cx + (r_max + 18) * math.cos(ang), cy + (r_max + 15) * math.sin(ang)
        lbl_tags.append(f'<text x="{lx:.1f}" y="{ly + 3:.1f}" text-anchor="middle" fill="{"#F6F3EB" if dark else "#102A36"}" font-size="9.5" font-weight="700" font-family="sans-serif">{lbl}</text>')
        px, py = cx + (r_max * val / 100.0) * math.cos(ang), cy + (r_max * val / 100.0) * math.sin(ang)
        pts_poly.append(f"{px:.1f},{py:.1f}")
        pts_dots.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="#EF4444" stroke="#FFFDF7" stroke-width="1.4"/>')

    rings = []
    for frac in (0.4, 0.7, 1.0):
        rpts = " ".join(
            f"{cx + r_max * frac * math.cos(math.radians(-90 + i * 72)):.1f},{cy + r_max * frac * math.sin(math.radians(-90 + i * 72)):.1f}"
            for i in range(5)
        )
        rings.append(f'<polygon points="{rpts}" fill="none" stroke="rgba(93,166,152,0.32)" stroke-width="1.1"/>')

    avg_score = int(round(sum(vals) / len(vals)))
    svg = "\n".join(l.strip() for l in f"""
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 220 245" width="190" height="212" style="display:block; margin:0 auto;">
      <style>
        @keyframes rPulse {{ 0%,100% {{ opacity: 0.78; transform: scale(1); }} 50% {{ opacity: 0.96; transform: scale(1.025); }} }}
        .r-area {{ animation: rPulse 3.2s ease-in-out infinite; transform-origin: {cx}px {cy}px; }}
      </style>
      {''.join(rings)}
      {''.join(axes_lines)}
      <polygon points="{' '.join(pts_poly)}" fill="rgba(93, 166, 152, 0.34)" stroke="#5DA698" stroke-width="2.2" class="r-area"/>
      {''.join(pts_dots)}
      {''.join(lbl_tags)}
      <rect x="44" y="194" width="132" height="24" rx="12" fill="#103A4A"/>
      <text x="110" y="210" text-anchor="middle" fill="#f7e7be" font-size="10" font-weight="800" font-family="sans-serif">{avg_score}% MATCH READY</text>
      <text x="110" y="233" text-anchor="middle" fill="{' #9FB0C0' if dark else '#4B6572'}" font-size="10" font-weight="700" font-family="sans-serif">5-Axis Readiness Index</text>
    </svg>""".splitlines() if l.strip())
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img src="data:image/svg+xml;base64,{b64}" alt="Athlete Readiness Radar" style="width:186px; height:auto; display:block; margin:0 auto;"/>'


def render_section_header(kicker: str, title: str, subtitle: str = ""):
    sub_html = f'<p class="sec-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    ornament_svg = (
        '<svg width="22" height="14" viewBox="0 0 22 14" xmlns="http://www.w3.org/2000/svg" style="display:block;">'
        '<polyline points="1,7 6,7 9,2 13,12 16,5 18,7 21,7" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )
    render_html(f"""
    <div class="sec-wrap">
      <div class="sec-divider">
        <span class="sec-line"></span>
        <span class="sec-ornament">{ornament_svg}</span>
        <span class="sec-line"></span>
      </div>
      <div class="eyebrow" style="margin-top:0.55rem;">{html.escape(kicker)}</div>
      <h3 class="sec-title">{html.escape(title)}</h3>
      {sub_html}
    </div>
    """)


# ------------------------------------------------------------------------------
# THEME TOKENS & HAND-CRAFTED CSS (FLUSH DYNAMIC ISLAND + ZERO RED SIDELINES)
# ------------------------------------------------------------------------------


def get_theme_tokens(dark: bool) -> dict:
    if dark:
        return {
            "bg": "#000000", "surface": "#0E1116", "soft": "#171C23", "ink": "#F6F3EB",
            "muted": "#9FB0C0", "accent": "#EF4444", "accent_soft": "rgba(239, 68, 68, 0.14)",
            "blue": "#7BC4F6", "green": "#5DA698", "cream": "#f7e7be",
            "border": "rgba(255, 255, 255, 0.10)",
            "shadow": "0 16px 38px rgba(0, 0, 0, 0.55), 0 0 0 1px rgba(255,255,255,0.06)",
            "danger_bg": "rgba(239, 68, 68, 0.10)", "island_bg": "#11151B", "island_ink": "#F6F3EB",
        }
    return {
        "bg": "#FBF7EC", "surface": "#FFFDF7", "soft": "#F7E7BE", "ink": "#102A36",
        "muted": "#4B6572", "accent": "#D92D20", "accent_soft": "rgba(217, 45, 32, 0.09)",
        "blue": "#7BC4F6", "green": "#5DA698", "cream": "#f7e7be",
        "border": "rgba(16, 42, 54, 0.11)",
        "shadow": "0 14px 34px rgba(16, 42, 54, 0.07), 0 4px 12px rgba(217, 45, 32, 0.06)",
        "danger_bg": "rgba(217, 45, 32, 0.07)", "island_bg": "#f7e7be", "island_ink": "#103A4A",
    }


@st.cache_data(show_spinner=False)
def get_welcome_css(backdrop_uri: str) -> str:
    bg_rule = (
        f"background: linear-gradient(180deg, rgba(123,196,246,0.18) 0%, rgba(123,196,246,0.06) 55%, rgba(247,231,190,0.22) 100%), url('{backdrop_uri}') center bottom / cover no-repeat, #7BC4F6 !important;"
        if backdrop_uri
        else "background: linear-gradient(155deg, #7BC4F6 0%, #8FD0FA 55%, #A4DCFB 100%) !important;"
    )
    return f"""
    <style>
      [data-testid="stAppViewContainer"], [data-testid="stApp"], [data-testid="stMain"] {{
        {bg_rule}
        color: #103A4A !important;
      }}
      [data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="collapsedControl"] {{ display: none !important; }}
      [data-testid="stMain"] .block-container {{
        max-width: 1180px !important;
        padding-top: 4.3rem !important;
        padding-bottom: 1rem !important;
      }}

      /* TRUE FLUSH-TOP APPLE DYNAMIC ISLAND (Attached to top ceiling with smooth concave shoulder curves) */
      .di-notch-host {{
        position: fixed;
        top: 0;
        left: 50%;
        transform: translateX(-50%);
        z-index: 9999;
        display: flex;
        justify-content: center;
      }}
      .di-notch {{
        position: relative;
        display: inline-flex;
        align-items: center;
        gap: 12px;
        background: #f7e7be;
        color: #103A4A;
        padding: 0.62rem 1.85rem 0.72rem 1.45rem;
        border-radius: 0 0 30px 30px;
        box-shadow: 0 12px 32px rgba(190, 30, 30, 0.22), inset 0 -2px 0 rgba(217, 45, 32, 0.22);
        transition: all 0.38s cubic-bezier(0.22, 1, 0.36, 1);
      }}
      .di-notch::before, .di-notch::after {{
        content: "";
        position: absolute;
        top: 0;
        width: 24px;
        height: 24px;
        pointer-events: none;
      }}
      .di-notch::before {{
        left: -24px;
        background: radial-gradient(circle at 0 24px, transparent 24px, #f7e7be 24.5px);
      }}
      .di-notch::after {{
        right: -24px;
        background: radial-gradient(circle at 24px 24px, transparent 24px, #f7e7be 24.5px);
      }}
      .di-notch:hover {{
        padding: 0.72rem 2.4rem 0.85rem 1.85rem;
        gap: 16px;
        box-shadow: 0 16px 40px rgba(190, 30, 30, 0.30), inset 0 -2.5px 0 rgba(217, 45, 32, 0.38);
      }}
      .di-cam {{
        display: inline-flex; align-items: center; gap: 6px;
        background: #0F171E; padding: 0.28rem 0.56rem; border-radius: 99px;
      }}
      .di-dot {{
        width: 7px; height: 7px; border-radius: 50%; background: #5DA698;
        box-shadow: 0 0 8px #5DA698; animation: diPulse 2.1s ease-in-out infinite;
      }}
      .di-title {{ font-weight: 900; font-size: 1.08rem; letter-spacing: -0.3px; color: #103A4A; }}
      .di-extra {{
        max-width: 0; overflow: hidden; opacity: 0; white-space: nowrap;
        font-size: 0.8rem; font-weight: 700; color: #D92D20;
        transition: max-width 0.38s ease, opacity 0.28s ease;
      }}
      .di-notch:hover .di-extra {{ max-width: 210px; opacity: 1; }}
      .di-bars {{ display: inline-flex; align-items: flex-end; gap: 2.5px; height: 13px; }}
      .di-bars span {{ width: 2.5px; background: #D92D20; border-radius: 2px; animation: diWave 1.1s ease-in-out infinite; }}
      .di-bars span:nth-child(2) {{ animation-delay: 0.2s; }}
      .di-bars span:nth-child(3) {{ animation-delay: 0.4s; }}
      @keyframes diPulse {{ 0%,100% {{ transform: scale(1); opacity: 1; }} 50% {{ transform: scale(1.25); opacity: 0.6; }} }}
      @keyframes diWave {{ 0%,100% {{ height: 4px; }} 50% {{ height: 13px; }} }}

      /* Frosted Sage Setup Surface */
      .st-key-welcome_card {{
        background: rgba(93, 166, 152, 0.90) !important;
        backdrop-filter: blur(18px) !important;
        border-radius: 30px !important;
        padding: 1.35rem 1.45rem 1.25rem 1.45rem !important;
        border: 1.5px solid rgba(255, 253, 247, 0.50) !important;
        box-shadow: 0 24px 48px rgba(190, 30, 30, 0.22), inset 0 1px 0 rgba(255,255,255,0.4) !important;
      }}
      .st-key-welcome_card label, .st-key-welcome_card label p {{
        color: #FFFDF7 !important; font-weight: 700 !important; font-size: 0.88rem !important;
      }}
      .st-key-welcome_card [data-testid="stTextInputRootElement"],
      .st-key-welcome_card [data-testid="stTextInputRootElement"] > div,
      .st-key-welcome_card [data-baseweb="input"],
      .st-key-welcome_card [data-baseweb="base-input"],
      .st-key-welcome_card [data-testid="stSelectbox"] > div > div,
      .st-key-welcome_card [data-baseweb="select"] > div {{
        background: #f7e7be !important; background-color: #f7e7be !important;
        border: 1.5px solid rgba(217, 45, 32, 0.22) !important;
        border-radius: 99px !important;
        box-shadow: 0 4px 12px rgba(180, 30, 30, 0.10) !important;
      }}
      .st-key-welcome_card input,
      .st-key-welcome_card [data-baseweb="select"] div,
      .st-key-welcome_card [data-baseweb="select"] span {{
        color: #103A4A !important; -webkit-text-fill-color: #103A4A !important;
        font-weight: 600 !important; background: transparent !important;
      }}
      .st-key-welcome_card [data-baseweb="select"] svg,
      .st-key-welcome_card [data-baseweb="select"] svg path {{ color: #103A4A !important; fill: #103A4A !important; opacity: 0.88 !important; }}

      .st-key-welcome_continue_btn button {{
        background: #f7e7be !important; color: #103A4A !important;
        border: 1.5px solid rgba(217, 45, 32, 0.36) !important;
        border-radius: 99px !important; font-weight: 800 !important; font-size: 1.02rem !important;
        padding: 0.68rem 1.8rem !important;
        box-shadow: 0 12px 28px rgba(200, 30, 30, 0.26) !important;
        transition: transform 0.2s cubic-bezier(0.22,1,0.36,1), box-shadow 0.2s ease !important;
      }}
      .st-key-welcome_continue_btn button:hover {{
        transform: translateY(-3px) scale(1.02) !important;
        box-shadow: 0 18px 36px rgba(200, 30, 30, 0.34) !important;
      }}

      /* Centered Broad Heroic Right-Side Coach Stage */
      .mascot-stage {{
        position: relative; display: flex; flex-direction: column;
        align-items: center; justify-content: flex-end; min-height: 495px; width: 100%;
      }}
      .coach-spotlight-ring {{
        position: absolute; bottom: 8px; width: 320px; height: 74px; border-radius: 50%; z-index: 1;
        border: 2px dashed rgba(217, 45, 32, 0.34);
        background: radial-gradient(ellipse at center, rgba(217, 45, 32, 0.26) 0%, rgba(93, 166, 152, 0.14) 52%, transparent 76%);
        animation: spotPulse 3.6s ease-in-out infinite;
      }}
      .mascot-cutout {{
        position: relative; z-index: 3; height: clamp(440px, 66vh, 560px); width: auto; max-width: 100%;
        object-fit: contain; transform: scaleX(1.06);
        filter: drop-shadow(0 20px 30px rgba(185, 28, 28, 0.26));
        transition: transform 0.32s cubic-bezier(0.22,1,0.36,1);
      }}
      .mascot-cutout:hover {{ transform: translateY(-4px) scale(1.09, 1.03); }}
      .mascot-breathe {{ animation: cbFloat 3.6s ease-in-out infinite; }}
      @keyframes spotPulse {{ 0%,100% {{ transform: scale(1); opacity: 0.85; }} 50% {{ transform: scale(1.06); opacity: 1; }} }}
      @keyframes cbFloat {{ 0%,100% {{ transform: translateY(0) scaleX(1.06); }} 50% {{ transform: translateY(-6px) scaleX(1.06); }} }}

      div[data-baseweb="popover"] ul, [data-testid="stSelectboxVirtualDropdown"] {{
        background: #f7e7be !important; color: #103A4A !important; border-radius: 16px !important;
      }}
      div[data-baseweb="popover"] li {{ color: #103A4A !important; }}
      @media (max-width: 780px) {{
        [data-testid="stMain"] .block-container {{ padding-top: 3.8rem !important; }}
        .mascot-stage {{ min-height: 340px; }}
        .mascot-cutout {{ height: 340px; transform: none; }}
      }}
    </style>
    """


@st.cache_data(show_spinner=False)
def get_dashboard_css(dark: bool) -> str:
    T = get_theme_tokens(dark)
    return f"""
    <style>
      :root {{
        --bg: {T['bg']}; --surface: {T['surface']}; --soft: {T['soft']};
        --ink: {T['ink']}; --muted: {T['muted']}; --accent: {T['accent']};
        --blue: {T['blue']}; --green: {T['green']}; --border: {T['border']};
      }}
      [data-testid="stAppViewContainer"], [data-testid="stApp"], [data-testid="stMain"] {{
        background-color: {T['bg']} !important;
      }}
      [data-testid="stHeader"] {{ background: transparent !important; }}
      [data-testid="stHeader"] [data-testid="stAppDeployButton"] span,
      [data-testid="stHeader"] [data-testid="stToolbar"] button {{ color: {T['ink']} !important; }}
      [data-testid="stHeader"] [data-testid="stMainMenu"] svg {{ color: {T['ink']} !important; }}
      [data-testid="stMain"] .block-container {{ max-width: 1220px !important; padding-top: 1.5rem !important; }}
      [data-testid="stMain"], [data-testid="stMain"] p, [data-testid="stMain"] span,
      [data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3,
      [data-testid="stMain"] label, [data-testid="stSidebar"] * {{
        color: {T['ink']} !important;
      }}
      [data-testid="stMain"] code {{
        background: {T['soft']} !important; color: {T['ink']} !important;
        border: 1px solid {T['border']}; border-radius: 6px; padding: 0.1rem 0.36rem;
      }}
      [data-testid="stMetricDelta"] {{
        background: {T['soft']} !important; border-radius: 99px !important; padding: 0.16rem 0.55rem !important;
      }}
      [data-testid="stMetricDelta"] > div {{ color: {T['accent']} !important; }}
      [data-testid="stRadio"] [data-baseweb="radio"] > div:first-child {{
        background-color: {T['surface']} !important; border: 1.5px solid {T['accent']} !important;
      }}
      [data-testid="stRadio"] label:has(input:not(:checked)) > div:first-child > div {{ background: transparent !important; }}
      [data-testid="stCheckbox"] label:has(input:not(:checked)) > span:first-child {{
        background-color: {T['surface']} !important; border: 1.5px solid {T['muted']} !important;
      }}
      [data-testid="stVegaLiteChart"] summary {{
        background: {T['surface']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important;
      }}
      [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primary"] *,
      button[kind="primary"], button[kind="primary"] * {{
        color: #FFFDF7 !important; -webkit-text-fill-color: #FFFDF7 !important;
        border-radius: 99px !important; font-weight: 700 !important;
      }}
      [data-testid="stBaseButton-secondary"], button[kind="secondary"] {{
        background: {T['soft']} !important; color: {T['ink']} !important;
        border: 1px solid {T['border']} !important; border-radius: 99px !important;
      }}
      [data-testid="stBaseButton-secondary"] *, button[kind="secondary"] *,
      [data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {{
        color: {T['ink']} !important; -webkit-text-fill-color: {T['ink']} !important;
      }}
      [data-testid="stExpander"] {{
        background: {T['surface']} !important; border: 1px solid {T['border']} !important; border-radius: 20px !important;
      }}
      [data-testid="stMainMenuPopover"], [data-testid="stMainMenuPopover"] * {{
        background: {T['surface']} !important; color: {T['ink']} !important;
      }}
      [data-testid="stSidebar"] {{
        background-color: {T['surface']} !important; border-right: 1px solid {T['border']} !important;
      }}
      [data-testid="stSelectbox"] .react-aria-ComboBox [role="group"],
      [data-testid="stTextInputRootElement"],
      [data-testid="stSelectbox"] [data-baseweb="select"] > div,
      [data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"], textarea {{
        background: {T['surface']} !important; background-color: {T['surface']} !important; color: {T['ink']} !important;
        border: 1px solid {T['border']} !important; border-radius: 14px !important;
      }}
      [data-testid="stSelectbox"] .react-aria-ComboBox [role="group"] *,
      [data-testid="stTextInputRootElement"] *,
      [data-baseweb="select"] > div *, [data-baseweb="input"] *, [data-baseweb="base-input"] * {{
        background-color: transparent !important; border-color: transparent !important;
        color: {T['ink']} !important; -webkit-text-fill-color: {T['ink']} !important;
      }}
      div[data-baseweb="popover"], div[data-baseweb="popover"] ul, [data-testid="stSelectboxVirtualDropdown"] {{
        background: {T['surface']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important;
      }}
      [role="dialog"] {{
        background: {T['surface']} !important; color: {T['ink']} !important;
        border: 1px solid {T['border']} !important; border-radius: 24px !important;
      }}

      /* Flush-Top Dashboard Dynamic Island */
      .dash-notch-host {{
        position: fixed; top: 0; left: 50%; transform: translateX(-50%); z-index: 999995 !important;
      }}
      .dash-notch {{
        display: inline-flex; align-items: center; gap: 9px;
        background: {T['island_bg']}; color: {T['island_ink']};
        padding: 0.42rem 1.35rem 0.5rem 1.15rem; border-radius: 0 0 24px 24px;
        border: 1px solid {T['border']}; border-top: none;
        box-shadow: {T['shadow']}; font-size: 0.82rem; font-weight: 800;
        white-space: nowrap; max-width: calc(100vw - 140px); overflow: hidden; text-overflow: ellipsis;
      }}
      .dash-notch span:last-child {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
      .dash-dot {{ flex: 0 0 8px; width: 8px; height: 8px; border-radius: 50%; background: {T['green']}; box-shadow: 0 0 8px {T['green']}; animation: dotP 2.2s infinite; }}
      @keyframes dotP {{ 0%,100%{{opacity:1;}} 50%{{opacity:0.45;}} }}

      /* Equal-Height 3-Card Animated Studio Grid (IDAI102 Craft, Zero Left Red Stripes) */
      .studio-grid {{ display: grid; grid-template-columns: 1fr 1.35fr 1fr; gap: 18px; align-items: stretch; margin: 0.55rem 0 1.05rem 0; }}
      .studio-panel {{
        background: {T['surface']}; border: 1px solid {T['border']}; border-radius: 24px;
        padding: 1.2rem 1.3rem; box-shadow: {T['shadow']};
        display: flex; flex-direction: column; justify-content: space-between;
        transition: transform 0.22s ease, box-shadow 0.22s ease;
      }}
      .studio-panel:hover {{ transform: translateY(-3px); }}
      .eyebrow {{ font-size: 0.72rem; font-weight: 800; letter-spacing: 0.9px; text-transform: uppercase; color: {T['accent']} !important; }}
      .soft-bar {{ width: 100%; height: 7px; background: {T['soft']}; border-radius: 99px; overflow: hidden; margin-top: 0.4rem; }}
      .soft-fill {{ height: 100%; background: {T['green']}; border-radius: 99px; transition: width 0.35s ease; }}

      /* Coach Studio Speech Bubble + Animated Avatar */
      .coach-avatar-ring {{
        width: 112px; height: 112px; border-radius: 50%; border: 2px solid {T['green']};
        background: radial-gradient(circle, rgba(123,196,246,0.22), rgba(93,166,152,0.14));
        overflow: hidden; display: flex; align-items: flex-start; justify-content: center;
        flex: 0 0 112px; box-shadow: {T['shadow']};
      }}
      .coach-avatar-ring img {{ width: 108px; height: auto; object-fit: contain; animation: avBob 3.2s ease-in-out infinite; }}
      @keyframes avBob {{ 0%,100%{{transform:translateY(2px);}} 50%{{transform:translateY(-4px);}} }}
      .coach-bubble {{
        background: {T['soft']}; border-radius: 18px; padding: 0.9rem 1.05rem;
        font-size: 0.87rem; line-height: 1.48; flex: 1;
      }}

      /* Tactile 3D Coaching Pillar Chips (Match WaterBuddy / ShopImpact Chip Tiles) */
      .asset-3d {{ transition: transform 0.25s cubic-bezier(.22,1,.36,1), filter 0.25s ease; filter: drop-shadow(0 8px 14px rgba(16,42,54,0.18)); }}
      .chip-tile {{
        background: {T['surface']}; border: 1px solid {T['border']}; border-radius: 22px;
        padding: 0.85rem 0.5rem; text-align: center; height: 158px; margin-bottom: 0.5rem;
        display: flex; flex-direction: column; justify-content: center; align-items: center;
        box-shadow: {T['shadow']}; transition: transform 0.22s ease, border-color 0.22s ease;
      }}
      .chip-tile:hover {{ transform: translateY(-4px); border-color: {T['accent']}; }}
      .chip-tile:hover .asset-3d {{ transform: scale(1.14) rotate(-5deg); }}

      /* Editorial Section Divider Header */
      .sec-wrap {{ margin: 1.4rem 0 0.75rem 0; }}
      .sec-divider {{ display: flex; align-items: center; gap: 12px; opacity: 0.82; }}
      .sec-line {{ flex: 1; height: 1px; background: linear-gradient(90deg, transparent, {T['accent']}, transparent); opacity: 0.42; }}
      .sec-ornament {{ color: {T['accent']} !important; background: {T['soft']}; border: 1px solid {T['border']}; padding: 4px 10px; border-radius: 99px; display: inline-flex; }}
      .sec-title {{ margin: 0.12rem 0 0 0 !important; font-size: 1.38rem !important; font-weight: 800 !important; letter-spacing: -0.35px; color: {T['ink']} !important; }}
      .sec-sub {{ margin: 0.18rem 0 0 0 !important; font-size: 0.86rem; color: {T['muted']} !important; }}

      .cb-pill {{
        display: inline-block; padding: 0.22rem 0.7rem; border-radius: 99px;
        font-size: 0.76rem; font-weight: 700; margin: 0 0.35rem 0.25rem 0;
      }}
      .pill-blue {{ background: rgba(123, 196, 246, 0.20); border: 1px solid rgba(123, 196, 246, 0.55); }}
      .pill-green {{ background: rgba(93, 166, 152, 0.20); border: 1px solid rgba(93, 166, 152, 0.55); }}
      .pill-red {{ background: {T['accent_soft']}; color: {T['accent']} !important; border: 1px solid {T['accent']}; }}

      .cb-avoid-surface {{
        background: {T['danger_bg']}; border: 1px solid rgba(239, 68, 68, 0.32);
        border-radius: 22px; padding: 1rem 1.25rem; margin: 0.75rem 0 1.15rem 0;
      }}
      .cb-avoid-hdr {{ color: {T['accent']} !important; font-weight: 800; font-size: 0.92rem; margin-bottom: 0.35rem; }}

      .timeline-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin: 0.8rem 0 1.15rem 0; }}
      .tl-node {{
        background: {T['surface']}; border: 1px solid {T['border']}; border-radius: 22px;
        padding: 1.1rem 1.2rem; box-shadow: {T['shadow']};
        transition: transform 0.22s ease, border-color 0.22s ease;
      }}
      .tl-node:hover {{ transform: translateY(-3px); border-color: {T['accent']}; }}
      .bento-why {{
        background: {T['soft']}; border-radius: 14px; padding: 0.62rem 0.85rem;
        margin-top: 0.5rem; font-size: 0.85rem; line-height: 1.46;
      }}
      .opt-strip {{
        background: {T['surface']}; border: 1px solid {T['border']}; border-radius: 22px;
        padding: 0.95rem 1.2rem; box-shadow: {T['shadow']}; margin: 0.5rem 0 0.95rem 0;
        display: grid; grid-template-columns: 1fr auto 1fr; gap: 14px; align-items: center;
      }}
      .opt-box {{ background: {T['soft']}; border-radius: 16px; padding: 0.72rem 0.95rem; }}
      .tl-badge {{
        display: inline-flex; align-items: center; justify-content: center;
        width: 28px; height: 28px; border-radius: 50%; font-size: 0.78rem; font-weight: 800;
        background: {T['accent']}; color: #FFFDF7 !important; margin-right: 8px;
      }}
      .tl-head {{ display: flex; align-items: center; font-weight: 800; font-size: 0.96rem; margin-bottom: 0.65rem; }}
      .tl-list {{ margin: 0; padding-left: 1.1rem; font-size: 0.88rem; line-height: 1.55; color: {T['ink']} !important; }}

      [data-testid="stMetric"] {{
        background: {T['surface']} !important; border: 1px solid {T['border']} !important;
        border-radius: 22px !important; padding: 0.9rem 1.05rem !important; box-shadow: {T['shadow']} !important;
      }}
      [data-testid="stAlert"], [data-testid="stToast"] {{
        background: {T['surface']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; border-radius: 18px !important;
      }}
      @media (max-width: 920px) {{ .studio-grid, .timeline-grid, .opt-strip {{ grid-template-columns: 1fr !important; }} }}
    </style>
    """


# ------------------------------------------------------------------------------
# EXTERNAL SERVICES: OPEN-METEO WEATHER + GEMINI ENGINE + CHART + EXPORT
# ------------------------------------------------------------------------------


@st.cache_data(ttl=900, show_spinner=False)
def fetch_weather_open_meteo(city: str) -> dict | None:
    clean = city.strip()
    if not clean:
        return None
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": clean, "count": 1, "language": "en"}, timeout=6,
        ).json()
        results = geo.get("results") or []
        if not results:
            return None
        loc = results[0]
        fc = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={"latitude": loc["latitude"], "longitude": loc["longitude"], "current": "temperature_2m,relative_humidity_2m,wind_speed_10m"}, timeout=6,
        ).json()
        cur = fc.get("current", {})
        return {
            "city": f"{loc.get('name', clean)}, {loc.get('country_code', '')}".strip(", "),
            "temp_c": cur.get("temperature_2m"), "humidity": cur.get("relative_humidity_2m"), "wind_kmh": cur.get("wind_speed_10m"),
        }
    except Exception:
        return None


def resolve_api_key() -> str:
    if st.session_state.api_key_override.strip():
        return st.session_state.api_key_override.strip()
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()


def build_coachbot_prompt(athlete: dict, prompt_cfg: dict, custom_note: str, weather: dict | None) -> tuple[str, str]:
    injuries_txt = ", ".join(athlete["injuries"]) if athlete["injuries"] else "None (Healthy)"
    allergies_txt = ", ".join(athlete["allergies"]) if athlete["allergies"] else "None"
    weather_txt = f"{weather['city']}: {weather['temp_c']} C, {weather['humidity']}% humidity" if weather else "Standard moderate climate"
    sys_msg = (
        f"You are CoachBot AI, an encouraging and safety-first sports coach acting as a '{athlete['tone']}'. "
        "Speak plainly to youth athletes. Never prescribe unsafe max lifts for minors or ignore listed injuries/allergies. "
        "If multiple injuries are active, intersect constraints so ZERO recommended exercises load ANY injured joint. "
        "Return ONLY valid JSON matching the exact schema without markdown fences."
    )
    chart_hint = (
        '7 objects [{"label":"Mon","value":6,"focus":"..."}, ..., {"label":"Sun","value":3,"focus":"..."}] (intensity 1-10)'
        if prompt_cfg["chart"] == "intensity"
        else '3 macro objects [{"label":"Carbohydrates","value":55,"focus":"Complex grains/fruit"},{"label":"Protein","value":25,"focus":"Repair/growth"},{"label":"Healthy Fats","value":20,"focus":"Joints/hormones"}] totaling 100'
    )
    user_msg = f"""<ATHLETE_PROFILE>
Name: {athlete['name'] or 'Athlete'} (Age bracket ~{athlete['age']} yrs)
Sport: {athlete['sport']} | Position: {athlete['position']}
Active Injuries / Risk Zones: {injuries_txt}
Intensity: {athlete['intensity']} | Equipment Tier: {athlete['resource']}
Diet Type: {athlete['diet']} | Calorie Target: {athlete['calories']}
Allergies / Exclusions: {allergies_txt}
Primary Goal: {athlete['goal']}
Training Climate: {weather_txt}
</ATHLETE_PROFILE>

<TASK_SPEC>
Feature: {prompt_cfg['id']} — {prompt_cfg['title']}
Objective: {prompt_cfg['instruction']}
Extra Athlete Request: {custom_note.strip() or 'Standard tailored plan for this position and profile.'}
</TASK_SPEC>

<OUTPUT_JSON_SCHEMA>
{{
  "summary": "2 clear sentences explaining how this plan fits the athlete's position and safety needs.",
  "avoid_movements": ["Specific exercise or allergen to avoid and exact reason (2-4 items)"],
  "warmup": ["Timed warm-up step (3-4 concise bullets)"],
  "main_drills": ["Actionable drill/meal/tactic — Why it helps this position (4-5 items)"],
  "cooldown_fuel": ["Cooldown stretch, hydration cue, and recovery food tip (3 items)"],
  "weekly_plan": [{{"Day": "Mon", "Session": "...", "Duration_Focus": "...", "Safety_Cue": "..."}}],
  "chart_data": {chart_hint},
  "safety_note": "1 clear line advising physiotherapist/coach check for any sharp pain >= 3/10."
}}
</OUTPUT_JSON_SCHEMA>"""
    return sys_msg, user_msg


def _extract_json(raw_text: str) -> dict:
    txt = raw_text.strip()
    if txt.startswith("```"):
        txt = txt.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    start, end = txt.find("{"), txt.rfind("}")
    if start != -1 and end != -1:
        txt = txt[start : end + 1]
    return json.loads(txt)


def call_gemini_coach(sys_msg: str, user_msg: str, model_name: str, temp: float, top_p: float, top_k: int, api_key: str) -> tuple[dict | None, dict]:
    t0 = time.perf_counter()
    tried_models = [model_name] + [m for m in ACTIVE_MODELS if m != model_name]
    last_err = ""
    if HAS_GENAI and genai is not None:
        genai.configure(api_key=api_key)
        for cand in tried_models:
            try:
                mdl = genai.GenerativeModel(model_name=cand, system_instruction=sys_msg)
                resp = mdl.generate_content(
                    user_msg,
                    generation_config=genai.types.GenerationConfig(temperature=float(temp), top_p=float(top_p), top_k=int(top_k), response_mime_type="application/json"),
                )
                return _extract_json(resp.text), {"model": cand, "latency_ms": int((time.perf_counter() - t0) * 1000), "status": "OK (SDK)", "error": ""}
            except Exception as exc:
                last_err = f"{cand}: {exc}"

    for cand in tried_models:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{cand}:generateContent?key={api_key}"
            payload = {
                "system_instruction": {"parts": [{"text": sys_msg}]},
                "contents": [{"parts": [{"text": user_msg}]}],
                "generationConfig": {"temperature": float(temp), "topP": float(top_p), "topK": int(top_k), "responseMimeType": "application/json"},
            }
            r = requests.post(url, json=payload, timeout=35)
            r.raise_for_status()
            txt = r.json()["candidates"][0]["content"]["parts"][0]["text"]
            return _extract_json(txt), {"model": cand, "latency_ms": int((time.perf_counter() - t0) * 1000), "status": "OK (REST)", "error": ""}
        except Exception as exc:
            last_err = f"{cand}: {exc}"

    return None, {"model": model_name, "latency_ms": int((time.perf_counter() - t0) * 1000), "status": "Error", "error": last_err}


def render_coach_chart(chart_rows: list[dict], chart_type: str, dark: bool) -> plt.Figure:
    T = get_theme_tokens(dark)
    edge_col = "#2A323C" if dark else "#D6CEB8"
    fig, ax = plt.subplots(figsize=(6.4, 2.7), dpi=140)
    fig.patch.set_facecolor(T["surface"])
    ax.set_facecolor(T["surface"])
    labels = [str(r.get("label", ""))[:14] for r in chart_rows][:7]
    vals = [float(r.get("value", 0)) if str(r.get("value", "")).replace(".", "", 1).isdigit() else 0.0 for r in chart_rows[:7]]
    palette = [T["blue"], T["green"], T["accent"], T["blue"], T["green"], T["blue"], T["accent"]]
    bars = ax.bar(labels, vals, color=palette[: len(labels)], width=0.52, edgecolor=edge_col, linewidth=0.8)
    for bar, v in zip(bars, vals):
        unit = "%" if chart_type == "macros" else "/10"
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(vals or [1]) * 0.03, f"{v:.0f}{unit}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=T["ink"])
    ax.set_title("Daily Macro Fueling Split (%)" if chart_type == "macros" else "7-Day Training Load & Recovery Balance (1-10)", fontsize=10.5, fontweight="bold", color=T["ink"], pad=10)
    ax.set_ylim(0, max(vals or [10]) * 1.24)
    ax.tick_params(colors=T["muted"], labelsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(edge_col)
    fig.tight_layout()
    return fig


def render_coach_altair(chart_rows: list[dict], chart_type: str, dark: bool):
    """Interactive sleek Altair chart with Light/Dark parity and full tooltips."""
    if not chart_rows:
        return
    T = get_theme_tokens(dark)
    df = pd.DataFrame(chart_rows)
    df["value"] = pd.to_numeric(df["value"], errors="coerce").fillna(0)
    if "focus" not in df.columns:
        df["focus"] = df["label"]
    unit_title = "Macro Share (%)" if chart_type == "macros" else "Training Intensity (1-10)"
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, size=34)
        .encode(
            x=alt.X("label:N", sort=None, title=None, axis=alt.Axis(labelAngle=-18, labelLimit=140)),
            y=alt.Y("value:Q", title=unit_title, scale=alt.Scale(domain=[0, 100 if chart_type == "macros" else 10])),
            color=alt.Color("label:N", legend=None, scale=alt.Scale(range=[T["green"], T["blue"], T["accent"], T["green"], T["blue"], T["accent"], T["green"]])),
            tooltip=["label:N", "value:Q", "focus:N"],
        )
        .properties(height=270, background="transparent")
        .configure_axis(labelColor=T["ink"], titleColor=T["muted"], gridColor=T["border"], domain=False)
        .configure_view(stroke=None)
    )
    st.altair_chart(chart, width="stretch")


def plan_to_markdown(athlete: dict, prompt_cfg: dict, res: dict, meta: dict) -> str:
    lines = [
        f"# CoachBot AI Plan — {prompt_cfg['title']} ({prompt_cfg['id']})",
        f"- **Athlete:** {athlete['name'] or 'Athlete'} ({athlete['age']} yrs) | **Sport / Position:** {athlete['sport']} ({athlete['position']})",
        f"- **Injuries:** {', '.join(athlete['injuries']) or 'None'} | **Diet / Allergies:** {athlete['diet']} / {', '.join(athlete['allergies']) or 'None'}",
        f"- **Model / Tuning:** {meta.get('model')} | Temp={meta.get('temp')} | Top-P={meta.get('top_p')}",
        "", "## Summary", res.get("summary", ""),
        "", "## Movements / Foods to Avoid", *[f"- {x}" for x in res.get("avoid_movements", [])],
        "", "## Phase 1: Warm-Up", *[f"- {x}" for x in res.get("warmup", [])],
        "", "## Phase 2: Main Drills & Coaching Actions", *[f"- {x}" for x in res.get("main_drills", [])],
        "", "## Phase 3: Cooldown & Recovery Fuel", *[f"- {x}" for x in res.get("cooldown_fuel", [])],
        "", f"**Safety Note:** {res.get('safety_note', 'Stop immediately if joint pain exceeds 3/10 and consult a physiotherapist.')}",
    ]
    return "\n".join(lines)


@st.dialog("Edit Athlete Profile & Safety Settings")
def open_profile_dialog():
    a = st.session_state.athlete
    d1, d2 = st.columns(2)
    name_v = d1.text_input("Athlete Name", value=a["name"])
    age_v = d2.number_input("Age (yrs)", min_value=10, max_value=25, value=int(a["age"]), step=1)
    sport_v = d1.selectbox("Sport", list(SPORTS_POSITIONS.keys()), index=list(SPORTS_POSITIONS.keys()).index(a["sport"]))
    pos_opts = SPORTS_POSITIONS[sport_v]
    pos_v = d2.selectbox("Position", pos_opts, index=pos_opts.index(a["position"]) if a["position"] in pos_opts else 0)
    inj_v = st.multiselect("Active Injuries / Risk Zones (multi-select)", INJURY_OPTIONS, default=[i for i in a["injuries"] if i in INJURY_OPTIONS])
    d3, d4 = st.columns(2)
    int_v = d3.selectbox("Training Intensity", INTENSITIES, index=INTENSITIES.index(a["intensity"]))
    res_v = d4.selectbox("Equipment / Resource Tier", RESOURCE_TIERS, index=RESOURCE_TIERS.index(a["resource"]))
    d5, d6 = st.columns(2)
    diet_v = d5.selectbox("Diet Type", DIET_TYPES, index=DIET_TYPES.index(a["diet"]))
    cal_v = d6.selectbox("Calorie / Fueling Target", CALORIE_GOALS, index=CALORIE_GOALS.index(a["calories"]))
    alg_v = st.multiselect("Allergies / Food Exclusions", ALLERGY_OPTIONS, default=[x for x in a["allergies"] if x in ALLERGY_OPTIONS])
    goal_v = st.selectbox("Primary Goal", GOALS_LIST, index=GOALS_LIST.index(a["goal"]))
    tone_v = st.selectbox("Coach Persona Tone", COACH_TONES, index=COACH_TONES.index(a["tone"]))

    if st.button("Save Athlete Profile", type="primary", width="stretch"):
        st.session_state.athlete.update({
            "name": name_v.strip() or "Athlete", "age": int(age_v), "sport": sport_v, "position": pos_v,
            "injuries": inj_v, "intensity": int_v, "resource": res_v, "diet": diet_v,
            "calories": cal_v, "allergies": alg_v, "goal": goal_v, "tone": tone_v,
        })
        st.rerun()


def apply_eval_preset(preset_key: str):
    p = EVAL_PRESETS[preset_key]
    st.session_state.athlete.update({
        "name": p["name"], "age": p["age"], "sport": p["sport"], "position": p["position"],
        "injuries": list(p["injuries"]), "intensity": p["intensity"], "resource": p["resource"],
        "diet": p["diet"], "calories": p["calories"], "allergies": list(p["allergies"]), "goal": p["goal"],
    })
    st.session_state.selected_prompt_id = p["prompt_id"]
    st.session_state.custom_note_input = p["note"]


@st.fragment
def render_rating_fragment():
    rating = st.select_slider("Rate Response Relevance (1-5)", options=[1, 2, 3, 4, 5], value=5)
    if st.button("Save Quality Rating", width="stretch") and st.session_state.run_logs:
        st.session_state.run_logs[0]["Rating"] = f"{rating}/5"
        st.toast("Saved feedback rating to session diagnostic log.")


# ------------------------------------------------------------------------------
# SCREEN 1: FLUSH DYNAMIC ISLAND + SPORTS ARENA HORIZON + HEROIC 3D COACH WELCOME
# ------------------------------------------------------------------------------

if not st.session_state.onboarded:
    st.markdown(get_welcome_css(load_welcome_backdrop_uri()), unsafe_allow_html=True)
    render_html(render_welcome_arena_fx_svg())
    render_html("""
    <div class="di-notch-host">
      <div class="di-notch" title="CoachBot AI Dynamic Notch">
        <span class="di-cam"><span class="di-dot"></span></span>
        <span class="di-title">Welcome to Coach AI</span>
        <span class="di-extra">NextGen Sports Lab • Ready</span>
        <span class="di-bars"><span></span><span></span><span></span></span>
      </div>
    </div>
    """)

    c_left, c_right = st.columns([0.88, 1.24], gap="large")
    with c_left:
        st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)
        with st.container(key="welcome_card"):
            render_html("<div style='color:#FFFDF7; font-size:1.12rem; font-weight:800; margin-bottom:0.55rem;'>Athlete Quick Setup</div>")
            w_name = st.text_input("1. Your Name", value=st.session_state.athlete["name"], placeholder="Enter your name")
            w_sport = st.selectbox("2. Choose Your Sport", list(SPORTS_POSITIONS.keys()), index=list(SPORTS_POSITIONS.keys()).index(st.session_state.athlete["sport"]))
            pos_list = SPORTS_POSITIONS[w_sport]
            cur_pos = st.session_state.athlete["position"]
            w_pos = st.selectbox("3. Playing Position", pos_list, index=pos_list.index(cur_pos) if cur_pos in pos_list else 0)
            w_goal = st.selectbox("4. Primary Goal", GOALS_LIST, index=GOALS_LIST.index(st.session_state.athlete["goal"]))

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        _, b_mid, _ = st.columns([0.35, 1.3, 0.35])
        with b_mid:
            if st.button("Continue →", key="welcome_continue_btn", width="stretch"):
                st.session_state.athlete["name"] = w_name.strip() or "Athlete"
                st.session_state.athlete["sport"] = w_sport
                st.session_state.athlete["position"] = w_pos
                st.session_state.athlete["goal"] = w_goal
                st.session_state.onboarded = True
                st.rerun()

    with c_right:
        mascot_markup, _ = load_mascot_media_html()
        render_html(f"""
        <div class="mascot-stage">
          {mascot_markup}
          <div class="coach-spotlight-ring"></div>
        </div>
        """)

# ------------------------------------------------------------------------------
# SCREEN 2: ANIMATED TACTICAL STUDIO GRID + 3D PILLAR TILES + DIAGNOSTICS
# ------------------------------------------------------------------------------

else:
    ctx_type = getattr(getattr(getattr(st, "context", None), "theme", None), "type", None)
    if ctx_type in {"light", "dark"} and ctx_type != st.session_state.get("_last_ctx_theme"):
        st.session_state["_last_ctx_theme"] = ctx_type
        st.session_state["dark_theme"] = ctx_type == "dark"
    is_dark = bool(st.session_state.dark_theme)
    T = get_theme_tokens(is_dark)
    st.markdown(get_dashboard_css(is_dark), unsafe_allow_html=True)

    athlete = st.session_state.athlete
    nav_opts = ["Coaching Studio", "Tuning, Edge Cases & Logs"]
    if st.session_state.sidebar_nav_radio not in nav_opts:
        st.session_state.sidebar_nav_radio = st.session_state.nav_view

    def _sync_nav():
        st.session_state.nav_view = st.session_state.sidebar_nav_radio

    def _switch_view(target: str):
        st.session_state.nav_view = target
        st.session_state.sidebar_nav_radio = target

    with st.sidebar:
        st.markdown(f"### {html.escape(athlete['name'] or 'Athlete')}")
        st.caption(f"{athlete['sport']} • {athlete['position']} • {athlete['age']} yrs")
        if athlete["injuries"]:
            st.warning("Active Risks: " + ", ".join(athlete["injuries"]))
        if st.button("Edit Full Athlete Profile", width="stretch"):
            open_profile_dialog()
        if st.button("Back to Welcome Screen", width="stretch"):
            st.session_state.onboarded = False
            st.rerun()
        st.divider()
        st.radio("Workspace", nav_opts, key="sidebar_nav_radio", on_change=_sync_nav)
        st.divider()
        st.toggle("Black & Crimson Dark Mode", key="dark_theme")
        _theme_sync_js = """<script>
        (function(){
          const p = document.querySelector('[data-testid="stApp"]') ? window : window.parent;
          if (!p || p._cbThemeHook) return;
          p._cbThemeHook = true;
          function findInp(){
            let inp = p.document.querySelector('input[aria-label="Black & Crimson Dark Mode"]');
            if (!inp) {
              const lbl = Array.from(p.document.querySelectorAll('[data-testid="stSidebar"] label')).find(el => (el.innerText || "").includes("Black & Crimson Dark Mode"));
              if (lbl) inp = lbl.querySelector('input[type="checkbox"]') || lbl.closest('[data-testid="stCheckbox"]')?.querySelector('input');
            }
            return inp;
          }
          p.document.addEventListener("click", function(ev){
            if (!ev.isTrusted) return;
            const item = ev.target && ev.target.closest && ev.target.closest('[data-testid^="stMainMenuItem-theme-"]');
            if (item) {
              const id = item.getAttribute("data-testid") || "";
              const wantDark = id.endsWith("Dark") ? true : id.endsWith("Light") ? false : p.matchMedia("(prefers-color-scheme: dark)").matches;
              setTimeout(function(){
                const inp = findInp();
                if (inp && Boolean(inp.checked) !== wantDark) inp.click();
              }, 80);
              return;
            }
            const tgl = ev.target && ev.target.closest && ev.target.closest('[data-testid="stSidebar"] [data-testid="stCheckbox"]');
            if (tgl && (tgl.innerText || "").includes("Black & Crimson Dark Mode")) {
              setTimeout(function(){
                const inp = findInp();
                const btn = p.document.querySelector('[data-testid="stMainMenuButton"]');
                if (!inp || !btn) return;
                const want = inp.checked ? "Dark" : "Light";
                const stEl = p.document.createElement("style");
                stEl.textContent = '[data-testid="stMainMenuPopover"]{opacity:0!important;pointer-events:none!important;}';
                p.document.head.appendChild(stEl);
                btn.click();
                setTimeout(function(){
                  const mItem = p.document.querySelector('[data-testid="stMainMenuItem-theme-' + want + '"]');
                  if (mItem) mItem.click();
                  setTimeout(function(){
                    if (p.document.querySelector('[data-testid="stMainMenuPopover"]')) btn.click();
                    stEl.remove();
                  }, 30);
                }, 40);
              }, 60);
            }
          }, true);
        })();
        </script>"""
        try:
            st.html(_theme_sync_js, unsafe_allow_javascript=True)
        except TypeError:
            components.html(_theme_sync_js, height=0)
        st.divider()
        with st.expander("Gemini API Key (Optional Override)", expanded=not bool(resolve_api_key())):
            st.text_input("GEMINI_API_KEY", type="password", key="api_key_override", placeholder="AIza...")
            st.caption("Uses Streamlit Secrets / .env automatically when set.")

    # Clean Minimalist Top Navigation Row (Zero overlapping notch banners)
    h1, h2 = st.columns([1.65, 1.45])
    with h1:
        inj_pills = "".join(f'<span class="cb-pill pill-red">{html.escape(i)}</span>' for i in athlete["injuries"]) or '<span class="cb-pill pill-green">Injury-Free</span>'
        render_html(f"""
        <div>
          <span style="font-size:1.55rem; font-weight:900; letter-spacing:-0.45px; color:{T['ink']};">CoachBot AI</span>
          <span style="font-size:0.88rem; color:{T['muted']}; margin-left:0.55rem;">Ready, <strong>{html.escape(athlete['name'])}</strong> • {html.escape(athlete['goal'])}</span>
        </div>
        <div style="margin-top:0.35rem;">{inj_pills}<span class="cb-pill pill-blue">{html.escape(athlete['diet'])}</span></div>
        """)
    with h2:
        b1, b2, b3 = st.columns([1.15, 0.9, 1.05])
        if b1.button("+ Edit Profile", type="primary", width="stretch"):
            open_profile_dialog()
        b2.button("Studio" if st.session_state.nav_view != "Coaching Studio" else "• Studio", width="stretch", on_click=_switch_view, args=("Coaching Studio",))
        b3.button("Tuning & Logs" if st.session_state.nav_view == "Coaching Studio" else "• Tuning & Logs", width="stretch", on_click=_switch_view, args=("Tuning, Edge Cases & Logs",))

    # --------------------------------------------------------------------------
    # VIEW 1: COACHING STUDIO (3-PANEL ANIMATED HERO GRID + 3D TILES + WORKSPACE)
    # --------------------------------------------------------------------------
    if st.session_state.nav_view == "Coaching Studio":
        safety_s = max(48, 100 - len(athlete["injuries"]) * 22)
        power_s = 54 if athlete["injuries"] else (90 if "High" in athlete["intensity"] else 74)
        stamina_s = 82 if "Stamina" in athlete["goal"] else 76
        iq_s = 86
        fuel_s = 90 if not athlete["allergies"] else 84
        readiness = int(round((safety_s + power_s + stamina_s + iq_s + fuel_s) / 5))
        coach_msg = (
            f"Safety lock active for {', '.join(athlete['injuries'])}: all high-impact drills are filtered and Temp is calibrated to 0.25."
            if athlete["injuries"]
            else f"Zero active injuries detected! Pick any of the 3D sports workflows below to sharpen your {athlete['position']} game."
        )
        coach_avatar = load_coach_png_fallback_uri(260)
        avatar_tag = f'<img src="{coach_avatar}" alt="Coach avatar"/>' if coach_avatar else '<span style="font-weight:900;">CB</span>'

        render_html(f"""
        <div class="studio-grid">
          <div class="studio-panel">
            <div style="display:flex; justify-content:space-between; align-items:center;">
              <span class="eyebrow">Animated Tactical Pitch</span>
              <span style="font-size:0.76rem; font-weight:700; color:{T['muted']};">Live Role</span>
            </div>
            {render_animated_pitch_svg(athlete['sport'], athlete['position'], tuple(athlete['injuries']), is_dark)}
            <div class="soft-bar"><div class="soft-fill" style="width:{safety_s}%;"></div></div>
          </div>

          <div class="studio-panel">
            <div style="display:flex; justify-content:space-between; align-items:center;">
              <span class="eyebrow">Coach Studio</span>
              <span style="font-size:0.74rem; font-weight:700; color:{T['accent']};">{html.escape(athlete['tone'])}</span>
            </div>
            <div style="display:flex; align-items:center; gap:1rem; margin:0.5rem 0;">
              <div class="coach-avatar-ring">{avatar_tag}</div>
              <div class="coach-bubble">
                <div style="font-weight:800; color:{T['accent']}; margin-bottom:0.2rem;">Coach says:</div>
                "{html.escape(coach_msg)}"
              </div>
            </div>
            <div>
              <div style="display:flex; justify-content:space-between; font-size:0.76rem; font-weight:700;">
                <span>Profile Readiness Score</span><span style="color:{T['accent']};">{readiness}%</span>
              </div>
              <div class="soft-bar"><div class="soft-fill" style="width:{readiness}%;"></div></div>
            </div>
          </div>

          <div class="studio-panel">
            <div style="display:flex; justify-content:space-between; align-items:center;">
              <span class="eyebrow">Athlete Radar</span>
              <span style="font-size:0.76rem; font-weight:700; color:{T['muted']};">{readiness}% Match Ready</span>
            </div>
            {render_animated_radar_svg(safety_s, power_s, stamina_s, iq_s, fuel_s, is_dark)}
            <div class="soft-bar"><div class="soft-fill" style="width:{readiness}%;"></div></div>
          </div>
        </div>
        """)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Position Role", athlete["position"], athlete["sport"])
        k2.metric("Joint Safety Cap", f"{safety_s}%", f"{len(athlete['injuries'])} risks tracked")
        k3.metric("Recommended Temp", "0.25" if athlete["injuries"] else "0.65", "Auto-tuned")
        k4.metric("Evaluated Queries", str(len(st.session_state.run_logs)), "10 prompts ready")

        # Interactive Injury Swap & Load Optimizer Card (Inspired by IDAI102 ShopImpact Optimizer)
        risk_move = "Heavy Deep Lunges & Plyo Jumps" if ("Knee Strain" in athlete["injuries"] or not athlete["injuries"]) else f"Full Load on {', '.join(athlete['injuries'])}"
        safe_move = "Split Isometric Holds + Band Monster Walks (0 Patellar Shear)" if ("Knee Strain" in athlete["injuries"] or not athlete["injuries"]) else f"Controlled CARs + Non-Impact Alternates ({', '.join(athlete['injuries'])})"
        sw_col1, sw_col2 = st.columns([3.2, 1.15], gap="medium")
        with sw_col1:
            render_html(f"""
            <div class="opt-strip">
              <div class="opt-box">
                <div class="eyebrow" style="color:{T['accent']} !important;">UNMODIFIED RISK LOAD</div>
                <div style="font-weight:800; font-size:0.95rem; margin-top:0.2rem;">{html.escape(risk_move)}</div>
                <div style="font-size:0.78rem; opacity:0.8;">{html.escape(athlete['sport'])} • {html.escape(athlete['position'])}</div>
              </div>
              <div style="font-weight:900; font-size:1.15rem; text-align:center;">→</div>
              <div class="opt-box">
                <div class="eyebrow" style="color:{T['green']} !important;">SAFE BIOMECHANICAL SWAP</div>
                <div style="font-weight:800; font-size:0.95rem; margin-top:0.2rem;">{html.escape(safe_move)}</div>
                <div style="font-size:0.78rem; opacity:0.8;">Joint-Safe Conditioning • Temp 0.25</div>
              </div>
            </div>
            """)
        with sw_col2:
            render_html("<div style='height:0.65rem;'></div>")
            if athlete["injuries"]:
                if st.button("Arm P02 Rehab Plan", key="opt_swap_p02", width="stretch"):
                    st.session_state.selected_prompt_id = "P02"
                    st.toast("Armed P02 Multi-Injury Safe Recovery!")
                    st.rerun()
            else:
                if st.button("Simulate Knee Guard", key="opt_sim_knee", width="stretch"):
                    st.session_state.athlete["injuries"] = ["Knee Strain"]
                    st.session_state.selected_prompt_id = "P02"
                    st.toast("Enabled Knee Strain safety lock & armed P02!")
                    st.rerun()

        # TACTILE 3D QUICK LAUNCHER CHIPS (IDAI102 3D Vessels / Purchases Craft)
        render_section_header("Fast Workflow Launcher", "Choose a 3D Coaching Studio", "Hover to inspect 3D gear or tap any studio tile to arm its prompt immediately.")
        chip_cols = st.columns(len(QUICK_3D_PILLARS))
        for idx, qp in enumerate(QUICK_3D_PILLARS):
            with chip_cols[idx]:
                render_html(f"""
                <div class="chip-tile">
                  <div>{render_3d_icon_img(qp['img'], qp['label'], 68)}</div>
                  <div style="font-weight:800; font-size:0.84rem; margin-top:0.25rem;">{html.escape(qp['label'])}</div>
                  <div style="color:{T['accent']}; font-weight:700; font-size:0.74rem;">{html.escape(qp['sub'])}</div>
                </div>
                """)
                if st.button(f"Select {qp['id']}", key=f"tile_btn_{qp['id']}", width="stretch"):
                    st.session_state.selected_prompt_id = qp["id"]
                    st.rerun()

        # PROMPT CONFIGURATOR & LIVE WEATHER CALIBRATION
        render_section_header("AI Engine & Presets", "Configure Prompt, Presets & Climate", "Switch across all 10 coaching workflows or load an evaluator preset below.")
        p_col1, p_col2 = st.columns([1.5, 1.0], gap="large")
        with p_col1:
            prompt_map = {p["id"]: p for p in COACH_PROMPTS}
            sel_id = st.selectbox(
                "All 10 Specialized Coaching Prompts",
                options=[p["id"] for p in COACH_PROMPTS],
                index=[p["id"] for p in COACH_PROMPTS].index(st.session_state.selected_prompt_id),
                format_func=lambda pid: f"{pid} — {prompt_map[pid]['title']}",
            )
            st.session_state.selected_prompt_id = sel_id
            active_prompt = prompt_map[sel_id]
            st.caption(active_prompt["instruction"])
            custom_note = st.text_area(
                "Custom Question, Injury Detail, or Specific Focus (Optional)",
                key="custom_note_input", height=84,
                placeholder="e.g., Avoid deep lunges due to right knee; suggest school-ground alternatives...",
            )
            pr1, pr2 = st.columns([1.5, 0.8])
            preset_choice = pr1.selectbox("Quick Presets", ["Custom Profile"] + list(EVAL_PRESETS.keys()), label_visibility="collapsed")
            if pr2.button("Load Preset", width="stretch") and preset_choice != "Custom Profile":
                apply_eval_preset(preset_choice)
                st.rerun()

        with p_col2:
            with st.container(border=True):
                st.markdown("**Model & Climate Calibration**")
                m_choice = st.selectbox("Gemini Model", ACTIVE_MODELS, index=0)
                t_default = 0.25 if athlete["injuries"] else active_prompt["temp"]
                mc1, mc2, mc3 = st.columns(3)
                u_temp = mc1.slider("Temp", 0.10, 0.95, float(t_default), 0.05)
                u_top_p = mc2.slider("Top-P", 0.70, 1.00, float(active_prompt["top_p"]), 0.02)
                u_top_k = mc3.slider("Top-K", 10, 60, 40, 5)
                w_city = st.text_input("Training City for Live Weather (Optional)", placeholder="e.g. Mumbai, Toronto")
                if w_city.strip():
                    st.session_state.weather_ctx = fetch_weather_open_meteo(w_city)
                    if st.session_state.weather_ctx:
                        wc = st.session_state.weather_ctx
                        st.caption(f"Live Weather ({wc['city']}): {wc['temp_c']} C, {wc['humidity']}% humidity")
                else:
                    st.session_state.weather_ctx = None

        b_gen, b_prev = st.columns([1.45, 1.0], gap="medium")
        with b_gen:
            do_generate = st.button(f"Generate {active_prompt['id']} Plan with CoachBot AI", type="primary", width="stretch")
        with b_prev:
            do_preview = st.button("Preview Offline Sample Plan", key="btn_preview_sample", width="stretch")

        if do_preview:
            sys_m, usr_m = build_coachbot_prompt(athlete, active_prompt, custom_note or "Balanced match stamina and safe agility showcase.", st.session_state.weather_ctx)
            st.session_state.last_compiled_prompt = f"[SYSTEM]\n{sys_m}\n\n[USER]\n{usr_m}"
            st.session_state.last_result = SAMPLE_COACH_PREVIEW
            st.session_state.last_meta = {"model": "Offline Preview Benchmark", "temp": u_temp, "top_p": u_top_p, "top_k": u_top_k, "prompt_cfg": active_prompt}
            st.toast("Loaded structured Bento sample plan without adding telemetry logs.")
            st.rerun()

        if do_generate:
            key = resolve_api_key()
            if not key:
                st.error("Missing Gemini API key. Add GEMINI_API_KEY in `.streamlit/secrets.toml`, `.env`, or the sidebar expander.")
            else:
                sys_m, usr_m = build_coachbot_prompt(athlete, active_prompt, custom_note, st.session_state.weather_ctx)
                st.session_state.last_compiled_prompt = f"[SYSTEM]\n{sys_m}\n\n[USER]\n{usr_m}"
                with st.spinner("CoachBot AI is building your tailored plan..."):
                    res_data, meta = call_gemini_coach(sys_m, usr_m, m_choice, u_temp, u_top_p, u_top_k, key)
                meta.update({"temp": u_temp, "top_p": u_top_p, "top_k": u_top_k})
                st.session_state.run_logs.insert(
                    0,
                    {
                        "Time": datetime.now().strftime("%H:%M:%S"), "Prompt": active_prompt["id"],
                        "Sport": athlete["sport"], "Position": athlete["position"],
                        "Injuries": ", ".join(athlete["injuries"]) or "None", "Model": meta["model"],
                        "Temp": u_temp, "Top_P": u_top_p, "Latency_ms": meta["latency_ms"],
                        "Status": meta["status"], "Rating": "-",
                    },
                )
                if res_data is not None:
                    st.session_state.last_result = res_data
                    st.session_state.last_meta = {**meta, "prompt_cfg": active_prompt}
                else:
                    st.error(f"Gemini call failed ({meta['error']}). Logged cleanly under Session Diagnostics.")

        res = st.session_state.last_result
        meta = st.session_state.last_meta
        if res:
            p_used = meta.get("prompt_cfg", active_prompt)
            render_section_header("Generated Action Plan", f"{p_used['id']} — {p_used['title']}", str(res.get("summary", "")))

            out_mode = st.session_state.get("coach_out_mode", "Structured Bento Coaching Cards")
            om1, om2, om3 = st.columns(3, gap="small")
            if om1.button("• Structured Bento" if out_mode == "Structured Bento Coaching Cards" else "Structured Bento", key="om_bento", width="stretch"):
                st.session_state["coach_out_mode"] = "Structured Bento Coaching Cards"
                st.rerun()
            if om2.button("• Formatting Diff" if out_mode == "Before vs. After Formatting Diff" else "Before vs. After Diff", key="om_diff", width="stretch"):
                st.session_state["coach_out_mode"] = "Before vs. After Formatting Diff"
                st.rerun()
            if om3.button("• Prompt & JSON" if out_mode == "Prompt & JSON Inspector" else "Prompt & JSON", key="om_json", width="stretch"):
                st.session_state["coach_out_mode"] = "Prompt & JSON Inspector"
                st.rerun()

            avoids = res.get("avoid_movements") or []
            if avoids:
                items_html = "".join(f"<li>{html.escape(str(x))}</li>" for x in avoids)
                render_html(f'<div class="cb-avoid-surface"><div class="cb-avoid-hdr">Contraindications &amp; Items to Avoid</div><ul style="margin:0.2rem 0 0 1.1rem;">{items_html}</ul></div>')

            if out_mode == "Before vs. After Formatting Diff":
                d1, d2 = st.columns(2, gap="medium")
                with d1:
                    render_html("""
                    <div class="tl-node">
                      <div class="eyebrow">BEFORE · RAW PARAGRAPH PROSE</div>
                      <p style="font-size:0.88rem; line-height:1.52; margin-top:0.45rem;">To improve stamina and athletic agility safely, you should run progressive shuttles multiple days a week, maintain hydration, eat balanced carbohydrates and proteins, and stop if anything hurts during drills or warmups.</p>
                    </div>
                    """)
                with d2:
                    bullets = "".join(f"<li>{html.escape(str(d))}</li>" for d in res.get("main_drills", []))
                    render_html(f'<div class="tl-node"><div class="eyebrow">AFTER · STRUCTURED DRILL + WHY BENTO</div><ul class="tl-list" style="margin-top:0.45rem;">{bullets}</ul></div>')
            elif out_mode == "Prompt & JSON Inspector":
                st.code(st.session_state.last_compiled_prompt, language="markdown")
                st.json(res)
            else:
                # Visual Bento Cards for Main Drills (Action -> Why) + Warm-up & Cooldown
                drills = res.get("main_drills") or []
                if drills:
                    d_cols = st.columns(min(2, len(drills)), gap="medium")
                    for idx, raw_d in enumerate(drills):
                        txt = str(raw_d)
                        if "—" in txt:
                            act, why = txt.split("—", 1)
                        elif " - " in txt:
                            act, why = txt.split(" - ", 1)
                        else:
                            act, why = txt, f"Optimized for {athlete['sport']} ({athlete['position']}) demands."
                        with d_cols[idx % 2]:
                            render_html(f"""
                            <div class="tl-node" style="margin-bottom:0.65rem;">
                              <div class="tl-head"><span class="tl-badge">{idx+1:02d}</span>{html.escape(act.strip())}</div>
                              <div class="bento-why"><strong>Biomechanical Why:</strong> {html.escape(why.strip())}</div>
                            </div>
                            """)
                            st.checkbox(f"Mark drill {idx+1} completed", key=f"cb_done_{idx}_{p_used['id']}")

                w_items = "".join(f"<li>{html.escape(str(i))}</li>" for i in res.get("warmup", []))
                c_items = "".join(f"<li>{html.escape(str(i))}</li>" for i in res.get("cooldown_fuel", []))
                ph1, ph2 = st.columns(2, gap="medium")
                with ph1:
                    render_html(f'<div class="tl-node"><div class="tl-head"><span class="tl-badge">W</span>Phase 1 · Warm-Up Activation</div><ul class="tl-list">{w_items}</ul></div>')
                with ph2:
                    render_html(f'<div class="tl-node"><div class="tl-head"><span class="tl-badge">C</span>Phase 3 · Cooldown &amp; Fuel</div><ul class="tl-list">{c_items}</ul></div>')

                v_left, v_right = st.columns([1.15, 1.0], gap="medium")
                with v_left:
                    weekly = res.get("weekly_plan") or []
                    if weekly:
                        st.markdown("**7-Day Positional Split Matrix**")
                        hdrs = list(weekly[0].keys())
                        th = "".join(f"<th style='padding:0.48rem 0.55rem;'>{html.escape(str(h))}</th>" for h in hdrs)
                        trs = "".join(
                            "<tr style='border-top:1px solid " + T["border"] + ";'>" + "".join(f"<td style='padding:0.46rem 0.55rem;'>{html.escape(str(row.get(h,'')))}</td>" for h in hdrs) + "</tr>"
                            for row in weekly
                        )
                        render_html(f'<div class="tl-node" style="overflow-x:auto; padding:0.75rem;"><table style="width:100%; border-collapse:collapse; font-size:0.84rem;"><thead><tr style="text-align:left;">{th}</tr></thead><tbody>{trs}</tbody></table></div>')
                with v_right:
                    c_rows = res.get("chart_data") or []
                    if c_rows:
                        st.markdown("**Interactive Load & Macro Telemetry**")
                        render_coach_altair(c_rows, p_used["chart"], is_dark)

            st.info(res.get("safety_note", "Stop any drill if joint pain exceeds 3/10 and consult a physiotherapist."))

            ex1, ex2 = st.columns([1.1, 1.0])
            md_export = plan_to_markdown(athlete, p_used, res, meta)
            ex1.download_button("Download Athlete Coaching Plan (.md)", md_export, file_name=f"coachbot_{p_used['id'].lower()}.md", mime="text/markdown", width="stretch")
            with ex2:
                render_rating_fragment()

    # --------------------------------------------------------------------------
    # VIEW 2: TUNING, EDGE CASES & DIAGNOSTIC LOGS
    # --------------------------------------------------------------------------
    else:
        render_section_header("Validation & Telemetry", "Model Tuning Policy, Edge Cases & Session Logs", "Inspect hyperparameter presets, safety guardrails, and all 10 engineered prompt templates.")
        t1, t2 = st.columns(2, gap="medium")
        with t1:
            render_html("""
            <div class="studio-panel" style="display:block;">
              <div style="font-weight:800; margin-bottom:0.65rem;">Hyperparameter Policy</div>
              <ul class="tl-list">
                <li><strong>Low Temp (0.25-0.30):</strong> Active injuries, rehab, and full-body load plans to suppress unsafe exercises.</li>
                <li><strong>Higher Temp (0.65-0.80):</strong> Tactical variations, meal variety, and tournament mental imagery.</li>
                <li><strong>Top-P (0.85-0.95) &amp; Top-K (40):</strong> Balances strict biomechanics against creative drill selection.</li>
              </ul>
            </div>
            """)
        with t2:
            render_html("""
            <div class="studio-panel" style="display:block;">
              <div style="font-weight:800; margin-bottom:0.65rem;">Compound Edge-Case Verification</div>
              <ul class="tl-list">
                <li><strong>Multi-Injury Intersect:</strong> Selecting Ankle Sprain + Shoulder Impingement removes jumping AND overhead loading.</li>
                <li><strong>Multi-Allergy Filter:</strong> Excludes Dairy + Peanuts across every day of the 7-day meal schedule.</li>
                <li><strong>API Resilience:</strong> Automatic model fallback + try/except error logging.</li>
              </ul>
            </div>
            """)

        st.markdown("**All 10 Engineered Prompts Inventory**")
        st.dataframe(
            pd.DataFrame([{"ID": p["id"], "Category": p["tag"], "Feature": p["title"], "Temp": p["temp"], "Top-P": p["top_p"]} for p in COACH_PROMPTS]),
            width="stretch", hide_index=True,
        )

        st.markdown("**Live Session Execution & Error Logs**")
        if st.session_state.run_logs:
            df_logs = pd.DataFrame(st.session_state.run_logs)
            st.dataframe(df_logs, width="stretch", hide_index=True)
            st.download_button("Export Session Logs (.csv)", df_logs.to_csv(index=False), file_name="coachbot_session_logs.csv", mime="text/csv")
        else:
            st.caption("No queries executed yet in this clean session. Run any prompt in Coaching Studio to log live telemetry.")
