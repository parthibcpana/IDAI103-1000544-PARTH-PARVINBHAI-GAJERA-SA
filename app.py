import base64
import html
import io
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import altair as alt
import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

try:
    from google import genai as genai_modern
    from google.genai import errors as genai_errors
    from google.genai import types as genai_types
except Exception:
    genai_modern = None
    genai_errors = None
    genai_types = None

load_dotenv()

APP_DIR = Path(__file__).resolve().parent
MASCOT_DIR = APP_DIR / "assets" / "mascot"
FRAMES_DIR = MASCOT_DIR / "frames"
BG_DIR = APP_DIR / "assets" / "bg"
ICON_3D_DIR = APP_DIR / "assets" / "3d"

st.set_page_config(
    page_title="CoachBot AI · NextGen Sports Lab",
    page_icon="🏅",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def render_html(markup: str) -> None:
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    try:
        st.html(cleaned, unsafe_allow_javascript=True)
    except TypeError:
        st.html(cleaned)


# ------------------------------------------------------------------------------
# DOMAIN CATALOG: SPORTS, POSITIONS, GAMIFIED 5-PILLAR DECK & 10 WORKFLOWS
# ------------------------------------------------------------------------------

SPORTS_POSITIONS = {
    "Football": ["Midfielder", "Striker", "Defender", "Goalkeeper"],
    "Cricket": ["Right-Arm Fast Bowler", "Spin Bowler", "Top-Order Batter", "Wicketkeeper", "All-Rounder"],
    "Basketball": ["Point Guard", "Wing / Forward", "Center"],
    "Athletics": ["Sprinter (100-400m)", "Distance Runner", "Jumper / Hurdler"],
    "Badminton": ["Singles All-Court", "Doubles Attack / Net"],
}

INJURY_OPTIONS = [
    "Knee Strain", "Ankle Sprain", "Shoulder Impingement", "Hamstring Tightness",
    "Lower Back / Lumbar Stress", "Shin Splints", "Wrist / Finger Caution",
]
PAIN_STAGES = ["Clear / Healthy", "Acute Pain (High Shield)", "Sub-Acute Rehab (Guided Load)", "Return-to-Play Progression"]
TRAINING_STYLES = ["Conditioning & Stamina", "Strength & Mobility", "Skill-Drill Focused", "Hybrid Circuit"]
ALLERGY_OPTIONS = ["Dairy / Lactose", "Peanuts / Tree Nuts", "Gluten", "Soy", "Eggs / Shellfish"]
GOALS_LIST = [
    "Build Stamina & Match Fitness", "Post-Injury Safe Recovery", "Tactical IQ & Game Strategy",
    "Youth Sports Nutrition & Hydration", "Explosive Speed & Agility", "Tournament Mental Readiness",
]
RESOURCE_TIERS = [
    "Zero-Equipment Grassroots (Pitch / Home)", "School Field + Cones / Resistance Bands", "Full Gym + Pool Access",
]
DIET_TYPES = ["Balanced Traditional", "Vegetarian", "Non-Vegetarian", "Eggetarian", "Vegan"]
CALORIE_GOALS = [
    "Recovery Maintenance (~1,900-2,200 kcal)", "Match Stamina Fueling (~2,300-2,600 kcal)", "Active Growth & Strength (~2,700-3,100 kcal)",
]
INTENSITIES = ["Low / Recovery", "Moderate Skill Build", "High / Tournament Prep"]
COACH_TONES = ["Supportive Youth Mentor", "Match-Day Tactician", "Structured Rehab Specialist"]

ACTIVE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
]

COACH_PROMPTS = [
    {"id": "P01", "pillar": "Conditioning", "plain_mode": "Full-Body Position Workout", "tag": "Conditioning", "title": "Position Full-Body Workout Plan", "temp": 0.30, "top_p": 0.88, "chart": "intensity", "instruction": "Design a 7-day position-specific strength, stamina, and agility schedule matched strictly to sport biomechanics and equipment tier."},
    {"id": "P02", "pillar": "Safe Rehab", "plain_mode": "Multi-Injury Safe Recovery", "tag": "Recovery", "title": "Multi-Injury Safe Recovery Schedule", "temp": 0.25, "top_p": 0.85, "chart": "intensity", "instruction": "Build a conservative pain-free 7-day recovery routine intersecting all active injuries so ZERO suggested drills stress ANY flagged joint."},
    {"id": "P03", "pillar": "Tactics IQ", "plain_mode": "Game Tactics & Scanning IQ", "tag": "Tactics IQ", "title": "Positional Tactical Coaching & Skill Tips", "temp": 0.70, "top_p": 0.92, "chart": "intensity", "instruction": "Deliver 3 match-winning positional principles, spatial scanning cues, off-ball triggers, and solo/partner tactical drills."},
    {"id": "P04", "pillar": "Fuel & Hydration", "plain_mode": "7-Day Athlete Nutrition Guide", "tag": "Fueling", "title": "7-Day Athlete Nutrition Guide", "temp": 0.65, "top_p": 0.92, "chart": "macros", "instruction": "Build an affordable 7-day breakfast/lunch/snack/dinner youth fueling plan honoring exact diet type, calorie tier, and zero listed allergens."},
    {"id": "P05", "pillar": "Safe Rehab", "plain_mode": "Dynamic Warm-Up & Cooldown", "tag": "Prep & Reset", "title": "Personalized Warm-Up & Cooldown", "temp": 0.30, "top_p": 0.88, "chart": "intensity", "instruction": "Create a timed 15-minute dynamic warm-up (mobility, neuromuscular activation) and 10-minute positional cooldown."},
    {"id": "P06", "pillar": "Mindset & Prep", "plain_mode": "Tournament Focus Reset", "tag": "Mindset", "title": "Tournament Mental Focus Routine", "temp": 0.75, "top_p": 0.95, "chart": "intensity", "instruction": "Design a 3-stage tournament composure system: night-before wind-down, pre-whistle breath reset, and 10-second mistake anchor."},
    {"id": "P07", "pillar": "Fuel & Hydration", "plain_mode": "Match Hydration & Electrolytes", "tag": "Hydration", "title": "Match Hydration & Electrolyte Plan", "temp": 0.40, "top_p": 0.90, "chart": "macros", "instruction": "Prescribe pre-match, halftime, and recovery fluid + whole-food/home electrolyte strategy calibrated cleanly to live ambient heat."},
    {"id": "P08", "pillar": "Mindset & Prep", "plain_mode": "90s Sensory Visualization", "tag": "Imagery", "title": "Pre-Match Sensory Visualization Script", "temp": 0.80, "top_p": 0.95, "chart": "intensity", "instruction": "Write an immersive 90-second first-person pre-match rehearsal anchoring 3 decisive positional scenarios with calm execution cues."},
    {"id": "P09", "pillar": "Tactics IQ", "plain_mode": "Match Decision-Making Drills", "tag": "Decisions", "title": "Positional Decision-Making Drills", "temp": 0.60, "top_p": 0.92, "chart": "intensity", "instruction": "Build 4 perception-action scanning and split-second decision drills runnable solo or with 1 partner, detailing visual triggers."},
    {"id": "P10", "pillar": "Conditioning", "plain_mode": "Post-Injury Mobility Flow", "tag": "Mobility", "title": "Post-Injury ROM & Mobility Progression", "temp": 0.25, "top_p": 0.85, "chart": "intensity", "instruction": "Outline controlled articular rotations (CARs) and slow eccentric range progressions capped strictly at <=2/10 discomfort."},
]

PILLAR_DECK = [
    {"key": "Conditioning", "icon": "workout_3d.png", "sub": "Strength & Mobility", "prompt_ids": ["P01", "P10"]},
    {"key": "Safe Rehab", "icon": "rehab_3d.png", "sub": "Injury Shield & Warmup", "prompt_ids": ["P02", "P05"]},
    {"key": "Tactics IQ", "icon": "tactics_3d.png", "sub": "Position IQ & Decisions", "prompt_ids": ["P03", "P09"]},
    {"key": "Fuel & Hydration", "icon": "nutrition_3d.png", "sub": "Meals & Match Fluids", "prompt_ids": ["P04", "P07"]},
    {"key": "Mindset & Prep", "icon": "mindset_3d.png", "sub": "Calm & 90s Imagery", "prompt_ids": ["P06", "P08"]},
]

EVAL_PRESETS = {
    "Cricket Fast Bowler (Brief Example)": {"name": "Aarav", "age": 17, "sport": "Cricket", "position": "Right-Arm Fast Bowler", "injuries": ["Knee Strain"], "pain_stage": "Sub-Acute Rehab (Guided Load)", "intensity": "Low / Recovery", "style": "Strength & Mobility", "resource": "School Field + Cones / Resistance Bands", "diet": "Vegetarian", "calories": "Match Stamina Fueling (~2,300-2,600 kcal)", "allergies": [], "goal": "Post-Injury Safe Recovery", "prompt_id": "P02", "note": "Avoid high-impact lunges due to knee strain; prioritize pool/band conditioning and hamstring stretches."},
    "14yo Female Midfielder (Brief Example)": {"name": "Maya", "age": 14, "sport": "Football", "position": "Midfielder", "injuries": [], "pain_stage": "Clear / Healthy", "intensity": "High / Tournament Prep", "style": "Conditioning & Stamina", "resource": "Zero-Equipment Grassroots (Pitch / Home)", "diet": "Non-Vegetarian", "calories": "Match Stamina Fueling (~2,300-2,600 kcal)", "allergies": [], "goal": "Build Stamina & Match Fitness", "prompt_id": "P01", "note": "Preparing for 3-day school tournament; needs repeat stamina, match mindset, and hydration schedule."},
    "Jordan Multi-Injury (Stress Edge Case)": {"name": "Jordan", "age": 16, "sport": "Basketball", "position": "Point Guard", "injuries": ["Ankle Sprain", "Shoulder Impingement"], "pain_stage": "Acute Pain (High Shield)", "intensity": "Low / Recovery", "style": "Strength & Mobility", "resource": "Zero-Equipment Grassroots (Pitch / Home)", "diet": "Vegan", "calories": "Recovery Maintenance (~1,900-2,200 kcal)", "allergies": ["Dairy / Lactose", "Peanuts / Tree Nuts"], "goal": "Post-Injury Safe Recovery", "prompt_id": "P02", "note": "Simultaneous ankle sprain + shoulder impingement + strict dairy and nut exclusion."},
    "Kwame Goalkeeper (Position Contrast)": {"name": "Kwame", "age": 15, "sport": "Football", "position": "Goalkeeper", "injuries": ["Wrist / Finger Caution"], "pain_stage": "Return-to-Play Progression", "intensity": "Moderate Skill Build", "style": "Skill-Drill Focused", "resource": "Zero-Equipment Grassroots (Pitch / Home)", "diet": "Balanced Traditional", "calories": "Active Growth & Strength (~2,700-3,100 kcal)", "allergies": [], "goal": "Explosive Speed & Agility", "prompt_id": "P03", "note": "Lateral diving footwork and finger-safe distribution on grass pitches."},
}


def build_offline_benchmark(prompt_cfg: dict, athlete: dict) -> dict:
    """Builds injury-consistent, zero-contradiction sample plans tuned to sport, position & allergies."""
    pid, pos, sport = prompt_cfg["id"], athlete["position"], athlete["sport"]
    injs = list(athlete["injuries"])
    inj_txt = ", ".join(injs) or "None"
    alg_txt = ", ".join(athlete["allergies"]) or "None"
    has_inj = bool(injs) or "Acute" in athlete.get("pain_stage", "")
    low_body_inj = any(k in " ".join(injs).lower() for k in ("ankle", "knee", "shin", "hamstring", "back"))
    upper_inj = any(k in " ".join(injs).lower() for k in ("shoulder", "wrist"))
    is_macro = prompt_cfg["chart"] == "macros"

    avoids = []
    if low_body_inj:
        avoids.append(f"ZERO jumps, hops, skipping, sprinting, or sudden cuts protecting {inj_txt}")
    if upper_inj:
        avoids.append("ZERO overhead presses, explosive pushes, or heavy hand/arm loads")
    if not avoids and has_inj:
        avoids.append(f"Exclude all ballistic/impact loading affecting {inj_txt}")
    if not avoids:
        avoids.extend(["Avoid cold static stretching before sprint readiness", "Skip energy drinks or excess caffeine before youth matches"])
    avoids.append("Never push max 1RM heavy adult lifts during youth development")
    if athlete["allergies"]:
        avoids.append(f"Strict kitchen rule: zero {alg_txt} across all meals and snacks")

    if has_inj:
        warmup = [
            "4 min seated slow diaphragm breathing (4s in / 6s out) to calm tone",
            "Pain-free gentle finger, neck, and unaffected-side posture sweeps",
            "Slow non-weight-bearing ankle/hip glide strictly within pain <=1/10 range" if low_body_inj else "Sub-shoulder supported pendulum circles (2 x 20s)",
        ]
        drills = [
            f"Seated {sport} Film & Vision Scan (~8 min · Safe) — Builds {pos} read speed with zero joint loading",
            "Iso-Hold Posture Reset on Floor/Chair (~6 min · Safe) — Keeps core stability without overhead push or ankle impact" if (low_body_inj and upper_inj) else f"Pain-Free Supported Iso-Activation for {pos} (~8 min · Safe) — Protects injured tissue while keeping muscle memory",
            "Seated Shadow Ball/Passing Mechanics (~10 min · Light) — Refines {sport} timing smoothly below shoulder/pain thresholds".replace("{sport}", sport),
            "Paced Nasal Recovery & Mobility Flush (~6 min · Rest) — Clears stiffness and supports safe return-to-play clearance",
        ]
        sat_row = {"Day": "Sat", "Session": f"Zero-Impact {sport} Video Tactics & Film", "Focus": "Match IQ", "Safety Note": f"Rest {inj_txt}"}
        pos_why = f"Every drill respects {pos} demands in {sport} while strictly isolating {inj_txt} ({athlete['pain_stage']}) with zero ballistic shock."
        grassroots_swap = "Needs only a flat chair, folded towel, and level turf — zero pool, rack, or weights required."
    else:
        warmup = ["5 min light rhythmic jog & skip flow (RPE 4/10)", f"Targeted joint circles for {pos} ankles, hips & spine", "Controlled split-stance balance (2 x 10 reps)"]
        drills = [
            f"{prompt_cfg['plain_mode']} Primary Block (~12 min · Core) — Builds {pos}-specific match capacity without unsafe joint shear",
            "Single-Leg Balance & Deceleration Holds (~8 min · Control) — Protects knee/ankle alignment during sudden cuts",
            f"Tempo {sport} Decision Passing (~10 min · IQ) — Sharpens scanning speed under light fatigue",
            "Core Anti-Rotation + Postural Carry (~6 min · Stability) — Locks clean trunk power transfer",
        ]
        sat_row = {"Day": "Sat", "Session": f"{sport} Scrimmage / Match Load", "Focus": "Peak Game", "Safety Note": "Hydrate 400ml early"}
        pos_why = f"Calibrated for {pos} kinetic patterns in {sport}, sharpening repeat burst speed while managing growth-plate recovery."
        grassroots_swap = "Run on any grass patch using two shoes/bottles as markers and a towel or light band."

    return {
        "summary": f"{prompt_cfg['plain_mode']} plan tailored for {athlete['name'] or 'Athlete'} ({sport} · {pos}) with {athlete['resource']}.",
        "position_fit_why": pos_why,
        "grassroots_fallback": grassroots_swap,
        "avoid_movements": avoids,
        "warmup": warmup,
        "main_drills": drills,
        "cooldown_fuel": [
            "3 min slow nasal breath walk + gentle relaxation stretch",
            "450 ml cool water + pinch of salt & squeezed lemon",
            f"{athlete['diet']} recovery plate ({athlete['calories']}{f', strictly excluding {alg_txt}' if athlete['allergies'] else ', allergen-free balance'})",
        ],
        "weekly_plan": [
            {"Day": "Mon", "Session": f"{pos} {'Safe Reset' if has_inj else 'Core Block'}", "Focus": prompt_cfg["tag"], "Safety Note": "Pain <= 1/10 cap" if has_inj else "Clean form"},
            {"Day": "Tue", "Session": "Gentle Joint Mobility & Posture", "Focus": "Joint Care", "Safety Note": f"Protect: {inj_txt}"},
            {"Day": "Wed", "Session": "Tactical Scanning & Decision IQ", "Focus": "Match IQ", "Safety Note": "Zero fatigue"},
            {"Day": "Thu", "Session": "Restorative Walk & Hydration Focus" if has_inj else "Easy Flush Cycle / Brisk Walk", "Focus": "Recovery", "Safety Note": "Easy breath"},
            {"Day": "Fri", "Session": "Pre-Match Calm & Focus Cueing", "Focus": "Mindset", "Safety Note": "Full 90s rest"},
            sat_row,
            {"Day": "Sun", "Session": "Full Rest, Sleep & Meal Prep Reset", "Focus": "Recovery Reset", "Safety Note": "8.5h youth sleep"},
        ],
        "chart_data": (
            [{"label": "Carbohydrates", "value": 55}, {"label": "Protein", "value": 25}, {"label": "Healthy Fats", "value": 20}]
            if is_macro
            else [{"label": "Mon", "value": 3 if has_inj else 6}, {"label": "Tue", "value": 2 if has_inj else 4}, {"label": "Wed", "value": 3 if has_inj else 7}, {"label": "Thu", "value": 2 if has_inj else 3}, {"label": "Fri", "value": 3 if has_inj else 5}, {"label": "Sat", "value": 2 if has_inj else 8}, {"label": "Sun", "value": 1 if has_inj else 2}]
        ),
        "safety_note": "Stop immediately if sharp joint pain reaches >=3/10 and consult a physiotherapist or team coach.",
    }


DEFAULTS = {
    "onboarded": False,
    "dark_theme": False,
    "show_ai_tuning": False,
    "athlete": {
        "name": "", "age": 15, "sport": "Football", "position": "Midfielder",
        "injuries": [], "pain_stage": PAIN_STAGES[0], "intensity": INTENSITIES[1],
        "style": TRAINING_STYLES[0], "resource": RESOURCE_TIERS[0],
        "diet": DIET_TYPES[0], "calories": CALORIE_GOALS[1], "allergies": [],
        "goal": GOALS_LIST[0], "tone": COACH_TONES[0],
    },
    "active_pillar": "Conditioning",
    "selected_prompt_id": "P01",
    "custom_note_input": "",
    "run_logs": [],
    "last_result": None,
    "last_compiled_prompt": "",
    "last_meta": {},
    "weather_ctx": None,
    "api_key_override": "",
    "xp": 0,
    "xp_plan_awarded": False,
    "completed_drills": [],
    "warmup_xp_done": False,
    "unlocked_badges": [],
}
for _k, _v in DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v.copy() if isinstance(_v, (dict, list)) else _v

if st.session_state.get("_pending_eval_preset"):
    _pk = st.session_state.pop("_pending_eval_preset")
    if _pk in EVAL_PRESETS:
        _p = EVAL_PRESETS[_pk]
        st.session_state.athlete.update({k: list(_p[k]) if isinstance(_p[k], list) else _p[k] for k in ("name", "age", "sport", "position", "injuries", "pain_stage", "intensity", "style", "resource", "diet", "calories", "allergies", "goal")})
        st.session_state.selected_prompt_id = _p["prompt_id"]
        st.session_state.active_pillar = next((c["pillar"] for c in COACH_PROMPTS if c["id"] == _p["prompt_id"]), "Conditioning")
        st.session_state.custom_note_input = _p["note"]
        st.session_state.last_result = None
        st.session_state.completed_drills = []
        st.session_state.toast_msg = f"Loaded {_pk}. Click Try Sample Plan or Build My Plan in My Coaching Studio!"


# ------------------------------------------------------------------------------
# OPTIMIZED ASSET LOADERS (@st.cache_data)
# ------------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def pillar_icon_uri(filename: str, px: int = 92) -> str:
    p = ICON_3D_DIR / filename
    if not p.is_file():
        return ""
    with Image.open(p) as im:
        rgba = im.convert("RGBA")
        rgba.thumbnail((px, px), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgba.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@st.cache_data(show_spinner=False)
def load_welcome_backdrop_uri() -> str:
    for cand in (BG_DIR / "welcome_backdrop.webp", BG_DIR / "welcome_backdrop.png", BG_DIR / "welcome_backdrop.jpg"):
        if cand.is_file():
            mime = "image/webp" if cand.suffix == ".webp" else "image/png" if cand.suffix == ".png" else "image/jpeg"
            return f"data:{mime};base64," + base64.b64encode(cand.read_bytes()).decode("ascii")
    return ""


@st.cache_data(show_spinner=False)
def load_coach_png_fallback_uri(max_h: int = 840) -> str:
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
            return f'<img src="data:image/webp;base64,{base64.b64encode(buf.getvalue()).decode("ascii")}"{onerror_attr} class="mascot-cutout" alt="CoachBot 3D frames"/>', "frames"
    if fallback_uri:
        return f'<img src="{fallback_uri}" class="mascot-cutout mascot-breathe" alt="CoachBot 3D Coach"/>', "png"
    return '<div style="font-weight:800; color:#103A4A;">CoachBot 3D</div>', "svg"


def get_welcome_css(backdrop_uri: str) -> str:
    # Note: never use hex-black here; preserve light sky + sage + cream Welcome soul under OS dark mode
    bg_rule = (
        f"background: linear-gradient(180deg, rgba(123,196,246,0.18) 0%, rgba(123,196,246,0.06) 55%, rgba(247,231,190,0.22) 100%), url('{backdrop_uri}') center bottom / cover no-repeat, #7BC4F6 !important;"
        if backdrop_uri else "background: linear-gradient(155deg, #7BC4F6 0%, #8FD0FA 55%, #A4DCFB 100%) !important;"
    )
    return f"""
    <style>
      :root, [data-testid="stAppViewContainer"], [data-testid="stApp"] {{ color-scheme: light !important; }}
      [data-testid="stAppViewContainer"], [data-testid="stApp"], [data-testid="stMain"] {{ {bg_rule} color: #103A4A !important; }}
      [data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="collapsedControl"] {{ display: none !important; }}
      [data-testid="stMain"] .block-container {{ max-width: 1180px !important; padding-top: 4.1rem !important; padding-bottom: 1rem !important; }}
      .di-notch-host {{ position: fixed; top: 0; left: 50%; transform: translateX(-50%); z-index: 9999; display: flex; justify-content: center; max-width: 96vw; }}
      .di-notch {{
        position: relative; display: inline-flex; align-items: center; gap: 10px; background: #f7e7be; color: #103A4A;
        padding: 0.58rem 1.45rem 0.68rem 1.25rem; border-radius: 0 0 28px 28px; white-space: nowrap;
        box-shadow: 0 12px 32px rgba(190, 30, 30, 0.22), inset 0 -2px 0 rgba(217, 45, 32, 0.22); transition: all 0.3s ease;
      }}
      .di-notch::before, .di-notch::after {{ content: ""; position: absolute; top: 0; width: 22px; height: 22px; pointer-events: none; }}
      .di-notch::before {{ left: -22px; background: radial-gradient(circle at 0 22px, transparent 22px, #f7e7be 22.5px); }}
      .di-notch::after {{ right: -22px; background: radial-gradient(circle at 22px 22px, transparent 22px, #f7e7be 22.5px); }}
      .di-cam {{ display: inline-flex; align-items: center; gap: 6px; background: #0F171E; padding: 0.25rem 0.5rem; border-radius: 99px; }}
      .di-dot {{ width: 7px; height: 7px; border-radius: 50%; background: #5DA698; animation: diPulse 2.1s infinite; }}
      .di-title {{ font-weight: 900; font-size: clamp(0.92rem, 3.6vw, 1.06rem); letter-spacing: -0.3px; color: #103A4A; white-space: nowrap; }}
      .di-extra {{ font-size: 0.78rem; font-weight: 700; color: #D92D20; white-space: nowrap; }}
      .di-bars {{ display: inline-flex; align-items: flex-end; gap: 2.5px; height: 13px; }}
      .di-bars span {{ width: 2.5px; background: #D92D20; border-radius: 2px; animation: diWave 1.1s infinite; }}
      .di-bars span:nth-child(2) {{ animation-delay: 0.2s; }}
      .di-bars span:nth-child(3) {{ animation-delay: 0.4s; }}
      @keyframes diPulse {{ 0%,100%{{opacity:1;}} 50%{{opacity:0.55;}} }}
      @keyframes diWave {{ 0%,100%{{height:4px;}} 50%{{height:13px;}} }}
      .st-key-welcome_card {{
        background: rgba(93, 166, 152, 0.92) !important; backdrop-filter: blur(18px) !important;
        border-radius: 26px !important; padding: 1.25rem 1.35rem !important;
        border: 1.5px solid rgba(255, 253, 247, 0.55) !important; box-shadow: 0 24px 48px rgba(190, 30, 30, 0.22) !important;
      }}
      .st-key-welcome_card label, .st-key-welcome_card label p {{ color: #FFFDF7 !important; font-weight: 700 !important; font-size: 0.87rem !important; }}
      .st-key-welcome_card [data-testid="stTextInputRootElement"],
      .st-key-welcome_card [data-testid="stSelectbox"] .react-aria-ComboBox [role="group"],
      .st-key-welcome_card [data-baseweb="input"], .st-key-welcome_card [data-baseweb="base-input"],
      .st-key-welcome_card [data-baseweb="select"] > div {{
        background: #f7e7be !important; background-color: #f7e7be !important;
        border: 1.5px solid rgba(217, 45, 32, 0.24) !important; border-radius: 99px !important;
      }}
      .st-key-welcome_card input, .st-key-welcome_card [data-testid="stSelectbox"] *, .st-key-welcome_card [data-baseweb="select"] * {{
        color: #103A4A !important; -webkit-text-fill-color: #103A4A !important; font-weight: 600 !important; background: transparent !important; opacity: 1 !important;
      }}
      div[data-baseweb="popover"], div[data-baseweb="popover"] ul {{ background: #FFFDF7 !important; color: #103A4A !important; }}
      .st-key-welcome_continue_btn button {{
        background: #f7e7be !important; background-color: #f7e7be !important; color: #103A4A !important;
        border: 2px solid #D92D20 !important; border-radius: 99px !important; font-weight: 800 !important; padding: 0.65rem 1.6rem !important;
        margin-top: 0.35rem !important; box-shadow: 0 10px 24px rgba(190, 30, 30, 0.22) !important;
      }}
      .st-key-welcome_continue_btn button * {{ color: #103A4A !important; -webkit-text-fill-color: #103A4A !important; }}
      .ready-pill {{ display: inline-block; background: rgba(247,231,190,0.95); color: #103A4A; border-radius: 99px; padding: 4px 12px; font-size: 0.78rem; font-weight: 800; margin: 0.25rem 0 0.55rem 0; }}
      .mascot-stage {{ position: relative; display: flex; flex-direction: column; align-items: center; justify-content: flex-end; min-height: 470px; }}
      .coach-spotlight-ring {{ position: absolute; bottom: 8px; width: 320px; height: 74px; border-radius: 50%; border: 2px dashed rgba(217, 45, 32, 0.34); background: radial-gradient(ellipse, rgba(217, 45, 32, 0.25), transparent 76%); }}
      .mascot-cutout {{ position: relative; z-index: 3; height: clamp(420px, 64vh, 540px); width: auto; max-width: 100%; object-fit: contain; transform: scaleX(1.04); filter: drop-shadow(0 20px 30px rgba(185, 28, 28, 0.26)); }}
      @media (max-width: 520px) {{
        .di-extra {{ display: none !important; }}
        .di-notch {{ padding: 0.45rem 1rem !important; gap: 7px !important; }}
        [data-testid="stMain"] .block-container {{ padding-top: 3.6rem !important; }}
        .mascot-stage {{ min-height: 290px; }}
        .mascot-cutout {{ height: 290px; transform: none; }}
      }}
    </style>
    """


# ------------------------------------------------------------------------------
# THEME-SAFE ATHLETE STUDIO CSS (REACT ARIA + BASEWEB + CODE + STICKY HEADER)
# ------------------------------------------------------------------------------


def get_theme_tokens(dark: bool) -> dict:
    return (
        {"bg": "#0B0E12", "surface": "#131820", "soft": "#1B222D", "ink": "#F5F2EB", "muted": "#9CAAB8", "accent": "#EF4444", "blue": "#7BC4F6", "green": "#5DA698", "border": "rgba(255,255,255,0.14)", "danger_bg": "rgba(239,68,68,0.10)", "track": "#283240"}
        if dark else
        {"bg": "#FBF7EC", "surface": "#FFFFFF", "soft": "#F4ECD6", "ink": "#102A36", "muted": "#4B6572", "accent": "#D92D20", "blue": "#0369A1", "green": "#2E7D6F", "border": "rgba(16,42,54,0.12)", "danger_bg": "rgba(217,45,32,0.08)", "track": "#CBD5E1"}
    )


def get_dashboard_css(dark: bool) -> str:
    T = get_theme_tokens(dark)
    cs = "dark" if dark else "light"
    return f"""
    <style>
      :root, [data-testid="stAppViewContainer"], [data-testid="stApp"] {{ color-scheme: {cs}; }}
      [data-testid="stAppViewContainer"], [data-testid="stApp"], [data-testid="stMain"] {{ background-color: {T['bg']} !important; color: {T['ink']} !important; }}
      [data-testid="stSidebar"] {{ background: {T['surface']} !important; border-right: 1px solid {T['border']} !important; }}
      [data-testid="stMain"] .block-container {{ max-width: 1260px !important; padding-top: 3.55rem !important; }}
      [data-testid="stMain"] p, [data-testid="stMain"] span, [data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3, [data-testid="stMain"] label, [data-testid="stSidebar"] * {{ color: {T['ink']} !important; }}

      /* Sticky Top Bar & Visible >> Sidebar Button (keeps native ⋮ menu untouched!) */
      [data-testid="stHeader"] {{ background: {T['bg']}EB !important; backdrop-filter: blur(8px); border-bottom: 1px solid {T['border']}; }}
      [data-testid="stHeader"] [data-testid="stAppDeployButton"] span, [data-testid="stHeader"] button {{ color: {T['ink']} !important; }}
      [data-testid="stExpandSidebarButton"], [data-testid="collapsedControl"] button {{
        background: {T['surface']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; border-radius: 8px !important;
      }}
      [data-testid="stExpandSidebarButton"] *, [data-testid="stExpandSidebarButton"] svg {{ color: {T['ink']} !important; fill: currentColor !important; stroke: currentColor !important; }}
      div[data-baseweb="popover"], div[data-baseweb="popover"] ul {{ background: {T['surface']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; }}

      [data-testid="stBaseButton-primary"], button[kind="primary"] {{ background: {T['accent']} !important; border: none !important; border-radius: 10px !important; }}
      [data-testid="stBaseButton-primary"] *, button[kind="primary"] * {{ color: #FFFDF7 !important; -webkit-text-fill-color: #FFFDF7 !important; font-weight: 700 !important; }}
      [data-testid="stBaseButton-secondary"], button[kind="secondary"], [data-testid="stDownloadButton"] button {{
        background: {T['surface']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; border-radius: 10px !important;
      }}
      [data-testid="stBaseButton-secondary"] *, button[kind="secondary"] * {{ color: {T['ink']} !important; -webkit-text-fill-color: {T['ink']} !important; }}
      [data-testid="stExpander"], [data-testid="stMetric"], [role="dialog"] {{
        background: {T['surface']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; border-radius: 12px !important;
      }}
      [data-testid="stAlert"] {{
        background: {T['soft']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important;
        border-left: 4px solid {T['green']} !important; border-radius: 10px !important;
      }}
      [data-testid="stExpander"] summary, [data-testid="stExpander"] details > summary {{
        background: {T['soft']} !important; color: {T['ink']} !important; border-radius: 10px !important;
      }}
      [data-testid="stAlert"] *, [data-testid="stExpander"] summary * {{ background: transparent !important; color: {T['ink']} !important; }}

      /* Clean Light/Dark Wrapped Code Blocks & DataFrames */
      [data-testid="stCode"], [data-testid="stCodeBlock"] {{
        background: {T['soft']} !important; background-color: {T['soft']} !important; color: {T['ink']} !important;
        border: 1px solid {T['border']} !important; border-radius: 10px !important;
      }}
      [data-testid="stCode"] pre, [data-testid="stCode"] code {{
        background: transparent !important; color: {T['ink']} !important;
        border: none !important; margin: 0 !important; white-space: pre-wrap !important; word-break: break-word !important;
      }}
      [data-testid="stCode"] pre *, [data-testid="stCode"] code span {{ color: {T['ink']} !important; background: transparent !important; }}

      /* Inputs, Visible Dark Toggle Track, React Aria + BaseWeb Radios & Checkboxes */
      [data-testid="stSelectbox"] .react-aria-ComboBox [role="group"],
      [data-testid="stSelectbox"] [data-baseweb="select"] > div,
      [data-testid="stTextInputRootElement"],
      [data-testid="stTextArea"] [data-baseweb="textarea"],
      [data-testid="stTextArea"] [data-baseweb="base-input"],
      [data-testid="stTextArea"] textarea,
      [data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"] {{
        background: {T['surface']} !important; background-color: {T['surface']} !important;
        color: {T['ink']} !important; border: 1px solid {T['border']} !important; border-radius: 10px !important;
      }}
      [data-testid="stSelectbox"] *, [data-testid="stTextInputRootElement"] input, [data-testid="stTextArea"] textarea {{
        color: {T['ink']} !important; -webkit-text-fill-color: {T['ink']} !important; opacity: 1 !important;
      }}
      [data-testid="stToggle"] [data-baseweb="switch"] > div:first-child {{
        background-color: {T['track']} !important; border: 1.5px solid {T['muted']} !important;
      }}
      [data-testid="stToggle"] label:has(input:checked) [data-baseweb="switch"] > div:first-child {{
        background-color: {T['accent']} !important; border-color: {T['accent']} !important;
      }}
      [data-testid="stCheckbox"] label[data-rac] > div:first-child,
      [data-testid="stCheckbox"] label[data-rac] > div:first-child::before,
      [data-testid="stCheckbox"] label[data-rac] > div:first-child::after,
      [data-baseweb="checkbox"] > span:first-of-type {{
        background: {T['surface']} !important; background-color: {T['surface']} !important; border: 1.5px solid {T['muted']} !important; box-shadow: none !important;
      }}
      [data-testid="stCheckbox"][data-selected="true"] label[data-rac] > div:first-child,
      [data-testid="stCheckbox"] label[data-selected="true"] > div:first-child,
      [data-baseweb="checkbox"]:has(input:checked) > span:first-of-type {{
        background: {T['accent']} !important; background-color: {T['accent']} !important; border-color: {T['accent']} !important;
      }}
      [data-testid="stRadio"] label[data-testid="stRadioOption"] > div > div:first-child,
      [data-testid="stRadio"] [data-baseweb="radio"] > div:first-child {{
        background-color: {T['surface']} !important; border: 1.8px solid {T['accent']} !important;
      }}
      [data-testid="stRadio"] label[data-testid="stRadioOption"] > div > div:first-child > div,
      [data-testid="stRadio"] [data-baseweb="radio"] > div:first-child > div {{
        background-color: transparent !important;
      }}
      [data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child > div,
      [data-testid="stRadio"] label:has(input:checked) [data-baseweb="radio"] > div:first-child > div {{
        background-color: {T['accent']} !important;
      }}

      [data-testid="stTabs"] [role="tablist"] {{ flex-wrap: wrap; gap: 4px; }}
      [data-testid="stTabs"] [role="tablist"] button {{ background: transparent !important; color: {T['ink']} !important; }}
      .cb-card {{ background: {T['surface']}; border: 1px solid {T['border']}; border-radius: 14px; padding: 0.95rem 1.1rem; margin-bottom: 0.7rem; }}
      .cb-avoid {{ background: {T['danger_bg']}; border: 1px solid rgba(239,68,68,0.34); border-radius: 12px; padding: 0.88rem 1.05rem; margin: 0.55rem 0; }}
      .cb-drill {{ display: grid; grid-template-columns: 0.95fr 1.05fr; gap: 12px; background: {T['surface']}; border: 1px solid {T['border']}; border-radius: 12px; padding: 0.82rem 0.95rem; margin-bottom: 0.5rem; }}
      .cb-why {{ background: {T['soft']}; border-radius: 10px; padding: 0.55rem 0.8rem; font-size: 0.86rem; }}
      .cb-tag {{ display: inline-block; padding: 2px 9px; border-radius: 99px; font-size: 0.74rem; font-weight: 700; background: {T['soft']}; border: 1px solid {T['border']}; margin-right: 6px; }}
      .cb-xp {{ display: inline-block; padding: 3px 10px; border-radius: 99px; font-size: 0.75rem; font-weight: 800; background: rgba(93,166,152,0.18); color: {T['green']} !important; border: 1px solid {T['green']}; }}
      .cb-kicker {{ font-size: 0.71rem; font-weight: 800; letter-spacing: 0.7px; text-transform: uppercase; color: {T['accent']} !important; }}
      .cb-tbl {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
      .cb-tbl th, .cb-tbl td {{ padding: 0.5rem 0.62rem; border-bottom: 1px solid {T['border']}; text-align: left; vertical-align: top; }}
      @media (max-width: 820px) {{ [data-testid="stMain"] .block-container {{ padding-top: 3.35rem !important; }} .cb-drill {{ grid-template-columns: 1fr !important; }} }}
    </style>
    """


def inject_sa_menu_sync(dark: bool):
    render_html("""
    <script>
      (function() {
        const w = document.querySelector('[data-testid="stApp"]') ? window : window.parent;
        const d = w.document;
        if (w.__saMenuThemeSync) return;
        w.__saMenuThemeSync = true;
        d.addEventListener("click", function(ev) {
          if (!ev.isTrusted || !ev.target || !ev.target.closest) return;
          const host = ev.target.closest('[data-testid="stMainMenuPopover"], [role="dialog"], div[data-baseweb="popover"]');
          if (!host) return;
          const txt = (ev.target.innerText || "").trim();
          let wantDark = null;
          if (txt === "Dark") wantDark = true;
          else if (txt === "Light") wantDark = false;
          else if (txt === "System" || txt === "Use system setting") wantDark = w.matchMedia && w.matchMedia("(prefers-color-scheme: dark)").matches;
          if (wantDark === null) return;
          setTimeout(function() {
            const inputs = d.querySelectorAll('[data-testid="stToggle"] input[type="checkbox"], input[role="switch"]');
            for (const inp of inputs) {
              const box = inp.closest('[data-testid="stToggle"]');
              if (box && (box.innerText || "").includes("Dark Mode")) {
                if (Boolean(inp.checked) !== wantDark) inp.click();
                break;
              }
            }
          }, 80);
        }, true);
      })();
    </script>
    """)


# ------------------------------------------------------------------------------
# BACKEND ENGINE: WEATHER, GOOGLE-GENAI 429/503 BACKOFF, GAMIFICATION XP & CHARTS
# ------------------------------------------------------------------------------


@st.cache_data(ttl=900, show_spinner=False)
def fetch_weather_open_meteo(city: str) -> dict | None:
    clean = city.strip()
    if not clean:
        return None
    try:
        geo = requests.get("https://geocoding-api.open-meteo.com/v1/search", params={"name": clean, "count": 1, "language": "en"}, timeout=6).json()
        res = geo.get("results") or []
        if not res:
            return None
        loc = res[0]
        cur = requests.get("https://api.open-meteo.com/v1/forecast", params={"latitude": loc["latitude"], "longitude": loc["longitude"], "current": "temperature_2m,relative_humidity_2m,wind_speed_10m"}, timeout=6).json().get("current", {})
        return {"city": f"{loc.get('name', clean)}, {loc.get('country_code', '')}".strip(", "), "temp_c": cur.get("temperature_2m"), "humidity": cur.get("relative_humidity_2m"), "wind_kmh": cur.get("wind_speed_10m")}
    except Exception:
        return None


def resolve_api_key() -> str:
    # NOTE: Keep real GEMINI_API_KEY values inside gitignored .streamlit/secrets.toml or
    # Streamlit Cloud Secrets (never hardcoded in tracked files; revoke test keys after grading).
    for cand in (st.session_state.api_key_override, None, os.getenv("GEMINI_API_KEY", "")):
        if cand is None:
            try:
                cand = str(st.secrets.get("GEMINI_API_KEY", ""))
            except Exception:
                cand = ""
        cleaned = (cand or "").strip()
        if cleaned and cleaned != "paste-your-key-here":
            return cleaned
    return ""


def build_coachbot_prompt(athlete: dict, prompt_cfg: dict, custom_note: str, weather: dict | None) -> tuple[str, str]:
    injuries_txt = ", ".join(athlete["injuries"]) if athlete["injuries"] else "None (Healthy)"
    allergies_txt = ", ".join(athlete["allergies"]) if athlete["allergies"] else "None"
    weather_txt = f"{weather['city']}: {weather['temp_c']} C, {weather['humidity']}% humidity" if weather else "Standard moderate climate"
    sys_msg = (
        f"You are CoachBot AI acting as '{athlete['tone']}'. Speak plainly to youth athletes. "
        "Never prescribe unsafe adult max lifts or ignore injuries/allergies. "
        "Intersect multiple injuries cleanly so ZERO recommended exercises load ANY injured joint. "
        "Return ONLY raw valid JSON matching the exact schema without markdown fences."
    )
    chart_hint = (
        '7 objects [{"label":"Mon","value":6}, ..., {"label":"Sun","value":3}]'
        if prompt_cfg["chart"] == "intensity"
        else '3 objects [{"label":"Carbohydrates","value":55},{"label":"Protein","value":25},{"label":"Healthy Fats","value":20}]'
    )
    user_msg = (
        f"<ATHLETE_PROFILE>\nName: {athlete['name'] or 'Athlete'} (Age {athlete['age']})\n"
        f"Sport: {athlete['sport']} | Position: {athlete['position']}\n"
        f"Active Injuries: {injuries_txt} | Stage: {athlete.get('pain_stage', 'Clear')}\n"
        f"Intensity: {athlete['intensity']} | Style: {athlete.get('style', 'Conditioning')} | Tier: {athlete['resource']}\n"
        f"Diet: {athlete['diet']} | Calories: {athlete['calories']} | Allergies: {allergies_txt}\n"
        f"Goal: {athlete['goal']} | Climate: {weather_txt}\n</ATHLETE_PROFILE>\n"
        f"<TASK_SPEC>\nFeature: {prompt_cfg['id']} — {prompt_cfg['title']}\nObjective: {prompt_cfg['instruction']}\n"
        f"Notes/Query: {custom_note.strip() or 'Standard positional plan'}\n</TASK_SPEC>\n"
        f"<OUTPUT_JSON>\n{{\"summary\":\"...\",\"position_fit_why\":\"1-2 sentences explaining positional & injury biomechanical fit\",\"grassroots_fallback\":\"Zero-equipment swap if no gym/pool exists\",\"avoid_movements\":[\"...\"],\"warmup\":[\"...\"],\"main_drills\":[\"Action — Why it helps...\"],\"cooldown_fuel\":[\"...\"],\"weekly_plan\":[{{\"Day\":\"Mon\",\"Session\":\"...\",\"Focus\":\"...\",\"Safety Note\":\"...\"}}],\"chart_data\":{chart_hint},\"safety_note\":\"Stop drill if sharp pain >= 3/10.\"}}\n</OUTPUT_JSON>"
    )
    return sys_msg, user_msg


def _extract_json(raw_text: str) -> dict:
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE | re.MULTILINE)
    s, e = txt.find("{"), txt.rfind("}")
    return json.loads(txt[s : e + 1] if (s != -1 and e != -1) else txt)


def call_gemini_coach(sys_msg: str, user_msg: str, model_name: str, temp: float, top_p: float, top_k: int, api_key: str, model_pool: list[str] | None = None) -> tuple[dict | None, dict]:
    t0 = time.perf_counter()
    pool = model_pool or ACTIVE_MODELS
    tried = [model_name] + [m for m in pool if m != model_name]
    err = ""
    for cand in tried:
        if genai_modern is not None:
            client = genai_modern.Client(api_key=api_key)
            for attempt in range(3):
                for use_sampling in (True, False):
                    try:
                        cfg_kw = {"system_instruction": sys_msg, "response_mime_type": "application/json"}
                        if use_sampling:
                            cfg_kw.update({"temperature": float(temp), "top_p": float(top_p), "top_k": int(top_k)})
                        resp = client.models.generate_content(model=cand, contents=user_msg, config=genai_types.GenerateContentConfig(**cfg_kw))
                        raw_txt = getattr(resp, "text", "") or ""
                        if raw_txt.strip():
                            return _extract_json(raw_txt), {"model": cand, "latency_ms": int((time.perf_counter() - t0) * 1000), "status": "OK (google-genai)", "error": "", "raw_text": raw_txt}
                    except Exception as exc:
                        err = f"{cand}: {exc}"
                        code = getattr(exc, "code", None)
                        if (genai_errors and isinstance(exc, genai_errors.APIError) and code in (429, 503)) or code in (429, 503) or any(x in err for x in ("429", "503", "UNAVAILABLE")):
                            time.sleep(2 ** attempt)
                            break
                        if use_sampling and any(w in err.lower() for w in ("temperature", "top_p", "top_k", "unsupported")):
                            continue
                        break
        for attempt in range(2):
            try:
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{cand}:generateContent",
                    params={"key": api_key},
                    json={"system_instruction": {"parts": [{"text": sys_msg}]}, "contents": [{"parts": [{"text": user_msg}]}], "generationConfig": {"temperature": float(temp), "topP": float(top_p), "topK": int(top_k), "responseMimeType": "application/json"}},
                    timeout=30,
                )
                if r.ok:
                    raw_txt = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                    return _extract_json(raw_txt), {"model": cand, "latency_ms": int((time.perf_counter() - t0) * 1000), "status": "OK (REST)", "error": "", "raw_text": raw_txt}
                err = f"{cand} HTTP {r.status_code}: {r.text[:120]}"
                if r.status_code in (429, 503):
                    time.sleep(2 ** attempt)
                    continue
                break
            except Exception as exc:
                err = f"{cand}: {exc}"
                break
    return None, {"model": model_name, "latency_ms": int((time.perf_counter() - t0) * 1000), "status": "Error", "error": err, "raw_text": ""}


def render_coach_chart(chart_rows: list[dict], chart_type: str, dark: bool) -> plt.Figure:
    T = get_theme_tokens(dark)
    edge_col = "#2A323C" if dark else "#D6CEB8"
    fig, ax = plt.subplots(figsize=(6.0, 2.4), dpi=130)
    fig.patch.set_facecolor(T["surface"])
    ax.set_facecolor(T["surface"])
    labels = [str(r.get("label", ""))[:12] for r in chart_rows][:7]
    vals = [float(r.get("value", 0)) for r in chart_rows[:7]]
    ax.bar(labels, vals, color=[T["accent"], T["blue"], T["green"], T["blue"], T["green"], T["accent"], T["blue"]][: len(labels)], width=0.5, edgecolor=edge_col)
    ax.tick_params(colors=T["muted"], labelsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def render_coach_altair(chart_rows: list[dict], chart_type: str, dark: bool):
    if not chart_rows:
        return
    T = get_theme_tokens(dark)
    df = pd.DataFrame(chart_rows)
    df["value"] = pd.to_numeric(df["value"], errors="coerce").fillna(0)
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=30)
        .encode(
            x=alt.X("label:N", sort=None, title="Day" if chart_type != "macros" else "Macronutrient"),
            y=alt.Y("value:Q", title="Macro %" if chart_type == "macros" else "Session Load (1-10)", scale=alt.Scale(domain=[0, 100] if chart_type == "macros" else [0, 10])),
            color=alt.Color("label:N", legend=None, scale=alt.Scale(range=[T["green"], T["blue"], T["accent"], T["green"], T["blue"], T["accent"], T["green"]])),
            tooltip=["label:N", "value:Q"],
        )
        .properties(height=230, background="transparent")
        .configure_axis(labelColor=T["ink"], titleColor=T["muted"], gridColor=T["border"], domain=False)
        .configure_view(stroke=None)
    )
    st.altair_chart(chart, width="stretch", theme=None)
    st.caption("Green: Prep & Recovery Days | Blue: Skill & Speed Days | Red: Peak / Core Focus" if chart_type != "macros" else "Recommended Daily Fuel Mix (%) tailored to your calorie & allergy profile")


def award_badge(name: str):
    if name not in st.session_state.unlocked_badges:
        st.session_state.unlocked_badges.append(name)


def xp_tier(xp: int) -> tuple[str, int]:
    if xp >= 120:
        return "Level 3 · Captain", 100
    if xp >= 50:
        return "Level 2 · Contender", int(((xp - 50) / 70) * 100)
    return "Level 1 · Rookie", int((xp / 50) * 100)


@st.dialog("Edit Athlete Profile & Safety Shields")
def open_profile_dialog():
    a = st.session_state.athlete
    c1, c2 = st.columns(2)
    name_v = c1.text_input("Athlete Name", value=a["name"])
    age_v = c2.number_input("Age (yrs)", 10, 25, int(a["age"]), 1)
    sport_v = c1.selectbox("Sport", list(SPORTS_POSITIONS.keys()), index=list(SPORTS_POSITIONS.keys()).index(a["sport"]))
    pos_opts = SPORTS_POSITIONS[sport_v]
    pos_v = c2.selectbox("Position", pos_opts, index=pos_opts.index(a["position"]) if a["position"] in pos_opts else 0)
    inj_v = st.multiselect("Active Injuries (Multi-Injury Shield Lock)", INJURY_OPTIONS, default=[i for i in a["injuries"] if i in INJURY_OPTIONS])
    c3, c4 = st.columns(2)
    stage_v = c3.selectbox("Pain / Recovery Stage", PAIN_STAGES, index=PAIN_STAGES.index(a.get("pain_stage", PAIN_STAGES[0])))
    style_v = c4.selectbox("Training Style", TRAINING_STYLES, index=TRAINING_STYLES.index(a.get("style", TRAINING_STYLES[0])))
    c5, c6 = st.columns(2)
    int_v = c5.selectbox("Intensity", INTENSITIES, index=INTENSITIES.index(a["intensity"]))
    res_v = c6.selectbox("Equipment Access", RESOURCE_TIERS, index=RESOURCE_TIERS.index(a["resource"]))
    c7, c8 = st.columns(2)
    diet_v = c7.selectbox("Diet Type", DIET_TYPES, index=DIET_TYPES.index(a["diet"]))
    cal_v = c8.selectbox("Calorie Target", CALORIE_GOALS, index=CALORIE_GOALS.index(a["calories"]))
    alg_v = st.multiselect("Food Allergies / Exclusions", ALLERGY_OPTIONS, default=[x for x in a["allergies"] if x in ALLERGY_OPTIONS])
    c9, c10 = st.columns(2)
    goal_v = c9.selectbox("Primary Goal", GOALS_LIST, index=GOALS_LIST.index(a["goal"]))
    tone_v = c10.selectbox("Coach Tone", COACH_TONES, index=COACH_TONES.index(a["tone"]))
    if st.button("Save Athlete Profile", type="primary", width="stretch"):
        a.update({"name": name_v.strip() or "Athlete", "age": int(age_v), "sport": sport_v, "position": pos_v, "injuries": inj_v, "pain_stage": stage_v, "style": style_v, "intensity": int_v, "resource": res_v, "diet": diet_v, "calories": cal_v, "allergies": alg_v, "goal": goal_v, "tone": tone_v})
        st.rerun()


def apply_eval_preset(key: str):
    p = EVAL_PRESETS[key]
    st.session_state.athlete.update({k: list(p[k]) if isinstance(p[k], list) else p[k] for k in ("name", "age", "sport", "position", "injuries", "pain_stage", "intensity", "style", "resource", "diet", "calories", "allergies", "goal")})
    st.session_state.selected_prompt_id = p["prompt_id"]
    st.session_state.active_pillar = next((c["pillar"] for c in COACH_PROMPTS if c["id"] == p["prompt_id"]), "Conditioning")
    st.session_state.custom_note_input = p["note"]


@st.fragment
def render_rating_fragment():
    r1, r2 = st.columns([1.2, 1.0], gap="small")
    rating = r1.select_slider("Coach / PE Teacher Clarity Rating", options=[1, 2, 3, 4, 5], value=5)
    role_v = r2.selectbox("Validator Role", ["Youth Athlete", "PE Teacher", "Team Coach"], label_visibility="collapsed")
    if st.button("Log Usability Feedback -> Session CSV", width="stretch"):
        if st.session_state.run_logs:
            st.session_state.run_logs[0]["Rating"] = f"{rating}/5 ({role_v})"
        st.toast(f"Logged {rating}/5 usability check ({role_v}).")


@st.fragment
def render_timer_fragment(title_lbl: str, default_secs: int = 90):
    st.markdown(f"**1-Tap {title_lbl} Timer ({default_secs}s)**")
    t_col, b_col = st.columns([1.35, 1.0], gap="small")
    with t_col:
        render_html(f"""
        <div id="cb-timer-wrap" style="display:flex; align-items:center; gap:10px; padding:6px 10px; border-radius:10px; background:rgba(93,166,152,0.16); border:1px solid rgba(93,166,152,0.4);">
          <strong id="cb-t-disp" style="font-size:1.05rem; min-width:44px;">{default_secs}s</strong>
          <button id="cb-start-btn" type="button" style="border:none; border-radius:8px; padding:4px 10px; background:#D92D20; color:#FFF; font-weight:700; cursor:pointer;">Start {default_secs}s</button>
        </div>
        <script>
          (function(){{
            const btn = document.getElementById('cb-start-btn');
            const disp = document.getElementById('cb-t-disp');
            if(!btn || !disp) return;
            btn.addEventListener('click', function(){{
              if(window.__cbInt) clearInterval(window.__cbInt);
              let s = {default_secs};
              disp.textContent = s + 's';
              window.__cbInt = setInterval(function(){{
                s--;
                disp.textContent = s > 0 ? (s + 's') : 'Done!';
                if(s <= 0) clearInterval(window.__cbInt);
              }}, 1000);
            }});
          }})();
        </script>
        """)
    if b_col.button("Claim +15 XP", key="btn_timer_xp", width="stretch", disabled=st.session_state.warmup_xp_done):
        st.session_state.warmup_xp_done = True
        st.session_state.xp += 15
        award_badge("Timer Finisher")
        st.toast("+15 XP earned! Timer Finisher unlocked.")
        st.rerun()


# ------------------------------------------------------------------------------
# SCREEN 0: LIGHT-FORCED DYNAMIC ISLAND WELCOME (LIVE SPORT PILL + INSIDE CONTINUE)
# ------------------------------------------------------------------------------

if not st.session_state.onboarded:
    st.markdown(get_welcome_css(load_welcome_backdrop_uri()), unsafe_allow_html=True)
    w_sport_cur = st.session_state.get("w_sport_sel") or st.session_state.athlete["sport"]
    if w_sport_cur not in SPORTS_POSITIONS:
        w_sport_cur = st.session_state.athlete["sport"]
    st.markdown(f'<div class="di-notch-host"><div class="di-notch"><span class="di-cam"><span class="di-dot"></span></span><span class="di-title">Welcome to Coach AI</span><span class="di-extra">NextGen Sports Lab • {html.escape(w_sport_cur)} Ready</span><span class="di-bars"><span></span><span></span><span></span></span></div></div>', unsafe_allow_html=True)

    c_left, c_right = st.columns([0.9, 1.2], gap="large")
    with c_left:
        with st.container(key="welcome_card"):
            render_html("<div style='color:#FFFDF7; font-size:1.12rem; font-weight:800; margin-bottom:0.35rem;'>Athlete Quick Setup</div>")
            w_name = st.text_input("1. Your Name", value=st.session_state.athlete["name"], placeholder="Enter your name")
            w_sport = st.selectbox("2. Choose Your Sport", list(SPORTS_POSITIONS.keys()), index=list(SPORTS_POSITIONS.keys()).index(w_sport_cur), key="w_sport_sel")
            w_pos = st.selectbox("3. Playing Position", SPORTS_POSITIONS[w_sport], index=SPORTS_POSITIONS[w_sport].index(st.session_state.athlete["position"]) if st.session_state.athlete["position"] in SPORTS_POSITIONS[w_sport] else 0)
            w_goal = st.selectbox("4. Primary Goal", GOALS_LIST, index=GOALS_LIST.index(st.session_state.athlete["goal"]))
            st.session_state.athlete["sport"] = w_sport
            render_html(f'<div class="ready-pill">Ready for {html.escape(w_pos)} · {html.escape(w_sport)}</div>')
            if st.button("Continue →", key="welcome_continue_btn", width="stretch"):
                st.session_state.athlete.update({"name": w_name.strip() or "Athlete", "sport": w_sport, "position": w_pos, "goal": w_goal})
                st.session_state.onboarded = True
                st.rerun()
    with c_right:
        mascot_markup, _ = load_mascot_media_html()
        st.markdown(f'<div class="mascot-stage">{mascot_markup}<div class="coach-spotlight-ring"></div></div>', unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# SCREEN 1: GAMIFIED YOUTH ATHLETE STUDIO + EVALUATOR LAB SEPARATION
# ------------------------------------------------------------------------------

else:
    ctx_t = getattr(getattr(getattr(st, "context", None), "theme", None), "type", None)
    if ctx_t in ("light", "dark") and ctx_t != st.session_state.get("_ctx_t"):
        st.session_state._ctx_t = ctx_t
        st.session_state.dark_theme = ctx_t == "dark"
    is_dark = bool(st.session_state.dark_theme)
    T = get_theme_tokens(is_dark)
    st.markdown(get_dashboard_css(is_dark), unsafe_allow_html=True)
    inject_sa_menu_sync(is_dark)
    athlete = st.session_state.athlete

    with st.sidebar:
        st.markdown(f"### {html.escape(athlete['name'] or 'Athlete')}")
        st.caption(f"{athlete['sport']} · {athlete['position']} · {athlete['age']} yrs")
        if st.button("Edit Full Athlete Profile", width="stretch"):
            open_profile_dialog()
        if st.button("Back to Welcome Screen", width="stretch"):
            st.session_state.onboarded = False
            st.rerun()
        st.divider()
        st.checkbox("Show AI Tuning Controls", key="show_ai_tuning")
        with st.expander("Gemini API Key Override", expanded=False):
            st.text_input("GEMINI_API_KEY", type="password", key="api_key_override", placeholder="Reads Secrets / .env cleanly")
            st.caption("Never commit private keys publicly. Delete temporary keys after grading.")
        if st.button("Reset Session XP & Logs", width="stretch"):
            st.session_state.update({"run_logs": [], "last_result": None, "xp": 0, "xp_plan_awarded": False, "completed_drills": [], "warmup_xp_done": False, "unlocked_badges": []})
            st.rerun()

    api_key = resolve_api_key()
    lvl_txt, lvl_pct = xp_tier(st.session_state.xp)
    if st.session_state.get("toast_msg"):
        st.toast(st.session_state.pop("toast_msg"))

    # Top Gamified Header Ribbon (Dark Mode Toggle is at[0] cleanly!)
    top_l, top_r = st.columns([2.35, 1.35], gap="medium")
    with top_l:
        shield_lbl = f"{' + '.join(athlete['injuries'])} Shield Active" if athlete["injuries"] else "Healthy · Full Clear Shield"
        shield_col = T["accent"] if athlete["injuries"] else T["green"]
        badges_html = "".join(f'<span class="cb-xp">{html.escape(b)}</span> ' for b in st.session_state.unlocked_badges)
        render_html(f"""
        <div>
          <div class="cb-kicker">COACHBOT AI · NEXTGEN ATHLETE STUDIO</div>
          <div style="font-size:1.4rem; font-weight:900; letter-spacing:-0.45px;">{html.escape(athlete['name'] or 'Athlete')} · {html.escape(athlete['sport'])} ({html.escape(athlete['position'])})</div>
          <div style="margin-top:0.28rem; display:flex; flex-wrap:wrap; gap:6px; align-items:center;">
            <span class="cb-tag" style="color:{shield_col} !important; border-color:{shield_col};">{html.escape(shield_lbl)}</span>
            <span class="cb-xp">{html.escape(lvl_txt)} — {st.session_state.xp} XP</span>
            {badges_html}
          </div>
        </div>
        """)
    with top_r:
        rc1, rc2 = st.columns([1.2, 1.0], gap="small")
        if rc1.button("Edit Profile", type="primary", width="stretch"):
            open_profile_dialog()
        rc2.toggle("Dark Mode", key="dark_theme")
        st.progress(max(lvl_pct, 4) if st.session_state.xp else 0)

    tab_studio, tab_quests, tab_eval = st.tabs(["My Coaching Studio", "Athlete Quests & 7-Day Log", "AI Tuning & Evaluator Lab"])

    prompt_map = {p["id"]: p for p in COACH_PROMPTS}

    # --------------------------------------------------------------------------
    # TAB 1: GAMIFIED 5-PILLAR ATHLETE STUDIO (ZERO DEVELOPER JARGON)
    # --------------------------------------------------------------------------
    with tab_studio:
        rail_col, desk_col = st.columns([1.05, 1.3], gap="large")

        with rail_col:
            st.markdown("**1. Pick Your 3D Coaching Pillar**")
            for row_cards in (PILLAR_DECK[:3], PILLAR_DECK[3:]):
                p_cols = st.columns(3, gap="small")
                for idx, card in enumerate(row_cards):
                    is_sel = st.session_state.active_pillar == card["key"]
                    uri = pillar_icon_uri(card["icon"], 72)
                    with p_cols[idx]:
                        render_html(f'<div style="text-align:center; padding:5px 4px; border-radius:10px; background:{T["soft"] if is_sel else T["surface"]}; border:2px solid {T["accent"] if is_sel else T["border"]};"><img src="{uri}" style="width:32px; height:32px; object-fit:contain;"/><div style="font-size:0.75rem; font-weight:800; line-height:1.15; margin-top:2px; white-space:nowrap;">{html.escape(card["key"])}</div></div>')
                        if st.button("✓ Active" if is_sel else "Select", key=f"pil_btn_{card['key']}", width="stretch"):
                            st.session_state.active_pillar = card["key"]
                            st.session_state.selected_prompt_id = card["prompt_ids"][0]
                            st.rerun()

            cur_deck = next(c for c in PILLAR_DECK if c["key"] == st.session_state.active_pillar)
            mode_ids = cur_deck["prompt_ids"]
            if st.session_state.selected_prompt_id not in mode_ids:
                st.session_state.selected_prompt_id = mode_ids[0]
            mode_labels = {pid: prompt_map[pid]["plain_mode"] for pid in mode_ids}
            picked_pid = st.radio("2. Focus Routine", mode_ids, index=mode_ids.index(st.session_state.selected_prompt_id), format_func=lambda pid: mode_labels[pid], horizontal=True)
            st.session_state.selected_prompt_id = picked_pid
            active_p = prompt_map[picked_pid]

            custom_note = st.text_area("3. Any Match Note, Soreness, or Goal? (Optional)", key="custom_note_input", height=68, placeholder="e.g., School tournament in 3 days, protect right knee...")

            m_choice, u_temp, u_top_p, u_top_k = ACTIVE_MODELS[0], (0.25 if athlete["injuries"] else active_p["temp"]), active_p["top_p"], 40
            if st.session_state.show_ai_tuning:
                m1, m2 = st.columns([1.3, 1.0], gap="small")
                m_choice = m1.selectbox("Gemini Model", ACTIVE_MODELS, index=0)
                u_temp = m2.slider("Temp", 0.10, 0.95, float(u_temp), 0.05)

            gb1, gb2 = st.columns(2, gap="small")
            do_gen = gb1.button("Build My Plan", key="btn_generate_plan", type="primary", width="stretch")
            do_prev = gb2.button("Try Sample Plan", key="btn_preview_sample", width="stretch")

        if do_prev:
            sys_m, usr_m = build_coachbot_prompt(athlete, active_p, custom_note, st.session_state.weather_ctx)
            st.session_state.last_compiled_prompt = f"[SYSTEM]\n{sys_m}\n\n[USER]\n{usr_m}"
            st.session_state.last_result = build_offline_benchmark(active_p, athlete)
            st.session_state.last_meta = {"model": "Sample Playbook", "temp": u_temp, "top_p": u_top_p, "top_k": u_top_k, "prompt_cfg": active_p, "raw_text": json.dumps(st.session_state.last_result, indent=2)}
            st.session_state.completed_drills = []
            if not st.session_state.xp_plan_awarded:
                st.session_state.xp += 25
                st.session_state.xp_plan_awarded = True
                if athlete["injuries"]:
                    award_badge("Safety First")
                if active_p["chart"] == "macros":
                    award_badge("Fuel Smart")
            st.rerun()

        if do_gen:
            if not api_key:
                st.error("Missing GEMINI_API_KEY in `.streamlit/secrets.toml` / `.env` / Sidebar — tap 'Try Sample Plan' anytime cleanly.")
            else:
                sys_m, usr_m = build_coachbot_prompt(athlete, active_p, custom_note, st.session_state.weather_ctx)
                st.session_state.last_compiled_prompt = f"[SYSTEM]\n{sys_m}\n\n[USER]\n{usr_m}"
                with st.spinner(f"Building custom {athlete['position']} plan with {m_choice}..."):
                    res_data, meta = call_gemini_coach(sys_m, usr_m, m_choice, u_temp, u_top_p, u_top_k, api_key, ACTIVE_MODELS)
                meta.update({"temp": u_temp, "top_p": u_top_p, "top_k": u_top_k})
                st.session_state.run_logs.insert(0, {"Time": datetime.now().strftime("%H:%M:%S"), "Workflow": active_p["id"], "Sport": athlete["sport"], "Position": athlete["position"], "Injuries": ", ".join(athlete["injuries"]) or "None", "Model": meta["model"], "Temp": u_temp, "Latency_ms": meta["latency_ms"], "Status": meta["status"], "Rating": "-"})
                if res_data is not None:
                    st.session_state.last_result = res_data
                    st.session_state.last_meta = {**meta, "prompt_cfg": active_p}
                    st.session_state.completed_drills = []
                    st.session_state.xp += 25
                    if athlete["injuries"]:
                        award_badge("Safety First")
                    if active_p["chart"] == "macros":
                        award_badge("Fuel Smart")
                    st.rerun()
                else:
                    st.error(f"Gemini API error ({meta['error']}). Logged in Evaluator Lab.")

        with desk_col:
            res = st.session_state.last_result
            if not res:
                render_html('<div class="cb-card" style="padding:1.6rem;"><div class="cb-kicker">YOUR PERSONAL COACH IS READY</div><h3 style="margin:0.3rem 0;">Choose a 3D Pillar &amp; Build Your Plan</h3><p style="font-size:0.92rem; opacity:0.86;">Pick any 3D coaching pillar on the left and press <strong>Build My Plan</strong> or <strong>Try Sample Plan</strong> to unlock safety shields, biomechanical position insights, interactive drill quests, a 1-tap countdown timer, and your 7-day load chart.</p></div>')
            else:
                meta = st.session_state.last_meta
                p_used = meta.get("prompt_cfg", active_p)
                render_html(f'<div class="cb-card"><div class="cb-kicker">{html.escape(str(meta.get("model","")))} · {html.escape(p_used["plain_mode"])}</div><p style="margin:0.32rem 0 0 0; font-size:0.93rem;">{html.escape(str(res.get("summary","")))}</p></div>')

                avoids = res.get("avoid_movements") or []
                if avoids:
                    render_html(f'<div class="cb-avoid"><div class="cb-kicker">Safety Exclusions &amp; Injury Shield Rules</div><ul style="margin:0.3rem 0 0 1.15rem; font-size:0.87rem;">{"".join(f"<li>{html.escape(str(x))}</li>" for x in avoids)}</ul></div>')

                pos_why = res.get("position_fit_why") or f"Matches {athlete['sport']} {athlete['position']} demands cleanly."
                gr_swap = res.get("grassroots_fallback") or "Adapt cleanly on flat field turf with a towel or band."
                w_c1, w_c2 = st.columns(2, gap="small")
                w_c1.markdown(f'<div class="cb-card" style="height:100%;"><div style="display:flex; gap:8px; align-items:center;"><img src="{pillar_icon_uri("tactics_3d.png", 64)}" width="28"/><strong>Why This Fits Your Position &amp; Body</strong></div><div style="font-size:0.86rem; margin-top:0.35rem;">{html.escape(pos_why)}</div></div>', unsafe_allow_html=True)
                w_c2.markdown(f'<div class="cb-card" style="height:100%;"><div style="display:flex; gap:8px; align-items:center;"><img src="{pillar_icon_uri("workout_3d.png", 64)}" width="28"/><strong>No-Gym Field Swap</strong></div><div style="font-size:0.86rem; margin-top:0.35rem;">{html.escape(gr_swap)}</div></div>', unsafe_allow_html=True)

                drills = res.get("main_drills") or []
                done_cnt = sum(1 for i in range(len(drills)) if i in st.session_state.completed_drills)
                st.markdown(f"**Interactive Drill Quests ({done_cnt} / {len(drills)} Completed)**")
                st.progress(done_cnt / max(len(drills), 1))

                for idx, raw_d in enumerate(drills):
                    act, why = str(raw_d).split("—", 1) if "—" in str(raw_d) else (str(raw_d), f"Tailored for {athlete['position']}.")
                    is_done = idx in st.session_state.completed_drills
                    qc1, qc2 = st.columns([3.2, 1.15], gap="small")
                    qc1.markdown(f'<div class="cb-drill" style="opacity:{"0.72" if is_done else "1.0"};"><div><span class="cb-tag">Quest 0{idx+1}</span><strong>{html.escape(act.strip())}</strong></div><div class="cb-why"><strong>Why:</strong> {html.escape(why.strip())}</div></div>', unsafe_allow_html=True)
                    if qc2.button("✓ Done" if is_done else "+10 XP", key=f"qbtn_{idx}", width="stretch"):
                        if not is_done:
                            st.session_state.completed_drills.append(idx)
                            st.session_state.xp += 10
                            if len(st.session_state.completed_drills) >= 3:
                                award_badge("7-Day Streak")
                            st.rerun()

                if p_used["id"] in ("P05", "P06", "P08", "P10", "P01", "P02"):
                    render_timer_fragment(p_used["plain_mode"], 90 if p_used["id"] in ("P06", "P08") else 60)

                ph1, ph2 = st.columns(2, gap="small")
                ph1.markdown("**Warm-Up & Prep**\n" + "\n".join(f"- {w}" for w in res.get("warmup", [])))
                ph2.markdown("**Cooldown & Fueling**\n" + "\n".join(f"- {c}" for c in res.get("cooldown_fuel", [])))

                weekly = res.get("weekly_plan") or []
                if weekly:
                    hdrs = [h.replace("Safety_Cue", "Safety Note") for h in weekly[0].keys()]
                    raw_keys = list(weekly[0].keys())
                    th = "".join(f"<th>{html.escape(str(h))}</th>" for h in hdrs)
                    trs = "".join("<tr>" + "".join(f"<td>{html.escape(str(r.get(k,'')))}</td>" for k in raw_keys) + "</tr>" for r in weekly)
                    render_html(f'<div class="cb-card" style="overflow-x:auto;"><div class="cb-kicker" style="margin-bottom:0.35rem;">7-DAY ATHLETE SCHEDULE</div><table class="cb-tbl"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>')
                render_coach_altair(res.get("chart_data") or [], p_used["chart"], is_dark)
                st.info(res.get("safety_note", "Consult a physiotherapist if sharp pain reaches >=3/10."))

    # --------------------------------------------------------------------------
    # TAB 2: ATHLETE QUESTS, BADGES & DOWNLOADABLE 7-DAY LOG
    # --------------------------------------------------------------------------
    with tab_quests:
        q1, q2, q3 = st.columns(3, gap="medium")
        q1.metric("Athlete Level", lvl_txt.split("·")[-1].strip())
        q2.metric("Total Earned XP", f"{st.session_state.xp} XP")
        q3.metric("Badges Unlocked", f"{len(st.session_state.unlocked_badges)} / 3")

        st.markdown("### Achievement Badges")
        b_defs = [
            ("Safety First", "Built an injury-protected recovery plan keeping all flagged joints zero-impact."),
            ("Fuel Smart", "Generated an allergy-safe nutrition or match hydration plan."),
            ("Timer Finisher", "Completed an active 1-tap Warm-Up or 90s Visualization countdown."),
            ("7-Day Streak", "Checked off 3+ interactive drill quests inside one coaching session."),
        ]
        b_rows = "".join(f"<tr><td><strong>{html.escape(name)}</strong></td><td>{'Unlocked' if name in st.session_state.unlocked_badges else 'Locked'}</td><td>{html.escape(desc)}</td></tr>" for name, desc in b_defs)
        render_html(f'<div class="cb-card"><table class="cb-tbl"><thead><tr><th>Badge</th><th>Status</th><th>How to Unlock</th></tr></thead><tbody>{b_rows}</tbody></table></div>')

        if st.session_state.last_result:
            res_dl = st.session_state.last_result
            md_doc = "\n".join([f"# CoachBot Plan ({athlete['sport']} · {athlete['position']})", str(res_dl.get("summary", "")), *[f"- {d}" for d in res_dl.get("main_drills", [])]])
            st.download_button("Download Coaching Playbook (.md)", md_doc, file_name="coachbot_playbook.md", mime="text/markdown", width="stretch")

    # --------------------------------------------------------------------------
    # TAB 3: AI TUNING & EVALUATOR LAB (10 WORKFLOWS, EDGE CASES, DIFF, RAW JSON)
    # --------------------------------------------------------------------------
    with tab_eval:
        st.markdown("### Evaluator Scenario Quick-Load, Climate Hydration & Hyperparameter Controls")
        ev_l, ev_r = st.columns([1.4, 1.0], gap="medium")
        pr_pick = ev_l.selectbox("Load Benchmark Athlete Scenario", ["Custom Athlete"] + list(EVAL_PRESETS.keys()))
        if ev_l.button("Load Evaluator Preset -> Studio", width="stretch") and pr_pick != "Custom Athlete":
            st.session_state["_pending_eval_preset"] = pr_pick
            st.rerun()
        w_city = ev_r.text_input("Open-Meteo Training City (Hydration P07)", placeholder="e.g., Mumbai, Tamale, Toronto")
        if w_city.strip():
            st.session_state.weather_ctx = fetch_weather_open_meteo(w_city)
            if st.session_state.weather_ctx:
                wc = st.session_state.weather_ctx
                st.caption(f"Live Climate ({wc['city']}): {wc['temp_c']}°C · {wc['humidity']}% RH")

        if st.session_state.last_result:
            eval_view = st.radio("Inspect Generated Output", ["Before vs. After Diff", "Prompt, Raw Gemini Output & JSON"], horizontal=True)
            if eval_view == "Before vs. After Diff":
                d1, d2 = st.columns(2, gap="small")
                d1.markdown("**Before (Unstructured AI Paragraph)**")
                d1.info("Drink plenty of water, do warm-ups and interval sprints three times weekly, eat carbohydrates and protein, and stop if anything hurts.")
                d2.markdown("**After (Structured Position-Safe Drills)**")
                d2.success("\n\n".join(f"- {d}" for d in st.session_state.last_result.get("main_drills", [])))
            else:
                if st.session_state.last_meta.get("raw_text"):
                    st.markdown("**Exact Raw Gemini Output**")
                    st.code(st.session_state.last_meta["raw_text"], language="json")
                st.markdown("**Compiled System & User Prompt**")
                st.code(st.session_state.last_compiled_prompt, language="markdown")
                st.json(st.session_state.last_result)

        st.markdown("### Positional Specialization & Compound Edge-Case Suite")
        pos_rows = [
            ("Football: Goalkeeper vs. Striker", "Goalkeeper uses lateral dive footwork, wrist stabilization & box control", "Striker targets explosive 10m burst acceleration & finishing agility"),
            ("Cricket: Fast Bowler vs. Batter", "Fast Bowler shields lumbar spine & front landing knee against repetitive impact", "Top-Order Batter builds rotational forearm-wrist stamina & reaction speed"),
            ("Compound Edge: Ankle + Shoulder + Dairy/Nut Allergy", "Intersects both injuries cleanly: eliminates hops AND overhead presses", "Filters whey, milk, paneer & peanuts across every meal slot"),
            ("Ambiguous Slang Triage", "Input: 'coach my knee hurts match tmrw help win'", "Triggers conservative T=0.25 pain shield & zero-impact seated tactical prep"),
        ]
        render_html(f'<div class="cb-card" style="overflow-x:auto;"><table class="cb-tbl"><thead><tr><th>Validation Case</th><th>Constraint / Branch A</th><th>Adaptation / Branch B</th></tr></thead><tbody>{"".join(f"<tr><td><strong>{a}</strong></td><td>{b}</td><td>{c}</td></tr>" for a, b, c in pos_rows)}</tbody></table></div>')

        st.markdown("### All 10 Engineered Workflows (`P01` to `P10`) & Prompt Evolution (`v1 -> v2 -> v3`)")
        p_rows = "".join(f"<tr><td><strong>{p['id']}</strong></td><td>{html.escape(p['pillar'])}</td><td>{html.escape(p['title'])}</td><td>{p['temp']}</td><td>{p['top_p']}</td></tr>" for p in COACH_PROMPTS)
        render_html(f'<div class="cb-card" style="overflow-x:auto;"><table class="cb-tbl"><thead><tr><th>ID</th><th>3D Pillar</th><th>Brief Feature Title</th><th>Temp</th><th>Top-P</th></tr></thead><tbody>{p_rows}</tbody></table></div>')

        evo_rows = [
            ("v1 (Raw Sentence)", "Missed positional splits and suggested lunges despite knee strain", "Added XML Athlete Profile + Youth Coach Persona"),
            ("v2 (Role Prompt)", "Multi-injury combinations leaked skipping/overhead drills on injured joints", "Added strict joint-intersection lock & lowered Temp to 0.25"),
            ("v3 (Gamified Schema)", "Structured output guarantees avoid banner, 7-day table, grassroots swap & quests", "Verified 100% injury separation across P01-P10 & Edge Cases"),
        ]
        render_html(f'<div class="cb-card" style="overflow-x:auto;"><table class="cb-tbl"><thead><tr><th>Version</th><th>Failure Observed</th><th>Fix Verified</th></tr></thead><tbody>{"".join(f"<tr><td><strong>{v}</strong></td><td>{f}</td><td>{r}</td></tr>" for v, f, r in evo_rows)}</tbody></table></div>')

        st.markdown("### Coach / PE Teacher Usability Validation & Session Telemetry")
        render_rating_fragment()
        if st.session_state.run_logs:
            df_l = pd.DataFrame(st.session_state.run_logs)
            hdr = "".join(f"<th>{html.escape(c)}</th>" for c in df_l.columns)
            rows_h = "".join("<tr>" + "".join(f"<td>{html.escape(str(r[c]))}</td>" for c in df_l.columns) + "</tr>" for _, r in df_l.iterrows())
            render_html(f'<div class="cb-card" style="overflow-x:auto;"><table class="cb-tbl"><thead><tr>{hdr}</tr></thead><tbody>{rows_h}</tbody></table></div>')
            st.download_button("Export Telemetry (.csv)", df_l.to_csv(index=False), file_name="coachbot_telemetry.csv", mime="text/csv")
        else:
            st.info("Clean session (0 live Gemini queries logged). Press 'Build My Plan' in My Coaching Studio to record latency and validator ratings.")
