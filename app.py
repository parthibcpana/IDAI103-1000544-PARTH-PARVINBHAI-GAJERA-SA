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
    genai_modern = genai_errors = genai_types = None

load_dotenv()

APP_DIR = Path(__file__).resolve().parent
MASCOT_DIR = APP_DIR / "assets" / "mascot"
FRAMES_DIR = MASCOT_DIR / "frames"
BG_DIR = APP_DIR / "assets" / "bg"
ICON_3D_DIR = APP_DIR / "assets" / "3d"

st.set_page_config(page_title="CoachBot AI · NextGen Sports Lab", page_icon="🏅", layout="wide", initial_sidebar_state="collapsed")


def render_html(markup: str) -> None:
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    try:
        st.html(cleaned, unsafe_allow_javascript=True)
    except TypeError:
        st.html(cleaned)


# ------------------------------------------------------------------------------
# DOMAIN DATA: SPORTS, INJURIES, 5-CARD 3D DECK & ALL 10 BRIEF WORKFLOWS (P01-P10)
# ------------------------------------------------------------------------------

SPORTS_POSITIONS = {
    "Football": ["Midfielder", "Striker", "Defender", "Goalkeeper"],
    "Cricket": ["Right-Arm Fast Bowler", "Spin Bowler", "Top-Order Batter", "Wicketkeeper", "All-Rounder"],
    "Basketball": ["Point Guard", "Wing / Forward", "Center"],
    "Athletics": ["Sprinter (100-400m)", "Distance Runner", "Jumper / Hurdler"],
    "Badminton": ["Singles All-Court", "Doubles Attack / Net"],
}
INJURY_OPTIONS = ["Knee Strain", "Ankle Sprain", "Shoulder Impingement", "Hamstring Tightness", "Lower Back / Lumbar Stress", "Shin Splints", "Wrist / Finger Caution"]
PAIN_STAGES = ["Clear / Healthy", "Acute Pain (High Shield)", "Sub-Acute Rehab (Guided Load)", "Return-to-Play Progression"]
TRAINING_STYLES = ["Conditioning & Stamina", "Strength & Mobility", "Skill-Drill Focused", "Hybrid Circuit"]
ALLERGY_OPTIONS = ["Dairy / Lactose", "Peanuts / Tree Nuts", "Gluten", "Soy", "Eggs / Shellfish"]
GOALS_LIST = ["Post-Injury Safe Recovery", "Build Stamina & Match Fitness", "Tactical IQ & Game Strategy", "Youth Sports Nutrition & Hydration", "Explosive Speed & Agility", "Tournament Mental Readiness"]
RESOURCE_TIERS = ["Zero-Equipment Grassroots (Pitch / Home)", "School Field + Cones / Resistance Bands", "Full Gym + Pool Access"]
DIET_TYPES = ["Balanced Traditional", "Vegetarian", "Non-Vegetarian", "Eggetarian", "Vegan"]
CALORIE_GOALS = ["Recovery Maintenance (~1,900-2,200 kcal)", "Match Stamina Fueling (~2,300-2,600 kcal)", "Active Growth & Strength (~2,700-3,100 kcal)"]
INTENSITIES = ["Low / Recovery", "Moderate Skill Build", "High / Tournament Prep"]
COACH_TONES = ["Supportive Youth Mentor", "Match-Day Tactician", "Structured Rehab Specialist"]
ACTIVE_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.1-flash-lite"]

COACH_PROMPTS = [
    {"id": "P01", "pillar": "Train", "plain_mode": "Full-Body Position Workout", "tag": "Conditioning", "title": "Position Full-Body Workout Plan", "temp": 0.30, "top_p": 0.88, "chart": "intensity", "instruction": "Build a 7-day position-specific strength, stamina, and agility plan matched to sport biomechanics and available gear."},
    {"id": "P02", "pillar": "Safe Rehab", "plain_mode": "Multi-Injury Safe Recovery", "tag": "Recovery", "title": "Multi-Injury Safe Recovery Schedule", "temp": 0.25, "top_p": 0.85, "chart": "intensity", "instruction": "Build a pain-free 7-day recovery plan intersecting ALL active injuries so ZERO drills load any injured joint."},
    {"id": "P03", "pillar": "Tactics IQ", "plain_mode": "Game Tactics & Scanning", "tag": "Tactics IQ", "title": "Positional Tactical Coaching & Skill Tips", "temp": 0.70, "top_p": 0.92, "chart": "intensity", "instruction": "Deliver 3 match-winning positional triggers, spatial scanning cues, and solo/partner drills."},
    {"id": "P04", "pillar": "Fuel & Water", "plain_mode": "7-Day Athlete Meal Plan", "tag": "Fueling", "title": "7-Day Athlete Nutrition Guide", "temp": 0.65, "top_p": 0.92, "chart": "macros", "instruction": "Build an affordable 7-day youth meal guide honoring exact diet, calorie goal, and ZERO listed allergens."},
    {"id": "P05", "pillar": "Safe Rehab", "plain_mode": "Dynamic Warm-Up & Cooldown", "tag": "Prep & Reset", "title": "Personalized Warm-Up & Cooldown", "temp": 0.30, "top_p": 0.88, "chart": "intensity", "instruction": "Create a timed 15-min dynamic warm-up and 10-min positional cooldown guarding high-load joints."},
    {"id": "P06", "pillar": "Focus Prep", "plain_mode": "Tournament Focus Reset", "tag": "Mindset", "title": "Tournament Mental Focus Routine", "temp": 0.75, "top_p": 0.95, "chart": "intensity", "instruction": "Design night-before wind-down, pre-whistle breath reset, and 10-second mistake recovery routine."},
    {"id": "P07", "pillar": "Fuel & Water", "plain_mode": "Heat & Match Hydration", "tag": "Hydration", "title": "Match Hydration & Electrolyte Plan", "temp": 0.40, "top_p": 0.90, "chart": "macros", "instruction": "Prescribe pre-match, halftime, and recovery fluid + whole-food electrolyte mix tuned to local heat."},
    {"id": "P08", "pillar": "Focus Prep", "plain_mode": "90s Match Visualization", "tag": "Imagery", "title": "Pre-Match Sensory Visualization Script", "temp": 0.80, "top_p": 0.95, "chart": "intensity", "instruction": "Write an immersive 90-second first-person pre-match rehearsal anchoring 3 decisive plays."},
    {"id": "P09", "pillar": "Tactics IQ", "plain_mode": "Split-Second Decision Drills", "tag": "Decisions", "title": "Positional Decision-Making Drills", "temp": 0.60, "top_p": 0.92, "chart": "intensity", "instruction": "Build 4 perception-action scanning and quick-decision drills runnable solo or with 1 partner."},
    {"id": "P10", "pillar": "Train", "plain_mode": "Pain-Capped Mobility Flow", "tag": "Mobility", "title": "Post-Injury ROM & Mobility Progression", "temp": 0.25, "top_p": 0.85, "chart": "intensity", "instruction": "Outline controlled articular rotations and gentle range work strictly capped at <=2/10 pain."},
]

PILLAR_DECK = [
    {"key": "Train", "icon": "workout_3d.png", "sub": "Strength & Mobility", "prompt_ids": ["P01", "P10"]},
    {"key": "Safe Rehab", "icon": "rehab_3d.png", "sub": "Injury Shield & Prep", "prompt_ids": ["P02", "P05"]},
    {"key": "Tactics IQ", "icon": "tactics_3d.png", "sub": "Smart Game Moves", "prompt_ids": ["P03", "P09"]},
    {"key": "Fuel & Water", "icon": "nutrition_3d.png", "sub": "Meals & Match Heat", "prompt_ids": ["P04", "P07"]},
    {"key": "Focus Prep", "icon": "mindset_3d.png", "sub": "Calm & 90s Imagery", "prompt_ids": ["P06", "P08"]},
]

EVAL_PRESETS = {
    "Cricket Fast Bowler (Brief Example)": {"name": "Aarav", "age": 17, "sport": "Cricket", "position": "Right-Arm Fast Bowler", "injuries": ["Knee Strain"], "pain_stage": PAIN_STAGES[2], "intensity": INTENSITIES[0], "style": TRAINING_STYLES[1], "resource": RESOURCE_TIERS[1], "diet": DIET_TYPES[1], "calories": CALORIE_GOALS[1], "allergies": [], "goal": GOALS_LIST[0], "prompt_id": "P02", "note": "Avoid high-impact lunges due to knee strain; prioritize low-impact conditioning and hamstring flexibility."},
    "14yo Female Midfielder (Brief Example)": {"name": "Maya", "age": 14, "sport": "Football", "position": "Midfielder", "injuries": [], "pain_stage": PAIN_STAGES[0], "intensity": INTENSITIES[2], "style": TRAINING_STYLES[0], "resource": RESOURCE_TIERS[0], "diet": DIET_TYPES[2], "calories": CALORIE_GOALS[1], "allergies": [], "goal": GOALS_LIST[1], "prompt_id": "P01", "note": "3-day school tournament; needs repeat stamina, match composure, and hydration pacing."},
    "Jordan Multi-Injury (Stress Edge Case)": {"name": "Jordan", "age": 16, "sport": "Basketball", "position": "Point Guard", "injuries": ["Ankle Sprain", "Shoulder Impingement"], "pain_stage": PAIN_STAGES[1], "intensity": INTENSITIES[0], "style": TRAINING_STYLES[1], "resource": RESOURCE_TIERS[0], "diet": DIET_TYPES[4], "calories": CALORIE_GOALS[0], "allergies": ["Dairy / Lactose", "Peanuts / Tree Nuts"], "goal": GOALS_LIST[0], "prompt_id": "P02", "note": "Simultaneous ankle sprain + shoulder impingement + strict dairy & peanut exclusion."},
    "Kwame Goalkeeper (Position Contrast)": {"name": "Kwame", "age": 15, "sport": "Football", "position": "Goalkeeper", "injuries": ["Wrist / Finger Caution"], "pain_stage": PAIN_STAGES[3], "intensity": INTENSITIES[1], "style": TRAINING_STYLES[2], "resource": RESOURCE_TIERS[0], "diet": DIET_TYPES[0], "calories": CALORIE_GOALS[2], "allergies": [], "goal": GOALS_LIST[4], "prompt_id": "P03", "note": "Lateral diving footwork and finger-safe distribution on grass pitch."},
}


def build_offline_benchmark(prompt_cfg: dict, athlete: dict) -> dict:
    """Generates injury-consistent, zero-contradiction plans tuned to sport, position & allergies."""
    pos, sport = athlete["position"], athlete["sport"]
    injs = list(athlete["injuries"])
    inj_txt = ", ".join(injs) or "None"
    alg_txt = ", ".join(athlete["allergies"])
    has_inj = bool(injs) or "Acute" in athlete.get("pain_stage", "")
    low_inj = any(k in " ".join(injs).lower() for k in ("ankle", "knee", "shin", "hamstring", "back"))
    up_inj = any(k in " ".join(injs).lower() for k in ("shoulder", "wrist"))
    is_macro = prompt_cfg["chart"] == "macros"

    avoids = []
    if low_inj:
        avoids.append(f"ZERO jumps, hops, skipping, sprinting, or sudden cuts protecting {inj_txt}")
    if up_inj:
        avoids.append("ZERO overhead presses, explosive pushes, or heavy hand/arm loads")
    if not avoids and has_inj:
        avoids.append(f"Exclude all ballistic or impact loading stressing {inj_txt}")
    if not avoids:
        avoids.extend(["Avoid cold static stretching before sprint readiness", "Skip energy drinks or excess caffeine before youth matches"])
    avoids.append("Never attempt max 1RM heavy adult lifts during youth growth stages")
    if athlete["allergies"]:
        avoids.append(f"Strict kitchen rule: zero {alg_txt} across all meals and snacks")

    if has_inj:
        warmup = [
            "4 min seated diaphragm breathing (4s in / 6s out) to lower protective tension",
            "Pain-free neck, finger, and uninjured-side posture sweeps",
            "Slow non-weight-bearing joint glide strictly <=1/10 discomfort" if low_inj else "Sub-shoulder supported pendulum swings (2 x 20s)",
        ]
        drills = [
            f"Seated {sport} Film & Vision Scan (~8 min · Safe) — Trains {pos} read speed with zero joint load",
            "Iso-Hold Posture Reset on Chair/Floor (~6 min · Safe) — Protects both ankle and shoulder without impact" if (low_inj and up_inj) else f"Pain-Free Supported Iso-Hold for {pos} (~8 min · Safe) — Maintains muscle readiness safely",
            f"Seated Shadow {sport} Decision Mechanics (~10 min · Light) — Sharpens timing well below pain limits",
            "Paced Nasal Recovery & Range Flush (~6 min · Rest) — Eases stiffness safely",
        ]
        sat_row = {"Day": "Sat", "Session": f"Zero-Impact {sport} Video Tactics & Film", "Focus": "Match IQ", "Safety Note": f"Rest {inj_txt}"}
        pos_why = f"Calibrated for {pos} reads in {sport} while strictly shielding {inj_txt} ({athlete['pain_stage']}) with zero impact."
        swap = "Needs only a flat chair, folded towel, and grass/room space — zero gym or pool required."
    else:
        warmup = [f"5 min light jog + rhythmic mobility for {pos} ({sport})", "Ankle, hip & thoracic circles (2 x 8 each)", "Split-stance balance sticks (2 x 10s)"]
        drills = [
            f"{prompt_cfg['plain_mode']} Primary Block (~12 min · Core) — Builds {pos} repeat match stamina cleanly",
            "Single-Leg Deceleration & Landing Control (~8 min · Shield) — Guards knee & ankle on sharp turns",
            f"Tempo {sport} Scanning & Pass Trigger (~10 min · IQ) — Speeds up match decisions under light fatigue",
            "Anti-Rotation Core + Posture Hold (~6 min · Power) — Transfers clean speed into tackles and sprints",
        ]
        sat_row = {"Day": "Sat", "Session": f"{sport} Scrimmage / Match Load", "Focus": "Peak Game", "Safety Note": "Hydrate 400ml early"}
        pos_why = f"Matches {pos} burst and deceleration patterns in {sport} without overloading youth growth plates."
        swap = "Works on any open turf or courtyard using two shoes/bottles as cones and a towel."

    fuel_rule = f", strictly excluding {alg_txt}" if athlete["allergies"] else ", allergen-free youth balance"
    return {
        "summary": f"{prompt_cfg['plain_mode']} built for {athlete['name'] or 'Athlete'} ({sport} · {pos}) using {athlete['resource']}.",
        "position_fit_why": pos_why,
        "grassroots_fallback": swap,
        "avoid_movements": avoids,
        "warmup": warmup,
        "main_drills": drills,
        "cooldown_fuel": ["3 min calm nasal walk + gentle stretch", "450 ml cool water + pinch of salt & lemon", f"{athlete['diet']} recovery plate ({athlete['calories']}{fuel_rule})"],
        "weekly_plan": [
            {"Day": "Mon", "Session": f"{pos} {'Safe Reset' if has_inj else 'Core Block'}", "Focus": prompt_cfg["tag"], "Safety Note": "Pain <= 1/10 cap" if has_inj else "Clean form"},
            {"Day": "Tue", "Session": "Gentle Mobility & Joint Care", "Focus": "Mobility", "Safety Note": f"Protect: {inj_txt}"},
            {"Day": "Wed", "Session": "Tactical Scanning & Decision IQ", "Focus": "Match IQ", "Safety Note": "Zero strain"},
            {"Day": "Thu", "Session": "Restorative Walk & Hydration Reset" if has_inj else "Easy Aerobic Flush Walk/Cycle", "Focus": "Recovery", "Safety Note": "Steady breath"},
            {"Day": "Fri", "Session": "Pre-Match Calm & Focus Cueing", "Focus": "Mindset", "Safety Note": "90s full rest"},
            sat_row,
            {"Day": "Sun", "Session": "Rest Day, Sleep & Meal Prep", "Focus": "Full Rest", "Safety Note": "8.5h youth sleep"},
        ],
        "chart_data": (
            [{"label": "Carbohydrates", "value": 55}, {"label": "Protein", "value": 25}, {"label": "Healthy Fats", "value": 20}]
            if is_macro else
            [{"label": "Mon", "value": 3 if has_inj else 6}, {"label": "Tue", "value": 2 if has_inj else 4}, {"label": "Wed", "value": 3 if has_inj else 7}, {"label": "Thu", "value": 2 if has_inj else 3}, {"label": "Fri", "value": 3 if has_inj else 5}, {"label": "Sat", "value": 2 if has_inj else 8}, {"label": "Sun", "value": 1 if has_inj else 2}]
        ),
        "safety_note": "Stop immediately if sharp joint pain hits >=3/10 and check with a coach or physiotherapist.",
    }


DEFAULTS = {
    "onboarded": False,
    "dark_theme": False,
    "athlete": {"name": "", "age": 15, "sport": "Football", "position": "Midfielder", "injuries": [], "pain_stage": PAIN_STAGES[0], "intensity": INTENSITIES[1], "style": TRAINING_STYLES[0], "resource": RESOURCE_TIERS[0], "diet": DIET_TYPES[0], "calories": CALORIE_GOALS[1], "allergies": [], "goal": GOALS_LIST[0], "tone": COACH_TONES[0]},
    "active_pillar": "Train",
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
    "water_ml": 0,
    "unlocked_badges": [],
}
for _k, _v in DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v.copy() if isinstance(_v, (dict, list)) else _v


def apply_eval_preset(key: str):
    p = EVAL_PRESETS[key]
    st.session_state.athlete.update({k: list(p[k]) if isinstance(p[k], list) else p[k] for k in ("name", "age", "sport", "position", "injuries", "pain_stage", "intensity", "style", "resource", "diet", "calories", "allergies", "goal")})
    st.session_state.selected_prompt_id = p["prompt_id"]
    st.session_state.active_pillar = next((c["pillar"] for c in COACH_PROMPTS if c["id"] == p["prompt_id"]), "Train")
    st.session_state.custom_note_input = p["note"]
    cfg = next(c for c in COACH_PROMPTS if c["id"] == p["prompt_id"])
    st.session_state.last_result = build_offline_benchmark(cfg, st.session_state.athlete)
    st.session_state.last_meta = {"model": "Sample Playbook", "prompt_cfg": cfg, "raw_text": json.dumps(st.session_state.last_result, indent=2)}
    st.session_state.completed_drills = []


if st.session_state.get("_pending_eval_preset"):
    _pk = st.session_state.pop("_pending_eval_preset")
    if _pk in EVAL_PRESETS:
        apply_eval_preset(_pk)
        st.session_state.toast_msg = f"Loaded {_pk} directly into Today's Training!"


# ------------------------------------------------------------------------------
# CACHED MEDIA LOADERS (@st.cache_data)
# ------------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def pillar_icon_uri(filename: str, px: int = 84) -> str:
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
    err = f' onerror="this.onerror=null;this.src=\'{fallback_uri}\';"' if fallback_uri else ""
    if (MASCOT_DIR / "mascot_wave.webp").is_file():
        b64 = base64.b64encode((MASCOT_DIR / "mascot_wave.webp").read_bytes()).decode("ascii")
        return f'<img src="data:image/webp;base64,{b64}"{err} class="mascot-cutout" alt="CoachBot 3D Coach waving"/>', "webp"
    if FRAMES_DIR.is_dir():
        fps = sorted(p for p in FRAMES_DIR.iterdir() if p.suffix.lower() in {".png", ".webp", ".jpg"})[:44]
        if fps:
            imgs = []
            for fp in fps:
                with Image.open(fp) as im:
                    r = im.convert("RGBA")
                    r.thumbnail((480, 720), Image.Resampling.LANCZOS)
                    imgs.append(r)
            buf = io.BytesIO()
            imgs[0].save(buf, format="WEBP", save_all=True, append_images=imgs[1:], duration=62, loop=0, quality=86, alpha_quality=95)
            return f'<img src="data:image/webp;base64,{base64.b64encode(buf.getvalue()).decode("ascii")}"{err} class="mascot-cutout" alt="CoachBot 3D frames"/>', "frames"
    if fallback_uri:
        return f'<img src="{fallback_uri}" class="mascot-cutout" alt="CoachBot 3D Coach"/>', "png"
    return '<div style="font-weight:800; color:#103A4A;">CoachBot 3D</div>', "svg"


# ------------------------------------------------------------------------------
# THEME-SAFE CSS (LIGHT-FORCED WELCOME + LIGHT/DARK STUDIO PARITY + SYNC)
# ------------------------------------------------------------------------------


def get_welcome_css(backdrop_uri: str) -> str:
    # Strictly avoid pure hex black so Welcome stays crisp Sky + Sage + Cream under OS dark mode
    bg_rule = (
        f"background: linear-gradient(180deg, rgba(123,196,246,0.18) 0%, rgba(123,196,246,0.06) 55%, rgba(247,231,190,0.22) 100%), url('{backdrop_uri}') center bottom / cover no-repeat, #7BC4F6 !important;"
        if backdrop_uri else "background: linear-gradient(155deg, #7BC4F6 0%, #98D6FA 60%, #CBEAFB 100%) !important;"
    )
    return f"""
    <style>
      :root, [data-testid="stAppViewContainer"], [data-testid="stApp"] {{ color-scheme: light !important; }}
      [data-testid="stAppViewContainer"], [data-testid="stApp"], [data-testid="stMain"] {{ {bg_rule} color: #103A4A !important; }}
      [data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="collapsedControl"] {{ display: none !important; }}
      [data-testid="stMain"] .block-container {{ max-width: 1180px !important; padding-top: 3.9rem !important; padding-bottom: 1rem !important; }}
      .di-notch-host {{ position: fixed; top: 0; left: 50%; transform: translateX(-50%); z-index: 9999; display: flex; justify-content: center; max-width: 96vw; }}
      .di-notch {{ position: relative; display: inline-flex; align-items: center; gap: 10px; background: #f7e7be; color: #103A4A; padding: 0.55rem 1.35rem 0.65rem 1.2rem; border-radius: 0 0 26px 26px; white-space: nowrap; box-shadow: 0 12px 30px rgba(190, 30, 30, 0.22), inset 0 -2px 0 rgba(217, 45, 32, 0.22); }}
      .di-notch::before, .di-notch::after {{ content: ""; position: absolute; top: 0; width: 20px; height: 20px; pointer-events: none; }}
      .di-notch::before {{ left: -20px; background: radial-gradient(circle at 0 20px, transparent 20px, #f7e7be 20.5px); }}
      .di-notch::after {{ right: -20px; background: radial-gradient(circle at 20px 20px, transparent 20px, #f7e7be 20.5px); }}
      .di-cam {{ display: inline-flex; align-items: center; background: #102530; padding: 0.24rem 0.45rem; border-radius: 99px; }}
      .di-dot {{ width: 7px; height: 7px; border-radius: 50%; background: #5DA698; animation: diPulse 2.1s infinite; }}
      .di-title {{ font-weight: 900; font-size: clamp(0.9rem, 3.6vw, 1.04rem); letter-spacing: -0.3px; color: #103A4A; white-space: nowrap; }}
      .di-extra {{ font-size: 0.78rem; font-weight: 800; color: #D92D20; white-space: nowrap; }}
      @keyframes diPulse {{ 0%,100%{{opacity:1;}} 50%{{opacity:0.5;}} }}
      .st-key-welcome_card {{ background: rgba(93, 166, 152, 0.93) !important; backdrop-filter: blur(18px) !important; border-radius: 26px !important; padding: 1.2rem 1.35rem !important; border: 1.5px solid rgba(255, 253, 247, 0.6) !important; box-shadow: 0 24px 48px rgba(190, 30, 30, 0.22) !important; }}
      .st-key-welcome_card label, .st-key-welcome_card label p {{ color: #FFFDF7 !important; font-weight: 700 !important; font-size: 0.85rem !important; }}
      .st-key-welcome_card [data-testid="stTextInputRootElement"],
      .st-key-welcome_card [data-testid="stSelectbox"] .react-aria-ComboBox [role="group"],
      .st-key-welcome_card [data-baseweb="input"], .st-key-welcome_card [data-baseweb="base-input"],
      .st-key-welcome_card [data-baseweb="select"] > div {{ background: #f7e7be !important; background-color: #f7e7be !important; border: 1.5px solid rgba(217, 45, 32, 0.25) !important; border-radius: 14px !important; }}
      .st-key-welcome_card input, .st-key-welcome_card [data-testid="stSelectbox"] *, .st-key-welcome_card [data-baseweb="select"] * {{ color: #103A4A !important; -webkit-text-fill-color: #103A4A !important; font-weight: 600 !important; background: transparent !important; opacity: 1 !important; }}
      div[data-baseweb="popover"], div[data-baseweb="popover"] ul {{ background: #FFFDF7 !important; color: #103A4A !important; }}
      .st-key-welcome_continue_btn button {{ background: #f7e7be !important; background-color: #f7e7be !important; color: #103A4A !important; border: 2px solid #D92D20 !important; border-radius: 99px !important; font-weight: 800 !important; padding: 0.62rem 1.4rem !important; box-shadow: 0 10px 24px rgba(190, 30, 30, 0.24) !important; }}
      .st-key-welcome_continue_btn button * {{ color: #103A4A !important; -webkit-text-fill-color: #103A4A !important; }}
      .coach-bubble {{ background: rgba(247, 231, 190, 0.96); color: #103A4A; border-radius: 14px; padding: 0.55rem 0.85rem; font-size: 0.82rem; font-weight: 700; border-left: 4px solid #D92D20; margin: 0.35rem 0 0.55rem 0; }}
      .mascot-stage {{ position: relative; display: flex; flex-direction: column; align-items: center; justify-content: flex-end; min-height: 465px; }}
      .coach-spotlight-ring {{ position: absolute; bottom: 8px; width: 320px; height: 72px; border-radius: 50%; border: 2px dashed rgba(217, 45, 32, 0.35); background: radial-gradient(ellipse, rgba(217, 45, 32, 0.24), transparent 76%); }}
      .mascot-cutout {{ position: relative; z-index: 3; height: clamp(410px, 64vh, 530px); width: auto; max-width: 100%; object-fit: contain; filter: drop-shadow(0 20px 30px rgba(185, 28, 28, 0.26)); }}
      @media (max-width: 520px) {{ .di-extra {{ display: none !important; }} [data-testid="stMain"] .block-container {{ padding-top: 3.5rem !important; }} .mascot-stage {{ min-height: 280px; }} .mascot-cutout {{ height: 280px; }} }}
    </style>
    """


def get_theme_tokens(dark: bool) -> dict:
    return (
        {"bg": "#0B0E12", "surface": "#131820", "soft": "#1B222D", "ink": "#F5F2EB", "muted": "#9CAAB8", "accent": "#EF4444", "blue": "#7BC4F6", "green": "#5DA698", "border": "rgba(255,255,255,0.14)", "danger_bg": "rgba(239,68,68,0.11)", "track": "#283240"}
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
      [data-testid="stMain"] .block-container {{ max-width: 1240px !important; padding-top: 3.45rem !important; }}
      [data-testid="stMain"] p, [data-testid="stMain"] span, [data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3, [data-testid="stMain"] label, [data-testid="stSidebar"] * {{ color: {T['ink']} !important; }}
      [data-testid="stHeader"] {{ background: {T['bg']}EC !important; backdrop-filter: blur(8px); border-bottom: 1px solid {T['border']}; }}
      [data-testid="stHeader"] [data-testid="stAppDeployButton"] span, [data-testid="stHeader"] button {{ color: {T['ink']} !important; }}
      [data-testid="stExpandSidebarButton"], [data-testid="collapsedControl"] button {{ background: {T['surface']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; border-radius: 8px !important; }}
      [data-testid="stExpandSidebarButton"] *, [data-testid="stExpandSidebarButton"] svg {{ color: {T['ink']} !important; fill: currentColor !important; stroke: currentColor !important; }}
      div[data-baseweb="popover"], div[data-baseweb="popover"] ul {{ background: {T['surface']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; }}
      [data-testid="stBaseButton-primary"], button[kind="primary"] {{ background: {T['accent']} !important; border: none !important; border-radius: 10px !important; }}
      [data-testid="stBaseButton-primary"] *, button[kind="primary"] * {{ color: #FFFDF7 !important; -webkit-text-fill-color: #FFFDF7 !important; font-weight: 700 !important; }}
      [data-testid="stBaseButton-secondary"], button[kind="secondary"], [data-testid="stDownloadButton"] button {{ background: {T['surface']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; border-radius: 10px !important; }}
      [data-testid="stBaseButton-secondary"] *, button[kind="secondary"] * {{ color: {T['ink']} !important; -webkit-text-fill-color: {T['ink']} !important; }}
      [data-testid="stExpander"], [data-testid="stMetric"], [role="dialog"] {{ background: {T['surface']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; border-radius: 12px !important; }}
      [data-testid="stAlert"] {{ background: {T['soft']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; border-left: 4px solid {T['green']} !important; border-radius: 10px !important; }}
      [data-testid="stExpander"] summary, [data-testid="stExpander"] details > summary {{ background: {T['soft']} !important; color: {T['ink']} !important; border-radius: 10px !important; }}
      [data-testid="stAlert"] *, [data-testid="stExpander"] summary * {{ background: transparent !important; color: {T['ink']} !important; }}
      [data-testid="stCode"], [data-testid="stCodeBlock"] {{ background: {T['soft']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; border-radius: 10px !important; }}
      [data-testid="stCode"] pre, [data-testid="stCode"] code {{ background: transparent !important; color: {T['ink']} !important; border: none !important; margin: 0 !important; white-space: pre-wrap !important; word-break: break-word !important; }}
      [data-testid="stCode"] pre *, [data-testid="stCode"] code span {{ color: {T['ink']} !important; background: transparent !important; }}
      [data-testid="stSelectbox"] .react-aria-ComboBox [role="group"], [data-testid="stSelectbox"] [data-baseweb="select"] > div, [data-testid="stTextInputRootElement"], [data-testid="stTextArea"] [data-baseweb="textarea"], [data-testid="stTextArea"] textarea, [data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"] {{ background: {T['surface']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; border-radius: 10px !important; }}
      [data-testid="stSelectbox"] *, [data-testid="stTextInputRootElement"] input, [data-testid="stTextArea"] textarea {{ color: {T['ink']} !important; -webkit-text-fill-color: {T['ink']} !important; opacity: 1 !important; }}
      [data-testid="stElementToolbar"], [data-testid="stElementToolbar"] > div, [data-testid="stElementToolbarButton"], [data-testid="stElementToolbar"] button, .vega-embed summary {{ background: {T['surface']} !important; background-color: {T['surface']} !important; color: {T['ink']} !important; border-color: {T['border']} !important; }}
      [data-testid="stElementToolbar"] svg, .vega-embed summary svg {{ fill: {T['ink']} !important; stroke: {T['ink']} !important; color: {T['ink']} !important; }}
      [data-testid="stToggle"], [data-testid="stToggle"] label, [data-testid="stToggle"] [data-testid="stWidgetLabel"], [data-testid="stToggle"] [data-testid="stMarkdownContainer"] {{ background: transparent !important; border: none !important; }}
      [data-testid="stToggle"] [data-baseweb="switch"] > div:first-child {{ background-color: {T['track']} !important; border: 1.5px solid {T['muted']} !important; }}
      [data-testid="stToggle"] label:has(input:checked) [data-baseweb="switch"] > div:first-child {{ background-color: {T['accent']} !important; border-color: {T['accent']} !important; }}
      [data-testid="stCheckbox"] label[data-rac] > div:first-child, [data-testid="stCheckbox"] label[data-rac] > div:first-child::before, [data-testid="stCheckbox"] label[data-rac] > div:first-child::after, [data-baseweb="checkbox"] > span:first-of-type {{ background: {T['surface']} !important; border: 1.5px solid {T['muted']} !important; box-shadow: none !important; }}
      [data-testid="stCheckbox"][data-selected="true"] label[data-rac] > div:first-child, [data-testid="stCheckbox"] label[data-selected="true"] > div:first-child, [data-baseweb="checkbox"]:has(input:checked) > span:first-of-type {{ background: {T['accent']} !important; border-color: {T['accent']} !important; }}
      [data-testid="stRadio"] label[data-testid="stRadioOption"] > div > div:first-child, [data-testid="stRadio"] [data-baseweb="radio"] > div:first-child {{ background-color: {T['surface']} !important; border: 1.8px solid {T['accent']} !important; }}
      [data-testid="stRadio"] label[data-testid="stRadioOption"] > div > div:first-child > div, [data-testid="stRadio"] [data-baseweb="radio"] > div:first-child > div {{ background-color: transparent !important; }}
      [data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child > div, [data-testid="stRadio"] label:has(input:checked) [data-baseweb="radio"] > div:first-child > div {{ background-color: {T['accent']} !important; }}
      [data-testid="stTabs"] [role="tablist"] {{ flex-wrap: wrap; gap: 6px; }}
      [data-testid="stTabs"] [role="tablist"] button {{ background: transparent !important; color: {T['ink']} !important; font-weight: 700 !important; }}
      .cb-card {{ background: {T['surface']}; border: 1px solid {T['border']}; border-radius: 14px; padding: 0.9rem 1.05rem; margin-bottom: 0.65rem; }}
      .cb-avoid {{ background: {T['danger_bg']}; border: 1px solid rgba(239,68,68,0.36); border-radius: 12px; padding: 0.85rem 1.05rem; margin: 0.5rem 0 0.7rem 0; }}
      .cb-drill {{ display: grid; grid-template-columns: 0.95fr 1.05fr; gap: 12px; background: {T['surface']}; border: 1px solid {T['border']}; border-radius: 12px; padding: 0.78rem 0.95rem; margin-bottom: 0.48rem; }}
      .cb-why {{ background: {T['soft']}; border-radius: 10px; padding: 0.52rem 0.78rem; font-size: 0.85rem; }}
      .cb-tag {{ display: inline-block; padding: 2px 9px; border-radius: 99px; font-size: 0.74rem; font-weight: 700; background: {T['soft']}; border: 1px solid {T['border']}; margin-right: 6px; }}
      .cb-xp {{ display: inline-block; padding: 3px 10px; border-radius: 99px; font-size: 0.75rem; font-weight: 800; background: rgba(93,166,152,0.18); color: {T['green']} !important; border: 1px solid {T['green']}; }}
      .cb-kicker {{ font-size: 0.71rem; font-weight: 800; letter-spacing: 0.7px; text-transform: uppercase; color: {T['accent']} !important; }}
      .cb-tbl {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
      .cb-tbl th, .cb-tbl td {{ padding: 0.48rem 0.6rem; border-bottom: 1px solid {T['border']}; text-align: left; vertical-align: top; }}
      @media (max-width: 820px) {{ [data-testid="stMain"] .block-container {{ padding-top: 3.3rem !important; }} .cb-drill {{ grid-template-columns: 1fr !important; }} }}
    </style>
    """


def inject_sa_menu_sync():
    render_html("""
    <script>(function(){
      const w = document.querySelector('[data-testid="stApp"]') ? window : window.parent;
      const d = w.document;
      if (w.__saMenuSync) return; w.__saMenuSync = true;
      d.addEventListener("click", function(ev){
        if (!ev.isTrusted || !ev.target || !ev.target.closest) return;
        if (!ev.target.closest('[data-testid="stMainMenuPopover"], [role="dialog"], div[data-baseweb="popover"]')) return;
        const txt = (ev.target.innerText || "").trim();
        const want = txt === "Dark" ? true : txt === "Light" ? false : (txt === "System" || txt === "Use system setting") ? !!(w.matchMedia && w.matchMedia("(prefers-color-scheme: dark)").matches) : null;
        if (want === null) return;
        setTimeout(function(){
          for (const inp of d.querySelectorAll('[data-testid="stToggle"] input[type="checkbox"], input[role="switch"]')) {
            const box = inp.closest('[data-testid="stToggle"]');
            if (box && (box.innerText || "").includes("Dark Mode") && Boolean(inp.checked) !== want) { inp.click(); break; }
          }
        }, 80);
      }, true);
    })();</script>
    """)


# ------------------------------------------------------------------------------
# BACKEND ENGINE: OPEN-METEO HYDRATION, GOOGLE-GENAI 429/503 RETRY & CHARTS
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
    # Store live keys strictly in gitignored .streamlit/secrets.toml or Streamlit Cloud Secrets.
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
    inj_txt = ", ".join(athlete["injuries"]) if athlete["injuries"] else "None (Healthy)"
    alg_txt = ", ".join(athlete["allergies"]) if athlete["allergies"] else "None"
    wx_txt = f"{weather['city']}: {weather['temp_c']} C, {weather['humidity']}% humidity" if weather else "Standard moderate climate"
    sys_msg = (
        f"You are CoachBot AI acting as '{athlete['tone']}'. Use plain, supportive language for youth athletes. "
        "Never prescribe max adult lifts or ignore allergies/injuries. "
        "Intersect multiple injuries cleanly so ZERO recommended exercises load ANY injured joint. Return ONLY raw valid JSON."
    )
    chart_hint = '7 objects [{"label":"Mon","value":6},...]' if prompt_cfg["chart"] == "intensity" else '3 objects [{"label":"Carbohydrates","value":55},{"label":"Protein","value":25},{"label":"Healthy Fats","value":20}]'
    user_msg = (
        f"<ATHLETE_PROFILE>\nName: {athlete['name'] or 'Athlete'} (Age {athlete['age']})\nSport: {athlete['sport']} | Position: {athlete['position']}\n"
        f"Injuries: {inj_txt} | Stage: {athlete.get('pain_stage', 'Clear')}\nIntensity: {athlete['intensity']} | Style: {athlete.get('style', 'Conditioning')} | Tier: {athlete['resource']}\n"
        f"Diet: {athlete['diet']} | Calories: {athlete['calories']} | Allergies: {alg_txt}\nGoal: {athlete['goal']} | Climate: {wx_txt}\n</ATHLETE_PROFILE>\n"
        f"<TASK_SPEC>\nFeature: {prompt_cfg['id']} — {prompt_cfg['title']}\nObjective: {prompt_cfg['instruction']}\nNotes: {custom_note.strip() or 'Standard positional focus'}\n</TASK_SPEC>\n"
        f"<OUTPUT_JSON>\n{{\"summary\":\"...\",\"position_fit_why\":\"...\",\"grassroots_fallback\":\"...\",\"avoid_movements\":[\"...\"],\"warmup\":[\"...\"],\"main_drills\":[\"Action — Why it helps...\"],\"cooldown_fuel\":[\"...\"],\"weekly_plan\":[{{\"Day\":\"Mon\",\"Session\":\"...\",\"Focus\":\"...\",\"Safety Note\":\"...\"}}],\"chart_data\":{chart_hint},\"safety_note\":\"Stop if pain >= 3/10.\"}}\n</OUTPUT_JSON>"
    )
    return sys_msg, user_msg


def _extract_json(raw_text: str) -> dict:
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE | re.MULTILINE)
    s, e = txt.find("{"), txt.rfind("}")
    return json.loads(txt[s : e + 1] if (s != -1 and e != -1) else txt)


def call_gemini_coach(sys_msg: str, user_msg: str, model_name: str, temp: float, top_p: float, top_k: int, api_key: str, model_pool: list[str] | None = None) -> tuple[dict | None, dict]:
    t0 = time.perf_counter()
    tried = [model_name] + [m for m in (model_pool or ACTIVE_MODELS) if m != model_name]
    err = ""
    for cand in tried:
        if genai_modern is not None:
            client = genai_modern.Client(api_key=api_key)
            for attempt in range(3):
                for use_samp in (True, False):
                    try:
                        kw = {"system_instruction": sys_msg, "response_mime_type": "application/json"}
                        if use_samp:
                            kw.update({"temperature": float(temp), "top_p": float(top_p), "top_k": int(top_k)})
                        resp = client.models.generate_content(model=cand, contents=user_msg, config=genai_types.GenerateContentConfig(**kw))
                        raw = getattr(resp, "text", "") or ""
                        if raw.strip():
                            return _extract_json(raw), {"model": cand, "latency_ms": int((time.perf_counter() - t0) * 1000), "status": "OK (google-genai)", "error": "", "raw_text": raw}
                    except Exception as exc:
                        err = f"{cand}: {exc}"
                        code = getattr(exc, "code", None)
                        if (genai_errors and isinstance(exc, genai_errors.APIError) and code in (429, 503)) or code in (429, 503) or any(x in err for x in ("429", "503", "UNAVAILABLE")):
                            time.sleep(2 ** attempt)
                            break
                        if use_samp and any(w in err.lower() for w in ("temperature", "top_p", "top_k", "unsupported")):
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
                    raw = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                    return _extract_json(raw), {"model": cand, "latency_ms": int((time.perf_counter() - t0) * 1000), "status": "OK (REST)", "error": "", "raw_text": raw}
                err = f"{cand} HTTP {r.status_code}"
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
    fig, ax = plt.subplots(figsize=(6.0, 2.3), dpi=130)
    fig.patch.set_facecolor(T["surface"])
    ax.set_facecolor(T["surface"])
    labels = [str(r.get("label", ""))[:12] for r in chart_rows][:7]
    vals = [float(r.get("value", 0)) for r in chart_rows[:7]]
    ax.bar(labels, vals, color=[T["green"], T["blue"], T["accent"], T["green"], T["blue"], T["accent"], T["green"]][: len(labels)], width=0.5)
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
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=34)
        .encode(
            x=alt.X("label:N", sort=None, title="Day" if chart_type != "macros" else "Macronutrient"),
            y=alt.Y("value:Q", title="Macro %" if chart_type == "macros" else "Load (1-10)", scale=alt.Scale(domain=[0, 100] if chart_type == "macros" else [0, 10])),
            color=alt.Color("label:N", legend=None, scale=alt.Scale(range=[T["green"], T["blue"], T["accent"], T["green"], T["blue"], T["accent"], T["green"]])),
            tooltip=["label:N", "value:Q"],
        )
        .properties(height=210, background="transparent")
        .configure_axis(labelColor=T["ink"], titleColor=T["muted"], gridColor=T["border"], domain=False)
        .configure_view(stroke=None)
    )
    st.altair_chart(chart, width="stretch", theme=None)
    st.caption("Green: Prep/Recovery | Blue: Speed/Skill IQ | Red: Peak Game Focus" if chart_type != "macros" else "Daily Fuel Split (%) calibrated to your calorie goal and allergen filters")


def award_badge(name: str):
    if name not in st.session_state.unlocked_badges:
        st.session_state.unlocked_badges.append(name)


def xp_tier(xp: int) -> tuple[str, int]:
    if xp >= 120:
        return "Level 3 · Captain", 100
    if xp >= 50:
        return "Level 2 · Contender", int(((xp - 50) / 70) * 100)
    return "Level 1 · Rookie", int((xp / 50) * 100)


@st.dialog("Edit Full Athlete Profile & Safety Shields")
def open_profile_dialog():
    a = st.session_state.athlete
    c1, c2 = st.columns(2)
    name_v = c1.text_input("Athlete Name", value=a["name"])
    age_v = c2.number_input("Age (yrs)", 10, 25, int(a["age"]), 1)
    sport_v = c1.selectbox("Sport", list(SPORTS_POSITIONS.keys()), index=list(SPORTS_POSITIONS.keys()).index(a["sport"]))
    pos_opts = SPORTS_POSITIONS[sport_v]
    pos_v = c2.selectbox("Position", pos_opts, index=pos_opts.index(a["position"]) if a["position"] in pos_opts else 0)
    inj_v = st.multiselect("Active Injuries (Zero-Load Safety Shield)", INJURY_OPTIONS, default=[i for i in a["injuries"] if i in INJURY_OPTIONS])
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
    if st.button("Save & Refresh My Session", type="primary", width="stretch"):
        a.update({"name": name_v.strip() or "Athlete", "age": int(age_v), "sport": sport_v, "position": pos_v, "injuries": inj_v, "pain_stage": stage_v, "style": style_v, "intensity": int_v, "resource": res_v, "diet": diet_v, "calories": cal_v, "allergies": alg_v, "goal": goal_v, "tone": tone_v})
        cfg = next(c for c in COACH_PROMPTS if c["id"] == st.session_state.selected_prompt_id)
        st.session_state.last_result = build_offline_benchmark(cfg, a)
        st.rerun()


@st.fragment
def render_timer_widget(title_lbl: str, secs: int):
    render_html(f"""
    <div style="display:flex; align-items:center; justify-content:space-between; gap:8px; margin-top:6px; padding:7px 10px; border-radius:10px; background:rgba(93,166,152,0.16); border:1px solid rgba(93,166,152,0.4);">
      <div><strong id="cb-t-disp" style="font-size:1.05rem;">{secs}s</strong> <span style="font-size:0.78rem; opacity:0.8;">{html.escape(title_lbl)}</span></div>
      <button id="cb-start-btn" type="button" style="border:none; border-radius:8px; padding:4px 10px; background:#D92D20; color:#FFF; font-weight:700; font-size:0.8rem; cursor:pointer;">Start {secs}s</button>
    </div>
    <script>(function(){{
      const b=document.getElementById('cb-start-btn'), d=document.getElementById('cb-t-disp');
      if(!b||!d) return;
      b.addEventListener('click', function(){{ if(window.__cbInt) clearInterval(window.__cbInt); let s={secs}; d.textContent=s+'s'; window.__cbInt=setInterval(function(){{ s--; d.textContent=s>0?(s+'s'):'Done!'; if(s<=0) clearInterval(window.__cbInt); }}, 1000); }});
    }})();</script>
    """)
    if st.button("Complete Timer (+15 XP)", key="btn_timer_xp", width="stretch", disabled=st.session_state.warmup_xp_done):
        st.session_state.warmup_xp_done = True
        st.session_state.xp += 15
        award_badge("Timer Finisher")
        st.toast("+15 XP earned! Timer Finisher unlocked.")
        st.rerun()


# ------------------------------------------------------------------------------
# SCREEN 0: CLARITY-FIRST WELCOME (POSITION + GEAR + INJURY SHIELD + MASCOT)
# ------------------------------------------------------------------------------

if not st.session_state.onboarded:
    st.markdown(get_welcome_css(load_welcome_backdrop_uri()), unsafe_allow_html=True)
    w_sp = st.session_state.get("w_sport_sel") or st.session_state.athlete["sport"]
    w_inj_live = st.session_state.get("w_inj_sel") or "None (Healthy)"
    badge_txt = f"{w_sp} · {'Shield: ' + w_inj_live if w_inj_live != 'None (Healthy)' else 'Full-Clear Ready'}"
    st.markdown(f'<div class="di-notch-host"><div class="di-notch"><span class="di-cam"><span class="di-dot"></span></span><span class="di-title">Welcome to Coach AI</span><span class="di-extra">{html.escape(badge_txt)}</span></div></div>', unsafe_allow_html=True)

    c_left, c_right = st.columns([0.96, 1.15], gap="large")
    with c_left:
        with st.container(key="welcome_card"):
            render_html("<div style='color:#FFFDF7; font-size:1.15rem; font-weight:900;'>Your Personal Position &amp; Injury-Safe Coach</div><div style='color:#F7E7BE; font-size:0.83rem; margin-bottom:0.55rem;'>Zero gym required. Get drills, injury shields, hydration &amp; match meals tuned to how you actually play.</div>")
            r1a, r1b = st.columns(2, gap="small")
            w_name = r1a.text_input("1. Your Name", value=st.session_state.athlete["name"], placeholder="Enter your name")
            w_sport = r1b.selectbox("2. Sport", list(SPORTS_POSITIONS.keys()), index=list(SPORTS_POSITIONS.keys()).index(w_sp), key="w_sport_sel")
            r2a, r2b = st.columns(2, gap="small")
            w_pos = r2a.selectbox("3. Position", SPORTS_POSITIONS[w_sport], index=SPORTS_POSITIONS[w_sport].index(st.session_state.athlete["position"]) if st.session_state.athlete["position"] in SPORTS_POSITIONS[w_sport] else 0)
            w_gear = r2b.selectbox("4. Equipment Access", RESOURCE_TIERS)
            r3a, r3b = st.columns(2, gap="small")
            w_inj = r3a.selectbox("5. Any Pain / Injury Today?", ["None (Healthy)"] + INJURY_OPTIONS, key="w_inj_sel")
            w_goal = r3b.selectbox("6. Main Goal", GOALS_LIST, index=GOALS_LIST.index("Post-Injury Safe Recovery" if w_inj != "None (Healthy)" else st.session_state.athlete["goal"]))
            injs_init = [] if w_inj == "None (Healthy)" else [w_inj]
            shield_note = f"Injury Shield ON for {w_inj}: all high-impact loads blocked automatically." if injs_init else f"{w_pos} · {w_sport} ready on {w_gear.split('(')[0].strip()}."
            render_html(f'<div class="coach-bubble">{html.escape(shield_note)}</div>')
            if st.button("Start Today's Session →", key="welcome_continue_btn", width="stretch"):
                p_start = next(c for c in COACH_PROMPTS if c["id"] == ("P02" if injs_init else "P01"))
                st.session_state.athlete.update({"name": w_name.strip() or "Athlete", "sport": w_sport, "position": w_pos, "resource": w_gear, "injuries": injs_init, "pain_stage": PAIN_STAGES[2] if injs_init else PAIN_STAGES[0], "goal": w_goal})
                st.session_state.active_pillar = p_start["pillar"]
                st.session_state.selected_prompt_id = p_start["id"]
                st.session_state.last_result = build_offline_benchmark(p_start, st.session_state.athlete)
                sys_m, usr_m = build_coachbot_prompt(st.session_state.athlete, p_start, "", None)
                st.session_state.last_compiled_prompt = f"[SYSTEM]\n{sys_m}\n\n[USER]\n{usr_m}"
                st.session_state.last_meta = {"model": "Today's Starter Playbook", "prompt_cfg": p_start, "raw_text": json.dumps(st.session_state.last_result, indent=2)}
                st.session_state.onboarded = True
                st.rerun()
    with c_right:
        mascot_markup, _ = load_mascot_media_html()
        st.markdown(f'<div class="mascot-stage">{mascot_markup}<div class="coach-spotlight-ring"></div></div>', unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# SCREEN 1: IMPACTFUL GAMIFIED ATHLETE WORKSPACE (FULL-WIDTH 5-CARD DECK)
# ------------------------------------------------------------------------------

else:
    ctx_t = getattr(getattr(getattr(st, "context", None), "theme", None), "type", None)
    if ctx_t in ("light", "dark") and ctx_t != st.session_state.get("_ctx_t"):
        st.session_state._ctx_t = ctx_t
        st.session_state.dark_theme = ctx_t == "dark"
    is_dark = bool(st.session_state.dark_theme)
    T = get_theme_tokens(is_dark)
    st.markdown(get_dashboard_css(is_dark), unsafe_allow_html=True)
    inject_sa_menu_sync()
    if st.session_state.get("toast_msg"):
        st.toast(st.session_state.pop("toast_msg"))
    athlete = st.session_state.athlete

    with st.sidebar:
        st.markdown(f"### {html.escape(athlete['name'] or 'Athlete')}")
        st.caption(f"{athlete['sport']} · {athlete['position']} · {athlete['age']} yrs")
        if st.button("Edit Full Profile & Allergies", width="stretch"):
            open_profile_dialog()
        if st.button("Back to Welcome Screen", width="stretch"):
            st.session_state.onboarded = False
            st.rerun()
        st.divider()
        with st.expander("Gemini API Key Override", expanded=False):
            st.text_input("GEMINI_API_KEY", type="password", key="api_key_override", placeholder="Reads Secrets / .env cleanly")
            st.caption("Keep keys private. Revoke test keys after grading.")
        if st.button("Reset XP, Water & Logs", width="stretch"):
            st.session_state.update({"run_logs": [], "xp": 0, "xp_plan_awarded": False, "completed_drills": [], "warmup_xp_done": False, "water_ml": 0, "unlocked_badges": []})
            st.rerun()

    api_key = resolve_api_key()
    lvl_txt, lvl_pct = xp_tier(st.session_state.xp)

    h_l, h_r = st.columns([2.4, 1.3], gap="medium")
    with h_l:
        sh_lbl = f"Shield Active: {' + '.join(athlete['injuries'])}" if athlete["injuries"] else "Healthy · Full Clear Shield"
        sh_col = T["accent"] if athlete["injuries"] else T["green"]
        b_html = "".join(f'<span class="cb-xp">{html.escape(b)}</span> ' for b in st.session_state.unlocked_badges)
        render_html(f"""
        <div>
          <div class="cb-kicker">COACHBOT AI · POSITION &amp; INJURY-SAFE LOCKER</div>
          <div style="font-size:1.38rem; font-weight:900; letter-spacing:-0.4px;">{html.escape(athlete['name'] or 'Athlete')} · {html.escape(athlete['sport'])} ({html.escape(athlete['position'])})</div>
          <div style="margin-top:0.25rem; display:flex; flex-wrap:wrap; gap:6px; align-items:center;">
            <span class="cb-tag" style="color:{sh_col} !important; border-color:{sh_col};">{html.escape(sh_lbl)}</span>
            <span class="cb-tag">{html.escape(athlete['resource'].split('(')[0].strip())}</span>
            <span class="cb-xp">{html.escape(lvl_txt)} — {st.session_state.xp} XP</span>
            {b_html}
          </div>
        </div>
        """)
    with h_r:
        rc1, rc2 = st.columns([1.2, 1.0], gap="small")
        if rc1.button("Edit Profile", type="primary", width="stretch"):
            open_profile_dialog()
        rc2.toggle("Dark Mode", key="dark_theme")
        st.progress(max(lvl_pct, 4) if st.session_state.xp else 0)

    tab_today, tab_tools, tab_eval = st.tabs(["Today's Training", "Match-Day Check-In & Hydration", "Prompt & Tuning Lab"])
    prompt_map = {p["id"]: p for p in COACH_PROMPTS}

    # --------------------------------------------------------------------------
    # TAB 1: FULL-WIDTH 5-CARD 3D DECK + INSTANT PLAYBOOK + INTERACTIVE QUESTS
    # --------------------------------------------------------------------------
    with tab_today:
        deck_cols = st.columns(5, gap="small")
        for idx, card in enumerate(PILLAR_DECK):
            sel = st.session_state.active_pillar == card["key"]
            uri = pillar_icon_uri(card["icon"], 84)
            with deck_cols[idx]:
                render_html(f'<div style="display:flex; align-items:center; gap:10px; padding:8px 10px; border-radius:12px; background:{T["soft"] if sel else T["surface"]}; border:2px solid {T["accent"] if sel else T["border"]};"><img src="{uri}" style="width:38px; height:38px; object-fit:contain; flex-shrink:0;"/><div style="min-width:0;"><div style="font-size:0.86rem; font-weight:800; line-height:1.15; white-space:nowrap;">{html.escape(card["key"])}</div><div style="font-size:0.72rem; opacity:0.78; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{html.escape(card["sub"])}</div></div></div>')
                if st.button("✓ Active" if sel else "Open", key=f"pil_btn_{card['key']}", width="stretch"):
                    st.session_state.active_pillar = card["key"]
                    st.session_state.selected_prompt_id = card["prompt_ids"][0]
                    st.rerun()

        cur_deck = next(c for c in PILLAR_DECK if c["key"] == st.session_state.active_pillar)
        m_ids = cur_deck["prompt_ids"]
        if st.session_state.selected_prompt_id not in m_ids:
            st.session_state.selected_prompt_id = m_ids[0]
        m_lbls = {pid: prompt_map[pid]["plain_mode"] for pid in m_ids}

        c_mode, c_note, c_act = st.columns([1.25, 1.45, 1.15], gap="small")
        picked_pid = c_mode.radio("Focus Mode", m_ids, index=m_ids.index(st.session_state.selected_prompt_id), format_func=lambda pid, _m=m_lbls: _m[pid], horizontal=True, key=f"mode_{cur_deck['key']}")
        st.session_state.selected_prompt_id = picked_pid
        active_p = prompt_map[picked_pid]
        custom_note = c_note.text_input("Anything hurting or match this week?", key="custom_note_input", placeholder="e.g., Match in 3 days, mild right knee tightness...")
        with c_act:
            st.markdown("<div style='height:1.55rem;'></div>", unsafe_allow_html=True)
            b1, b2 = st.columns(2, gap="small")
            do_gen = b1.button("Generate AI Plan", key="btn_generate_plan", type="primary", width="stretch")
            do_prev = b2.button("Try Sample Plan", key="btn_preview_sample", width="stretch")

        u_temp = float(st.session_state.get("lab_temp", 0.25 if athlete["injuries"] else active_p["temp"]))
        u_top_p = float(st.session_state.get("lab_top_p", active_p["top_p"]))
        u_top_k = int(st.session_state.get("lab_top_k", 40))
        u_model = st.session_state.get("lab_model", ACTIVE_MODELS[0])

        if do_prev:
            sys_m, usr_m = build_coachbot_prompt(athlete, active_p, custom_note, st.session_state.weather_ctx)
            st.session_state.last_compiled_prompt = f"[SYSTEM]\n{sys_m}\n\n[USER]\n{usr_m}"
            st.session_state.last_result = build_offline_benchmark(active_p, athlete)
            st.session_state.last_meta = {"model": "Sample Playbook", "prompt_cfg": active_p, "raw_text": json.dumps(st.session_state.last_result, indent=2)}
            st.session_state.completed_drills = []
            if not st.session_state.xp_plan_awarded:
                st.session_state.xp += 25
                st.session_state.xp_plan_awarded = True
                if athlete["injuries"]:
                    award_badge("Injury Smart")
                if active_p["chart"] == "macros":
                    award_badge("Fuel Smart")
            st.rerun()

        if do_gen:
            if not api_key:
                st.error("Add GEMINI_API_KEY in Sidebar or Secrets for live AI generation — use 'Try Sample Plan' anytime.")
            else:
                sys_m, usr_m = build_coachbot_prompt(athlete, active_p, custom_note, st.session_state.weather_ctx)
                st.session_state.last_compiled_prompt = f"[SYSTEM]\n{sys_m}\n\n[USER]\n{usr_m}"
                with st.spinner(f"CoachBot building {athlete['position']} session on {u_model}..."):
                    res_d, meta = call_gemini_coach(sys_m, usr_m, u_model, u_temp, u_top_p, u_top_k, api_key, ACTIVE_MODELS)
                st.session_state.run_logs.insert(0, {"Time": datetime.now().strftime("%H:%M:%S"), "Workflow": active_p["id"], "Sport": athlete["sport"], "Position": athlete["position"], "Injuries": ", ".join(athlete["injuries"]) or "None", "Model": meta["model"], "Temp": u_temp, "Latency_ms": meta["latency_ms"], "Status": meta["status"], "Rating": "-"})
                if res_d is not None:
                    st.session_state.last_result = res_d
                    st.session_state.last_meta = {**meta, "prompt_cfg": active_p}
                    st.session_state.completed_drills = []
                    st.session_state.xp += 25
                    if athlete["injuries"]:
                        award_badge("Injury Smart")
                    if active_p["chart"] == "macros":
                        award_badge("Fuel Smart")
                    st.rerun()
                else:
                    st.error(f"Gemini error ({meta['error']}). Logged cleanly in Prompt & Tuning Lab.")

        res = st.session_state.last_result or build_offline_benchmark(active_p, athlete)
        meta = st.session_state.last_meta or {"model": "Ready Starter Session", "prompt_cfg": active_p}
        p_used = meta.get("prompt_cfg", active_p)

        avoids = res.get("avoid_movements") or []
        if avoids:
            render_html(f'<div class="cb-avoid"><div class="cb-kicker">DO NOT PERFORM TODAY · SAFETY SHIELD</div><ul style="margin:0.28rem 0 0 1.15rem; font-size:0.87rem;">{"".join(f"<li>{html.escape(str(x))}</li>" for x in avoids)}</ul></div>')

        b_left, b_mid, b_right = st.columns([1.05, 1.05, 0.95], gap="small")
        b_left.markdown(f'<div class="cb-card" style="height:100%;"><div style="display:flex; gap:8px; align-items:center;"><img src="{pillar_icon_uri("tactics_3d.png", 60)}" width="26"/><strong>Why This Fits {html.escape(athlete["position"])}</strong></div><div style="font-size:0.85rem; margin-top:0.35rem;">{html.escape(str(res.get("position_fit_why","")))}</div></div>', unsafe_allow_html=True)
        b_mid.markdown(f'<div class="cb-card" style="height:100%;"><div style="display:flex; gap:8px; align-items:center;"><img src="{pillar_icon_uri("workout_3d.png", 60)}" width="26"/><strong>No-Gym Field Swap</strong></div><div style="font-size:0.85rem; margin-top:0.35rem;">{html.escape(str(res.get("grassroots_fallback","")))}</div></div>', unsafe_allow_html=True)
        with b_right:
            st.markdown(f"**Session Timer ({html.escape(p_used['plain_mode'])})**")
            render_timer_widget(p_used["plain_mode"], 90 if p_used["id"] in ("P06", "P08") else 60)

        drills = res.get("main_drills") or []
        done_cnt = sum(1 for i in range(len(drills)) if i in st.session_state.completed_drills)
        st.markdown(f"**Today's Drill Quests ({done_cnt} / {len(drills)} Done)**")
        st.progress(done_cnt / max(len(drills), 1))
        for idx, raw_d in enumerate(drills):
            act, why = str(raw_d).split("—", 1) if "—" in str(raw_d) else (str(raw_d), f"Tuned for {athlete['position']}.")
            is_done = idx in st.session_state.completed_drills
            qc1, qc2 = st.columns([4.6, 0.9], gap="small")
            qc1.markdown(f'<div class="cb-drill" style="opacity:{"0.72" if is_done else "1.0"};"><div><span class="cb-tag">Quest 0{idx+1}</span><strong>{html.escape(act.strip())}</strong></div><div class="cb-why"><strong>Why:</strong> {html.escape(why.strip())}</div></div>', unsafe_allow_html=True)
            if qc2.button("✓ Done" if is_done else "+10 XP", key=f"qbtn_{idx}", width="stretch"):
                if not is_done:
                    st.session_state.completed_drills.append(idx)
                    st.session_state.xp += 10
                    if len(st.session_state.completed_drills) >= 3:
                        award_badge("Drill Finisher")
                    st.rerun()

        w1, w2 = st.columns(2, gap="small")
        w1.markdown(f'<div class="cb-card"><div class="cb-kicker">WARM-UP &amp; PREP</div><ul style="margin:0.35rem 0 0 1.1rem; font-size:0.86rem;">{"".join(f"<li>{html.escape(str(x))}</li>" for x in res.get("warmup", []))}</ul></div>', unsafe_allow_html=True)
        w2.markdown(f'<div class="cb-card"><div class="cb-kicker">COOLDOWN &amp; ALLERGY-SAFE FUEL</div><ul style="margin:0.35rem 0 0 1.1rem; font-size:0.86rem;">{"".join(f"<li>{html.escape(str(x))}</li>" for x in res.get("cooldown_fuel", []))}</ul></div>', unsafe_allow_html=True)

        sch_l, sch_r = st.columns([1.25, 1.0], gap="medium")
        with sch_l:
            weekly = res.get("weekly_plan") or []
            if weekly:
                keys = list(weekly[0].keys())
                th = "".join(f"<th>{html.escape(k.replace('Safety_Cue','Safety Note'))}</th>" for k in keys)
                trs = "".join("<tr>" + "".join(f"<td>{html.escape(str(r.get(k,'')))}</td>" for k in keys) + "</tr>" for r in weekly)
                render_html(f'<div class="cb-card" style="overflow-x:auto;"><div class="cb-kicker" style="margin-bottom:0.3rem;">7-DAY POSITION SCHEDULE</div><table class="cb-tbl"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>')
        with sch_r:
            render_coach_altair(res.get("chart_data") or [], p_used["chart"], is_dark)
        st.info(res.get("safety_note", "Stop if sharp pain >=3/10."))

    # --------------------------------------------------------------------------
    # TAB 2: PRACTICAL MATCH-DAY PAIN CHECK-IN & LIVE WEATHER HYDRATION TRACKER
    # --------------------------------------------------------------------------
    with tab_tools:
        t_left, t_right = st.columns(2, gap="large")
        with t_left:
            st.markdown("### Quick Pain & Safe-to-Play Check")
            pain_val = st.slider("How does the joint or body feel right now? (0 = Fresh, 10 = Sharp Pain)", 0, 10, 2 if athlete["injuries"] else 0)
            if pain_val <= 2:
                st.success(f"Green Light ({pain_val}/10): Cleared for today's controlled {athlete['position']} quests cleanly.")
            elif pain_val <= 4:
                st.warning(f"Amber Caution ({pain_val}/10): Skip sprints & jumps — switch Today's Training to Safe Rehab mode.")
            else:
                st.error(f"Red Stop ({pain_val}/10): Stop active drills now, ice/rest cleanly, and consult a physiotherapist.")

            st.markdown("### Earned Achievements & Playbook Export")
            b_list = ["Injury Smart", "Fuel Smart", "Timer Finisher", "Drill Finisher", "Hydrated Pro"]
            render_html(" ".join(f'<span class="{"cb-xp" if b in st.session_state.unlocked_badges else "cb-tag"}">{html.escape(b)} {"✓" if b in st.session_state.unlocked_badges else ""}</span>' for b in b_list))
            md_doc = "\n".join([f"# CoachBot Plan ({athlete['sport']} · {athlete['position']})", str(res.get("summary", "")), *[f"- {d}" for d in res.get("main_drills", [])]])
            st.download_button("Download Today's Playbook (.md)", md_doc, file_name="coachbot_playbook.md", mime="text/markdown", width="stretch")

        with t_right:
            st.markdown("### Match Heat Hydration Calculator (Open-Meteo)")
            city_in = st.text_input("Enter your field / training city", placeholder="e.g., Mumbai, Tamale, Manchester, Toronto")
            if city_in.strip():
                st.session_state.weather_ctx = fetch_weather_open_meteo(city_in)
            wx = st.session_state.weather_ctx
            need_ml = 1500
            if wx:
                temp_c = float(wx.get("temp_c") or 24)
                need_ml = 2200 if temp_c >= 30 else 1800 if temp_c >= 23 else 1500
                st.info(f"**{wx['city']}** — {temp_c}°C · {wx.get('humidity')}% Humidity -> Target **{need_ml} ml** fluids today + 1 pinch sea salt & half lemon per bottle.")
            else:
                st.caption("Default moderate climate target: **1,500 ml** match fluids (pre-game 400ml, halftime 250ml, recovery 850ml).")

            st.metric("Water Logged Today", f"{st.session_state.water_ml} / {need_ml} ml")
            st.progress(min(st.session_state.water_ml / max(need_ml, 1), 1.0))
            if st.button("+250 ml Water Bottle Drank (+5 XP)", width="stretch"):
                st.session_state.water_ml += 250
                st.session_state.xp += 5
                if st.session_state.water_ml >= 750:
                    award_badge("Hydrated Pro")
                st.toast("+250 ml logged! +5 XP earned.")
                st.rerun()

    # --------------------------------------------------------------------------
    # TAB 3: PROMPT & TUNING LAB (10 WORKFLOWS, EDGE CASES, RAW JSON, TELEMETRY)
    # --------------------------------------------------------------------------
    with tab_eval:
        e1, e2 = st.columns([1.25, 1.0], gap="medium")
        pr_pick = e1.selectbox("Load Benchmark Athlete Preset -> Studio", ["Custom Athlete"] + list(EVAL_PRESETS.keys()))
        if e1.button("Apply Preset to Today's Training", width="stretch") and pr_pick != "Custom Athlete":
            st.session_state["_pending_eval_preset"] = pr_pick
            st.rerun()
        with e2:
            m1, m2 = st.columns(2, gap="small")
            m1.selectbox("Gemini Model", ACTIVE_MODELS, index=0, key="lab_model")
            m2.slider("Temperature", 0.10, 0.95, 0.25 if athlete["injuries"] else 0.30, 0.05, key="lab_temp")
            m3, m4 = st.columns(2, gap="small")
            m3.slider("Top-P", 0.70, 1.00, 0.88, 0.02, key="lab_top_p")
            m4.slider("Top-K", 10, 60, 40, 5, key="lab_top_k")

        view_mode = st.radio("Inspect Generated Output", ["Before vs. After Diff", "Prompt, Raw Gemini Output & JSON"], horizontal=True)
        if view_mode == "Before vs. After Diff":
            d1, d2 = st.columns(2, gap="small")
            d1.markdown("**Before (Generic Unstructured Advice)**")
            d1.info("Drink water, do sprints and pushups three times a week, eat healthy meals, and stop if anything hurts.")
            d2.markdown("**After (Position & Injury-Safe Playbook)**")
            d2.success("\n\n".join(f"- {d}" for d in res.get("main_drills", [])))
        else:
            if st.session_state.last_meta.get("raw_text"):
                st.code(st.session_state.last_meta["raw_text"], language="json")
            st.code(st.session_state.last_compiled_prompt or build_coachbot_prompt(athlete, active_p, custom_note, st.session_state.weather_ctx)[1], language="markdown")

        p_rows = "".join(f"<tr><td><strong>{p['id']}</strong></td><td>{html.escape(p['pillar'])}</td><td>{html.escape(p['title'])}</td><td>{p['temp']}</td><td>{p['top_p']}</td></tr>" for p in COACH_PROMPTS)
        evo_rows = "".join(f"<tr><td><strong>{v}</strong></td><td>{f}</td><td>{r}</td></tr>" for v, f, r in [
            ("v1 (Raw sentence)", "Suggested lunges despite knee strain; missed position splits", "XML Athlete Profile + Youth Coach Persona"),
            ("v2 (Role + limits)", "Multi-injury combinations leaked skipping/overhead work", "Strict joint-intersection lock + Temp 0.25"),
            ("v3 (Interactive Locker)", "Added Do-Not-Perform shield, 1-tap timer, pain meter & quests", "100% injury separation across P01-P10 & Edge Cases"),
        ])
        edge_rows = "".join(f"<tr><td><strong>{a}</strong></td><td>{b}</td><td>{c}</td></tr>" for a, b, c in [
            ("Football: Goalkeeper vs. Striker", "Lateral diving footwork, wrist stabilization & box reads", "10m explosive burst cuts & finishing agility"),
            ("Cricket: Fast Bowler vs. Batter", "Shields lumbar spine & front landing knee impact", "Rotational forearm-wrist endurance & reaction eye"),
            ("Compound Edge: Ankle + Shoulder + Allergies", "Zero hops AND zero overhead push simultaneously", "Removes whey, milk, paneer & peanuts across all meals"),
            ("Ambiguous Slang Input", "'coach my knee hurts match tmrw help win'", "Triggers conservative T=0.25 shield & seated film prep"),
        ])
        render_html(f'<div class="cb-card" style="overflow-x:auto;"><div class="cb-kicker" style="margin-bottom:0.3rem;">POSITIONAL SPECIALIZATION &amp; COMPOUND EDGE SUITE</div><table class="cb-tbl"><thead><tr><th>Validation Case</th><th>Constraint / Branch A</th><th>Adaptation / Branch B</th></tr></thead><tbody>{edge_rows}</tbody></table></div>')
        render_html(f'<div class="cb-card" style="overflow-x:auto;"><div class="cb-kicker" style="margin-bottom:0.3rem;">ALL 10 BRIEF WORKFLOWS (P01-P10)</div><table class="cb-tbl"><thead><tr><th>ID</th><th>Deck</th><th>Brief Feature Title</th><th>Temp</th><th>Top-P</th></tr></thead><tbody>{p_rows}</tbody></table></div>')
        render_html(f'<div class="cb-card" style="overflow-x:auto;"><div class="cb-kicker" style="margin-bottom:0.3rem;">PROMPT EVOLUTION (V1 -&gt; V2 -&gt; V3)</div><table class="cb-tbl"><thead><tr><th>Version</th><th>Failure Observed</th><th>Fix Verified</th></tr></thead><tbody>{evo_rows}</tbody></table></div>')

        r1, r2, r3 = st.columns([1.2, 0.9, 1.0], gap="small")
        rating = r1.select_slider("Coach / PE Usability Rating", [1, 2, 3, 4, 5], value=5)
        role_v = r2.selectbox("Role", ["Youth Athlete", "PE Teacher", "Team Coach"])
        if r3.button("Log Rating -> CSV", width="stretch") and st.session_state.run_logs:
            st.session_state.run_logs[0]["Rating"] = f"{rating}/5 ({role_v})"
            st.toast(f"Logged {rating}/5 ({role_v}).")

        if st.session_state.run_logs:
            df_l = pd.DataFrame(st.session_state.run_logs)
            st.download_button("Export Session Telemetry (.csv)", df_l.to_csv(index=False), file_name="coachbot_telemetry.csv", mime="text/csv")
        else:
            st.info("Clean session (0 live Gemini queries logged). Press 'Generate AI Plan' in Today's Training to record latency.")
