import base64, hashlib, html, io, json, os, re, time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import altair as alt
import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from PIL import Image

try:
    from google import genai as genai_modern
    from google.genai import errors as genai_errors, types as genai_types
except Exception:
    genai_modern = genai_errors = genai_types = None

load_dotenv()

APP_DIR = Path(__file__).resolve().parent
MASCOT_DIR, BG_DIR, ICON_3D_DIR = APP_DIR / "assets" / "mascot", APP_DIR / "assets" / "bg", APP_DIR / "assets" / "3d"

st.set_page_config(page_title="CoachBot AI · NextGen Sports Lab", page_icon="🏅", layout="wide", initial_sidebar_state="collapsed")


def render_html(markup: str) -> None:
    st.html("\n".join(line.strip() for line in markup.splitlines() if line.strip()))


def svg_img(svg: str, w: int | None = None, h: int | None = None, alt_txt: str = "", cls: str = "") -> str:
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    sz = (f' width="{w}"' if w else "") + (f' height="{h}"' if h else "") + (f' class="{cls}"' if cls else "")
    return f'<img src="data:image/svg+xml;base64,{b64}" alt="{html.escape(alt_txt)}"{sz} style="display:block;max-width:100%;height:auto;"/>'


# ------------------------------------------------------------------------------
# DOMAIN CATALOG & 10+ CUSTOMIZABLE WORKFLOWS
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
GOAL_SHORT = {"Post-Injury Safe Recovery": "Injury-Safe Recovery", "Build Stamina & Match Fitness": "Match Stamina & Fitness", "Tactical IQ & Game Strategy": "Tactical IQ & Strategy", "Youth Sports Nutrition & Hydration": "Nutrition & Hydration", "Explosive Speed & Agility": "Speed & Agility", "Tournament Mental Readiness": "Mental Readiness"}
RESOURCE_TIERS = ["Zero-Equipment Grassroots (Pitch / Home)", "School Field + Cones / Resistance Bands", "Full Gym + Pool Access"]
TIER_SHORT = {"Zero-Equipment Grassroots (Pitch / Home)": "Pitch / Home · No Gear", "School Field + Cones / Resistance Bands": "School Field + Bands", "Full Gym + Pool Access": "Full Gym + Pool"}
DIET_TYPES = ["Balanced Traditional", "Vegetarian", "Non-Vegetarian", "Eggetarian", "Vegan"]
CALORIE_GOALS = ["Recovery Maintenance (~1,900-2,200 kcal)", "Match Stamina Fueling (~2,300-2,600 kcal)", "Active Growth & Strength (~2,700-3,100 kcal)"]
INTENSITIES = ["Low / Recovery", "Moderate Skill Build", "High / Tournament Prep"]
COACH_TONES = ["Supportive Youth Mentor", "Match-Day Tactician", "Structured Rehab Specialist"]

ACTIVE_MODELS = ["gemini-3-flash-preview", "gemini-3.1-flash-lite-preview", "gemini-3.1-flash-lite"]

COACH_PROMPTS = [
    {"id": "P01", "pillar": "Conditioning", "plain_mode": "Position Workout", "tag": "Prep / Core", "title": "Position Full-Body Workout Plan", "temp": 0.30, "top_p": 0.88, "top_k": 40, "chart": "intensity", "instruction": "Build a 7-day position-specific strength, stamina, and agility schedule calibrated to sport biomechanics and available gear."},
    {"id": "P02", "pillar": "Safe Rehab", "plain_mode": "Safe Recovery", "tag": "Rest / Rehab", "title": "Multi-Injury Safe Recovery Schedule", "temp": 0.25, "top_p": 0.85, "top_k": 30, "chart": "intensity", "instruction": "Build a pain-free 7-day recovery routine intersecting ALL active injuries so ZERO drills load any flagged joint."},
    {"id": "P03", "pillar": "Tactics IQ", "plain_mode": "Game Tactics", "tag": "Skill & IQ", "title": "Positional Tactical Coaching & Skill Tips", "temp": 0.70, "top_p": 0.92, "top_k": 40, "chart": "intensity", "instruction": "Deliver 3 match-winning positional triggers, spatial scanning cues, and solo/partner tactical drills."},
    {"id": "P04", "pillar": "Fuel & Water", "plain_mode": "7-Day Meal Plan", "tag": "Fueling", "title": "7-Day Athlete Nutrition Guide", "temp": 0.65, "top_p": 0.92, "top_k": 40, "chart": "macros", "instruction": "Build an affordable 7-day youth meal guide honoring exact diet, calorie goal, and ZERO listed allergens."},
    {"id": "P05", "pillar": "Safe Rehab", "plain_mode": "Warm-Up & Cooldown", "tag": "Rest / Rehab", "title": "Personalized Warm-Up & Cooldown", "temp": 0.30, "top_p": 0.88, "top_k": 35, "chart": "intensity", "instruction": "Create a timed 15-min dynamic warm-up and 10-min positional cooldown guarding high-load joints."},
    {"id": "P06", "pillar": "Match Mindset", "plain_mode": "Tournament Focus", "tag": "Skill & IQ", "title": "Tournament Mental Focus Routine", "temp": 0.75, "top_p": 0.95, "top_k": 40, "chart": "intensity", "instruction": "Design night-before wind-down, pre-whistle breath reset, and 10-second mistake recovery routine."},
    {"id": "P07", "pillar": "Fuel & Water", "plain_mode": "Heat Hydration", "tag": "Hydration", "title": "Match Hydration & Electrolyte Plan", "temp": 0.40, "top_p": 0.90, "top_k": 35, "chart": "macros", "instruction": "Prescribe pre-match, halftime, and recovery fluid + natural home electrolyte mix tuned to ambient heat."},
    {"id": "P08", "pillar": "Match Mindset", "plain_mode": "90s Visualization", "tag": "Skill & IQ", "title": "Pre-Match Sensory Visualization Script", "temp": 0.80, "top_p": 0.95, "top_k": 40, "chart": "intensity", "instruction": "Write a 90-second first-person pre-match sensory rehearsal anchoring 3 decisive positional scenarios."},
    {"id": "P09", "pillar": "Tactics IQ", "plain_mode": "Decision Drills", "tag": "Skill & IQ", "title": "Positional Decision-Making Drills", "temp": 0.60, "top_p": 0.92, "top_k": 40, "chart": "intensity", "instruction": "Build 4 perception-action scanning and split-second decision drills runnable solo or with 1 partner."},
    {"id": "P10", "pillar": "Conditioning", "plain_mode": "Mobility Flow", "tag": "Rest / Rehab", "title": "Post-Injury ROM & Mobility Progression", "temp": 0.25, "top_p": 0.85, "top_k": 30, "chart": "intensity", "instruction": "Outline controlled articular rotations and gentle range work strictly capped at <=2/10 pain."},
]

PILLAR_DECK = [
    {"key": "Conditioning", "icon": "workout_3d.png", "sub": "Strength & ROM"},
    {"key": "Safe Rehab", "icon": "rehab_3d.png", "sub": "Injury Shield"},
    {"key": "Tactics IQ", "icon": "tactics_3d.png", "sub": "Smart Moves"},
    {"key": "Fuel & Water", "icon": "nutrition_3d.png", "sub": "Meals & Heat"},
    {"key": "Match Mindset", "icon": "mindset_3d.png", "sub": "Calm & Focus"},
]

EVAL_PRESETS = {
    "Cricket Fast Bowler (Knee Strain)": {"name": "Aarav", "age": 17, "sport": "Cricket", "position": "Right-Arm Fast Bowler", "injuries": ["Knee Strain"], "pain_stage": PAIN_STAGES[2], "intensity": INTENSITIES[0], "style": TRAINING_STYLES[1], "resource": RESOURCE_TIERS[1], "diet": DIET_TYPES[1], "calories": CALORIE_GOALS[1], "allergies": [], "goal": GOALS_LIST[0], "about_me": "Right knee aches after hard concrete bowling; veg hostel meals.", "prompt_id": "P02", "note": "Avoid high-impact lunges; build hamstring & lumbar resilience."},
    "14yo Female Midfielder (Tournament)": {"name": "Maya", "age": 14, "sport": "Football", "position": "Midfielder", "injuries": [], "pain_stage": PAIN_STAGES[0], "intensity": INTENSITIES[2], "style": TRAINING_STYLES[0], "resource": RESOURCE_TIERS[0], "diet": DIET_TYPES[2], "calories": CALORIE_GOALS[1], "allergies": [], "goal": GOALS_LIST[1], "about_me": "School exams until Friday; prefers 20-min morning pitch sessions.", "prompt_id": "P01", "note": "3-day school tournament; repeat stamina & hydration."},
    "Jordan Multi-Injury (Edge Case)": {"name": "Jordan", "age": 16, "sport": "Basketball", "position": "Point Guard", "injuries": ["Ankle Sprain", "Shoulder Impingement"], "pain_stage": PAIN_STAGES[1], "intensity": INTENSITIES[0], "style": TRAINING_STYLES[1], "resource": RESOURCE_TIERS[0], "diet": DIET_TYPES[4], "calories": CALORIE_GOALS[0], "allergies": ["Dairy / Lactose", "Peanuts / Tree Nuts"], "goal": GOALS_LIST[0], "about_me": "Hates burpees; needs strictly seated, joint-safe options.", "prompt_id": "P02", "note": "Simultaneous ankle sprain + shoulder impingement + vegan dairy/nut exclusions."},
    "Kwame Goalkeeper (Position Contrast)": {"name": "Kwame", "age": 15, "sport": "Football", "position": "Goalkeeper", "injuries": ["Wrist / Finger Caution"], "pain_stage": PAIN_STAGES[3], "intensity": INTENSITIES[1], "style": TRAINING_STYLES[2], "resource": RESOURCE_TIERS[0], "diet": DIET_TYPES[0], "calories": CALORIE_GOALS[2], "allergies": [], "goal": GOALS_LIST[4], "about_me": "Training on bumpy grass field without goalkeeper mats.", "prompt_id": "P03", "note": "Lateral diving footwork and finger-safe distribution."},
}


def get_active_workflows() -> list[dict]:
    ov, cu = st.session_state.get("workflow_overrides", {}), st.session_state.get("custom_workflows", [])
    return [{**p, **ov.get(p["id"], {})} for p in COACH_PROMPTS] + [dict(c) for c in cu]


def reset_workflow_by_id(pid: str) -> None:
    st.session_state.workflow_overrides.pop(pid, None)
    st.session_state.custom_workflows = [c for c in st.session_state.custom_workflows if c["id"] != pid]
    st.session_state.cust_rev = int(st.session_state.get("cust_rev", 0)) + 1
    for k in [k for k in st.session_state if k.startswith(("ed_lbl_", "ed_inst_", "ed_t_", "ed_p_", "ed_k_", "cust_pick_id_"))]:
        st.session_state.pop(k, None)


def drill_uid(routine_id: str, drill_text: str) -> str:
    return f"{routine_id}:{hashlib.md5(drill_text.encode('utf-8')).hexdigest()[:8]}"


def build_offline_benchmark(prompt_cfg: dict, athlete: dict) -> dict:
    pos, sport = athlete["position"], athlete["sport"]
    injs = list(athlete["injuries"])
    inj_txt, alg_txt = ", ".join(injs) or "None", ", ".join(athlete["allergies"])
    has_inj = bool(injs) or "Acute" in athlete.get("pain_stage", "") or int(st.session_state.get("pain_level", 0)) >= 5
    low_inj = any(k in " ".join(injs).lower() for k in ("ankle", "knee", "shin", "hamstring", "back"))
    up_inj = any(k in " ".join(injs).lower() for k in ("shoulder", "wrist"))
    is_macro = prompt_cfg.get("chart") == "macros"

    avoids = []
    if low_inj:
        avoids.append(f"No jumps, hops, sprinting, or sudden cuts ({inj_txt})")
    if up_inj:
        avoids.append("No overhead presses, explosive pushes, or heavy hand loads")
    if not avoids and has_inj:
        avoids.append(f"No ballistic or impact loading ({inj_txt})")
    if not avoids:
        avoids.extend(["Skip cold static holds before sprint speed", "No energy drinks or excess caffeine"])
    avoids.append("No max 1RM adult lifts")
    if athlete["allergies"]:
        avoids.append(f"Zero {alg_txt}")

    if has_inj:
        warmup = ["4 min seated diaphragm breathing (4s in / 6s out)", "Pain-free neck, finger, and uninjured-side posture sweeps", "Slow non-weight-bearing glide <=1/10 pain" if low_inj else "Sub-shoulder supported pendulum swings (2 x 20s)"]
        drills = [
            f"Seated {sport} Film & Vision Scan (~8 min · Safe) — Trains {pos} read speed with zero joint load",
            "Chair/Floor Iso-Hold Posture Reset (~6 min · Safe) — Protects both ankle and shoulder safely" if (low_inj and up_inj) else f"Supported Iso-Hold for {pos} (~8 min · Safe) — Maintains readiness pain-free",
            f"Seated Shadow {sport} Decision Flow (~10 min · Light) — Sharpens timing well below pain limits",
            "Nasal Recovery & Range Flush (~6 min · Rest) — Eases stiffness safely",
        ]
        sat_row = {"Day": "Sat", "Session": f"Zero-Impact {sport} Video Tactics & Film", "Focus": "Rest / Rehab", "Safety Note": f"Rest {inj_txt}"}
        pos_why = f"Tuned for {pos} read speed in {sport} while isolating {inj_txt} ({athlete['pain_stage']}) with zero ballistic shock."
        swap = "Run cleanly with a flat chair, folded towel, and grass or bedroom floor."
    else:
        warmup = [f"5 min easy jog + rhythm prep for {pos} ({sport})", "Ankle, hip & thoracic circles (2 x 8)", "Split-stance balance sticks (2 x 10s)"]
        drills = [
            f"{prompt_cfg['plain_mode']} Primary Block (~12 min · Core) — Builds {pos} repeat match stamina cleanly",
            "Single-Leg Deceleration Control (~8 min · Shield) — Guards knee & ankle on sharp turns",
            f"Tempo {sport} Scanning & Pass Trigger (~10 min · IQ) — Speeds match choices under light fatigue",
            "Anti-Rotation Core + Posture Hold (~6 min · Power) — Transfers speed cleanly into sprints",
        ]
        sat_row = {"Day": "Sat", "Session": f"{sport} Scrimmage / Match Load", "Focus": "Load", "Safety Note": "Hydrate 400ml early"}
        pos_why = f"Matches {pos} acceleration and deceleration patterns in {sport} while guarding youth growth plates."
        swap = "Use two shoes/water bottles as cones on any open turf or courtyard."

    fuel_rule = f", excluding {alg_txt}" if athlete["allergies"] else ", allergen-free youth balance"
    return {
        "summary": f"{prompt_cfg['plain_mode']} tailored for {athlete['name'] or 'Athlete'} ({sport} · {pos}) using {TIER_SHORT.get(athlete['resource'], athlete['resource'])}.",
        "position_fit_why": pos_why,
        "grassroots_fallback": swap,
        "avoid_movements": avoids,
        "warmup": warmup,
        "main_drills": drills,
        "cooldown_fuel": ["3 min calm nasal walk + stretch", "450 ml cool water + pinch of salt & lemon", f"{athlete['diet']} recovery plate ({athlete['calories']}{fuel_rule})"],
        "weekly_plan": [
            {"Day": "Mon", "Session": f"{pos} {'Safe Reset' if has_inj else 'Core Block'}", "Focus": "Rest / Rehab" if has_inj else "Prep / Core", "Safety Note": "Pain <= 1/10 cap" if has_inj else "Clean form"},
            {"Day": "Tue", "Session": "Gentle Mobility & Joint Care", "Focus": "Rest / Rehab", "Safety Note": f"Protect: {inj_txt}"},
            {"Day": "Wed", "Session": "Tactical Scanning & Decision IQ", "Focus": "Skill & IQ", "Safety Note": "Zero strain"},
            {"Day": "Thu", "Session": "Restorative Walk & Hydration Reset" if has_inj else "Easy Aerobic Flush Walk", "Focus": "Rest / Rehab", "Safety Note": "Steady breath"},
            {"Day": "Fri", "Session": "Pre-Match Calm & Focus Cueing", "Focus": "Skill & IQ", "Safety Note": "90s full rest"},
            sat_row,
            {"Day": "Sun", "Session": "Rest Day, Sleep & Meal Prep", "Focus": "Rest / Rehab", "Safety Note": "8.5h youth sleep"},
        ],
        "chart_data": (
            [{"label": "Carbohydrates", "value": 55, "Focus": "Load"}, {"label": "Protein", "value": 25, "Focus": "Skill & IQ"}, {"label": "Healthy Fats", "value": 20, "Focus": "Prep / Core"}]
            if is_macro else [
                {"label": "Mon", "value": 3 if has_inj else 6, "Focus": "Rest / Rehab" if has_inj else "Prep / Core"},
                {"label": "Tue", "value": 2 if has_inj else 4, "Focus": "Rest / Rehab"},
                {"label": "Wed", "value": 3 if has_inj else 7, "Focus": "Skill & IQ"},
                {"label": "Thu", "value": 2 if has_inj else 3, "Focus": "Rest / Rehab"},
                {"label": "Fri", "value": 3 if has_inj else 5, "Focus": "Skill & IQ"},
                {"label": "Sat", "value": 2 if has_inj else 8, "Focus": "Rest / Rehab" if has_inj else "Load"},
                {"label": "Sun", "value": 1 if has_inj else 2, "Focus": "Rest / Rehab"},
            ]
        ),
        "safety_note": "Stop immediately if sharp joint pain reaches >=3/10 and check with a physiotherapist or coach.",
    }


def adapt_offline_fallback(cur_plan: dict, athlete: dict, note: str) -> dict:
    updated = json.loads(json.dumps(cur_plan))
    low = note.lower()
    if any(w in low for w in ("pain", "hurt", "lighter", "easy", "sore")):
        updated["summary"] = f"Adapted Lighter Shield Mode for {athlete['name'] or 'Athlete'}."
        updated["main_drills"] = [f"Gentle Seat/Floor Reset (~6 min · Pain <=1/10) — {athlete['position']} joint unload", *cur_plan.get("main_drills", [])[:3]]
        updated["chart_data"] = [{"label": r["label"], "value": min(int(r["value"]), 3), "Focus": "Rest / Rehab"} for r in cur_plan.get("chart_data", [])]
    elif any(w in low for w in ("meal", "rice", "dal", "food", "eat")):
        alg = ", ".join(athlete["allergies"]) or "no listed allergens"
        updated["cooldown_fuel"] = [f"Home Dal & Rice / Roti Recovery Bowl (zero {alg})", "450 ml lemon-salt water or coconut water", "1 seasonal fruit + soaked legumes"]
    else:
        updated["grassroots_fallback"] = f"Updated per request ('{note[:55]}'): zero-equipment courtyard/chair setup verified safe."
    return updated


DEFAULTS = {
    "onboarded": False,
    "dark_theme": False,
    "athlete": {"name": "", "age": 15, "sport": "Football", "position": "Midfielder", "injuries": [], "pain_stage": PAIN_STAGES[0], "intensity": INTENSITIES[1], "style": TRAINING_STYLES[0], "resource": RESOURCE_TIERS[0], "diet": DIET_TYPES[0], "calories": CALORIE_GOALS[1], "allergies": [], "goal": GOALS_LIST[0], "tone": COACH_TONES[0], "about_me": ""},
    "active_pillar": "Conditioning",
    "selected_prompt_id": "P01",
    "custom_note_input": "",
    "workflow_overrides": {},
    "custom_workflows": [],
    "cust_rev": 0,
    "run_logs": [],
    "last_result": None,
    "last_meta": {},
    "weather_ctx": None,
    "api_key_override": "",
    "xp": 0,
    "xp_plan_awarded": False,
    "completed_quests": [],
    "warmup_xp_done": False,
    "water_ml": 0,
    "pain_level": 0,
    "unlocked_badges": [],
    "coach_bubble": "",
    "adapt_history": [],
}
for _k, _v in DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v.copy() if isinstance(_v, (dict, list)) else _v


def export_locker_json() -> str:
    return json.dumps({k: st.session_state[k] for k in ("onboarded", "athlete", "active_pillar", "selected_prompt_id", "workflow_overrides", "custom_workflows", "xp", "water_ml", "pain_level", "completed_quests", "unlocked_badges")}, indent=2)


def sync_local_storage() -> None:
    if st.session_state.get("onboarded"):
        payload = json.dumps(export_locker_json())
        components.html(f"<script>try{{window.parent.localStorage.setItem('coachbot_locker_v1',{payload});}}catch(e){{}}</script>", height=0)


def apply_preset(pk: str) -> None:
    if pk not in EVAL_PRESETS:
        return
    p = EVAL_PRESETS[pk]
    st.session_state.athlete.update({k: list(p[k]) if isinstance(p[k], list) else p[k] for k in ("name", "age", "sport", "position", "injuries", "pain_stage", "intensity", "style", "resource", "diet", "calories", "allergies", "goal", "about_me")})
    st.session_state.selected_prompt_id = p["prompt_id"]
    wf = next((w for w in get_active_workflows() if w["id"] == p["prompt_id"]), get_active_workflows()[0])
    st.session_state.active_pillar = wf["pillar"]
    st.session_state.custom_note_input = p["note"]
    st.session_state.pain_level = 5 if "Acute" in p["pain_stage"] else 2 if p["injuries"] else 0
    st.session_state.last_result = build_offline_benchmark(wf, st.session_state.athlete)
    st.session_state.last_meta = {"model": "Starter Session", "prompt_cfg": wf, "raw_text": json.dumps(st.session_state.last_result, indent=2)}
    st.session_state.completed_quests = []
    st.session_state.adapt_history = []
    st.session_state.coach_bubble = f"Loaded {p['name']} ({p['sport']} · {p['position']}). Memory & Safety Shield active!"
    st.session_state.toast_msg = f"Loaded {pk}."


if st.session_state.get("_pending_eval_preset"):
    apply_preset(st.session_state.pop("_pending_eval_preset"))


# ------------------------------------------------------------------------------
# CACHED MEDIA & BASE64 SVG BUILDERS (NEVER STRIPPED BY STREAMLIT SANITIZER)
# ------------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def asset_uri(folder: str, filename: str, px: int = 84) -> str:
    p = APP_DIR / "assets" / folder / filename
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
def load_coach_png_fallback_uri(max_h: int = 820) -> str:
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
    fb = load_coach_png_fallback_uri(820)
    err = f' onerror="this.onerror=null;this.src=\'{fb}\';"' if fb else ""
    if (MASCOT_DIR / "mascot_wave.webp").is_file():
        b64 = base64.b64encode((MASCOT_DIR / "mascot_wave.webp").read_bytes()).decode("ascii")
        return f'<img src="data:image/webp;base64,{b64}"{err} class="mascot-cutout" alt="CoachBot 3D Coach waving"/>', "webp"
    if fb:
        return f'<img src="{fb}" class="mascot-cutout" alt="CoachBot 3D Coach"/>', "png"
    return '<div style="font-weight:800;color:#0F1B24;">CoachBot 3D</div>', "svg"


def get_theme_tokens(dark: bool) -> dict:
    return (
        {"bg": "#0F1B24", "surface": "#162632", "soft": "#1D3242", "ink": "#F4F1EA", "muted": "#A3B6C4", "accent": "#EF4444", "blue": "#7BC4F6", "sky_bg": "#13293A", "green": "#5DA698", "amber": "#F59E0B", "slate": "#94A3B8", "border": "rgba(255,255,255,0.14)", "danger_bg": "rgba(239,68,68,0.14)", "amber_bg": "rgba(245,158,11,0.16)", "ok_bg": "rgba(93,166,152,0.18)", "track": "#283E4F"}
        if dark else
        {"bg": "#FAF7F0", "surface": "#FFFDF7", "soft": "#F3EDE0", "ink": "#0F1B24", "muted": "#4A6170", "accent": "#D92D20", "blue": "#0284C7", "sky_bg": "#E0F2FE", "green": "#2E7D6F", "amber": "#D97706", "slate": "#64748B", "border": "rgba(15,27,36,0.12)", "danger_bg": "rgba(217,45,32,0.09)", "amber_bg": "rgba(217,119,6,0.12)", "ok_bg": "rgba(46,125,111,0.12)", "track": "#CBD5E1"}
    )


def svg_body_shield(injuries: list[str], dark: bool) -> str:
    txt, T = " ".join(injuries).lower(), get_theme_tokens(dark)
    c_sh, c_bk, c_wr, c_kn, c_an = ("#D92D20" if k in txt else T["green"] for k in ("shoulder", "back", "wrist", "knee", "ankle"))
    if "hamstring" in txt or "shin" in txt:
        c_kn = "#D92D20"
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 110 130" width="96" height="114">
      <circle cx="55" cy="18" r="10" fill="{T['soft']}" stroke="{T['ink']}" stroke-width="2"/>
      <rect x="40" y="31" width="30" height="40" rx="8" fill="{T['soft']}" stroke="{c_bk}" stroke-width="2.5"/>
      <line x1="25" y1="36" x2="22" y2="68" stroke="{c_sh}" stroke-width="5" stroke-linecap="round"/>
      <line x1="85" y1="36" x2="88" y2="68" stroke="{c_sh}" stroke-width="5" stroke-linecap="round"/>
      <line x1="46" y1="73" x2="43" y2="115" stroke="{T['muted']}" stroke-width="6" stroke-linecap="round"/>
      <line x1="64" y1="73" x2="67" y2="115" stroke="{T['muted']}" stroke-width="6" stroke-linecap="round"/>
      <circle cx="38" cy="35" r="5.5" fill="{c_sh}"/><circle cx="72" cy="35" r="5.5" fill="{c_sh}"/>
      <circle cx="22" cy="69" r="5" fill="{c_wr}"/><circle cx="88" cy="69" r="5" fill="{c_wr}"/>
      <circle cx="44" cy="94" r="5.5" fill="{c_kn}"/><circle cx="66" cy="94" r="5.5" fill="{c_kn}"/>
      <circle cx="43" cy="116" r="5" fill="{c_an}"/><circle cx="67" cy="116" r="5" fill="{c_an}"/>
    </svg>"""


def svg_sport_zone(sport: str, pos: str, dark: bool) -> str:
    T, p = get_theme_tokens(dark), pos.lower()
    zx, zy, zw, zh = (76, 20, 48, 60) if any(k in p for k in ("mid", "all", "spin")) else (122, 20, 54, 60) if any(k in p for k in ("strik", "batter", "sprint")) else (18, 22, 40, 56)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100" width="180" height="90">
      <rect x="4" y="4" width="192" height="92" rx="10" fill="{T['soft']}" stroke="{T['muted']}" stroke-width="1.6"/>
      <line x1="100" y1="4" x2="100" y2="96" stroke="{T['muted']}" stroke-width="1.2" stroke-dasharray="4 3"/>
      <circle cx="100" cy="50" r="16" fill="none" stroke="{T['muted']}" stroke-width="1.2"/>
      <rect x="{zx}" y="{zy}" width="{zw}" height="{zh}" rx="8" fill="#5DA698" fill-opacity="0.28" stroke="#5DA698" stroke-width="2"/>
      <text x="100" y="52" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="800" fill="{T['ink']}">{html.escape(pos[:20])}</text>
      <text x="100" y="88" text-anchor="middle" font-family="sans-serif" font-size="8.5" font-weight="700" fill="{T['muted']}">{html.escape(sport)} Active Zone</text>
    </svg>"""


def svg_water_bottle(ml: int, target_ml: int, dark: bool) -> str:
    T = get_theme_tokens(dark)
    pct = min(max(ml / max(target_ml, 1), 0.0), 1.0)
    fill_h = int(pct * 96)
    fill_y = 124 - fill_h
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 142" width="96" height="142">
      <rect x="35" y="4" width="26" height="13" rx="3" fill="{T['green']}"/>
      <path d="M25 22 Q48 16 71 22 L76 38 L76 124 Q76 134 65 134 L31 134 Q20 134 20 124 L20 38 Z" fill="{T['soft']}" stroke="{T['muted']}" stroke-width="2.2"/>
      <clipPath id="btl"><rect x="22" y="26" width="52" height="104" rx="8"/></clipPath>
      <g clip-path="url(#btl)"><rect x="20" y="{fill_y}" width="56" height="{fill_h+14}" fill="#0284C7" fill-opacity="0.88"/><rect x="20" y="{fill_y}" width="56" height="5" fill="#7BC4F6"/></g>
      <text x="48" y="83" text-anchor="middle" font-family="sans-serif" font-size="14" font-weight="900" fill="{'#FFF' if pct > 0.42 else T['ink']}">{int(pct*100)}%</text>
    </svg>"""


def svg_xp_ring(pct: int, dark: bool) -> str:
    T, dash = get_theme_tokens(dark), round((pct / 100) * 150.8, 1)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 60 60" width="58" height="58">
      <circle cx="30" cy="30" r="24" fill="none" stroke="{T['track']}" stroke-width="6"/>
      <circle cx="30" cy="30" r="24" fill="none" stroke="{T['green']}" stroke-width="6" stroke-dasharray="{dash} 150.8" stroke-linecap="round" transform="rotate(-90 30 30)"/>
      <text x="30" y="34" text-anchor="middle" font-family="sans-serif" font-size="11.5" font-weight="900" fill="{T['ink']}">{pct}%</text>
    </svg>"""


def svg_trophy_crest(unlocked: bool, color: str, dark: bool) -> str:
    fill = color if unlocked else ("#334155" if dark else "#CBD5E1")
    rim = "#FFFDF7" if unlocked else ("#64748B" if dark else "#94A3B8")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36" width="34" height="34">
      <path d="M18 3 L30 8 V18 C30 25 24 30 18 33 C12 30 6 25 6 18 V8 Z" fill="{fill}" stroke="{rim}" stroke-width="1.8"/>
      <path d="M13 18 L16.5 21.5 L23 14.5" fill="none" stroke="{rim}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" opacity="{'1' if unlocked else '0.35'}"/>
    </svg>"""


# ------------------------------------------------------------------------------
# THEME-SAFE CSS (ZERO BLACK TRACKS, UNIFIED 3D PILLAR BUTTONS, AAA CONTRAST)
# ------------------------------------------------------------------------------


def get_welcome_css(backdrop_uri: str) -> str:
    bg_rule = (
        f"background: linear-gradient(180deg, rgba(123,196,246,0.18) 0%, rgba(123,196,246,0.06) 55%, rgba(247,231,190,0.24) 100%), url('{backdrop_uri}') center bottom / cover no-repeat, #7BC4F6 !important;"
        if backdrop_uri else "background: linear-gradient(155deg, #7BC4F6 0%, #98D6FA 60%, #CBEAFB 100%) !important;"
    )
    return f"""<style>
      :root, [data-testid="stAppViewContainer"], [data-testid="stApp"] {{ color-scheme: light !important; }}
      [data-testid="stAppViewContainer"], [data-testid="stApp"], [data-testid="stMain"] {{ {bg_rule} color: #0F1B24 !important; }}
      [data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="collapsedControl"] {{ display: none !important; }}
      [data-testid="stMain"] .block-container {{ max-width: 1180px !important; padding-top: 3.6rem !important; padding-bottom: 1rem !important; }}
      .di-notch-host {{ position: fixed; top: 0; left: 50%; transform: translateX(-50%); z-index: 9999; display: flex; justify-content: center; max-width: 96vw; }}
      .di-notch {{ position: relative; display: inline-flex; align-items: center; gap: 10px; background: #F7E7BE; color: #0F1B24; padding: 0.48rem 1.35rem 0.58rem 1.2rem; border-radius: 0 0 24px 24px; white-space: nowrap; box-shadow: 0 10px 26px rgba(15, 27, 36, 0.14); }}
      .di-cam {{ display: inline-flex; align-items: center; background: #0F1B24; padding: 0.22rem 0.44rem; border-radius: 99px; }}
      .di-dot {{ width: 7px; height: 7px; border-radius: 50%; background: #5DA698; }}
      .di-title {{ font-weight: 900; font-size: clamp(0.9rem, 3.6vw, 1.02rem); color: #0F1B24; }}
      .di-extra {{ font-size: 0.77rem; font-weight: 800; color: #D92D20; }}
      .st-key-welcome_card {{ background: #FFFDF7 !important; border-radius: 24px !important; padding: 1.35rem 1.45rem !important; border: 1.5px solid rgba(93, 166, 152, 0.55) !important; box-shadow: 0 18px 42px rgba(15, 27, 36, 0.12) !important; }}
      .st-key-welcome_card label, .st-key-welcome_card [data-testid="stWidgetLabel"], .st-key-welcome_card [data-testid="stWidgetLabel"] p, .st-key-welcome_card [data-testid="stWidgetLabel"] span {{ color: #0F1B24 !important; -webkit-text-fill-color: #0F1B24 !important; font-weight: 700 !important; font-size: 0.84rem !important; }}
      .st-key-welcome_card [data-testid="stTextInputRootElement"], .st-key-welcome_card [data-testid="stSelectbox"] .react-aria-ComboBox [role="group"], .st-key-welcome_card [data-baseweb="input"], .st-key-welcome_card [data-baseweb="select"] > div, .st-key-welcome_card [data-baseweb="textarea"] {{ background: #F7E7BE !important; border: 1px solid rgba(15, 27, 36, 0.16) !important; border-radius: 12px !important; }}
      .st-key-welcome_card input, .st-key-welcome_card textarea, .st-key-welcome_card [data-testid="stSelectbox"] *, .st-key-welcome_card [data-baseweb="select"] * {{ color: #0F1B24 !important; -webkit-text-fill-color: #0F1B24 !important; font-weight: 600 !important; background: transparent !important; opacity: 1 !important; }}
      .st-key-welcome_card [data-testid="stExpander"] {{ background: #FAF7F0 !important; border: 1px solid rgba(15,27,36,0.12) !important; border-radius: 12px !important; }}
      .st-key-welcome_card [data-testid="stExpander"] summary * {{ color: #0F1B24 !important; -webkit-text-fill-color: #0F1B24 !important; }}
      div[data-baseweb="popover"], div[data-baseweb="popover"] ul, [role="listbox"] {{ background: #FFFDF7 !important; color: #0F1B24 !important; border: 1px solid rgba(15,27,36,0.14) !important; }}
      div[data-baseweb="popover"] li, [role="option"] {{ color: #0F1B24 !important; background: #FFFDF7 !important; }}
      .st-key-welcome_continue_btn button {{ background: #D92D20 !important; border: none !important; border-radius: 99px !important; font-weight: 800 !important; padding: 0.65rem 1.4rem !important; box-shadow: 0 10px 24px rgba(217, 45, 32, 0.28) !important; }}
      .st-key-welcome_continue_btn button * {{ color: #FFFDF7 !important; -webkit-text-fill-color: #FFFDF7 !important; }}
      .ed-crumb {{ font-size: 0.71rem; font-weight: 800; letter-spacing: 0.05em; text-transform: uppercase; color: #2E7D6F; margin: 0.25rem 0 0.7rem 0; }}
      .ready-status-pill {{ background: #E0F2FE; color: #0F1B24; border-radius: 10px; padding: 0.48rem 0.8rem; font-size: 0.81rem; font-weight: 700; margin: 0.35rem 0 0.5rem 0; }}
      .mascot-stage {{ position: relative; display: flex; flex-direction: column; align-items: center; justify-content: flex-end; min-height: 440px; }}
      .mascot-cutout {{ height: clamp(360px, 58vh, 500px); width: auto; max-width: 100%; object-fit: contain; filter: drop-shadow(0 18px 28px rgba(15, 27, 36, 0.18)); }}
      .mobile-coach-hero {{ display: none; }}
      @media (max-width: 520px) {{ .di-extra {{ display: none !important; }} .mascot-stage {{ display: none !important; }} .mobile-coach-hero {{ display: flex; justify-content: center; margin-bottom: 0.4rem; }} .mobile-coach-hero img {{ height: 155px; width: auto; object-fit: contain; }} [data-testid="stMain"] .block-container {{ padding-top: 3.1rem !important; }} }}
    </style>"""


def get_dashboard_css(dark: bool) -> str:
    T = get_theme_tokens(dark)
    cs = "dark" if dark else "light"
    pillar_css = ""
    for c in PILLAR_DECK:
        uri = asset_uri("3d", c["icon"], 96)
        k = re.sub(r"[^a-zA-Z0-9]+", "_", c["key"])
        is_act = st.session_state.active_pillar == c["key"]
        bg = T["sky_bg"] if is_act else T["surface"]
        bd = f"2px solid {T['blue'] if dark else T['green']}" if is_act else f"1px solid {T['border']}"
        pillar_css += f""".st-key-pil_{k} button {{
          min-height: 76px !important; padding: 10px 10px 10px 58px !important; text-align: left !important; justify-content: flex-start !important;
          background: {bg} url('{uri}') 10px center / 38px 38px no-repeat !important; border: {bd} !important; border-radius: 14px !important;
          transition: transform 0.18s ease, box-shadow 0.18s ease !important; box-shadow: 0 4px 14px rgba(15,27,36,0.06) !important;
        }}
        .st-key-pil_{k} button:hover {{ transform: translateY(-2px); }}
        .st-key-pil_{k} button p {{ font-size: 0.84rem !important; font-weight: 800 !important; line-height: 1.2 !important; margin: 0 !important; }}"""
    return f"""<style>
      :root, [data-testid="stAppViewContainer"], [data-testid="stApp"] {{ color-scheme: {cs}; }}
      [data-testid="stApp"] {{ background: {T['bg']} !important; color: {T['ink']} !important; }}
      [data-testid="stAppViewContainer"], [data-testid="stMain"] {{ background-color: {T['bg']} !important; color: {T['ink']} !important; }}
      [data-testid="stSidebar"] {{ background: {T['surface']} !important; border-right: 1px solid {T['border']} !important; }}
      [data-testid="stMain"] .block-container {{ max-width: 1180px !important; padding-top: 3.25rem !important; }}
      [data-testid="stApp"] [data-testid="stMain"] p, [data-testid="stApp"] [data-testid="stMain"] span, [data-testid="stApp"] [data-testid="stMain"] h1, [data-testid="stApp"] [data-testid="stMain"] h2, [data-testid="stApp"] [data-testid="stMain"] h3, [data-testid="stApp"] [data-testid="stMain"] label, [data-testid="stSidebar"] * {{ color: {T['ink']} !important; }}
      [data-testid="stApp"] code {{ background: {T['soft']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; border-radius: 5px; padding: 1px 5px; }}
      [data-testid="stHeader"] {{ background: {T['bg']}EE !important; backdrop-filter: blur(8px); border-bottom: 1px solid {T['border']}; }}
      [data-testid="stExpandSidebarButton"], [data-testid="collapsedControl"] button {{ background: {T['surface']} !important; color: {T['ink']} !important; border: 1.5px solid {T['muted']} !important; border-radius: 9px !important; box-shadow: 0 2px 8px rgba(15,27,36,0.08); }}
      [data-testid="stExpandSidebarButton"] svg {{ color: {T['ink']} !important; fill: currentColor !important; stroke: currentColor !important; }}
      [data-baseweb="popover"], [data-baseweb="popover"] ul, [role="listbox"], [data-testid="stMainMenuPopover"] {{ background: {T['surface']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; }}
      [data-baseweb="popover"] li, [role="option"], [data-testid="stMainMenuPopover"] * {{ color: {T['ink']} !important; }}
      [data-testid="stBaseButton-primary"], button[kind="primary"] {{ background: {T['accent']} !important; border: none !important; border-radius: 10px !important; }}
      [data-testid="stBaseButton-primary"] *, button[kind="primary"] * {{ color: #FFFDF7 !important; -webkit-text-fill-color: #FFFDF7 !important; font-weight: 700 !important; }}
      [data-testid="stBaseButton-secondary"], button[kind="secondary"], [data-testid="stDownloadButton"] button {{ background: {T['surface']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; border-radius: 10px !important; }}
      [data-testid="stApp"] [data-testid="stButtonGroup"] button {{ background: {T['surface']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; border-radius: 99px !important; }}
      [data-testid="stApp"] [data-testid="stButtonGroup"] button[aria-checked="true"],
      [data-testid="stApp"] [data-testid="stButtonGroup"] button[aria-pressed="true"],
      [data-testid="stApp"] [data-testid="stBaseButton-pillsActive"],
      [data-testid="stApp"] [data-testid="stBaseButton-segmented_controlActive"],
      [data-testid="stApp"] button[kind="pillsActive"],
      [data-testid="stApp"] button[kind="segmented_controlActive"] {{ background: {'#7BC4F6' if dark else '#0F1B24'} !important; background-color: {'#7BC4F6' if dark else '#0F1B24'} !important; border-color: {'#7BC4F6' if dark else '#0F1B24'} !important; }}
      [data-testid="stApp"] [data-testid="stButtonGroup"] button[aria-checked="true"] *,
      [data-testid="stApp"] [data-testid="stButtonGroup"] button[aria-pressed="true"] *,
      [data-testid="stApp"] [data-testid="stBaseButton-pillsActive"] *,
      [data-testid="stApp"] button[kind="pillsActive"] *,
      [data-testid="stApp"] button[kind="segmented_controlActive"] * {{ color: {'#0F1B24' if dark else '#FFFDF7'} !important; -webkit-text-fill-color: {'#0F1B24' if dark else '#FFFDF7'} !important; font-weight: 800 !important; }}
      [data-testid="stProgress"] > div > div > div {{ background-color: {T['track']} !important; }}
      [data-testid="stProgress"] > div > div > div > div {{ background-color: {T['green']} !important; }}
      [data-testid="stAlert"] {{ background: {T['sky_bg']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; border-radius: 12px !important; }}
      [data-testid="stAlert"] * {{ color: {T['ink']} !important; -webkit-text-fill-color: {T['ink']} !important; background: transparent !important; }}
      [data-testid="stExpander"], [role="dialog"] {{ background: {T['surface']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; border-radius: 12px !important; }}
      [data-testid="stCode"], [data-testid="stCodeBlock"] {{ background: {T['soft']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; border-radius: 10px !important; }}
      [data-testid="stCode"] pre, [data-testid="stCode"] code {{ background: transparent !important; color: {T['ink']} !important; border: none !important; white-space: pre-wrap !important; word-break: break-word !important; }}
      [data-testid="stSelectbox"] .react-aria-ComboBox [role="group"], [data-testid="stTextInputRootElement"], [data-testid="stTextArea"] [data-baseweb="textarea"], [data-testid="stTextArea"] textarea, [data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"] {{ background: {T['surface']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; border-radius: 10px !important; }}
      [data-testid="stSelectbox"] *, [data-testid="stTextInputRootElement"] input, [data-testid="stTextArea"] textarea {{ color: {T['ink']} !important; -webkit-text-fill-color: {T['ink']} !important; opacity: 1 !important; }}
      [data-testid="stToggle"], [data-testid="stToggle"] label, [data-testid="stToggle"] [data-testid="stWidgetLabel"] {{ background: transparent !important; border: none !important; white-space: nowrap !important; }}
      [data-testid="stToggle"] [data-baseweb="switch"] > div:first-child {{ background-color: {T['track']} !important; border: 1.5px solid {T['muted']} !important; }}
      [data-testid="stToggle"] label:has(input:checked) [data-baseweb="switch"] > div:first-child {{ background-color: {T['accent']} !important; border-color: {T['accent']} !important; }}
      [data-testid="stRadio"] label > div:first-child {{ border-color: {T['muted']} !important; }}
      [data-testid="stElementToolbar"], [data-testid="stElementToolbar"] > div, [data-testid="stElementToolbar"] button, .vega-embed summary {{ background: {T['surface']} !important; color: {T['ink']} !important; border-color: {T['border']} !important; }}
      [data-testid="stElementToolbar"] svg, .vega-embed summary svg {{ fill: {T['ink']} !important; stroke: {T['ink']} !important; }}
      [data-testid="stTabs"] [role="tablist"] {{ flex-wrap: wrap; gap: 10px; border-bottom: none !important; margin-bottom: 0.7rem; }}
      [data-testid="stTabs"] button[role="tab"], [data-testid="stTabs"] button[data-baseweb="tab"] {{ background: {T['soft']} !important; color: {T['ink']} !important; border: 1px solid {T['border']} !important; border-radius: 99px !important; padding: 0.42rem 1.05rem !important; font-weight: 700 !important; }}
      [data-testid="stTabs"] button[role="tab"][aria-selected="true"], [data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {{ background: {T['accent']} !important; color: #FFFDF7 !important; border-color: {T['accent']} !important; }}
      [data-testid="stTabs"] button[role="tab"][aria-selected="true"] * {{ color: #FFFDF7 !important; -webkit-text-fill-color: #FFFDF7 !important; }}
      [data-testid="stTabs"] [data-baseweb="tab-highlight"] {{ display: none !important; }}
      {pillar_css}
      .hud-bar {{ display: flex; align-items: center; gap: 14px; background: {T['surface']}; border: 1px solid {T['border']}; border-radius: 16px; padding: 0.72rem 1rem; margin-bottom: 0.8rem; }}
      .hud-bubble {{ background: {T['soft']}; border-radius: 11px; padding: 0.42rem 0.78rem; font-size: 0.84rem; font-weight: 600; margin-top: 0.28rem; }}
      .ed-sec {{ border-top: 1px solid {T['border']}; padding-top: 0.9rem; margin-top: 0.9rem; }}
      .ed-card {{ background: {T['surface']}; border: 1px solid {T['border']}; border-radius: 14px; padding: 0.95rem 1.05rem; height: 100%; }}
      .ed-shield-pill {{ display: inline-block; padding: 4px 10px; border-radius: 99px; font-size: 0.75rem; font-weight: 700; background: {T['danger_bg']}; color: {T['accent']} !important; margin: 2px 5px 2px 0; }}
      .ed-xp {{ display: inline-block; padding: 4px 10px; border-radius: 99px; font-size: 0.75rem; font-weight: 800; background: {T['ok_bg']}; color: {T['green']} !important; margin: 2px 5px 2px 0; }}
      .ed-pill {{ display: inline-block; padding: 4px 10px; border-radius: 99px; font-size: 0.75rem; font-weight: 700; background: {T['soft']}; color: {T['ink']} !important; margin: 2px 5px 2px 0; }}
      .pain-green {{ background: {T['ok_bg']}; border: 1.5px solid {T['green']}; color: {T['ink']}; border-radius: 12px; padding: 0.72rem 0.95rem; font-weight: 700; }}
      .pain-amber {{ background: {T['amber_bg']}; border: 1.5px solid #D97706; color: {T['ink']}; border-radius: 12px; padding: 0.72rem 0.95rem; font-weight: 700; }}
      .pain-red {{ background: {T['danger_bg']}; border: 1.5px solid {T['accent']}; color: {T['ink']}; border-radius: 12px; padding: 0.72rem 0.95rem; font-weight: 700; }}
      .ed-tbl {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
      .ed-tbl th, .ed-tbl td {{ padding: 0.5rem 0.45rem; border-bottom: 1px solid {T['border']}; text-align: left; vertical-align: top; }}
      @media (max-width: 820px) {{ [data-testid="stMain"] .block-container {{ padding-top: 3.1rem !important; }} .hud-bar {{ flex-wrap: wrap; }} }}
    </style>"""


def inject_sa_menu_sync():
    render_html("""<script>(function(){const w=document.querySelector('[data-testid="stApp"]')?window:window.parent,d=w.document;if(w.__saMenuSync)return;w.__saMenuSync=true;d.addEventListener("click",function(ev){if(!ev.isTrusted||!ev.target||!ev.target.closest)return;if(!ev.target.closest('[data-testid="stMainMenuPopover"],[role="dialog"],div[data-baseweb="popover"]'))return;const txt=(ev.target.innerText||"").trim();const want=txt==="Dark"?true:txt==="Light"?false:(txt==="System"||txt==="Use system setting")?!!(w.matchMedia&&w.matchMedia("(prefers-color-scheme: dark)").matches):null;if(want===null)return;setTimeout(function(){for(const inp of d.querySelectorAll('[data-testid="stToggle"] input[type="checkbox"],input[role="switch"]')){const box=inp.closest('[data-testid="stToggle"]');if(box&&(box.innerText||"").includes("Dark Mode")&&Boolean(inp.checked)!==want){inp.click();break;}}},80);},true);})();</script>""")


# ------------------------------------------------------------------------------
# BACKEND: MOCK SHORT-CIRCUIT, 404 FAST-FAIL, 429/503 RETRY & WEATHER
# ------------------------------------------------------------------------------


def is_mock_key(api_key: str) -> bool:
    low = (api_key or "").strip().lower()
    return (not low) or low.startswith(("test_", "fake_", "mock_")) or ("offline" in low) or ("paste-your-key" in low)


@st.cache_data(ttl=1800, show_spinner=False)
def discover_live_models(api_key: str) -> list[str]:
    if is_mock_key(api_key):
        return ACTIVE_MODELS
    try:
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models", params={"key": api_key.strip()}, timeout=6)
        if r.ok:
            names = [m["name"].split("/")[-1] for m in r.json().get("models", []) if "generateContent" in m.get("supportedGenerationMethods", [])]
            pref = [m for m in ("gemini-3-flash-preview", "gemini-3.1-flash-lite-preview", "gemini-3.1-flash-lite", "gemini-flash-latest", "gemini-3.1-pro-preview") if m in names]
            if pref:
                return pref
    except Exception:
        pass
    return ACTIVE_MODELS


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
    # Keep live API keys strictly in gitignored .streamlit/secrets.toml or Streamlit Cloud Secrets.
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
    mem_txt = (athlete.get("about_me") or "").strip() or "None provided"
    wx_txt = f"{weather['city']}: {weather['temp_c']} C, {weather['humidity']}% humidity" if weather else "Standard moderate climate"
    sys_msg = (
        f"You are CoachBot AI acting as '{athlete['tone']}'. Use plain, encouraging words for youth athletes. "
        "Respect <ATHLETE_MEMORY>, never prescribe max 1RM adult lifts, and NEVER ignore allergies or injuries. "
        "Intersect multiple injuries cleanly so ZERO recommended exercises load ANY injured joint. Return ONLY raw valid JSON."
    )
    chart_hint = '7 objects [{"label":"Mon","value":6,"Focus":"Load"},...] (Focus in Load, Skill & IQ, Prep / Core, Rest / Rehab)' if prompt_cfg.get("chart", "intensity") == "intensity" else '3 objects [{"label":"Carbohydrates","value":55,"Focus":"Load"},{"label":"Protein","value":25,"Focus":"Skill & IQ"},{"label":"Healthy Fats","value":20,"Focus":"Prep / Core"}]'
    user_msg = (
        f"<ATHLETE_PROFILE>\nName: {athlete['name'] or 'Athlete'} (Age {athlete['age']})\nSport: {athlete['sport']} | Position: {athlete['position']}\n"
        f"Injuries: {inj_txt} | Stage: {athlete.get('pain_stage', 'Clear')} | Current Pain: {st.session_state.get('pain_level', 0)}/10\n"
        f"Intensity: {athlete['intensity']} | Style: {athlete.get('style', 'Conditioning')} | Tier: {athlete['resource']}\n"
        f"Diet: {athlete['diet']} | Calories: {athlete['calories']} | Allergies: {alg_txt}\nGoal: {athlete['goal']} | Climate: {wx_txt}\n</ATHLETE_PROFILE>\n"
        f"<ATHLETE_MEMORY>\n{mem_txt}\n</ATHLETE_MEMORY>\n"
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
        skip_rest = False
        if genai_modern is not None:
            try:
                client = genai_modern.Client(api_key=api_key, http_options={"api_version": "v1beta"})
            except TypeError:
                client = genai_modern.Client(api_key=api_key)
            for attempt in range(3):
                retry_transient = False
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
                        if code in (400, 404) or any(x in err.upper() for x in ("404", "NOT_FOUND", "400")):
                            skip_rest = True
                            break
                        if (genai_errors and isinstance(exc, genai_errors.APIError) and code in (429, 503)) or code in (429, 503) or any(x in err for x in ("429", "503", "UNAVAILABLE")):
                            time.sleep(2 ** attempt)
                            retry_transient = True
                            break
                        if use_samp and any(w in err.lower() for w in ("temperature", "top_p", "top_k", "unsupported", "invalid_argument")):
                            continue
                        break
                if skip_rest or not retry_transient:
                    break
        if skip_rest or is_mock_key(api_key):
            continue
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
                if r.status_code in (400, 404):
                    break
                if r.status_code in (429, 503):
                    time.sleep(2 ** attempt)
                    continue
                break
            except Exception as exc:
                err = f"{cand}: {exc}"
                break
    return None, {"model": model_name, "latency_ms": int((time.perf_counter() - t0) * 1000), "status": "Error", "error": err, "raw_text": ""}


FOCUS_COLORS = {"Load": "#0284C7", "Skill & IQ": "#5DA698", "Prep / Core": "#D97706", "Rest / Rehab": "#94A3B8"}


def render_coach_chart(chart_rows: list[dict], chart_type: str, dark: bool) -> plt.Figure:
    T = get_theme_tokens(dark)
    fig, ax = plt.subplots(figsize=(6.0, 2.3), dpi=130)
    fig.patch.set_facecolor(T["surface"]); ax.set_facecolor(T["surface"])
    labels = [str(r.get("label", ""))[:12] for r in chart_rows][:7]
    vals = [float(r.get("value", 0)) for r in chart_rows[:7]]
    ax.bar(labels, vals, color=[FOCUS_COLORS.get(str(r.get("Focus", "")), "#0284C7") for r in chart_rows[:7]], width=0.52)
    ax.tick_params(colors=T["ink"], labelsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def render_coach_altair(chart_rows: list[dict], chart_type: str, dark: bool):
    if not chart_rows:
        return
    T, df = get_theme_tokens(dark), pd.DataFrame(chart_rows)
    df["value"] = pd.to_numeric(df["value"], errors="coerce").fillna(0)
    if "Focus" not in df.columns:
        df["Focus"] = "Skill & IQ"
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=32)
        .encode(
            x=alt.X("label:N", sort=None, title="Day" if chart_type != "macros" else "Macronutrient"),
            y=alt.Y("value:Q", title="Macro %" if chart_type == "macros" else "Load (1-10)", scale=alt.Scale(domain=[0, 100] if chart_type == "macros" else [0, 10])),
            color=alt.Color("Focus:N", scale=alt.Scale(domain=list(FOCUS_COLORS.keys()), range=list(FOCUS_COLORS.values())), legend=alt.Legend(orient="bottom", title=None, labelColor=T["ink"], labelFontSize=11)),
            tooltip=["label:N", "Focus:N", "value:Q"],
        )
        .properties(height=230, background="transparent")
        .configure_axis(labelColor=T["ink"], titleColor=T["muted"], labelFontSize=12, gridColor=T["border"], domain=False)
        .configure_view(stroke=None)
    )
    st.altair_chart(chart, width="stretch", theme=None)


def award_badge(name: str):
    if name not in st.session_state.unlocked_badges:
        st.session_state.unlocked_badges.append(name)


def xp_tier(xp: int) -> tuple[str, int]:
    return ("Level 3 · Captain", 100) if xp >= 120 else ("Level 2 · Contender", int(((xp - 50) / 70) * 100)) if xp >= 50 else ("Level 1 · Rookie", int((xp / 50) * 100))


@st.dialog("Edit Athlete Profile & Coach Memory")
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
    mem_v = st.text_area("About Me (Coach Memory)", value=a.get("about_me", ""), height=72, placeholder="e.g., Right knee aches on concrete, vegetarian hostel meals, exams this week, short morning drills...")
    c9, c10 = st.columns(2)
    goal_v = c9.selectbox("Primary Goal", GOALS_LIST, index=GOALS_LIST.index(a["goal"]))
    tone_v = c10.selectbox("Coach Tone", COACH_TONES, index=COACH_TONES.index(a["tone"]))
    if st.button("Save Profile & Update Session", type="primary", width="stretch"):
        a.update({"name": name_v.strip() or "Athlete", "age": int(age_v), "sport": sport_v, "position": pos_v, "injuries": inj_v, "pain_stage": stage_v, "style": style_v, "intensity": int_v, "resource": res_v, "diet": diet_v, "calories": cal_v, "allergies": alg_v, "goal": goal_v, "tone": tone_v, "about_me": mem_v.strip()})
        cfg = next((c for c in get_active_workflows() if c["id"] == st.session_state.selected_prompt_id), get_active_workflows()[0])
        st.session_state.last_result = build_offline_benchmark(cfg, a)
        st.session_state.coach_bubble = f"Updated locker & memory for {a['name']} ({sport_v} · {pos_v})."
        st.rerun()


@st.fragment
def render_guided_timer_studio(title_lbl: str, default_secs: int, dark: bool):
    T = get_theme_tokens(dark)
    components.html(f"""<!doctype html><html><body style="margin:0;padding:0;font-family:system-ui,sans-serif;background:transparent;color:{T['ink']};">
    <div style="display:flex;align-items:center;justify-content:space-between;gap:14px;padding:12px 16px;border-radius:14px;background:{T['surface']};border:1px solid {T['border']};">
      <div style="display:flex;align-items:center;gap:12px;">
        <svg viewBox="0 0 56 56" width="52" height="52">
          <circle cx="28" cy="28" r="22" fill="none" stroke="{T['track']}" stroke-width="5"/>
          <circle id="ring" cx="28" cy="28" r="22" fill="none" stroke="#D92D20" stroke-width="5" stroke-dasharray="138.2" stroke-dashoffset="0" stroke-linecap="round" transform="rotate(-90 28 28)"/>
          <text id="disp" x="28" y="33" text-anchor="middle" font-size="13" font-weight="800" fill="{T['ink']}">{default_secs}s</text>
        </svg>
        <div>
          <div id="lbl" style="font-size:14px;font-weight:800;">{html.escape(title_lbl)} · Guided Timer</div>
          <div style="font-size:11.5px;opacity:0.78;margin-top:2px;">Smooth 60fps client-side ring — zero page reruns</div>
          <div style="display:flex;gap:5px;margin-top:6px;">
            <button onclick="setMode(30,'30s Quick Drill',false)" style="border:1px solid {T['border']};background:{T['soft']};color:{T['ink']};border-radius:99px;padding:2px 9px;font-size:11px;font-weight:700;cursor:pointer;">30s</button>
            <button onclick="setMode(45,'45s Interval',false)" style="border:1px solid {T['border']};background:{T['soft']};color:{T['ink']};border-radius:99px;padding:2px 9px;font-size:11px;font-weight:700;cursor:pointer;">45s</button>
            <button onclick="setMode(60,'60s Mobility',false)" style="border:1px solid {T['border']};background:{T['soft']};color:{T['ink']};border-radius:99px;padding:2px 9px;font-size:11px;font-weight:700;cursor:pointer;">60s</button>
            <button onclick="setMode(56,'Box Breath 4-4-6',true)" style="border:1px solid #5DA698;background:{T['ok_bg']};color:{T['ink']};border-radius:99px;padding:2px 9px;font-size:11px;font-weight:700;cursor:pointer;">4-4-6 Calm</button>
          </div>
        </div>
      </div>
      <div style="display:flex;gap:7px;">
        <button id="go" onclick="toggleTimer()" style="border:none;border-radius:9px;padding:7px 14px;background:#D92D20;color:#FFFDF7;font-weight:800;font-size:12.5px;cursor:pointer;">Start</button>
        <button onclick="resetTimer()" style="border:1px solid {T['border']};border-radius:9px;padding:7px 12px;background:{T['soft']};color:{T['ink']};font-weight:700;font-size:12.5px;cursor:pointer;">Reset</button>
      </div>
    </div>
    <script>
      let tot={default_secs}, rem=tot, breath=false, baseLbl={json.dumps(title_lbl + ' · Guided Timer')}, iv=null;
      const circ=138.2, ring=document.getElementById('ring'), disp=document.getElementById('disp'), lbl=document.getElementById('lbl'), go=document.getElementById('go');
      function paint(){{ disp.textContent=rem>0?(rem+'s'):'Done'; ring.style.strokeDashoffset=String(circ*(1-Math.max(rem,0)/tot)); }}
      function stopIv(){{ if(iv){{ clearInterval(iv); iv=null; }} go.textContent='Start'; }}
      function resetTimer(){{ stopIv(); rem=tot; lbl.textContent=baseLbl; paint(); }}
      function setMode(s,t,b){{ tot=s; baseLbl=t; breath=b; resetTimer(); }}
      function toggleTimer(){{
        if(iv){{ stopIv(); return; }}
        if(rem<=0) rem=tot;
        go.textContent='Pause';
        iv=setInterval(()=>{{
          rem--;
          if(breath && rem>0){{ const c=(tot-rem)%14; lbl.textContent=c<4?'Inhale slow (4s)':c<8?'Hold calm (4s)':'Exhale smooth (6s)'; }}
          paint();
          if(rem<=0){{ stopIv(); lbl.textContent='Session Complete!'; }}
        }},1000);
      }}
    </script></body></html>""", height=106)
    if st.button("Complete Guided Session & Claim +15 XP", key="btn_timer_xp", disabled=st.session_state.warmup_xp_done):
        st.session_state.warmup_xp_done = True
        st.session_state.xp += 15
        award_badge("Timer Finisher")
        st.session_state.coach_bubble = "Great discipline finishing your guided session (+15 XP)!"
        st.toast("+15 XP earned! Timer Finisher unlocked.")
        st.rerun()


# ------------------------------------------------------------------------------
# SCREEN 0: CLARITY-FIRST WELCOME
# ------------------------------------------------------------------------------

if not st.session_state.onboarded:
    st.markdown(get_welcome_css(load_welcome_backdrop_uri()), unsafe_allow_html=True)
    w_sp = st.session_state.get("w_sport_sel") or st.session_state.athlete["sport"]
    w_inj_live = st.session_state.get("w_inj_sel") or "None (Healthy)"
    badge_txt = f"{w_sp} · {'Shield: ' + w_inj_live if w_inj_live != 'None (Healthy)' else 'Full-Clear Ready'}"
    render_html(f'<div class="di-notch-host"><div class="di-notch"><span class="di-cam"><span class="di-dot"></span></span><span class="di-title">Welcome to Coach AI</span><span class="di-extra">{html.escape(badge_txt)}</span></div></div>')
    mascot_markup, _ = load_mascot_media_html()
    render_html(f'<div class="mobile-coach-hero">{mascot_markup}</div>')

    c_left, c_right = st.columns([1.05, 1.0], gap="large")
    with c_left:
        with st.container(key="welcome_card"):
            render_html('<div style="color:#0F1B24;font-size:1.3rem;font-weight:900;letter-spacing:-0.3px;">Train smarter for your position</div><div class="ed-crumb">01 Build Profile &nbsp;·&nbsp; 02 Unlock AI Coach &nbsp;·&nbsp; 03 Track Readiness</div>')
            r1a, r1b = st.columns(2, gap="small")
            w_name = r1a.text_input("1. Your Name", value=st.session_state.athlete["name"], placeholder="Enter your name")
            w_sport = r1b.selectbox("2. Sport", list(SPORTS_POSITIONS.keys()), index=list(SPORTS_POSITIONS.keys()).index(w_sp), key="w_sport_sel")
            r2a, r2b = st.columns(2, gap="small")
            w_pos = r2a.selectbox("3. Position", SPORTS_POSITIONS[w_sport], index=SPORTS_POSITIONS[w_sport].index(st.session_state.athlete["position"]) if st.session_state.athlete["position"] in SPORTS_POSITIONS[w_sport] else 0)
            w_inj = r2b.selectbox("4. Any Pain Today?", ["None (Healthy)"] + INJURY_OPTIONS, key="w_inj_sel")
            w_gear = st.selectbox("5. Equipment Tier", RESOURCE_TIERS, format_func=lambda v, _t=TIER_SHORT: _t.get(v, v))
            w_goal = st.selectbox("6. Main Goal", GOALS_LIST, index=GOALS_LIST.index("Post-Injury Safe Recovery" if w_inj != "None (Healthy)" else st.session_state.athlete["goal"]), format_func=lambda v, _g=GOAL_SHORT: _g.get(v, v))
            with st.expander("Personalize More (Allergies, Diet & About Me)", expanded=False):
                w_diet = st.selectbox("Diet Type", DIET_TYPES, index=DIET_TYPES.index(st.session_state.athlete["diet"]))
                w_alg = st.multiselect("Food Allergies", ALLERGY_OPTIONS, default=st.session_state.athlete["allergies"])
                w_mem = st.text_area("About Me (Coach Memory)", value=st.session_state.athlete.get("about_me", ""), height=64, placeholder="e.g., Knee hurts on concrete, veg hostel meals, exams this week...")
            injs_init = [] if w_inj == "None (Healthy)" else [w_inj]
            shield_note = f"Shield ON for {w_inj} · High-impact loads blocked automatically" if injs_init else f"{w_pos} · {w_sport} ready · {TIER_SHORT.get(w_gear, w_gear)}"
            render_html(f'<div class="ready-status-pill">{html.escape(shield_note)}</div>')
            if st.button("Start Coaching →", key="welcome_continue_btn", width="stretch"):
                wfs = get_active_workflows()
                p_start = next(w for w in wfs if w["id"] == ("P02" if injs_init else "P01"))
                nm = w_name.strip() or "Athlete"
                st.session_state.athlete.update({"name": nm, "sport": w_sport, "position": w_pos, "resource": w_gear, "injuries": injs_init, "pain_stage": PAIN_STAGES[2] if injs_init else PAIN_STAGES[0], "goal": w_goal, "diet": w_diet, "allergies": w_alg, "about_me": w_mem.strip()})
                st.session_state.active_pillar, st.session_state.selected_prompt_id = p_start["pillar"], p_start["id"]
                st.session_state.last_result = build_offline_benchmark(p_start, st.session_state.athlete)
                st.session_state.last_meta = {"model": "Starter Session", "prompt_cfg": p_start, "raw_text": json.dumps(st.session_state.last_result, indent=2)}
                mem_hint = " Remembered your About Me note." if w_mem.strip() else ""
                st.session_state.coach_bubble = f"{'Injury Shield locked, ' + nm + '.' if injs_init else 'Welcome, ' + nm + '.'} Built your {w_pos} plan.{mem_hint}"
                st.session_state.onboarded = True
                st.rerun()
    with c_right:
        render_html(f'<div class="mascot-stage">{mascot_markup}</div>')

# ------------------------------------------------------------------------------
# SCREEN 1: MAIN ATHLETE LOCKER & EVALUATOR HUB
# ------------------------------------------------------------------------------

else:
    ctx_t = getattr(getattr(getattr(st, "context", None), "theme", None), "type", None)
    if ctx_t in ("light", "dark") and ctx_t != st.session_state.get("_ctx_t"):
        st.session_state._ctx_t, st.session_state.dark_theme = ctx_t, (ctx_t == "dark")
    is_dark = bool(st.session_state.dark_theme)
    T = get_theme_tokens(is_dark)
    st.markdown(get_dashboard_css(is_dark), unsafe_allow_html=True)
    inject_sa_menu_sync()
    sync_local_storage()
    if st.session_state.get("toast_msg"):
        st.toast(st.session_state.pop("toast_msg"))
    athlete, workflows = st.session_state.athlete, get_active_workflows()
    wf_map = {w["id"]: w for w in workflows}

    with st.sidebar:
        st.markdown(f"### {html.escape(athlete['name'] or 'Athlete')}")
        st.caption(f"{athlete['sport']} · {athlete['position']} · {athlete['age']} yrs")
        if st.button("Edit Full Profile & Memory", width="stretch"):
            open_profile_dialog()
        if st.button("New / Switch Athlete", width="stretch"):
            st.session_state.onboarded = False
            st.rerun()
        st.divider()
        st.download_button("Export Locker Backup (.json)", export_locker_json(), file_name="coachbot_locker.json", mime="application/json", width="stretch")
        up_json = st.file_uploader("Import Locker Backup (.json)", type=["json"], label_visibility="collapsed")
        if up_json is not None:
            try:
                loaded = json.loads(up_json.read().decode("utf-8"))
                for k in ("onboarded", "athlete", "active_pillar", "selected_prompt_id", "workflow_overrides", "custom_workflows", "xp", "water_ml", "pain_level", "completed_quests", "unlocked_badges"):
                    if k in loaded:
                        st.session_state[k] = loaded[k]
                st.toast("Locker restored!")
                st.rerun()
            except Exception as exc:
                st.error(f"Invalid backup JSON: {exc}")
        with st.expander("Gemini API Key Override", expanded=False):
            st.text_input("GEMINI_API_KEY", type="password", key="api_key_override", placeholder="Reads Secrets / .env cleanly")
            st.caption("Never commit private keys publicly.")
        if st.button("Reset XP, Water & Logs", width="stretch"):
            st.session_state.update({"run_logs": [], "xp": 0, "xp_plan_awarded": False, "completed_quests": [], "warmup_xp_done": False, "water_ml": 0, "pain_level": 0, "unlocked_badges": [], "adapt_history": []})
            st.rerun()

    api_key = resolve_api_key()
    lvl_txt, lvl_pct = xp_tier(st.session_state.xp)

    # Top Locker HUD (Visible on Train & Check-In!)
    hud_l, hud_r = st.columns([2.55, 1.15], gap="medium")
    with hud_l:
        coach_uri = load_coach_png_fallback_uri(180)
        sh_lbl = f"Shield: {' + '.join(athlete['injuries'])}" if athlete["injuries"] else "Healthy · Clear"
        sh_html = f'<span class="ed-shield-pill">{html.escape(sh_lbl)}</span>' if athlete["injuries"] else f'<span class="ed-xp">{html.escape(sh_lbl)}</span>'
        mem_chip = f' · Memory active' if (athlete.get("about_me") or "").strip() else ""
        bubble = st.session_state.coach_bubble or f"{athlete['position']} locker ready.{mem_chip}"
        render_html(f"""<div class="hud-bar">
          <img src="{coach_uri}" style="width:52px;height:62px;object-fit:contain;flex-shrink:0;" alt="Coach 3D"/>
          <div style="flex:1;min-width:0;">
            <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;">
              <strong style="font-size:1.22rem;">{html.escape(athlete['name'] or 'Athlete')} · {html.escape(athlete['sport'])} ({html.escape(athlete['position'])})</strong>
              {sh_html}<span class="ed-xp">{html.escape(lvl_txt)} · {st.session_state.xp} XP</span>
            </div>
            <div class="hud-bubble">Coach: “{html.escape(bubble)}”</div>
          </div>
          {svg_img(svg_xp_ring(lvl_pct, is_dark), 58, 58, "XP Ring")}
        </div>""")
    with hud_r:
        rc1, rc2 = st.columns([1.05, 1.15], gap="small")
        if rc1.button("Edit Memory", type="primary", width="stretch"):
            open_profile_dialog()
        rc2.toggle("Dark Mode", key="dark_theme")
        st.caption(f"{TIER_SHORT.get(athlete['resource'], athlete['resource'])} · {athlete['diet']}")

    tab_train, tab_checkin, tab_eval = st.tabs(["Train · Daily Coaching", "Check-In · Hydration & Trophies", "AI Lab & Evaluator Hub"])

    # --------------------------------------------------------------------------
    # TAB 1: TRAIN (UNIFIED 3D PILLAR CARDS + 2-COL BENTO + GUIDED STUDIO)
    # --------------------------------------------------------------------------
    with tab_train:
        if int(st.session_state.pain_level) >= 5:
            render_html(f'<div class="pain-red" style="margin-bottom:0.7rem;">Safety Interlock Active (Pain {st.session_state.pain_level}/10 from Check-In): High-impact drills are locked down until soreness drops below 5/10.</div>')

        p_cols = st.columns(5, gap="small")
        for idx, card in enumerate(PILLAR_DECK):
            k = re.sub(r"[^a-zA-Z0-9]+", "_", card["key"])
            if p_cols[idx].button(card["key"], key=f"pil_{k}", width="stretch"):
                st.session_state.active_pillar = card["key"]
                cat_wfs = [w["id"] for w in workflows if w["pillar"] == card["key"]]
                if cat_wfs:
                    st.session_state.selected_prompt_id = cat_wfs[0]
                st.rerun()

        cat_wfs = [w for w in workflows if w["pillar"] == st.session_state.active_pillar] or workflows[:2]
        m_ids = [w["id"] for w in cat_wfs]
        if st.session_state.selected_prompt_id not in m_ids:
            st.session_state.selected_prompt_id = m_ids[0]
        m_lbls = {w["id"]: w["plain_mode"] for w in cat_wfs}

        picked_pid = st.pills("Choose Routine", m_ids, default=st.session_state.selected_prompt_id, format_func=lambda pid, _m=m_lbls: _m[pid], key=f"wf_pills_{st.session_state.active_pillar}")
        if picked_pid and picked_pid != st.session_state.selected_prompt_id:
            st.session_state.selected_prompt_id = picked_pid
        active_p = wf_map.get(st.session_state.selected_prompt_id, cat_wfs[0])

        c_note, c_act = st.columns([1.65, 1.05], gap="small")
        custom_note = c_note.text_input("Weekly note or soreness (optional)", key="custom_note_input", placeholder="e.g., Match in 3 days, mild right knee tightness...")
        with c_act:
            st.markdown("<div style='height:1.55rem;'></div>", unsafe_allow_html=True)
            b1, b2 = st.columns(2, gap="small")
            do_gen = b1.button("Generate AI Plan", key="btn_generate_plan", type="primary", width="stretch")
            do_prev = b2.button("Sample Plan", key="btn_preview_sample", width="stretch")

        u_model = st.session_state.get("lab_model", ACTIVE_MODELS[0])
        u_temp = float(st.session_state.get("lab_temp", 0.25 if athlete["injuries"] else active_p["temp"]))
        u_topp = float(st.session_state.get("lab_top_p", active_p["top_p"]))
        u_topk = int(st.session_state.get("lab_top_k", active_p.get("top_k", 40)))

        if do_prev:
            st.session_state.last_result = build_offline_benchmark(active_p, athlete)
            st.session_state.last_meta = {"model": "Sample Playbook", "prompt_cfg": active_p, "raw_text": json.dumps(st.session_state.last_result, indent=2)}
            st.session_state.completed_quests = []
            st.session_state.coach_bubble = f"Loaded {active_p['plain_mode']} for your {athlete['position']} role."
            if not st.session_state.xp_plan_awarded:
                st.session_state.xp += 25
                st.session_state.xp_plan_awarded = True
                if athlete["injuries"]:
                    award_badge("Injury Smart")
                if active_p.get("chart") == "macros":
                    award_badge("Fuel Smart")
            st.rerun()

        if do_gen:
            if not api_key:
                st.error("Add GEMINI_API_KEY in Sidebar or Secrets for live Gemini coaching — or tap Sample Plan anytime.")
            else:
                sys_m, usr_m = build_coachbot_prompt(athlete, active_p, custom_note, st.session_state.weather_ctx)
                with st.spinner(f"CoachBot building live {athlete['position']} plan via {u_model}..."):
                    res_d, meta = call_gemini_coach(sys_m, usr_m, u_model, u_temp, u_topp, u_topk, api_key, ACTIVE_MODELS)
                st.session_state.run_logs.insert(0, {"Time": datetime.now().strftime("%H:%M:%S"), "Workflow": active_p["id"], "Sport": athlete["sport"], "Position": athlete["position"], "Injuries": ", ".join(athlete["injuries"]) or "None", "Model": meta["model"], "Temp": u_temp, "Latency_ms": meta["latency_ms"], "Status": meta["status"], "Rating": "-"})
                if res_d is not None:
                    st.session_state.last_result, st.session_state.last_meta = res_d, {**meta, "prompt_cfg": active_p}
                    st.session_state.completed_quests = []
                    st.session_state.xp += 25
                    st.session_state.coach_bubble = f"Live Gemini plan ready in {meta['latency_ms']/1000:.1f}s ({meta['model']})."
                    if athlete["injuries"]:
                        award_badge("Injury Smart")
                    if active_p.get("chart") == "macros":
                        award_badge("Fuel Smart")
                    st.rerun()
                else:
                    st.error(f"Gemini error ({meta['error']}). Logged in AI Lab & Evaluator Hub.")

        res = st.session_state.last_result or build_offline_benchmark(active_p, athlete)
        p_used = st.session_state.last_meta.get("prompt_cfg", active_p)

        # Balanced 2-Col Bento Row (50% / 50%) with crisp Base64 SVGs!
        bl, br = st.columns(2, gap="medium")
        with bl:
            chips = "".join(f'<span class="ed-shield-pill">{html.escape(str(x))}</span>' for x in (res.get("avoid_movements") or []))
            render_html(f'<div class="ed-card" style="display:flex;gap:14px;align-items:center;">{svg_img(svg_body_shield(athlete["injuries"], is_dark), 96, 114, "Injury Shield")}<div><div style="font-weight:800;font-size:0.98rem;margin-bottom:0.35rem;">Anatomical Injury Shield &amp; Blocklist</div><div>{chips}</div></div></div>')
        with br:
            render_html(f'<div class="ed-card" style="display:flex;gap:14px;align-items:center;">{svg_img(svg_sport_zone(athlete["sport"], athlete["position"], is_dark), 170, 85, "Sport Zone")}<div><div style="font-weight:800;font-size:0.98rem;">Why This Fits {html.escape(athlete["position"])}</div><div style="font-size:0.84rem;margin:0.2rem 0 0.35rem 0;">{html.escape(str(res.get("position_fit_why","")))}</div><div style="font-size:0.8rem;opacity:0.85;"><strong>No-Gym Swap:</strong> {html.escape(str(res.get("grassroots_fallback","")))}</div></div></div>')

        # Dedicated Guided Timer & 4-4-6 Box-Breathing Studio (60fps client-side!)
        st.markdown("")
        render_guided_timer_studio(p_used["plain_mode"], 90 if p_used["id"] in ("P06", "P08") else 60, is_dark)

        # Drill Quests keyed by (routine_id, drill_hash)
        drills = res.get("main_drills") or []
        d_keys = [drill_uid(p_used["id"], str(d)) for d in drills]
        done_cnt = sum(1 for dk in d_keys if dk in st.session_state.completed_quests)
        render_html('<div class="ed-sec"></div>')
        st.markdown(f"### Drill Quests ({done_cnt} / {len(drills)} Done)")
        st.progress(done_cnt / max(len(drills), 1))
        for idx, raw_d in enumerate(drills):
            dk = d_keys[idx]
            act, why = str(raw_d).split("—", 1) if "—" in str(raw_d) else (str(raw_d), f"Tuned for {athlete['position']}.")
            is_done = dk in st.session_state.completed_quests
            qc1, qc2 = st.columns([4.6, 0.9], gap="small")
            st_done = "text-decoration:line-through;opacity:0.65;" if is_done else ""
            qc1.markdown(f'<div class="ed-card" style="padding:0.65rem 0.9rem;margin-bottom:0.35rem;"><span style="{st_done}"><strong>0{idx+1}. {html.escape(act.strip())}</strong></span><div style="font-size:0.82rem;opacity:0.82;margin-top:2px;">Why: {html.escape(why.strip())}</div></div>', unsafe_allow_html=True)
            if qc2.button("✓ Done" if is_done else "+10 XP", key=f"qbtn_{idx}", width="stretch"):
                if not is_done:
                    st.session_state.completed_quests.append(dk)
                    st.session_state.xp += 10
                    st.session_state.coach_bubble = f"Quest 0{idx+1} cleared! Total XP: {st.session_state.xp}."
                    if len(st.session_state.completed_quests) >= 3:
                        award_badge("Drill Finisher")
                    st.toast("+10 XP earned!")
                    st.rerun()

        # Conversational Ask Coach Bar + 3 Quick Adaptation Chips
        render_html('<div class="ed-sec"></div>')
        st.markdown("**Ask Coach to Adapt (Remembers Your `About Me` Context)**")
        a1, a2 = st.columns([3.8, 1.0], gap="small")
        adapt_txt = a1.text_input("Follow-up", placeholder="e.g., Swap Drill 2 for zero gear, or shorten to 15 minutes...", label_visibility="collapsed", key="adapt_input")
        send_adapt = a2.button("Ask Coach", type="primary", width="stretch")
        c1, c2, c3 = st.columns(3, gap="small")
        chip_req = "No equipment swap" if c1.button("No equipment swap", width="stretch") else "Pain is 3/10 — go lighter" if c2.button("Pain is 3/10 — go lighter", width="stretch") else "Shorter 15-min morning version" if c3.button("Shorter 15-min version", width="stretch") else ""
        req_note = chip_req or (adapt_txt.strip() if send_adapt else "")
        if req_note:
            if api_key and not is_mock_key(api_key):
                sys_a, usr_a = build_coachbot_prompt(athlete, p_used, f"Adapt existing plan cleanly: {req_note}", st.session_state.weather_ctx)
                res_a, _ = call_gemini_coach(sys_a, usr_a, u_model, u_temp, u_topp, u_topk, api_key, ACTIVE_MODELS)
                st.session_state.last_result = res_a if res_a else adapt_offline_fallback(res, athlete, req_note)
            else:
                st.session_state.last_result = adapt_offline_fallback(res, athlete, req_note)
            mem_ack = f" (honoring memory: {athlete['about_me'][:40]}...)" if athlete.get("about_me") else ""
            st.session_state.adapt_history = (st.session_state.adapt_history + [(req_note, f"Adapted cleanly{mem_ack} with active injury locks.")])[-3:]
            st.session_state.coach_bubble = f"Adapted: {req_note}"
            st.rerun()
        for q_msg, a_msg in st.session_state.adapt_history:
            st.caption(f"**You:** {q_msg}  ->  **Coach:** {a_msg}")

        render_html('<div class="ed-sec"></div>')
        w1, w2 = st.columns(2, gap="large")
        w1.markdown("**Warm-Up & Prep**\n" + "\n".join(f"- {w}" for w in res.get("warmup", [])))
        w2.markdown("**Cooldown & Allergy-Safe Fuel**\n" + "\n".join(f"- {c}" for c in res.get("cooldown_fuel", [])))

        render_html('<div class="ed-sec"></div>')
        sch_l, sch_r = st.columns([1.2, 1.0], gap="large")
        with sch_l:
            weekly = res.get("weekly_plan") or []
            if weekly:
                keys = list(weekly[0].keys())
                th = "".join(f"<th>{html.escape(k.replace('Safety_Cue','Safety Note'))}</th>" for k in keys)
                trs = "".join("<tr>" + "".join(f"<td>{html.escape(str(r.get(k,'')))}</td>" for k in keys) + "</tr>" for r in weekly)
                render_html(f'<div style="font-weight:800;margin-bottom:0.35rem;">7-Day Position Schedule</div><table class="ed-tbl"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>')
        with sch_r:
            render_coach_altair(res.get("chart_data") or [], p_used.get("chart", "intensity"), is_dark)
        st.caption(res.get("safety_note", "Stop immediately if sharp joint pain reaches >=3/10."))

    # --------------------------------------------------------------------------
    # TAB 2: CHECK-IN (DYNAMIC PAIN, BASE64 WATER BOTTLE & TROPHY LOCKER)
    # --------------------------------------------------------------------------
    with tab_checkin:
        t_left, t_right = st.columns(2, gap="large")
        with t_left:
            st.markdown("### Pain & Readiness Check-In")
            pain_val = st.slider("Current joint soreness (0 = Fresh, 10 = Sharp Pain)", 0, 10, int(st.session_state.pain_level), key="pain_slider")
            st.session_state.pain_level = int(pain_val)
            already_rehab = st.session_state.active_pillar == "Safe Rehab"
            if pain_val <= 2:
                render_html(f'<div class="pain-green">Green Light ({pain_val}/10): Ready for today’s {html.escape(athlete["position"])} training quests.</div>')
            elif pain_val <= 4:
                msg = "Safe Recovery already active — intensity capped at 2/10." if already_rehab else "Skip sprints & jumps — switch Train tab to Safe Rehab."
                render_html(f'<div class="pain-amber">Amber Caution ({pain_val}/10): {msg}</div>')
            else:
                render_html(f'<div class="pain-red">Red Stop ({pain_val}/10): Pause active drills, rest cleanly, and see a physio. Train tab interlock is now ON.</div>')

            render_html('<div class="ed-sec"></div>')
            st.markdown("### Trophy & Shield Locker")
            trophies = [
                ("Injury Smart", "#D92D20", "Build an injury-safe plan keeping flagged joints shielded"),
                ("Fuel Smart", "#0284C7", "Generate an allergy-checked meal or hydration plan"),
                ("Timer Finisher", "#5DA698", "Finish a Guided Timer or 4-4-6 Box-Breath session"),
                ("Drill Finisher", "#D97706", f"{len(st.session_state.completed_quests)} / 3 quests cleared"),
                ("Hydrated Pro", "#0284C7", f"{st.session_state.water_ml} / 750 ml logged"),
            ]
            t_html = "".join(
                f'<div class="ed-card" style="display:flex;align-items:center;gap:10px;padding:0.55rem 0.8rem;margin-bottom:6px;opacity:{"1" if n in st.session_state.unlocked_badges else "0.75"};">'
                f'{svg_img(svg_trophy_crest(n in st.session_state.unlocked_badges, col, is_dark), 34, 34, n)}'
                f'<div><strong>{html.escape(n)}</strong><div style="font-size:0.77rem;opacity:0.82;">{html.escape(desc)}</div></div></div>'
                for n, col, desc in trophies
            )
            render_html(t_html)
            md_doc = "\n".join([f"# CoachBot Plan ({athlete['sport']} · {athlete['position']})", str(res.get("summary", "")), *[f"- {d}" for d in res.get("main_drills", [])]])
            st.download_button("Download Today's Playbook (.md)", md_doc, file_name="coachbot_playbook.md", mime="text/markdown", width="stretch")

        with t_right:
            st.markdown("### Match Heat Hydration Bottle (Open-Meteo)")
            city_in = st.text_input("Training city", placeholder="e.g., Mumbai, Tamale, Manchester, Toronto")
            if city_in.strip():
                st.session_state.weather_ctx = fetch_weather_open_meteo(city_in)
            wx = st.session_state.weather_ctx
            need_ml = 1500
            if wx:
                temp_c = float(wx.get("temp_c") or 24)
                need_ml = 2200 if temp_c >= 30 else 1800 if temp_c >= 23 else 1500
                st.info(f"**{wx['city']}** · {temp_c}°C · {wx.get('humidity')}% RH -> Daily Target: **{need_ml} ml** + pinch salt & lemon.")
            else:
                st.caption("Default moderate climate target: **1,500 ml** (400ml pre-game, 250ml halftime, 850ml recovery).")

            hb1, hb2 = st.columns([0.48, 1.0], gap="small")
            with hb1:
                render_html(svg_img(svg_water_bottle(st.session_state.water_ml, need_ml, is_dark), 96, 142, "Hydration Bottle"))
            with hb2:
                st.metric("Water Logged Today", f"{st.session_state.water_ml} / {need_ml} ml")
                if st.button("+250 ml Bottle Drank (+5 XP)", width="stretch"):
                    st.session_state.water_ml += 250
                    st.session_state.xp += 5
                    if st.session_state.water_ml >= 750:
                        award_badge("Hydrated Pro")
                    st.session_state.coach_bubble = f"Hydration logged ({st.session_state.water_ml} ml)!"
                    st.toast("+250 ml logged! +5 XP earned.")
                    st.rerun()

    # --------------------------------------------------------------------------
    # TAB 3: AI LAB & EVALUATOR HUB (CLEAN 5-BAND VERTICAL STACK)
    # --------------------------------------------------------------------------
    with tab_eval:
        st.markdown("### 1. All 10 Prompt Workflows (`P01–P10`) Editor & Reset")
        rev = int(st.session_state.get("cust_rev", 0))
        opts = [w["id"] for w in workflows] + ["+ Create Custom Workflow"]
        lbls = {w["id"]: f"{w['id']} · {w['plain_mode']} ({w['pillar']})" for w in workflows}
        lbls["+ Create Custom Workflow"] = "+ Create New Custom Workflow"
        pick_id = st.selectbox("Select workflow to inspect, edit, or reset", opts, format_func=lambda x, _l=lbls: _l[x], key=f"cust_pick_id_{rev}")
        if pick_id == "+ Create Custom Workflow":
            ec1, ec2 = st.columns(2, gap="small")
            new_n = ec1.text_input("Routine Name", placeholder="e.g., Death Overs Bowling Prep")
            new_cat = ec2.selectbox("Category", [c["key"] for c in PILLAR_DECK])
            new_inst = st.text_area("Prompt Instruction", height=70, placeholder="Exact drills & constraints...")
            if st.button("Create Workflow", type="primary") and new_n.strip() and new_inst.strip():
                nid = f"P{11 + len(st.session_state.custom_workflows):02d}"
                st.session_state.custom_workflows.append({"id": nid, "pillar": new_cat, "plain_mode": new_n.strip(), "tag": "Custom", "title": new_n.strip(), "temp": 0.45, "top_p": 0.90, "top_k": 40, "chart": "intensity", "instruction": new_inst.strip()})
                st.session_state.active_pillar, st.session_state.selected_prompt_id = new_cat, nid
                st.toast(f"Created {nid}.")
                st.rerun()
        else:
            cur = wf_map[pick_id]
            e_mode = st.text_input("Routine Label", value=cur["plain_mode"], key=f"ed_lbl_{pick_id}_{rev}")
            e_inst = st.text_area("Coaching Prompt Instruction", value=cur["instruction"], height=70, key=f"ed_inst_{pick_id}_{rev}")
            sb1, sb2, sb3 = st.columns(3, gap="small")
            if sb1.button("Save Workflow", key=f"save_wf_{pick_id}", type="primary", width="stretch"):
                upd = {"plain_mode": e_mode.strip() or cur["plain_mode"], "instruction": e_inst.strip() or cur["instruction"]}
                if any(c["id"] == pick_id for c in st.session_state.custom_workflows):
                    for c in st.session_state.custom_workflows:
                        if c["id"] == pick_id:
                            c.update(upd)
                else:
                    st.session_state.workflow_overrides[pick_id] = upd
                st.toast(f"Saved {pick_id}.")
                st.rerun()
            if sb2.button("Reset This Workflow", key=f"reset_wf_{pick_id}", width="stretch"):
                reset_workflow_by_id(pick_id)
                st.toast(f"Reset {pick_id}.")
                st.rerun()
            if sb3.button("Reset All Workflows", key="reset_all_wfs", width="stretch"):
                for wid in list(st.session_state.workflow_overrides.keys()) + [c["id"] for c in st.session_state.custom_workflows]:
                    reset_workflow_by_id(wid)
                st.toast("All workflows restored.")
                st.rerun()

        render_html('<div class="ed-sec"></div>')
        st.markdown("### 2. Single Model & Hyperparameter Lab + `v1 -> v2 -> v3` Ledger")
        m_pool = discover_live_models(api_key)
        st.selectbox("Active Gemini Model (`404` fast-fail + `429/503` backoff)", m_pool, index=0, key="lab_model")
        h1, h2, h3 = st.columns(3, gap="small")
        h1.slider("Temperature", 0.10, 0.95, 0.25 if athlete["injuries"] else 0.30, 0.05, key="lab_temp")
        h2.slider("Top-P", 0.70, 1.00, 0.88, 0.02, key="lab_top_p")
        h3.slider("Top-K", 10, 60, 40, 5, key="lab_top_k")
        evo_rows = "".join(f"<tr><td><strong>{v}</strong></td><td>{f}</td><td>{r}</td></tr>" for v, f, r in [
            ("v1", "Suggested lunges despite knee strain", "XML Athlete Profile + Youth Mentor Tone"),
            ("v2", "Multi-injury leaked skipping/overhead work", "Joint-intersection lock + Temp 0.25"),
            ("v3", "Base64 SVGs, Coach Memory & conversational adapts", "100% injury separation across P01-P10"),
        ])
        render_html(f'<table class="ed-tbl"><thead><tr><th>Ver</th><th>Failure Fixed</th><th>Upgrade</th></tr></thead><tbody>{evo_rows}</tbody></table>')

        render_html('<div class="ed-sec"></div>')
        st.markdown("### 3. 1-Click Brief & Multi-Injury Edge-Case Presets")
        p_keys = list(EVAL_PRESETS.keys())
        r1c1, r1c2 = st.columns(2, gap="small")
        r2c1, r2c2 = st.columns(2, gap="small")
        for col, pk in zip((r1c1, r1c2, r2c1, r2c2), p_keys):
            if col.button(pk, key=f"preset_{pk[:8]}", width="stretch"):
                st.session_state["_pending_eval_preset"] = pk
                st.rerun()

        render_html('<div class="ed-sec"></div>')
        st.markdown("### 4. Live Before vs. After Diff & Compiled XML / Raw JSON")
        fresh_sys, fresh_usr = build_coachbot_prompt(athlete, p_used, custom_note, st.session_state.weather_ctx)
        ev_v = st.radio("Inspect View", ["Before vs. After Diff", "Compiled XML Prompt & Raw JSON"], horizontal=True)
        if ev_v == "Before vs. After Diff":
            d1, d2 = st.columns(2, gap="small")
            d1.markdown("**Before (Generic Unstructured Advice)**")
            d1.info("Drink water, do sprints and pushups three times a week, eat healthy meals, and stop if anything hurts.")
            d2.markdown("**After (Position & Injury-Safe Output)**")
            d2.success("\n\n".join(f"- {d}" for d in res.get("main_drills", [])))
        else:
            st.code(f"[SYSTEM]\n{fresh_sys}\n\n[USER]\n{fresh_usr}", language="markdown")
            st.code(st.session_state.last_meta.get("raw_text") or json.dumps(res, indent=2), language="json")

        render_html('<div class="ed-sec"></div>')
        st.markdown("### 5. Clarity Rating & Session Telemetry Export")
        r1, r2, r3 = st.columns([1.2, 0.9, 0.9], gap="small")
        rating = r1.select_slider("Coach / PE Teacher Clarity Rating", [1, 2, 3, 4, 5], value=5)
        role_v = r2.selectbox("Validator Role", ["Youth Athlete", "PE Teacher", "Team Coach"])
        if r3.button("Log Rating -> CSV", width="stretch") and st.session_state.run_logs:
            st.session_state.run_logs[0]["Rating"] = f"{rating}/5 ({role_v})"
            st.toast(f"Logged {rating}/5 ({role_v}).")
        if st.session_state.run_logs:
            df_l = pd.DataFrame(st.session_state.run_logs)
            st.dataframe(df_l, width="stretch", hide_index=True)
            st.download_button("Export Telemetry (.csv)", df_l.to_csv(index=False), file_name="coachbot_telemetry.csv", mime="text/csv")
        else:
            st.info("Clean session (0 live Gemini queries logged). Press 'Generate AI Plan' in Train to log live model latency.")
