<p align="center">
  <img src="assets/svg/coachbot_hero.svg" alt="CoachBot AI Pipeline from Athlete Profile and Injury Context to Position-Tailored Coaching" width="880"/>
</p>

# CoachBot AI

<p align="center">
  <strong>Adaptive Youth Sports Coaching, Injury Recovery, Tactical IQ, and Nutrition Assistant</strong><br/>
  <sub>NextGen Sports Lab Track &nbsp;|&nbsp; CRS: Artificial Intelligence &nbsp;|&nbsp; Course: Generative A.I (IDAI103)</sub>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-103A4A?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Streamlit-Web_App-D92D20?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/google--genai-Gemini_3_Flash-5DA698?style=flat-square&logo=googlegemini&logoColor=white" alt="Google GenAI"/>
  <img src="https://img.shields.io/badge/Light_%26_Dark-Theme_Parity-7BC4F6?style=flat-square" alt="Dual Theme"/>
</p>

**Student:** Parth Pravinbhai Gajera | **Candidate Registration No.:** `1000544` | **School:** Aspee Nutan Academy / WACP International

### Runnable Artifacts & Quick Navigation

| Artifact | Purpose | Direct Link |
| :--- | :--- | :--- |
| **Main Web App** | Adaptive CoachBot AI Studio: `Coach Session` (5 3D category cards, Anatomical Injury Shield SVG, sport-specific pitch/court/track SVGs, responsive guided timer & 4-4-6 breather, distinct `P01-P10` drill/meal/tactic/visualization outputs, `Ask Coach` targeted adapt), `Readiness & Hydration` (injury-synced 0-10 pain interlock, fillable SVG water bottle, live heat target), and `Evaluator & Prompt Lab` (`P01-P10` editor, tuning lab, 2x2 presets, live XML/JSON) | [app.py](app.py) |
| **Experiment Notebook** | Prompt compiler checks, refinement ledger, and live tuning sweeps | [experiments.ipynb](experiments.ipynb) |
| **Dependencies** | Exact package manifest for Streamlit Cloud deployment | [requirements.txt](requirements.txt) |
| **Theme Configuration** | Dual Light (`#FAF7F0` + `#D92D20`) and Dark (`#0F1B24` + `#EF4444`) config | [.streamlit/config.toml](.streamlit/config.toml) |
| **Live App URL** | Hosted Streamlit Community Cloud deployment | *Pending final user Streamlit Cloud link* |

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 1. Research Findings & Problem Framing

**Direct Answer:** Young athletes outside elite academies rarely fail from lack of effort; they stall because free workout templates ignore playing position, compound joint injuries, dietary allergies, and available pitch equipment.

1. **Position Drives Energy & Joint Load:** A football goalkeeper needs rapid lateral footwork and landing mechanics, whereas a box midfielder needs repeated intermittent aerobic recovery (`15 m` to `40 m` shuttles). Similarly, a cricket right-arm fast bowler absorbs high lumbar and front-knee braking forces that a top-order batter does not.
2. **Compound Injury Risk Cannot Be Handled by Simple Filters:** When an athlete reports two injuries at once (for example, `Ankle Sprain` plus `Shoulder Impingement`), naive plans break down: upper-body substitutes prescribe shoulder planks while lower-body substitutes add plyometric hops. Our system prompt intersects all active injuries so zero suggested exercises stress any flagged joint.
3. **Under-Resourced Grassroots Access:** Across community fields and home courtyards, heavy barbells and swimming pools are often unavailable. Separating athlete preferences into a `Resource Tier` (`Zero-Equipment Grassroots`, `School Field + Bands`, `Full Gym`) ensures every routine remains actionable regardless of facility budget.
4. **Safe Clinical Boundaries for Youth:** Adolescent growth plates demand pain-capped mobility progressions (`<= 2/10` discomfort), zero maximal adult weightlifting prescriptions, and explicit warnings to consult a physiotherapist before returning from acute pain.

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 2. Academic & Technical References

Every clinical safety rule, exercise pairing, and prompt pattern in CoachBot AI is grounded in verified external references:

| Reference Area | Source / Study | Applied Contribution to CoachBot AI |
| :--- | :--- | :--- |
| **Youth Injury Return-to-Sport** | [NCBI StatPearls: Sports Injury Rehabilitation (NBK566046)](https://www.ncbi.nlm.nih.gov/books/NBK566046/) | Contraindication exclusion rules, pain ceiling awareness, and gradual load progression in `P02` and `P10` |
| **Positional Exercise Taxonomy** | [ExRx.net Exercise & Workout Menu](https://exrx.net/Lists/WorkoutMenu) | Biomechanical movement matching across muscle groups and safe low-impact substitutions (`P01`, `P05`) |
| **Youth Sports Nutrition & Hydration** | [Academy of Nutrition and Dietetics (EatRight)](https://www.eatright.org/) | Age-safe calorie fueling, affordable whole-food macro balance, and allergy filtering (`P04`, `P07`) |
| **Structured Prompt Engineering** | [Google AI: Gemini API Prompting Strategies](https://ai.google.dev/gemini-api/docs/prompting-strategies) | XML-style `<ATHLETE_PROFILE>` delimiters, system role framing, and strict JSON output schemas |
| **AI Coaching System Studies** | [IJISRT: AI-Powered Fitness Web App](https://www.ijisrt.com/artificial-intelligence-powered-fitness-web-app) & [TIJER Sports Guidance Study](https://tijer.org/tijer/papers/TIJERC001307.pdf) | User-state profile binding, ethical disclaimers, and interactive athlete feedback loops |
| **Ethical Guardrails** | [EREPS: AI Usage Boundaries in Fitness](https://www.ereps.eu/news/how-can-ai-be-used-fitness) | Explicit non-diagnostic clinical notices separating virtual drill coaching from qualified medical care |

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 3. UI Concept Sketch & System Flow

Before writing application code, I sketched a calm sky-blue (`#7BC4F6`) welcome canvas pairing a clean 4-field sage-green (`#5DA698`) athlete form and creamy-white (`#F7E7BE`) controls on the left with a frameless waving figure on the right anchored by subtle fitness-red (`#D92D20`) 3D depth shadows.

<p align="center">
  <a href="assets/sketch/sketch_upright.png">
    <img src="assets/sketch/sketch_upright.png" alt="Hand-drawn CoachBot AI Welcome screen wireframe" width="520"/>
  </a>
</p>

```mermaid
flowchart LR
    U["Welcome Screen (Profile, Sport, Gear, Injury Shield & About Me)"] --> P["Coach HUD (3D Avatar, Coach Bubble & Session Progress Ring)"]
    P --> F["Coach Session (5 3D Category Cards, Shield SVG & Sport Pitch/Court/Track Map)"]
    F --> M["Gemini Engine (gemini-3-flash-preview -> 3.1-flash-lite-preview -> 3.1-flash-lite, 404 Fast-Fail)"]
    M --> V["Workflow Outputs (Drills w/ Sets & Cues, 7-Day Meal Matrix, Tactics, 90s Script, Timer & Hydration)"]
    V --> L["Evaluator & Prompt Lab (P01-P10 Editor, v1->v3 Ledger, XML/JSON & CSV)"]
```

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 4. Models Used, Hyperparameter Tuning & Prompt Refinement

### Model Strategy & Resilience
While the course brief originally referenced Gemini 1.5 Pro, legacy `1.5`, `2.0`, and `2.5` endpoints are retired or unavailable to new keys. Our `call_gemini_coach()` pipeline in [app.py](app.py) uses **`google-genai`** on **`v1beta`** (`genai.Client(..., http_options={"api_version": "v1beta"})`) routing cleanly across **`gemini-3-flash-preview`** (default), **`gemini-3.1-flash-lite-preview`**, and **`gemini-3.1-flash-lite`** with immediate **`404` fast-fail** (zero wasted retries on invalid model IDs) and `3`-attempt exponential backoff (`1s`, `2s`, `4s`) strictly on transient `429`/`503` responses.

### Hyperparameter Policy

| Parameter | Conservative Setting (Injury / Rehab) | Exploratory Setting (Tactics / Fuel) | Purpose Observed During Testing |
| :--- | :--- | :--- | :--- |
| **`temperature`** | `0.25` to `0.30` | `0.65` to `0.80` | Low temperature keeps rehab drills predictable and blocks risky variations; higher values enrich meal plans and imagery scripts |
| **`top_p`** | `0.85` to `0.88` | `0.92` to `0.95` | Tightens token nucleus for anatomical safety while expanding drill variety in tactical workouts |
| **`top_k`** | `20` to `35` | `40` | Caps long-tail token sampling variance inside JSON fields |
| **`response_mime_type`** | `application/json` | `application/json` | Enforces clean machine-parsed sections (`avoid_movements`, `weekly_plan`, `chart_data`) without markdown chatter |

### Iterative Prompt Optimization (`v1` -> `v2` -> `v3`)

| Version | Prompt Architecture | Safety Exclusion Reliability | Key Refinement Made |
| :--- | :--- | :--- | :--- |
| **`v1`** | Unstructured single-line sport query | Low (`~60%`) | Raw responses suggested weighted lunges even when knee pain was mentioned |
| **`v2`** | Youth coach role + injury text tag | Moderate (`~88%`) | Improved tone, but missed combined intersections when two injuries were selected together |
| **`v3`** | XML-delimited `<ATHLETE_PROFILE>`, multi-injury intersect rule, and JSON schema | High (`100%` structural bound) | Guarantees explicit `avoid_movements` banner, resource-tier match, `pandas` schedule, and chart arrays |

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 5. Crafted Prompts Inventory (`P01` to `P10`)

CoachBot AI implements all **10 specialized prompt workflows** (5 core coaching pillars plus 5 holistic athlete modules) inside both [app.py](app.py) and [experiments.ipynb](experiments.ipynb):

| ID | Feature Name | Target Category | Default Temp / Top-P | Structured Output Highlights |
| :--- | :--- | :--- | :--- | :--- |
| **`P01`** | Position Full-Body Workout Plan | Core Conditioning | `0.30 / 0.88` | 7-day positional strength/stamina split (`pandas`) + load balance chart |
| **`P02`** | Multi-Injury Safe Recovery Schedule | Injury Recovery | `0.25 / 0.85` | Intersected `avoid_movements` banner + zero-impact safe substitutes |
| **`P03`** | Positional Tactical Coaching & Skill Tips | Tactics & IQ | `0.70 / 0.92` | 3 game triggers, off-ball scanning cues, and solo/partner drills |
| **`P04`** | 7-Day Athlete Nutrition Guide | Youth Fueling | `0.65 / 0.92` | 7-day meal matrix respecting diet/allergies + Carbs/Protein/Fat chart |
| **`P05`** | Personalized Warm-Up & Cooldown | Prep & Reset | `0.30 / 0.88` | 15-minute dynamic activation + 10-minute joint-specific cooldown |
| **`P06`** | Tournament Mental Focus Routine | Mindset | `0.75 / 0.95` | Night-before routine, breathing reset, and 10-second mistake anchor |
| **`P07`** | Match Hydration & Electrolyte Plan | Climate Fuel | `0.40 / 0.90` | Pre/halftime/post fluid schedule calibrated via live Open-Meteo weather |
| **`P08`** | Pre-Match Sensory Visualization Script | Mental Imagery | `0.80 / 0.95` | 90-second first-person rehearsal across 3 decisive position scenarios |
| **`P09`** | Positional Decision-Making Drills | Cognitive Edge | `0.60 / 0.92` | 4 scan-and-react drills runnable solo or with 1 teammate |
| **`P10`** | Post-Injury ROM & Mobility Progression | Joint Mobility | `0.25 / 0.85` | Controlled articular rotations capped at `<= 2/10` joint discomfort |

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 6. Validation & Simulation Summary

| Verification Suite | Scope Checked | Result Observed |
| :--- | :--- | :--- |
| **Automated AppTest (`verify_app.py`)** | Light-forced Welcome CSS (`color-scheme: light !important`), sport-specific SVG generators (`Cricket` oval pitch w/ full position label, `Basketball` court, `Athletics` track), workflow-specific outputs (`P04` 7-day allergen-free meal matrix, `P07` sport-accurate `drinks break` hydration, `P03` tactical scenarios, `P08` 90s visualization script, `P01/P02` sets/reps/how-to cues), targeted `Ask Coach` Drill 2 replacement, reload persistence round-trip, zero `components.v1.html` deprecations, initial injury pain sync (`Knee Strain` -> `4/10`), `ACTIVE_MODELS` 404 fast-fail & mocked 429 retry | All assertions passed cleanly (`0` unhandled exceptions) |
| **Notebook Verification ([experiments.ipynb](experiments.ipynb))** | Executed end-to-end live against **`gemini-3-flash-preview` (`v1beta`)** across all `10` prompts (`P01` to `P10`) plus a `3`-point hyperparameter sweep (`Temp 0.25 / 0.50 / 0.85`, `Top-P 0.80 / 0.90 / 0.95`, `Top-K 20 / 35 / 40`) | **`10 / 10` prompts `OK (google-genai)`** (`9.0s` to `19.6s`, `Avoid_Count` `4` to `5`) + **`3 / 3` sweep `OK (google-genai)`** (`Zero_Unsafe_Drills = True`, latency chart saved inline) |
| **Browser UI & Responsive QA** | Inspected live rendered app at `1400x850` (Welcome + expanded `Personalize More` cream textarea, Light & Dark modes, `7-Day Meal Plan`, `Game Tactics`, `Ask Coach`, `Edit Memory` dialog, `Readiness & Hydration`, `Evaluator & Prompt Lab`, `F5` reload persistence) and `412x915` (Mobile, wrapped Guided Timer `st.iframe`) | Zero console errors on `F5` reload restore; unclipped `Start`, `Reset`, `30s`, `45s`, `60s`, and `4-4-6 Calm` pills at `412px`; `0px` horizontal overflow on mobile |

### Validated Simulation Excerpts

| Athlete Scenario | Constraints Enforced | Verified CoachBot Output Summary |
| :--- | :--- | :--- |
| **Aarav (`17`, Cricket Fast Bowler)** | `Knee Strain`, `Sub-Acute Rehab`, `Vegetarian`, `Allergies: None` | Blocks jumps/hops/sprinting protecting `Knee Strain`; routes seated film scan + supported iso-activation; displays `allergen-free balance` fueling without placeholder text |
| **Maya (`14`, Football Midfielder)** | `Clear / Healthy`, `High / Tournament Prep`, `Zero-Equipment Grassroots` | Unlocks position conditioning primary block, single-leg deceleration holds, tempo decision passing, grass-patch markers swap, and Saturday peak load (`8/10`) |
| **Jordan (`16`, Basketball Point Guard)** | `Ankle Sprain + Shoulder Impingement`, `Acute Pain`, `Vegan`, `Dairy + Peanuts Allergy` | Intersects BOTH joints (`ZERO jumps/hops/cuts` AND `ZERO overhead presses/heavy pushes`); substitutes seated film & floor/chair iso-holds; Saturday switches to `Zero-Impact Basketball Video Tactics & Film` |
| **Kwame (`15`, Football Goalkeeper)** | `Wrist / Finger Caution`, `Return-to-Play`, `Skill-Drill Focused` | Eliminates heavy hand/arm impact loads while preserving lateral diving footwork & scanning cues tailored cleanly to Goalkeeper box demands |

### API Key & Custom Mascot Setup
1. Provision a Gemini API key via [Google AI Studio](https://aistudio.google.com/app/apikey) and set `GEMINI_API_KEY` inside `.env` (or Streamlit Cloud Secrets). Use **Sample Plan** in `Train` anytime to inspect structured benchmarks without spending API quota.
2. Optional waving mascot video: place your `.mp4` / `.mov` clip in `assets/mascot/` or run `python Docs/extract_mascot_frames.py path/to/video.mp4` to extract transparent WebP frames (`mascot_wave.webp`). When no animated WebP/frames exist, the transparent 3D coach image (`assets/mascot/coach_3d.png`) renders automatically as the fallback.

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 7. Application Walkthrough & Screenshots

<p align="center">
  <img src="assets/screenshots/studio_tour.gif" alt="CoachBot AI walkthrough across Welcome, Light Studio, Black and Crimson Dark Mode, and Tuning Logs" width="760"/>
</p>

| Welcome Screen (`#7BC4F6` + `#5DA698` + `#F7E7BE`) | Coach Session & Cricket Pitch Shield (Light Mode) |
| :---: | :---: |
| <a href="assets/screenshots/welcome_screen.png"><img src="assets/screenshots/welcome_screen.png" alt="CoachBot AI Welcome Screen" width="420"/></a> | <a href="assets/screenshots/dashboard_light.png"><img src="assets/screenshots/dashboard_light.png" alt="CoachBot AI Light Mode Coach Session" width="420"/></a> |
| **7-Day Athlete Meal Matrix (`P04` Light Mode)** | **Dark Mode Studio & Tactics IQ** |
| <a href="assets/screenshots/bento_studio_light.png"><img src="assets/screenshots/bento_studio_light.png" alt="CoachBot AI 7-Day Meal Plan Matrix" width="420"/></a> | <a href="assets/screenshots/dashboard_dark.png"><img src="assets/screenshots/dashboard_dark.png" alt="CoachBot AI Dark Mode Coach Session" width="420"/></a> |
| **Mobile Responsive View (`412px` Wrapped Timer)** | **Evaluator & Prompt Lab (Dark Mode)** |
| <a href="assets/screenshots/mobile_responsive.png"><img src="assets/screenshots/mobile_responsive.png" alt="CoachBot AI Mobile Responsive Layout" width="260"/></a> | <a href="assets/screenshots/logs_tuning_dark.png"><img src="assets/screenshots/logs_tuning_dark.png" alt="CoachBot AI Evaluator and Prompt Lab" width="420"/></a> |
