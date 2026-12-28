<p align="center">
  <img src="assets/svg/coachbot_hero.svg" alt="CoachBot AI Pipeline from Youth Athlete Profile to Personalized Coaching" width="880"/>
</p>

# CoachBot AI: Adaptive Youth Sports Coaching Assistant

<p align="center">
  <strong>Scenario 2: NextGen Sports Lab &nbsp;|&nbsp; Smart Fitness Assistance Web App Powered by Generative AI</strong><br/>
  <sub>CRS: Artificial Intelligence &nbsp;|&nbsp; Course: Generative A.I (IDAI103) &nbsp;|&nbsp; Individual Summative Assessment</sub>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-103A4A?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Streamlit-Web_App-D92D20?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/google--genai-Gemini_3_Flash-5DA698?style=flat-square&logo=googlegemini&logoColor=white" alt="Google GenAI"/>
  <img src="https://img.shields.io/badge/Sports_Covered-5_Sports_x_18_Roles-7BC4F6?style=flat-square" alt="Sports Coverage"/>
  <img src="https://img.shields.io/badge/Theme_Parity-Light_%26_Dark-0F1B24?style=flat-square" alt="Dual Theme"/>
</p>

**Student:** Parth Pravinbhai Gajera | **Candidate Registration No.:** `1000544` | **School:** Aspee Nutan Academy / WACP International

### Runnable Artifacts & Quick Navigation

| Deliverable | What You Will Find Inside | Direct Link |
| :--- | :--- | :--- |
| **Main Web App (`app.py`)** | Zero-seed production app with strict Welcome validation, 3 distinct navigation views (`1. My Coach Plan`, `2. Pain & Water Check-In`, `3. AI Prompts & Testing Lab`), plain-English categories (`Fitness & Strength`, `Injury Recovery`, `Game Smarts`, `Food & Water`, `Match Confidence`), sport-specific SVG maps, responsive timer, and `localStorage` resume banner | [app.py](app.py) |
| **Experiment Notebook** | Live prompt compiler, refinement checks, `P01` to `P10` Gemini runs, and hyperparameter tuning sweep plots | [experiments.ipynb](experiments.ipynb) |
| **Dependencies** | Exact package manifest used for local runs and Streamlit Community Cloud deployment | [requirements.txt](requirements.txt) |
| **Theme Configuration** | Dual Light (`#FAF7F0` + `#D92D20`) and Dark (`#0F1B24` + `#EF4444`) config | [.streamlit/config.toml](.streamlit/config.toml) |
| **Public App URL** | Hosted Streamlit Community Cloud deployment | *Pending final user Streamlit Cloud link* |

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 1. Scenario Overview, Objectives & Target Audience

### Problem Statement (NextGen Sports Lab)
Aspiring young athletes, especially in under-resourced communities or early stages of training, rarely have access to private coaches, sports physiotherapists, or nutritionists. Free generic workout templates ignore playing position, compound injuries, food allergies, and equipment limits, leading to stalled progress and preventable injuries.

### Who CoachBot AI Is Built For (Target Audience)

| Audience Group | Real-World Need | How CoachBot AI Helps |
| :--- | :--- | :--- |
| **Youth Athletes (Ages 13 to 18)** | Safe, motivating workouts that match their exact sport and position without confusing jargon | Plain-English categories (`Fitness & Strength`, `Injury Recovery`, `Game Smarts`, `Food & Water`, `Match Confidence`), exact sets/reps/how-to cues, and a built-in countdown timer |
| **Under-Resourced & Grassroots Players** | Training plans that work without gyms, pools, or expensive equipment | Dedicated `No Equipment (Home / Field)` mode plus zero-cost home electrolyte and kitchen meal swaps |
| **Recovering & Injured Players** | Staying sharp while avoiding every movement that hurts an injured joint | Multi-injury intersection safety shield (`Knee`, `Ankle`, `Shoulder`, `Hamstring`, `Lower Back`, `Shin`, `Wrist`) and automatic pain interlock (`>= 5/10`) |
| **School PE Teachers & Community Coaches** | Quick, structured, position-aware templates they can review and customize | Dedicated `3. AI Prompts & Testing Lab` with editable expert prompts, `Before vs. After` views, clarity ratings, and CSV logs |

### Core Project Objectives
1. Empower young players with accessible, AI-driven personal coaching written in motivating everyday language.
2. Generate adaptive routines grounded in sport, position, session length, training style, intensity, equipment, diet, and live climate.
3. Enforce strict safety guardrails for growing joints (no max-weight adult lifts, strict pain ceilings, allergy-free meal plans, non-diagnostic medical notices).
4. Keep every feature genuinely usable offline or online, starting cleanly with **zero fake seed data** until the player enters their details and requests a plan.

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 2. Research Findings & Academic References

### Key Findings Shaping CoachBot AI
1. **Position Drives Energy & Joint Load:** A football goalkeeper relies on explosive lateral footwork and safe landings, while a midfielder needs repeat aerobic recovery. A cricket fast bowler absorbs heavy knee and lower-back braking loads that a batter does not.
2. **Multiple Injuries Require Intersection Logic:** When a player reports two injuries together (for example, `Ankle Sprain` plus `Shoulder Pain`), naive plans leak unsafe substitutes. CoachBot AI intersects ALL active injuries so zero suggested drills stress any flagged joint.
3. **Grassroots Equipment Constraints Matter:** Separating equipment into three tiers (`No Equipment`, `School Field + Bands`, `Full Gym + Pool`) guarantees actionable drills on any courtyard, terrace, or school pitch.
4. **Adolescent Safety Boundaries:** Youth athletes need pain-capped mobility (`<= 2/10`), zero max-effort adult weightlifting, simple hydration math adjusted for ambient heat, and clear prompts to consult a qualified coach or doctor when pain persists.

### Verified External References

| Research Area | Source / Study | Applied Contribution in CoachBot AI |
| :--- | :--- | :--- |
| **Youth Injury Recovery** | [NCBI StatPearls: Sports Injury Rehabilitation (NBK566046)](https://www.ncbi.nlm.nih.gov/books/NBK566046/) | Contraindication rules, pain ceiling awareness, and gradual return-to-play progression in `P02` and `P10` |
| **Exercise Taxonomy** | [ExRx.net Exercise & Workout Menu](https://exrx.net/Lists/WorkoutMenu) | Movement-to-position matching and low-impact safe substitutions (`P01`, `P05`) |
| **Sports Nutrition & Hydration** | [Academy of Nutrition and Dietetics (EatRight)](https://www.eatright.org/) | Balanced carb/protein/fat fueling, affordable home staples, and allergy filtering (`P04`, `P07`) |
| **Prompt Engineering** | [Google AI: Gemini API Prompting Strategies](https://ai.google.dev/gemini-api/docs/prompting-strategies) | Role framing, XML delimiters (`<ATHLETE_PROFILE>`, `<ATHLETE_MEMORY>`, `<USER_REQUEST>`), and strict JSON output |
| **AI Coaching Studies** | [IJISRT: AI-Powered Fitness Web App](https://www.ijisrt.com/artificial-intelligence-powered-fitness-web-app) & [TIJER Sports Guidance Study](https://tijer.org/tijer/papers/TIJERC001307.pdf) | User-state personalization, athlete feedback loops, and structured response formatting |
| **Ethical Boundaries** | [EREPS: AI Usage Boundaries in Fitness](https://www.ereps.eu/news/how-can-ai-be-used-fitness) | Clear non-diagnostic guidance separating virtual coaching from medical diagnosis |

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 3. UI Concept Sketch, User Journey & System Architecture

Before coding, I hand-sketched a calm sky-blue (`#7BC4F6`) welcome screen combining a clean cream-and-teal athlete form on the left with a frameless waving 3D coach on the right and focused crimson (`#D92D20`) primary actions.

<p align="center">
  <a href="assets/sketch/sketch_upright.png">
    <img src="assets/sketch/sketch_upright.png" alt="Hand-drawn CoachBot AI Welcome screen wireframe" width="500"/>
  </a>
</p>

### How a Player Uses CoachBot AI (User Journey)

```mermaid
flowchart LR
    A["Welcome Screen (Name, Sport, Position, Pain, Goal & Request)"] --> B["Strict Validation (Blocks Blank Submissions)"]
    B --> C["1. My Coach Plan (Pick Topic, Preferences & Request -> Build My AI Plan)"]
    C --> D["2. Pain & Water Check-In (0-10 Safety Lock, Live Heat Target & Water Bottle)"]
    D --> E["3. AI Prompts & Testing Lab (Edit P01-P10, Tune Temp/Top-P/Top-K, Logs)"]
```

### Technical Architecture & Data Flow

```mermaid
flowchart TD
    UI["Streamlit App (app.py) - Zero Fake Seed State"] --> P["XML Prompt Builder (Profile + Memory + User Request + P01-P10 Rules)"]
    WX["Open-Meteo Live Weather API"] --> P
    P --> G["google-genai SDK (v1beta) -> gemini-3-flash-preview"]
    G -->|404 Fast-Fail / 429-503 Backoff| FB["Fallback: gemini-3.1-flash-lite-preview -> 3.1-flash-lite"]
    G --> JSON["Strict Structured JSON Output"]
    FB --> JSON
    JSON --> OUT["Rendered Drills / 7-Day Meal Matrix / Tactics / 90s Script / Altair Chart"]
    UI --> ST["Browser Persistence (?cb= + localStorage Resume Banner)"]
```

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 4. Captured User Inputs & Deep Personalization Matrix

| Required Brief Input | App Field(s) | Exact Options / Controls |
| :--- | :--- | :--- |
| **Sport & Position** | `2. Sport *`, `3. Position *` | `5` sports (`Football`, `Cricket`, `Basketball`, `Athletics`, `Badminton`) × `18` specific positions |
| **Injury History & Risk Zones** | `4. Any Pain or Injury?`, `Edit Profile -> Past Injuries`, `Pain Slider (0-10)` | Multi-select `7` injury areas (`Knee Strain`, `Ankle Sprain`, `Shoulder Pain`, `Tight Hamstring`, `Lower Back Ache`, `Shin Pain`, `Wrist / Finger Injury`) + `4` plain-English recovery stages |
| **Training Preferences** | `Session Length`, `Training Style`, `Effort Level`, `Equipment You Have` | `15 / 30 / 45 / 60 min`, `4` styles, `3` effort levels, `3` resource tiers (`No Equipment` to `Full Gym + Pool`) |
| **Nutrition & Allergies** | `Food Preference`, `Daily Energy Goal`, `Food Allergies` | `5` diets (`Balanced Traditional`, `Vegetarian`, `Non-Vegetarian`, `Eggetarian`, `Vegan`), `3` calorie tiers, `5` strict allergy exclusions |
| **Personal Goal & Free-Text Request** | `6. Main Goal`, `7. What do you want help with today? *`, `Coach Memory` | Required request box telling CoachBot exactly what to build today + persistent `Coach Memory` note (e.g., hostel meals, school exams, surface pain) |

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 5. Models Used, Hyperparameter Tuning & Prompt Refinement

### Active Gemini Engine (`google-genai` on `v1beta`)
The brief originally referenced `Gemini 1.5 Pro` and `google-generativeai`. Because legacy `1.5`, `2.0`, and `2.5` endpoints are retired or unavailable to new keys, [app.py](app.py) uses Google's active **`google-genai`** SDK on **`v1beta`** (`gemini-3-flash-preview` default, falling back cleanly to `gemini-3.1-flash-lite-preview` and `gemini-3.1-flash-lite`). Invalid `404` model IDs fast-fail immediately without stalling, while transient `429`/`503` limits retry with exponential backoff (`1s`, `2s`, `4s`).

### Hyperparameter Tuning Policy

| Parameter | Safer Setting (Injury / Recovery) | Creative Setting (Tactics / Meals / Imagery) | Effect Observed |
| :--- | :--- | :--- | :--- |
| **`temperature`** | `0.25` to `0.30` | `0.65` to `0.80` | Low values keep recovery drills conservative and strictly safe; higher values enrich meal variety, tactics, and visualization scripts |
| **`top_p`** | `0.85` to `0.88` | `0.92` to `0.95` | Tightens sampling around verified safe choices during injury recovery |
| **`top_k`** | `20` to `35` | `40` | Limits long-tail surprises inside structured JSON fields |
| **`response_mime_type`** | `application/json` | `application/json` | Enforces clean machine-parsed sections (`avoid_movements`, `main_drills`, `meal_matrix`, `tactical_scenarios`, `vis_script`, `chart_data`) |

### Iterative Prompt Optimization Ledger (`v1` -> `v2` -> `v3`)

| Version | Prompt Architecture | Safety Reliability | Key Improvement |
| :--- | :--- | :--- | :--- |
| **`v1`** | Simple unstructured sport query | Low (`~60%`) | Occasionally suggested weighted lunges despite knee pain |
| **`v2`** | Coach role + injury text tag | Moderate (`~88%`) | Improved tone, but missed compound intersections on two simultaneous injuries |
| **`v3`** | XML `<ATHLETE_PROFILE>`, `<ATHLETE_MEMORY>`, `<USER_REQUEST>`, multi-injury intersection, and deep `P01-P10` JSON specs | High (`100%` structural bound) | Zero-seed validation, plain everyday language, 3 distinct card navigation views, and format-appropriate outputs per workflow |

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 6. All 10 Pre-Built Expert Prompts (`P01` to `P10`)

Every workflow is available inside both [app.py](app.py) (`3. AI Prompts & Testing Lab` allows editing and resetting any prompt individually) and [experiments.ipynb](experiments.ipynb):

| ID | Friendly Name | Topic Card | Default `Temp / Top-P` | Specialized Output Format |
| :--- | :--- | :--- | :--- | :--- |
| **`P01`** | Full Workout Plan | Fitness & Strength | `0.30 / 0.88` | 4 drills with exact sets, reps, rest, step-by-step form cues, position fit, no-gear swap + 7-day chart |
| **`P02`** | Safe Recovery Plan | Injury Recovery | `0.25 / 0.85` | Intersected multi-injury blocklist + zero-impact pain-capped (`<= 1/10`) drills + red-flag care note |
| **`P03`** | Game Tactics | Game Smarts | `0.70 / 0.92` | 3 positional scenarios (`Situation`, `What to Spot`, `Best Move`, `Practice Drill`) |
| **`P04`** | 7-Day Meal Plan | Food & Water | `0.65 / 0.92` | Full Mon to Sun meal matrix (`Breakfast`, `Lunch`, `Pre-Training`, `Dinner`, `Hydration`), zero allergens + macro chart |
| **`P05`** | Warm-Up & Cooldown | Injury Recovery | `0.30 / 0.88` | Timed 15-min dynamic activation + 10-min cooldown tailored to playing position and injuries |
| **`P06`** | Match-Day Focus | Match Confidence | `0.75 / 0.95` | Night-before routine, pre-start calm reset, and 10-second mistake recovery plan |
| **`P07`** | Water & Heat Plan | Food & Water | `0.40 / 0.90` | Sport-accurate break timing (`drinks break` / `halftime` / `change of ends`), live heat math + DIY home electrolyte recipe |
| **`P08`** | 90s Visualization | Match Confidence | `0.80 / 0.95` | 5-paragraph first-person sensory rehearsal paired with the 4-4-6 Calm Breath Timer |
| **`P09`** | Quick Decision Drills | Game Smarts | `0.60 / 0.92` | 4 solo/1-partner scan-and-react drills using water bottles or shoes as markers |
| **`P10`** | Gentle Stretching | Fitness & Strength | `0.25 / 0.85` | 4 controlled joint-circle and flexibility holds capped strictly at `<= 2/10` discomfort |

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 7. Validation, Edge Cases & Simulation Results

| Test Suite | What Was Verified | Observed Outcome |
| :--- | :--- | :--- |
| **Automated Suite (`verify_app.py`)** | Blank Welcome form rejection, zero fake seed data on start, plain-English category names (no jargon), deep `P01-P10` prompt length (`>= 200` chars), multi-injury safety intersection, allergen-free `P04` meal matrix, Cricket `drinks break` wording in `P07`, `P03` tactics, `P08` script, Drill 2 swap adaptation, `?cb=` persistence round-trip, `404` fast-fail & mocked `429` retry, sport-specific SVGs | All assertions passed (`0` unhandled exceptions, zero deprecation warnings) |
| **Live Notebook ([experiments.ipynb](experiments.ipynb))** | Executed live against `gemini-3-flash-preview` (`v1beta`) across all `10` prompts (`P01-P10`) and a `3`-point tuning sweep (`Temp 0.25 / 0.50 / 0.85`) | **`10 / 10` prompts `OK (google-genai)`** (`9.0s` to `19.6s`, `Avoid_Count` `4` to `5`) + **`3 / 3` sweep `OK`** (`Zero_Unsafe_Drills = True`, chart saved inline) |
| **Live Browser QA (Desktop & Mobile)** | Tested Welcome validation error, clean zero-seed empty state, 3 separated card nav buttons, `See Example Output`, `Dark Mode`, `2. Pain & Water Check-In`, `3. AI Prompts & Testing Lab`, bare URL `Resume Saved Session` banner, and `412x915` Mobile layout | Unclipped wrapped timer (`Start`, `Reset`, `30s`, `45s`, `60s`, `4-4-6 Calm`), `0px` horizontal overflow on mobile, clean `localStorage` resume prompt |

### Validated Edge-Case Simulation Summary

| Test Athlete | Constraints Checked | Verified Safe Output |
| :--- | :--- | :--- |
| **Aarav (`17`, Cricket Fast Bowler)** | `Knee Strain`, `Recovering`, `Vegetarian`, `veg hostel meals` | Blocks jumps/hops/sprinting; Cricket oval SVG shows full `Right-Arm Fast Bowler`; initializes pain slider at `4/10` (`Yellow Caution`) |
| **Maya (`14`, Football Midfielder)** | `Healthy`, `Hard / Match Prep`, `No Equipment` | Repeat stamina blocks, soft-landing sticks, bottle-marker field swaps, and Saturday match load (`8/10`) |
| **Jordan (`16`, Basketball Point Guard)** | `Ankle Sprain + Shoulder Pain`, `Hurting Now`, `Vegan`, `Dairy + Nuts` allergy | Intersects BOTH joints (zero jumps AND zero overhead presses); seated drills only; vegan meal matrix excludes milk, paneer, curd, and nuts |
| **Kwame (`15`, Football Goalkeeper)** | `Wrist / Finger Injury`, `Getting Back to Games`, `No Equipment` | Removes heavy hand loads while delivering goalkeeper-specific scanning and lateral positioning cues |

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 8. Application Walkthrough & Screenshots

<p align="center">
  <img src="assets/screenshots/studio_tour.gif" alt="CoachBot AI Walkthrough Reel across Welcome, Empty Zero-Seed Coach Plan, Example Output, Dark Mode, and Prompt Lab" width="760"/>
</p>

| Welcome Screen (Strict Validation & Plain Language) | Clean Zero-Seed Start & 3 Distinct Card Tabs |
| :---: | :---: |
| <a href="assets/screenshots/welcome_screen.png"><img src="assets/screenshots/welcome_screen.png" alt="CoachBot AI Welcome Screen" width="420"/></a> | <a href="assets/screenshots/dashboard_light.png"><img src="assets/screenshots/dashboard_light.png" alt="CoachBot AI Clean Zero-Seed Coach Plan" width="420"/></a> |
| **7-Day Allergen-Safe Meal Matrix (`P04`)** | **Dark Mode Coaching Studio** |
| <a href="assets/screenshots/bento_studio_light.png"><img src="assets/screenshots/bento_studio_light.png" alt="CoachBot AI 7-Day Meal Plan Matrix" width="420"/></a> | <a href="assets/screenshots/dashboard_dark.png"><img src="assets/screenshots/dashboard_dark.png" alt="CoachBot AI Dark Mode Coaching Studio" width="420"/></a> |
| **Mobile Responsive Layout (`412px` Wrapped Timer)** | **AI Prompts & Testing Lab (`P01-P10`)** |
| <a href="assets/screenshots/mobile_responsive.png"><img src="assets/screenshots/mobile_responsive.png" alt="CoachBot AI Mobile Layout" width="260"/></a> | <a href="assets/screenshots/logs_tuning_dark.png"><img src="assets/screenshots/logs_tuning_dark.png" alt="CoachBot AI Prompts and Testing Lab" width="420"/></a> |

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 9. Run Locally & Deploy on Streamlit Community Cloud

### Local Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Provision a free API key from [Google AI Studio](https://aistudio.google.com/app/apikey) and add it to `.streamlit/secrets.toml` (never commit secrets to GitHub):
   ```toml
   GEMINI_API_KEY = "your-key-here"
   ```
3. Launch the app:
   ```bash
   streamlit run app.py
   ```

### Streamlit Community Cloud Deployment
1. Push `app.py`, `requirements.txt`, `README.md`, `experiments.ipynb`, `.streamlit/config.toml`, and `assets/` to GitHub (`IDAI103-1000544-PARTH-PARVINBHAI-GAJERA-SA`).
2. Create a new app on `share.streamlit.io` pointing to `app.py`.
3. Paste `GEMINI_API_KEY = "your-key-here"` under **App Settings -> Secrets**, deploy, and verify on desktop and mobile.
