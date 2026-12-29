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
  <img src="https://img.shields.io/badge/Zero_Seed-Production_Ready-0F1B24?style=flat-square" alt="Production Ready"/>
  <img src="https://img.shields.io/badge/Tests-10%2F10_Live_Gemini_OK-2E7D6F?style=flat-square" alt="Live Gemini Tests"/>
</p>

**Student:** Parth Pravinbhai Gajera | **Candidate Registration No.:** `1000544` | **School:** Aspee Nutan Academy / WACP International

| Deliverable | Purpose | Direct Link |
| :--- | :--- | :--- |
| **Main Web App (`app.py`)** | Clean, user-focused 3-section coaching app: `1. My Coach Plan`, `2. Pain & Water Check-In`, `3. My Prompts & AI Settings` | [app.py](app.py) |
| **Experiment Notebook (`experiments.ipynb`)** | Live `P01-P10` Gemini execution (`10/10 OK`), hyperparameter tuning sweep (`3/3 OK`), and inline latency plots | [experiments.ipynb](experiments.ipynb) |
| **Dependencies (`requirements.txt`)** | Deployment package manifest using Google's active `google-genai` SDK | [requirements.txt](requirements.txt) |
| **Theme Config (`.streamlit/config.toml`)** | Full Light (`#FAF7F0` + `#D92D20`) and Dark (`#0F1B24` + `#EF4444`) parity | [.streamlit/config.toml](.streamlit/config.toml) |
| **Public App URL** | Hosted Streamlit Community Cloud deployment | [idai103-1000544-parth-parvinbhai-gajera-sa.streamlit.app](https://idai103-1000544-parth-parvinbhai-gajera-sa.streamlit.app/) |

> **Design Split:** The live app (`app.py`) is strictly kept clean for real youth athletes (zero fake seed data, zero jargon, zero evaluator clutter). All validation tests, `Before vs. After` comparisons, `v1 -> v2 -> v3` logs, and edge-case proofs live right here in `README.md` and `experiments.ipynb`.

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 1. Problem Definition, Objectives & Target Audience

### Problem Statement
Aspiring youth athletes outside elite academies lack affordable, position-aware coaching, safe injury adaptations, and practical nutrition advice. Generic internet routines ignore playing position, compound injuries, food allergies, and limited equipment.

### Target Audience

| Audience | Core Challenge | CoachBot AI Solution |
| :--- | :--- | :--- |
| **Youth Athletes (Ages 13 to 18)** | Confusing fitness jargon and unsafe one-size-fits-all plans | Plain-English topics (`Fitness & Strength`, `Injury Recovery`, `Game Smarts`, `Food & Water`, `Match Confidence`) with exact sets, reps, rest, and step-by-step form cues |
| **Under-Resourced & Grassroots Players** | No gym, pool, or professional coach access | Dedicated `No Equipment (Home / Field)` routines using only chairs, walls, or water bottles plus low-cost home meals |
| **Injured / Recovering Players** | Risk of worsening one injury while training another area | Multi-injury safety intersection blocking any move that stresses ANY flagged joint, plus an automatic `>= 5/10` pain lock |
| **School PE Teachers & Local Coaches** | Little time to customize plans per student position | Editable `3. My Prompts & AI Settings` tab to tailor coaching instructions and creativity safely |

### Objectives
- Deliver real-time, personalized youth coaching using Gemini (`google-genai`) via a clean, zero-seed Streamlit interface.
- Adapt every session to sport, position, injuries, pain stage, session length, training style, effort level, equipment, diet, allergies, and live weather.
- Protect growing athletes with strict safety boundaries (no max-weight adult lifts, strict allergy filtering, non-diagnostic medical notices).

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 2. Research Findings & Academic References

| Finding | Evidence / Source | How CoachBot AI Applies It |
| :--- | :--- | :--- |
| **Position Changes Physical Load** | [ExRx.net Exercise Taxonomy](https://exrx.net/Lists/WorkoutMenu) | Tailors exercises and diagrams across `5` sports × `18` roles (e.g., Football Goalkeeper vs. Midfielder, Cricket Fast Bowler vs. Batter) |
| **Compound Injuries Need Intersection Rules** | [NCBI StatPearls: Sports Injury Rehab (NBK566046)](https://www.ncbi.nlm.nih.gov/books/NBK566046/) | Simultaneously excludes lower-body impact AND upper-body overhead loads when both injuries exist (`P02`, `P10`) |
| **Affordable Nutrition & Allergy Safety** | [EatRight (Academy of Nutrition and Dietetics)](https://www.eatright.org/) | Builds 7-day home/hostel meals (`55%` carbs, `25%` protein, `20%` fats) with zero listed allergens (`P04`, `P07`) |
| **Structured XML & JSON Prompting** | [Google Gemini API Prompting Strategies](https://ai.google.dev/gemini-api/docs/prompting-strategies) | Wraps `<ATHLETE_PROFILE>`, `<ATHLETE_MEMORY>`, `<USER_REQUEST>`, and `<OUTPUT_JSON>` for consistent parsed responses |
| **Feedback Loops & Non-Diagnostic Guardrails** | [IJISRT Fitness Web App Study](https://www.ijisrt.com/artificial-intelligence-powered-fitness-web-app), [TIJER Sports Study](https://tijer.org/tijer/papers/TIJERC001307.pdf), [EREPS AI Ethics](https://www.ereps.eu/news/how-can-ai-be-used-fitness) | Includes explicit pain stop cues (`>= 3/10` stop, ask parent/coach/doctor) and separates virtual coaching from medical diagnosis |

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 3. Concept Sketch, User Journey & System Architecture

<p align="center">
  <a href="assets/sketch/sketch_upright.png">
    <img src="assets/sketch/sketch_upright.png" alt="Hand-drawn CoachBot AI Welcome screen wireframe" width="480"/>
  </a>
</p>

```mermaid
flowchart LR
    W["Welcome Form (Required Name + Request + Sport/Position/Pain)"] --> V{"Strict Validation"}
    V -->|Blank| W
    V -->|Valid| C["1. My Coach Plan (Zero Seed -> Build My AI Plan)"]
    C --> H["2. Pain & Water Check-In (0-10 Safety Lock + Weather Water Target)"]
    C --> S["3. My Prompts & AI Settings (Edit P01-P10 + Creativity Controls)"]
```

```mermaid
flowchart TD
    IN["User Inputs + Coach Memory + Live Request"] --> XML["XML Prompt Compiler (P01-P10 Expert Rules)"]
    WX["Open-Meteo Weather API"] --> XML
    XML --> API["google-genai (v1beta): gemini-3-flash-preview"]
    API -->|404 Fast-Fail / 429-503 Backoff| FB["gemini-3.1-flash-lite-preview -> 3.1-flash-lite"]
    API --> OUT["Strict JSON -> Drills / 7-Day Meals / Tactics / 90s Script / Chart"]
    FB --> OUT
```

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 4. Captured User Inputs (Complete Mapping)

| Input Category | App Controls | Supported Values |
| :--- | :--- | :--- |
| **Sport & Position** | `2. Sport *`, `3. Position *` | `5` sports (`Football`, `Cricket`, `Basketball`, `Athletics`, `Badminton`) × `18` roles |
| **Injury History & Pain** | `4. Any Pain or Injury?`, `Edit Profile`, `Pain Slider (0-10)` | Multi-select `7` areas + `4` plain-English stages (`Healthy`, `Hurting Now`, `Recovering`, `Getting Back to Games`) |
| **Training Preferences** | `Session Length`, `Training Style`, `Effort Level`, `Equipment` | `15 / 30 / 45 / 60 min`, `4` styles, `3` effort tiers, `3` equipment tiers (`No Equipment` to `Full Gym + Pool`) |
| **Nutrition & Allergies** | `Food Preference`, `Daily Energy Goal`, `Food Allergies` | `5` diets, `3` calorie goals, `5` strict allergen exclusions (`Dairy`, `Peanuts/Nuts`, `Gluten`, `Soy`, `Eggs/Shellfish`) |
| **Goal & Free-Text Request** | `6. Main Goal`, `7. What do you want help with today? *`, `Coach Memory` | Required request box + persistent athlete memory injected into every Gemini call |

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 5. Models, Hyperparameter Tuning & Prompt Evolution

### Model Migration & Resilience
The brief originally referenced `Gemini 1.5 Pro` and `google-generativeai`. Because `1.5`, `2.0`, and `2.5` endpoints are retired or unavailable for new keys, `app.py` uses Google's active **`google-genai`** SDK on **`v1beta`**:
- **Primary:** `gemini-3-flash-preview`
- **Fallbacks:** `gemini-3.1-flash-lite-preview` -> `gemini-3.1-flash-lite`
- **Resilience:** Instant `404` fast-fail (zero wasted retries) plus `3`-attempt exponential backoff (`1s`, `2s`, `4s`) for `429`/`503` limits.

### Hyperparameter Tuning Table

| Parameter | Recovery / Safety (`P01, P02, P05, P10`) | Creative (`P03, P04, P06, P08`) | Verified Effect |
| :--- | :--- | :--- | :--- |
| **`temperature`** | `0.25 - 0.30` | `0.65 - 0.80` | Low values lock safe repeatable exercises; higher values enrich meal plans, tactics, and visualization scripts |
| **`top_p`** | `0.85 - 0.88` | `0.92 - 0.95` | Keeps token choices tight during injury recovery |
| **`top_k`** | `20 - 35` | `40` | Caps variance inside JSON fields |
| **`response_mime_type`** | `application/json` | `application/json` | Guarantees clean machine-parsed output with zero markdown chatter |

### Prompt Refinement History (`v1` -> `v2` -> `v3`)

| Version | Prompt Design | Issue Observed | Upgrade Made | Safety Pass Rate |
| :--- | :--- | :--- | :--- | :---: |
| **`v1`** | Unstructured 1-line sport prompt | Suggested weighted lunges despite knee pain | Added youth coach role + explicit injury tag | `~60%` |
| **`v2`** | Role + single injury text tag | Multi-injury cases leaked skipping or overhead pushes | Added joint-intersection blocklist + `Temp 0.25` | `~88%` |
| **`v3`** | XML `<ATHLETE_PROFILE>`, `<ATHLETE_MEMORY>`, `<USER_REQUEST>`, deep `P01-P10` rules & strict JSON | Generic fallback text & jargon in UI | Plain-English workflows, distinct outputs per `P01-P10`, zero-seed validation | **`100%`** |

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 6. All 10 Crafted Prompts (`P01` to `P10`)

Every prompt is engineered (`>= 200` chars of specific coaching rules) inside [app.py](app.py) and [experiments.ipynb](experiments.ipynb), and can be edited or reset individually in **`3. My Prompts & AI Settings`**:

| ID | Friendly Name | Category | `Temp / Top-P` | Specialized Output Returned |
| :--- | :--- | :--- | :---: | :--- |
| **`P01`** | Full Workout Plan | Fitness & Strength | `0.30 / 0.88` | 4 drills with exact sets, reps, rest, form cues, position fit, no-gear swap + 7-day chart |
| **`P02`** | Safe Recovery Plan | Injury Recovery | `0.25 / 0.85` | Intersected multi-injury blocklist + pain-capped (`<= 1/10`) drills + doctor red-flag note |
| **`P03`** | Game Tactics | Game Smarts | `0.70 / 0.92` | 3 positional match scenarios (`Situation`, `What to Spot`, `Best Move`, `Practice Drill`) |
| **`P04`** | 7-Day Meal Plan | Food & Water | `0.65 / 0.92` | Full Mon to Sun meal table (`Breakfast`, `Lunch`, `Pre-Training`, `Dinner`, `Hydration`), zero allergens + macro chart |
| **`P05`** | Warm-Up & Cooldown | Injury Recovery | `0.30 / 0.88` | Timed 15-min dynamic warm-up + 10-min cooldown honoring injuries |
| **`P06`** | Match-Day Focus | Match Confidence | `0.75 / 0.95` | Night-before routine, pre-start calm reset, and 10-second mistake recovery plan |
| **`P07`** | Water & Heat Plan | Food & Water | `0.40 / 0.90` | Sport-accurate break plan (`drinks break` / `halftime` / `change of ends`), live heat math + DIY home electrolyte recipe |
| **`P08`** | 90s Visualization | Match Confidence | `0.80 / 0.95` | 5-paragraph first-person sensory rehearsal paired with the 4-4-6 Calm Breath Timer |
| **`P09`** | Quick Decision Drills | Game Smarts | `0.60 / 0.92` | 4 solo/1-partner scan-and-react drills using bottles or shoes |
| **`P10`** | Gentle Stretching | Fitness & Strength | `0.25 / 0.85` | 4 controlled joint-circle and flexibility holds capped at `<= 2/10` discomfort |

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 7. Validation, Before vs. After & Edge-Case Results

### Automated & Live Test Summary

| Suite | Scope Verified | Result |
| :--- | :--- | :--- |
| **Live Notebook ([experiments.ipynb](experiments.ipynb))** | All `10` prompts (`P01-P10`) + `3`-point tuning sweep (`Temp 0.25 / 0.50 / 0.85`, `Top-P 0.80 / 0.90 / 0.95`, `Top-K 20 / 35 / 40`) against **`gemini-3-flash-preview` (`v1beta`)** | **`10 / 10` prompts `OK`** (`9.0s` to `19.6s`, `Avoid_Count` `4` to `5`) + **`3 / 3` sweep `OK`** (`Zero_Unsafe_Drills = True`, inline chart saved) |
| **Automated Suite (`verify_app.py`)** | Blank Welcome form rejection, zero-seed start (`last_result is None`), plain-English categories, `>= 200`-char prompts, multi-injury intersection, allergen-free `P04` meals, Cricket `drinks break` in `P07`, `P03` tactics, `P08` script, Drill 2 swap adaptation, `?cb=` reload persistence round-trip, `404` fast-fail & mocked `429` retry, sport-specific SVGs | **100% Passed** (`0` unhandled exceptions, zero deprecation warnings) |
| **Browser UI & Responsive QA** | Verified Desktop (`1400x850` Light & Dark) and Mobile (`412x915`) | 3 clearly separated nav buttons, clean empty state, wrapped unclipped timer (`Start`, `Reset`, `30s`, `45s`, `60s`, `4-4-6 Calm`), `0px` horizontal overflow on mobile |

### Before vs. After Comparison (Why Prompt Engineering Matters)

| Prompt Style | Actual Output Characteristic |
| :--- | :--- |
| **Before (Generic 1-Line Prompt)** | *"Drink water, do sprints and pushups three times a week, eat healthy meals, and stop if anything hurts."* (Ignores injury, ignores position, gives zero sets/reps/form cues, unsafe for joint pain.) |
| **After (CoachBot AI `v3` Structured Prompt)** | Explicit `Safety Shield` banning jumps/hops/sprinting for `Knee Strain` and banning overhead presses for `Shoulder Pain`; Cricket oval pitch SVG with full `Right-Arm Fast Bowler` label; 4 step-by-step drills with exact sets, reps, rest, and `<= 1/10` pain cap; zero-cost home swap; and allergen-checked meal/hydration plans. |

### Multi-Injury & Position Contrast Test Matrix

| Test Athlete | Constraints Applied | Verified Safe Behavior |
| :--- | :--- | :--- |
| **Aarav (`17`, Cricket Fast Bowler)** | `Knee Strain`, `Recovering`, `Vegetarian`, `veg hostel meals` | Blocks jumps/hops/sprinting; Cricket pitch SVG; pain slider initializes at `4/10` (`Yellow Caution`) |
| **Maya (`14`, Football Midfielder)** | `Healthy`, `Hard / Match Prep`, `No Equipment` | Repeat stamina blocks, soft-landing sticks, bottle-marker swaps, Saturday match load (`8/10`) |
| **Jordan (`16`, Basketball Point Guard)** | `Ankle Sprain + Shoulder Pain`, `Hurting Now`, `Vegan`, `Dairy + Nuts` allergy | Intersects BOTH joints (zero jumps AND zero overhead presses); seated drills only; meal matrix excludes milk, paneer, curd, and nuts |
| **Kwame (`15`, Football Goalkeeper)** | `Wrist / Finger Injury`, `Getting Back to Games`, `No Equipment` | Removes heavy hand loads while delivering goalkeeper scanning and lateral positioning cues |

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 8. Application Walkthrough & Screenshots

<p align="center">
  <img src="assets/screenshots/studio_tour.gif" alt="CoachBot AI Walkthrough Reel across Welcome, Clean Zero-Seed Coach Plan, 7-Day Meal Matrix, Dark Mode, and My Prompts & AI Settings" width="760"/>
</p>

| Welcome Screen (Strict Required Fields) | Clean Zero-Seed Start & 3 Distinct Nav Cards |
| :---: | :---: |
| <a href="assets/screenshots/welcome_screen.png"><img src="assets/screenshots/welcome_screen.png" alt="CoachBot AI Welcome Screen" width="420"/></a> | <a href="assets/screenshots/dashboard_light.png"><img src="assets/screenshots/dashboard_light.png" alt="CoachBot AI Zero-Seed Coach Plan" width="420"/></a> |
| **7-Day Allergen-Safe Meal Matrix (`P04`)** | **Dark Mode Coaching Studio** |
| <a href="assets/screenshots/bento_studio_light.png"><img src="assets/screenshots/bento_studio_light.png" alt="CoachBot AI 7-Day Meal Plan Matrix" width="420"/></a> | <a href="assets/screenshots/dashboard_dark.png"><img src="assets/screenshots/dashboard_dark.png" alt="CoachBot AI Dark Mode Coaching Studio" width="420"/></a> |
| **Mobile Responsive View (`412px` Wrapped Timer)** | **My Prompts & AI Settings (User-Only)** |
| <a href="assets/screenshots/mobile_responsive.png"><img src="assets/screenshots/mobile_responsive.png" alt="CoachBot AI Mobile Layout" width="260"/></a> | <a href="assets/screenshots/logs_tuning_dark.png"><img src="assets/screenshots/logs_tuning_dark.png" alt="CoachBot AI Prompts and AI Settings" width="420"/></a> |
| **Google AI Studio API Key Setup (Masked)** | **Streamlit Cloud Secrets Configuration (Masked)** |
| <a href="assets/screenshots/AI_Studio.png"><img src="assets/screenshots/AI_Studio.png" alt="Google AI Studio Masked API Keys" width="420"/></a> | <a href="assets/screenshots/StreamLit_Settings.png"><img src="assets/screenshots/StreamLit_Settings.png" alt="Streamlit Community Cloud Masked Secrets" width="420"/></a> |

<p align="center"><img src="assets/svg/section_divider.svg" alt="" width="780"/></p>

## 9. Local Setup & Streamlit Community Cloud Deployment

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Get a free API key from [Google AI Studio](https://aistudio.google.com/app/apikey) and save it in `.streamlit/secrets.toml` (never commit secrets):
   ```toml
   GEMINI_API_KEY = "your-key-here"
   ```
3. Run locally:
   ```bash
   streamlit run app.py
   ```
4. **Deploy to Streamlit Community Cloud:** Push `app.py`, `requirements.txt`, `README.md`, `experiments.ipynb`, `.streamlit/config.toml`, and `assets/` to GitHub (`IDAI103-1000544-PARTH-PARVINBHAI-GAJERA-SA`), create a new app on `share.streamlit.io` pointing to `app.py`, add `GEMINI_API_KEY` in **App Settings -> Secrets**, and verify on desktop and mobile.
