# Mascot Waving Video / Frames Folder

Place your 3D waving character video OR pre-extracted frames right here:

Option 1 (Automatic Frame Extraction on App Load):
- Drop your video file (`.mp4`, `.mov`, or `.webm`, e.g. `coach_wave.mp4`) directly inside `assets/mascot/`.
- `app.py` automatically detects it, extracts optimized 24fps WebP frames using OpenCV (`cv2`) + Pillow inside `@st.cache_data`, removes uniform backdrop if requested, and plays them smoothly as a frameless looping animation on the right side of the Welcome page.

Option 2 (Best Performance for Streamlit Cloud — Zero Video Codec Overhead):
- Run `python Docs/extract_mascot_frames.py path/to/your_video.mp4` once locally.
- That saves ~36–48 lightweight WebP frames into `assets/mascot/frames/` (and removes the heavy raw `.mp4` bloat before pushing to GitHub).
- `app.py` prioritizes `assets/mascot/frames/*.webp` (or `.png` / `.jpg`) automatically whenever present!
