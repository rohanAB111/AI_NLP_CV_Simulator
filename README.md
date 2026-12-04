# PGCP-AI NLP & Computer Vision Interactive Simulation Platform

**Developed by Dr. Rohan Borgalli, AI Trainer and Consultant**

An end-to-end, GitHub-deployable Streamlit virtual simulation platform mapping all **20 sessions (120 Hours: 40T + 60L + 20SL)** of the **CDAC PGCP-AI Natural Language Processing & Computer Vision** syllabus into **11 structured hands-on modules** (7 NLP + 4 Computer Vision).

## Key Features
- **Role-Based Authentication:** Student, Faculty, and Admin login with salted SHA-256 hashing, student self-registration, and Admin bulk CSV user import (`<firstname>@123` default password support).
- **11 Complete Interactive Modules:** Each module includes **Theory & Syllabus Concepts**, **Step-by-Step Practical Lab Guide**, **Live Interactive Lab** (text input, `.txt`/`.csv`/`.pdf`/`.docx` document upload, or `.jpg`/`.png` image upload with real-time parameter sliders), and **Learning Takeaway + Quick 5 MCQs**.
- **Randomized MCQs with No Preselect:** All 55 MCQs (5 per module) dynamically shuffle option positions per user/attempt and enforce `index=None` (no preselected option) until the student explicitly selects all 5 answers.
- **Actual Cloud Database Integration:** Native **Supabase PostgreSQL** integration via PostgREST (`requests`) with automatic zero-config **SQLite fallback** for local testing.
- **Streamlit 1.50+ / 1.68+ Ready:** Uses modern `width="stretch"` layouts (zero deprecated `use_container_width` arguments) and includes both `opencv-python-headless` (`requirements.txt`) and `libgl1` / `libglib2.0-0` (`packages.txt`) for smooth Linux cloud builds.

## Quick Deployment on GitHub + Supabase + Streamlit Community Cloud

### Step 1: Initialize Supabase PostgreSQL (Free Tier)
1. Create a free project at [supabase.com](https://supabase.com).
2. Open **SQL Editor**, paste the contents of `supabase_schema.sql`, and click **Run**.
3. Copy your **Project URL** (`https://<id>.supabase.co`) and **API Key** (`anon` or `service_role`) from **Project Settings -> API**.

### Step 2: Push Repository to GitHub
```bash
git init
git add .
git commit -m "Initial deploy: PGCP-AI NLP & CV Simulation Platform"
git branch -M main
git remote add origin https://github.com/<your-username>/pgcp-ai-nlp-cv-simulator.git
git push -u origin main
```

### Step 3: Deploy on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io) -> **Create app**.
2. Select your GitHub repository, branch `main`, and main file path `app.py`.
3. Click **Advanced settings** -> confirm **Python 3.12** -> paste your secrets:
   ```toml
   SUPABASE_URL = "https://YOUR_PROJECT_ID.supabase.co"
   SUPABASE_KEY = "YOUR_SUPABASE_API_KEY"
   GROQ_API_KEY = "gsk_OPTIONAL_GROQ_KEY"
   GROQ_MODEL = "openai/gpt-oss-20b"
   ```
4. Click **Deploy!**

## Default Demo Accounts (Update via Admin Panel after Deploy)
| Role | Username | Password |
| :--- | :--- | :--- |
| **Admin** | `admin` | `admin@123` |
| **Faculty** | `faculty` | `faculty@123` |
| **Student** | `student1` | `student@123` |

## Local Run & Automated Verification
```bash
pip install -r requirements.txt
python tests/verify_platform.py
streamlit run app.py
```
