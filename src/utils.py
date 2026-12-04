"""Shared utilities: document extraction (.txt/.csv/.pdf/.docx), safe NLTK bootstrap,
synthetic datasets & CV images, Groq LLM helper with offline fallback, and MCQ randomization.
"""

from __future__ import annotations

import hashlib
import io
import os
import random
import re
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import requests
from PIL import Image

BUILTIN_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for", "from",
    "has", "have", "had", "he", "her", "his", "i", "in", "is", "it", "its", "me",
    "my", "not", "of", "on", "or", "our", "she", "that", "the", "their", "them",
    "they", "this", "to", "us", "was", "we", "were", "what", "when", "where",
    "which", "who", "will", "with", "would", "you", "your", "but", "if", "so",
    "do", "does", "did", "can", "could", "should", "about", "into", "over", "after",
    "very", "just", "than", "then", "also", "more", "most", "some", "such", "only",
}

DISNEYLAND_REVIEWS_SAMPLE = """Disneyland Paris was magical! The rides were exciting, staff members were friendly, and the evening parade amazed our kids.
We waited nearly two hours for Space Mountain and the food prices inside the park were ridiculously expensive.
Great atmosphere for families, clean pathways, and wonderful fireworks near Sleeping Beauty Castle.
Disappointing visit because three major attractions were closed for maintenance and queues were poorly managed.
Absolutely loved the Pirates of the Caribbean ride and Mickey Mouse meet-and-greet! Will definitely visit again.
The hotel shuttle was late and the ticket counter staff seemed stressed, though the roller coasters were thrilling."""

SAMPLE_DISCOURSE_TEXT = """Dr. A. P. J. Abdul Kalam led India's missile program at DRDO. He inspired millions of students across the country.
ISRO launched Chandrayaan-3 from Sriharikota in July 2023. The spacecraft landed safely near the lunar south pole.
It carried the Pragyan rover to analyze moon soil. Scientists celebrated the mission because they achieved a historic milestone.
Natural Language Processing enables computers to parse syntax and extract structured knowledge. Semantic Web ontologies store these facts as RDF triples."""

SAMPLE_LABELED_CORPUS = [
    ("SpaceX launched a reusable rocket into low Earth orbit carrying communication satellites.", "Space"),
    ("NASA's telescope captured high-resolution infrared images of distant exoplanets.", "Space"),
    ("ISRO completed lunar orbit insertion for the robotic lander mission.", "Space"),
    ("Astronomers discovered water vapor signatures in a nearby planetary atmosphere.", "Space"),
    ("The rover drilled Martian rock samples to search for ancient biosignatures.", "Space"),
    ("Neural networks optimize weights via backpropagation and gradient descent.", "AI & Tech"),
    ("Transformers rely on scaled dot-product self-attention across token sequences.", "AI & Tech"),
    ("Support vector machines maximize the margin between separating hyperplanes.", "AI & Tech"),
    ("Convolutional filters detect edges, textures, and object parts in images.", "AI & Tech"),
    ("Python libraries like scikit-learn and OpenCV accelerate machine learning pipelines.", "AI & Tech"),
    ("The striker scored a stunning volley in the final minute of the championship match.", "Sports"),
    ("India chased down the target with three overs to spare in the cricket test series.", "Sports"),
    ("Olympic swimmers broke two world records during the freestyle relay finals.", "Sports"),
    ("The tennis player served twelve aces to clinch the straight-sets victory.", "Sports"),
    ("Marathon runners paced steadily through the humid stadium circuit.", "Sports"),
    ("Central banks adjusted interest rates to curb quarterly consumer inflation.", "Finance"),
    ("Technology equities rallied after strong quarterly cloud revenue earnings.", "Finance"),
    ("Portfolio diversification reduces volatility across equity and bond markets.", "Finance"),
    ("Startup founders pitched their SaaS metrics to venture capital investors.", "Finance"),
    ("Export growth strengthened the trade balance and foreign exchange reserves.", "Finance"),
]


def ensure_nltk_resources() -> Dict[str, bool]:
    """Attempt lightweight NLTK corpus downloads without failing if offline."""
    status: Dict[str, bool] = {}
    try:
        import nltk
        resources = [
            ("tokenizers/punkt", "punkt"),
            ("tokenizers/punkt_tab", "punkt_tab"),
            ("corpora/stopwords", "stopwords"),
            ("corpora/wordnet", "wordnet"),
            ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        ]
        for path, name in resources:
            try:
                nltk.data.find(path)
                status[name] = True
            except LookupError:
                try:
                    nltk.download(name, quiet=True)
                    status[name] = True
                except Exception:
                    status[name] = False
    except Exception:
        pass
    return status


def extract_text_from_upload(uploaded_file: Any) -> Tuple[str, str]:
    """Extract plain text from uploaded .txt, .csv, .pdf, or .docx files."""
    if uploaded_file is None:
        return "", "No file provided."
    name = getattr(uploaded_file, "name", "upload.txt").lower()
    raw_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
    if isinstance(raw_bytes, str):
        raw_bytes = raw_bytes.encode("utf-8")

    try:
        if name.endswith(".txt") or name.endswith(".md"):
            text = raw_bytes.decode("utf-8", errors="replace")
            return text.strip(), f"Loaded text file ({len(text)} chars)."
        if name.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(raw_bytes))
            text_cols = [c for c in df.columns if df[c].dtype == object]
            if text_cols:
                lines = df[text_cols[0]].dropna().astype(str).tolist()[:150]
                text = "\n".join(lines)
            else:
                text = df.head(50).to_string(index=False)
            return text.strip(), f"Loaded CSV ({len(df)} rows, using column '{text_cols[0] if text_cols else 'all'}')."
        if name.endswith(".pdf"):
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(raw_bytes))
            pages = [(p.extract_text() or "") for p in reader.pages[:20]]
            text = "\n".join(pages).strip()
            return text, f"Extracted {len(reader.pages)} PDF page(s) ({len(text)} chars)."
        if name.endswith(".docx"):
            import docx
            doc = docx.Document(io.BytesIO(raw_bytes))
            text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            return text.strip(), f"Extracted DOCX ({len(doc.paragraphs)} paragraphs)."
        return raw_bytes.decode("utf-8", errors="replace").strip(), "Decoded generic text file."
    except Exception as exc:
        return "", f"Could not parse file '{name}': {exc}"


def safe_word_tokenize(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?|[^\w\s]", text)


def safe_alpha_tokens(text: str) -> List[str]:
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)


def safe_sent_tokenize(text: str) -> List[str]:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s.strip()]
    return sents if sents else ([text.strip()] if text.strip() else [])


def safe_stopwords() -> set:
    try:
        from nltk.corpus import stopwords
        return set(stopwords.words("english"))
    except Exception:
        return set(BUILTIN_STOPWORDS)


def simple_heuristic_pos(tokens: List[str]) -> List[Tuple[str, str]]:
    """Use NLTK POS tagger if installed; fall back cleanly to linguistic heuristics."""
    try:
        import nltk
        return nltk.pos_tag(tokens)
    except Exception:
        tagged = []
        dets = {"the", "a", "an", "this", "that", "these", "those", "my", "our", "their", "his", "her"}
        preps = {"in", "on", "at", "by", "for", "with", "from", "to", "of", "near", "into", "over", "under"}
        pronouns = {"i", "we", "you", "he", "she", "it", "they", "me", "him", "them", "us"}
        aux = {"is", "are", "was", "were", "be", "been", "am", "has", "have", "had", "will", "would", "can", "could", "should"}
        conjs = {"and", "or", "but", "because", "although", "while", "if"}
        for tok in tokens:
            low = tok.lower()
            if not re.match(r"^[A-Za-z0-9]+", tok):
                tag = "PUNCT"
            elif low.isdigit():
                tag = "CD"
            elif low in dets:
                tag = "DT"
            elif low in preps:
                tag = "IN"
            elif low in pronouns:
                tag = "PRP"
            elif low in aux:
                tag = "VB"
            elif low in conjs:
                tag = "CC"
            elif tok[0].isupper() and len(tok) > 1:
                tag = "NNP"
            elif low.endswith("ly"):
                tag = "RB"
            elif low.endswith("ing"):
                tag = "VBG"
            elif low.endswith("ed"):
                tag = "VBD"
            elif low.endswith(("ous", "ful", "able", "ive", "al", "ic")):
                tag = "JJ"
            elif low.endswith("s") and len(low) > 3 and not low.endswith("ss"):
                tag = "NNS"
            else:
                tag = "NN"
            tagged.append((tok, tag))
        return tagged


def simple_lemmatize(word: str) -> str:
    """Use WordNetLemmatizer if available; fallback to clean morphological rules."""
    low = word.lower()
    try:
        from nltk.stem import WordNetLemmatizer
        lem = WordNetLemmatizer()
        out = lem.lemmatize(low, pos="v")
        if out == low:
            out = lem.lemmatize(low, pos="n")
        return out
    except Exception:
        irregular = {
            "went": "go", "gone": "go", "better": "good", "best": "good",
            "mice": "mouse", "children": "child", "ran": "run", "running": "run",
            "studies": "study", "studying": "study", "leaves": "leaf", "was": "be",
            "were": "be", "is": "be", "are": "be", "amazed": "amaze", "waiting": "wait",
        }
        if low in irregular:
            return irregular[low]
        if len(low) > 4 and low.endswith("ies"):
            return low[:-3] + "y"
        if len(low) > 5 and low.endswith("ing"):
            base = low[:-3]
            if len(base) >= 2 and base[-1] == base[-2]:
                base = base[:-1]
            return base
        if len(low) > 4 and low.endswith("ed"):
            return low[:-2]
        if len(low) > 3 and low.endswith("s") and not low.endswith("ss"):
            return low[:-1]
        return low


def generate_sample_cv_image(preset: str = "Campus Shapes & Objects", size: Tuple[int, int] = (320, 480)) -> np.ndarray:
    """Generate crisp, deterministic synthetic RGB images for CV labs (zero external files needed)."""
    h, w = size
    img = np.full((h, w, 3), 245, dtype=np.uint8)

    if preset == "Campus Shapes & Objects":
        for y in range(h // 2):
            img[y, :] = [215, 232, 248]
        img[h // 2 :, :] = [232, 236, 228]
        cv2.rectangle(img, (40, 80), (190, 260), (65, 95, 130), -1)
        cv2.rectangle(img, (40, 80), (190, 260), (25, 40, 60), 3)
        for rx in [60, 105, 150]:
            for ry in [105, 155, 205]:
                cv2.rectangle(img, (rx, ry), (rx + 25, ry + 30), (245, 235, 175), -1)
                cv2.rectangle(img, (rx, ry), (rx + 25, ry + 30), (30, 30, 30), 2)
        cv2.circle(img, (380, 75), 40, (245, 180, 45), -1)
        cv2.circle(img, (380, 75), 40, (180, 110, 10), 2)
        pts = np.array([[250, 260], [340, 130], [430, 260]], np.int32)
        cv2.fillPoly(img, [pts], (185, 75, 65))
        cv2.polylines(img, [pts], True, (60, 20, 20), 3)
        sq = 18
        for i in range(4):
            for j in range(4):
                c = (25, 25, 25) if (i + j) % 2 == 0 else (240, 240, 240)
                cv2.rectangle(img, (215 + j * sq, 20 + i * sq), (215 + (j + 1) * sq, 20 + (i + 1) * sq), c, -1)

    elif preset == "Traffic & Road Scene":
        img[:, :] = [210, 225, 240]
        cv2.rectangle(img, (0, 180), (w, h), (70, 72, 78), -1)
        for x in range(20, w, 75):
            cv2.rectangle(img, (x, 240), (x + 40, 252), (245, 220, 60), -1)
        cv2.rectangle(img, (60, 165), (190, 215), (30, 110, 195), -1)
        cv2.rectangle(img, (85, 135), (165, 168), (150, 205, 245), -1)
        cv2.circle(img, (90, 218), 18, (25, 25, 25), -1)
        cv2.circle(img, (160, 218), 18, (25, 25, 25), -1)
        cv2.rectangle(img, (280, 175), (410, 220), (195, 55, 55), -1)
        cv2.rectangle(img, (305, 148), (385, 178), (225, 235, 245), -1)
        cv2.circle(img, (310, 222), 16, (25, 25, 25), -1)
        cv2.circle(img, (380, 222), 16, (25, 25, 25), -1)
        cv2.circle(img, (430, 95), 28, (210, 35, 35), -1)
        cv2.putText(img, "STOP", (408, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    else:
        img[:, :] = [235, 240, 246]
        cv2.ellipse(img, (240, 290), (110, 60), 0, 180, 360, (45, 75, 115), -1)
        cv2.ellipse(img, (240, 145), (68, 86), 0, 0, 360, (228, 185, 152), -1)
        cv2.ellipse(img, (240, 145), (68, 86), 0, 0, 360, (120, 85, 65), 2)
        cv2.ellipse(img, (240, 105), (70, 52), 0, 180, 360, (45, 35, 30), -1)
        cv2.circle(img, (215, 132), 9, (255, 255, 255), -1)
        cv2.circle(img, (265, 132), 9, (255, 255, 255), -1)
        cv2.circle(img, (215, 132), 4, (30, 30, 35), -1)
        cv2.circle(img, (265, 132), 4, (30, 30, 35), -1)
        cv2.line(img, (240, 135), (236, 162), (140, 95, 75), 2)
        cv2.ellipse(img, (240, 178), (24, 12), 0, 15, 165, (165, 65, 65), 3)
        cv2.rectangle(img, (25, 25), (105, 105), (40, 120, 100), 3)
        cv2.line(img, (25, 25), (105, 105), (40, 120, 100), 2)
        cv2.line(img, (105, 25), (25, 105), (40, 120, 100), 2)

    return img


def load_image_from_upload_or_preset(uploaded_file: Any, preset: str) -> np.ndarray:
    """Return RGB uint8 numpy image from an uploaded file or synthetic preset."""
    if uploaded_file is not None:
        raw = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        max_dim = 640
        if max(pil_img.size) > max_dim:
            pil_img.thumbnail((max_dim, max_dim))
        return np.array(pil_img, dtype=np.uint8)
    return generate_sample_cv_image(preset)


def call_groq_or_simulate(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.3,
    max_tokens: int = 350,
) -> Tuple[str, str]:
    """Call Groq OpenAI-compatible API if GROQ_API_KEY is configured; otherwise run deterministic simulator."""
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b").strip()
    if not api_key:
        try:
            import streamlit as st
            api_key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
            model = str(st.secrets.get("GROQ_MODEL", model)).strip()
        except Exception:
            pass

    if api_key:
        try:
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": float(temperature),
                    "max_tokens": int(max_tokens),
                },
                timeout=15,
            )
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"]
                return content, f"Live Groq API ({model})"
        except Exception:
            pass

    sents = safe_sent_tokenize(user_prompt)
    key_summary = " ".join(sents[:2]) if sents else user_prompt[:200]
    hallucination_note = (
        "Higher temperature increases token entropy and hallucination risk when external grounding is absent."
        if temperature >= 0.7
        else "Low temperature narrows the Softmax distribution toward high-probability, grounded tokens."
    )
    simulated = (
        f"[Offline LLM Simulation Mode — Temp={temperature:.2f}]\n\n"
        f"**Structured Response:**\n"
        f"- **System Framing Applied:** {system_prompt[:120]}\n"
        f"- **Extracted Core Context:** {key_summary[:260]}\n"
        f"- **Decoding Behavior:** {hallucination_note}\n\n"
        f"_Tip: Add `GROQ_API_KEY` in `.streamlit/secrets.toml` to route this exact prompt live to Groq (`{model}`)._"
    )
    return simulated, "Offline Deterministic Simulator (set GROQ_API_KEY for live LLM)"


def get_shuffled_mcqs(
    questions: List[Dict[str, Any]],
    username: str,
    module_id: int,
    attempt_seed: int = 0,
) -> List[Dict[str, Any]]:
    """Return a copy of the 5 MCQs where options (and correct answer position) are randomized
    cleanly per user/module/attempt.
    """
    seed_str = f"{username}::mod_{module_id}::attempt_{attempt_seed}"
    seed_int = int(hashlib.sha256(seed_str.encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed_int)

    randomized: List[Dict[str, Any]] = []
    for idx, q in enumerate(questions):
        opts = list(q["options"])
        rng.shuffle(opts)
        randomized.append(
            {
                "qid": q.get("qid", f"m{module_id}_q{idx + 1}"),
                "question": q["question"],
                "options": opts,
                "answer": q["answer"],
                "explanation": q["explanation"],
            }
        )
    return randomized
