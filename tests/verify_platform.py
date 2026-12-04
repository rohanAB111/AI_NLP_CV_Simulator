"""End-to-end automated verification suite for the PGCP-AI NLP & CV Simulation Platform.
Verifies syntax, deployment hygiene, database auth/CRUD, file/image uploads, 55 randomized MCQs,
all 11 NLP/CV engines, and Streamlit UI execution paths.
"""

from __future__ import annotations

import io
import os
import py_compile
import sys
import tempfile
import types
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))


def test_syntax_and_deployment_hygiene():
    py_files = list(ROOT_DIR.rglob("*.py"))
    assert len(py_files) >= 9, f"Expected >= 9 python files, found {len(py_files)}"
    for pf in py_files:
        py_compile.compile(str(pf), doraise=True)
        txt = pf.read_text(encoding="utf-8")
        if pf.name != "verify_platform.py":
            assert "use_container_width" not in txt, f"Deprecated use_container_width found in {pf}"
            assert "[cite:" not in txt, f"Citation marker found in {pf}"

    # Verify required deployment files exist
    for req_file in [
        "app.py",
        "requirements.txt",
        "packages.txt",
        "supabase_schema.sql",
        "README.md",
        ".gitignore",
        ".streamlit/config.toml",
        ".streamlit/secrets.toml.example",
    ]:
        assert (ROOT_DIR / req_file).exists(), f"Missing required deployment file: {req_file}"

    reqs = (ROOT_DIR / "requirements.txt").read_text(encoding="utf-8")
    assert "opencv-python-headless" in reqs and "streamlit>=" in reqs

    print(f"[PASS] Syntax & Streamlit 2026 deployment hygiene passed for {len(py_files)} Python files.")


def test_database_and_roles():
    from src.database import DatabaseManager

    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test_pgcp.db")
        db = DatabaseManager(db_path=db_path, force_sqlite=True)
        assert db.backend == "sqlite"

        # 1. Seeded accounts + role checks
        ok, _, u_adm = db.authenticate("admin", "admin@123", expected_role="admin")
        assert ok and u_adm["role"] == "admin"
        ok, _, u_fac = db.authenticate("faculty", "faculty@123", expected_role="faculty")
        assert ok and u_fac["role"] == "faculty"
        ok, _, u_stu = db.authenticate("student1", "student@123", expected_role="student")
        assert ok and u_stu["role"] == "student"

        # Role mismatch must fail
        ok_bad, _, _ = db.authenticate("student1", "student@123", expected_role="admin")
        assert not ok_bad

        # 2. Bulk CSV onboarding with default <firstname>@123 password
        csv_data = "username,full_name,email,role,password,batch\npriya_p,Priya Patil,priya@cdac.in,student,,PGCP-AI Aug 2026\n"
        created, skipped, _ = db.bulk_import_users_csv(csv_data)
        assert created == 1 and skipped == 0
        ok_p, _, _ = db.authenticate("priya_p", "priya@123", expected_role="student")
        assert ok_p, "Default firstname@123 password failed"

        # 3. Learning Takeaway & Quiz persistence + best score retention
        ok_t, _ = db.save_learning_takeaway("priya_p", 6, "Scaling by sqrt(d_k) stabilizes Softmax attention gradients.")
        assert ok_t
        ok_q1, _ = db.save_quiz_result("priya_p", 6, 4, 5, {"m6_q1": {"is_right": True}})
        assert ok_q1
        ok_q2, _ = db.save_quiz_result("priya_p", 6, 2, 5, {"m6_q1": {"is_right": False}})
        assert ok_q2
        rec = db.get_module_progress("priya_p", 6)
        assert rec["quiz_score"] == 4, "Best score must be retained across attempts"
        assert rec["quiz_passed"] is True and rec["quiz_attempts"] == 2
        assert "sqrt(d_k)" in rec["learning_takeaway"]

        # 4. Supabase URL normalization check (prevent PGRST125 double /rest/v1)
        db.supabase_url = "https://demo.supabase.co"
        assert db._sb_endpoint("pgcp_nlp_cv_users") == "https://demo.supabase.co/rest/v1/pgcp_nlp_cv_users"

        # 5. Reset & delete
        ok_r, _ = db.reset_password("priya_p", "newpass99")
        assert ok_r
        assert db.authenticate("priya_p", "newpass99", "student")[0]
        assert db.delete_user("priya_p")[0]
        assert not db.delete_user("admin")[0], "Primary admin must be protected"

    print("[PASS] Database Auth, Roles, Bulk CSV, Takeaway & Quiz Persistence verified.")


def test_file_and_image_uploads():
    import docx
    from PIL import Image
    from pypdf import PdfWriter
    from src.utils import extract_text_from_upload, load_image_from_upload_or_preset

    class FakeUpload:
        def __init__(self, name: str, data: bytes):
            self.name = name
            self._data = data

        def getvalue(self):
            return self._data

    # TXT
    t, _ = extract_text_from_upload(FakeUpload("notes.txt", b"Natural Language Processing lab"))
    assert "Natural Language Processing" in t

    # CSV
    t, _ = extract_text_from_upload(FakeUpload("reviews.csv", b"review,rating\nAwesome rides,5\nLong queue,2\n"))
    assert "Awesome rides" in t and "Long queue" in t

    # DOCX
    d = docx.Document()
    d.add_paragraph("Computer Vision uses OpenCV and Vision Transformers.")
    buf = io.BytesIO()
    d.save(buf)
    t, _ = extract_text_from_upload(FakeUpload("doc.docx", buf.getvalue()))
    assert "Vision Transformers" in t

    # PDF
    w = PdfWriter()
    w.add_blank_page(width=200, height=200)
    pbuf = io.BytesIO()
    w.write(pbuf)
    _, msg = extract_text_from_upload(FakeUpload("empty.pdf", pbuf.getvalue()))
    assert "Extracted 1 PDF page" in msg

    # JPEG / PNG Image Upload
    img_buf = io.BytesIO()
    Image.new("RGB", (300, 200), color=(40, 110, 180)).save(img_buf, format="PNG")
    arr = load_image_from_upload_or_preset(FakeUpload("sample.png", img_buf.getvalue()), "Campus Shapes & Objects")
    assert arr.shape == (200, 300, 3)

    print("[PASS] Document (.txt, .csv, .docx, .pdf) & Image (.png/.jpg) upload handlers verified.")


def test_mcq_bank_and_randomization():
    from src.quiz_bank import QUIZ_BANK
    from src.utils import get_shuffled_mcqs

    assert len(QUIZ_BANK) == 11, "Must have 11 modules in QUIZ_BANK"
    answer_positions = set()
    for mid in range(1, 12):
        qs = QUIZ_BANK[mid]
        assert len(qs) == 5, f"Module {mid} must have 5 MCQs"
        for q in qs:
            assert len(q["options"]) == 4
            assert len(set(q["options"])) == 4
            assert q["answer"] in q["options"], f"Answer missing in options for {q['qid']}"
            assert len(q["explanation"]) > 15

        shuf = get_shuffled_mcqs(qs, username="student1", module_id=mid, attempt_seed=mid)
        for sq in shuf:
            answer_positions.add(sq["options"].index(sq["answer"]))

    assert len(answer_positions) == 4, f"Expected randomized answers across all 4 slots, got {answer_positions}"

    ui_src = (ROOT_DIR / "src" / "modules_ui.py").read_text(encoding="utf-8")
    assert "index=None" in ui_src, "st.radio must enforce index=None (no preselect)"
    print(f"[PASS] 55 MCQs verified; randomized answer positions span all 4 slots {sorted(answer_positions)} with index=None.")


def test_all_11_engines():
    from src.cv_engine import (
        process_opencv_basics,
        run_conv_and_resnet_lab,
        run_cv_applications_lab,
        run_edges_and_features,
        run_nms_simulation,
        run_vit_patch_lab,
        simulate_transfer_learning,
    )
    from src.nlp_engine import (
        analyze_linguistic_levels,
        build_corpus_embeddings,
        compute_next_token_softmax,
        compute_self_attention,
        run_deep_parsing_and_ie,
        run_markov_and_entropy,
        run_shallow_parsing_pipeline,
        run_text_classification_and_clustering,
        score_sentiment_text,
        simulate_bert_mlm_and_nsp,
        simulate_lstm_gru_step,
        synthesize_speech_dsp,
        transliterate_and_spellcheck,
    )
    from src.utils import (
        DISNEYLAND_REVIEWS_SAMPLE,
        SAMPLE_DISCOURSE_TEXT,
        SAMPLE_LABELED_CORPUS,
        call_groq_or_simulate,
        generate_sample_cv_image,
    )

    # M1
    r1 = analyze_linguistic_levels("Could you open the window near the river bank?", window_size=3)
    assert r1["nlu_frame"]["intent"] == "Query/Request" and len(r1["morphology"]) > 0
    r1_art = analyze_linguistic_levels("x = (a + b) * 2")
    assert "Artificial" in r1_art["language_type"]

    # M2
    for st_name in ("Porter", "Snowball", "Lancaster"):
        r2 = run_shallow_parsing_pipeline(DISNEYLAND_REVIEWS_SAMPLE + " river bank water", stemmer_name=st_name)
        assert r2["filtered_count"] > 0 and len(r2["wsd_results"]) >= 1

    # M3
    for meth in ("TF-IDF", "TextRank (Graph Similarity)"):
        r3 = run_deep_parsing_and_ie(SAMPLE_DISCOURSE_TEXT, summary_ratio=0.5, summary_method=meth)
        assert len(r3["summary"]) > 20 and len(r3["triples"]) > 0 and len(r3["anaphora"]) > 0

    # M4
    r4a = run_markov_and_entropy(SAMPLE_DISCOURSE_TEXT, "ISRO launched Chandrayaan near the pole", n_order=2, laplace_alpha=0.5)
    assert r4a["perplexity"] > 1.0 and len(r4a["generated_text"]) > 10
    r4b = run_text_classification_and_clustering(SAMPLE_LABELED_CORPUS, "ISRO rocket orbit launch", svm_c=2.0, n_clusters=4)
    assert r4b["svm_query_pred"] == "Space"

    # M5
    r5a = build_corpus_embeddings(SAMPLE_DISCOURSE_TEXT + " " + DISNEYLAND_REVIEWS_SAMPLE, window=2, emb_dim=6)
    assert r5a["sim_matrix"].shape[0] == len(r5a["vocab"])
    r5b = simulate_lstm_gru_step(0.8, 0.5, 1.2, 1.0, 0.8, 1.0)
    assert 0.0 <= r5b["lstm_forget_gate"] <= 1.0 and 0.0 <= r5b["gru_update_gate"] <= 1.0
    r5c = score_sentiment_text("Great rides and magical fireworks!")
    assert r5c["label"] == "Positive"

    # M6
    r6a = compute_self_attention("Transformers use scaled self attention", d_k=16, use_scaling=True)
    assert abs(float(r6a["attention_weights"][0].sum()) - 1.0) < 1e-5
    r6b = compute_next_token_softmax("Transformers compute deep", temperature=0.5, top_k=4, top_p=0.85)
    assert abs(float(r6b["Final Sampling Prob"].sum()) - 1.0) < 1e-3
    sim_out, _ = call_groq_or_simulate("Summarize concisely.", SAMPLE_DISCOURSE_TEXT, temperature=0.3)
    assert len(sim_out) > 20

    # M7
    r7a = simulate_bert_mlm_and_nsp("BERT uses [MASK] attention", "BERT uses attention", "Attention links tokens")
    assert len(r7a["mlm_df"]) == 5 and 0.0 <= r7a["nsp_is_next_prob"] <= 1.0
    r7b = synthesize_speech_dsp(150.0, "/i/ (as in see)", 0.03)
    assert len(r7b["signal"]) == 3200 and r7b["rms_energy"] > 0
    r7c = transliterate_and_spellcheck("namaste bharat transfromer")
    assert "नमस्ते" in r7c["devanagari_transliteration"] and len(r7c["spell_suggestions"]) >= 1

    # M8
    img = generate_sample_cv_image("Campus Shapes & Objects")
    for mode in ("RGB", "Grayscale", "HSV Visualization", "LAB Visualization"):
        r8 = process_opencv_basics(img, color_mode=mode, filter_type="Gaussian Blur", threshold_mode="Otsu Automatic", morph_op="Opening")
        assert r8["processed_rgb"].shape == img.shape

    # M9
    for em in ("Canny", "Sobel Magnitude", "Prewitt", "Laplacian"):
        r9 = run_edges_and_features(img, edge_method=em, orb_max_kp=150, bovw_clusters=6)
        assert r9["edges_img"].shape == img.shape[:2] and r9["orb_kp_count"] > 0
    tl = simulate_transfer_learning("ResNet-50", 80, 1000)
    assert tl["trainable_params_m"] < tl["total_params_m"]

    # M10
    r10a = run_conv_and_resnet_lab(img, "Vertical Edge (Sobel X)", stride=2, padding=1, apply_relu=True, network_depth=50)
    assert r10a["actual_shape"] == r10a["output_shape"]
    r10b = run_vit_patch_lab(img, patch_size=32, query_patch_idx=10)
    assert r10b["num_patches"] == 64 and r10b["attention_overlay"].shape == (256, 256, 3)

    # M11
    r11a = run_nms_simulation(img, conf_thresh=0.45, iou_thresh=0.45)
    assert r11a["kept_count"] < r11a["raw_count"] and r11a["kept_count"] >= 2
    r11b = run_cv_applications_lab(img, None, lowe_ratio=0.75, min_contour_area=500, inpaint_radius=5)
    assert r11b["contours_found"] >= 1 and r11b["recreated_img"].shape == img.shape

    print("[PASS] All 11 NLP & Computer Vision computational engines verified end-to-end.")


def test_streamlit_ui_dry_run():
    """Dry-run every Streamlit page & all 11 module UIs using a lightweight Streamlit stub."""
    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def __getattr__(self, name):
            return getattr(st_stub, name)

    class _SessionState(dict):
        def __getattr__(self, k):
            return self[k]

        def __setattr__(self, k, v):
            self[k] = v

    st_stub = types.ModuleType("streamlit")
    st_stub.session_state = _SessionState()
    st_stub.secrets = {}
    st_stub.sidebar = _Ctx()
    st_stub.set_page_config = lambda **kw: None
    st_stub.cache_resource = lambda fn: fn
    st_stub.markdown = lambda *a, **kw: None
    st_stub.title = lambda *a, **kw: None
    st_stub.header = lambda *a, **kw: None
    st_stub.subheader = lambda *a, **kw: None
    st_stub.caption = lambda *a, **kw: None
    st_stub.write = lambda *a, **kw: None
    st_stub.info = lambda *a, **kw: None
    st_stub.success = lambda *a, **kw: None
    st_stub.warning = lambda *a, **kw: None
    st_stub.error = lambda *a, **kw: None
    st_stub.code = lambda *a, **kw: None
    st_stub.json = lambda *a, **kw: None
    st_stub.metric = lambda *a, **kw: None
    st_stub.dataframe = lambda *a, **kw: None
    st_stub.bar_chart = lambda *a, **kw: None
    st_stub.line_chart = lambda *a, **kw: None
    st_stub.pyplot = lambda *a, **kw: None
    st_stub.image = lambda *a, **kw: None
    st_stub.rerun = lambda: None
    st_stub.download_button = lambda *a, **kw: False
    st_stub.button = lambda *a, **kw: False
    st_stub.file_uploader = lambda *a, **kw: None
    st_stub.checkbox = lambda label, value=False, **kw: value
    st_stub.text_input = lambda label, value="", **kw: value
    st_stub.text_area = lambda label, value="", **kw: value
    st_stub.slider = lambda label, min_value=0, max_value=10, value=None, *a, **kw: min_value if value is None else value
    st_stub.select_slider = lambda label, options=None, value=None, **kw: options[0] if value is None else value
    st_stub.selectbox = lambda label, options=None, index=0, **kw: options[index]
    st_stub.radio = lambda label, options=None, index=0, **kw: None if index is None else options[index]
    st_stub.columns = lambda spec, **kw: [_Ctx() for _ in range(spec if isinstance(spec, int) else len(spec))]
    st_stub.tabs = lambda names: [_Ctx() for _ in names]
    st_stub.expander = lambda *a, **kw: _Ctx()

    sys.modules["streamlit"] = st_stub

    from src.config import DEVELOPER_CREDIT
    from src.dashboards import (
        render_admin_dashboard,
        render_faculty_dashboard,
        render_login_page,
        render_student_overview,
    )
    from src.database import DatabaseManager
    from src.modules_ui import render_module_page

    assert DEVELOPER_CREDIT == "Developed by Dr. Rohan Borgalli, AI Trainer and Consultant"

    with tempfile.TemporaryDirectory() as tmp:
        db = DatabaseManager(db_path=os.path.join(tmp, "ui_test.db"), force_sqlite=True)
        _, _, user = db.authenticate("student1", "student@123", "student")

        # Seed one progress record so faculty/student analytics render with live data too
        db.save_learning_takeaway("student1", 1, "Pragmatics captures context beyond literal semantics.")
        db.save_quiz_result("student1", 1, 5, 5, {"m1_q1": {"is_right": True}})

        render_login_page(db)
        render_student_overview(db, user)
        render_faculty_dashboard(db)
        render_admin_dashboard(db)
        for mid in range(1, 12):
            render_module_page(db, user, mid)

    print("[PASS] Streamlit UI dry-run passed across Login, Student/Faculty/Admin Dashboards, and ALL 11 Modules!")


if __name__ == "__main__":
    test_syntax_and_deployment_hygiene()
    test_database_and_roles()
    test_file_and_image_uploads()
    test_mcq_bank_and_randomization()
    test_all_11_engines()
    test_streamlit_ui_dry_run()
    print("\nALL END-TO-END VERIFICATION CHECKS PASSED 100%!")
