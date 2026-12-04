"""Interactive Streamlit UI for all 11 PGCP-AI NLP & CV Modules
plus unified Learning Takeaway & Randomized 5-MCQ Assessment engine (no preselect).
Compatible with Streamlit 1.50+ / 1.68+ (uses width="stretch", zero deprecated args).
"""

from __future__ import annotations

import time
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import MODULES_BLUEPRINT, PASS_SCORE_THRESHOLD
from src.cv_engine import (
    CONV_KERNELS,
    DETECTOR_COMPARISON_DF,
    process_opencv_basics,
    run_conv_and_resnet_lab,
    run_cv_applications_lab,
    run_edges_and_features,
    run_nms_simulation,
    run_vit_patch_lab,
    simulate_transfer_learning,
)
from src.database import DatabaseManager
from src.nlp_engine import (
    FLASK_TEMPLATE_CODE,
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
from src.quiz_bank import QUIZ_BANK
from src.theory_content import MODULE_PRACTICAL_GUIDE, MODULE_THEORY
from src.utils import (
    DISNEYLAND_REVIEWS_SAMPLE,
    SAMPLE_DISCOURSE_TEXT,
    SAMPLE_LABELED_CORPUS,
    call_groq_or_simulate,
    extract_text_from_upload,
    get_shuffled_mcqs,
    load_image_from_upload_or_preset,
)


def _text_or_document_input(
    module_id: int,
    default_text: str,
    label: str = "Enter text or upload a document (.txt, .csv, .pdf, .docx)",
) -> str:
    """Reusable input block allowing students to type/paste text OR upload a document."""
    up = st.file_uploader(
        "Upload Document (Optional — overrides text box below)",
        type=["txt", "csv", "pdf", "docx"],
        key=f"m{module_id}_doc_upload",
    )
    active_default = default_text
    if up is not None:
        extracted, status = extract_text_from_upload(up)
        if extracted:
            st.success(f"Document loaded: {status}")
            active_default = extracted
            st.session_state[f"m{module_id}_text_area"] = extracted
        else:
            st.warning(status)

    text_val = st.text_area(label, value=active_default, height=130, key=f"m{module_id}_text_area")
    return text_val.strip() or default_text


def _image_or_preset_input(
    module_id: int,
    label: str = "Upload Image (.jpg / .png) or choose built-in CV preset",
) -> np.ndarray:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        up = st.file_uploader(label, type=["jpg", "jpeg", "png"], key=f"m{module_id}_img_upload")
    with c2:
        preset = st.selectbox(
            "Built-in Synthetic CV Scene",
            ["Campus Shapes & Objects", "Traffic & Road Scene", "Synthetic Portrait & Texture"],
            key=f"m{module_id}_img_preset",
        )
    return load_image_from_upload_or_preset(up, preset)


# ==============================================================================
# UNIFIED LEARNING TAKEAWAY & RANDOMIZED 5-MCQ WIDGET (NO PRESELECT)
# ==============================================================================
def render_takeaway_and_quiz(db: DatabaseManager, user: Dict[str, Any], module_id: int) -> None:
    username = user["username"]
    existing = db.get_module_progress(username, module_id) or {}

    st.subheader("1. Module Learning Takeaway")
    st.caption("Summarize in 2–4 sentences what you observed by changing parameters in this module's lab.")
    takeaway_key = f"takeaway_input_{username}_{module_id}"
    takeaway_text = st.text_area(
        "Your Key Learning Takeaway",
        value=existing.get("learning_takeaway", ""),
        height=110,
        placeholder="Example: Lowering Softmax temperature sharpened probability mass onto the top token, while higher temperature flattened it...",
        key=takeaway_key,
    )
    if st.button("Save Learning Takeaway", key=f"save_takeaway_btn_{module_id}", type="primary"):
        if len(takeaway_text.strip()) < 12:
            st.warning("Please write a meaningful takeaway (at least 12 characters) before saving.")
        else:
            ok, msg = db.save_learning_takeaway(username, module_id, takeaway_text)
            if ok:
                st.success(f"Learning takeaway saved! ({msg})")
            else:
                st.error(msg)

    st.markdown("---")
    st.subheader("2. Quick 5-MCQ Knowledge Check (Randomized Options — No Preselect)")

    if existing.get("quiz_attempts", 0) > 0:
        badge = "PASSED" if existing.get("quiz_passed") else "ATTEMPTED"
        st.info(
            f"Best Recorded Score: **{existing.get('quiz_score', 0)} / {existing.get('quiz_total', 5)}** "
            f"| Attempts: **{existing.get('quiz_attempts', 0)}** | Status: **{badge}** (Pass threshold: {PASS_SCORE_THRESHOLD}/5)"
        )

    seed_state_key = f"quiz_seed_{username}_{module_id}"
    if seed_state_key not in st.session_state:
        st.session_state[seed_state_key] = int(existing.get("quiz_attempts", 0))

    questions = get_shuffled_mcqs(
        QUIZ_BANK[module_id],
        username=username,
        module_id=module_id,
        attempt_seed=st.session_state[seed_state_key],
    )

    selections: Dict[str, Any] = {}
    for idx, q in enumerate(questions, start=1):
        st.markdown(f"**Q{idx}. {q['question']}**")
        # index=None guarantees NO preselected option; student must explicitly choose.
        sel = st.radio(
            f"Select answer for Q{idx}",
            options=q["options"],
            index=None,
            key=f"mcq_{username}_m{module_id}_s{st.session_state[seed_state_key]}_{q['qid']}",
            label_visibility="collapsed",
        )
        selections[q["qid"]] = sel

    col_sub, col_res = st.columns([1.2, 1])
    with col_sub:
        submit_clicked = st.button("Submit 5 MCQs & Save Score", key=f"submit_mcq_{module_id}", type="primary")
    with col_res:
        if st.button("Reshuffle Options (New Attempt)", key=f"reshuffle_mcq_{module_id}"):
            st.session_state[seed_state_key] += 1
            st.rerun()

    if submit_clicked:
        unanswered = [f"Q{i}" for i, q in enumerate(questions, start=1) if selections[q["qid"]] is None]
        if unanswered:
            st.warning(f"Please select an option for all 5 questions before submitting. Unanswered: {', '.join(unanswered)}")
            return

        score = 0
        answer_log = {}
        for idx, q in enumerate(questions, start=1):
            chosen = selections[q["qid"]]
            is_right = chosen == q["answer"]
            if is_right:
                score += 1
            answer_log[q["qid"]] = {"selected": chosen, "correct": q["answer"], "is_right": is_right}

        ok, msg = db.save_quiz_result(username, module_id, score, len(questions), answer_log)
        if score >= PASS_SCORE_THRESHOLD:
            st.success(f"Score: **{score} / {len(questions)}** — Passed! ({msg})")
        else:
            st.warning(
                f"Score: **{score} / {len(questions)}** — Score {PASS_SCORE_THRESHOLD}/5 or higher to pass. "
                f"Review explanations below and try reshuffling! ({msg})"
            )

        with st.expander("Detailed Answer Review & Explanations", expanded=True):
            for idx, q in enumerate(questions, start=1):
                chosen = selections[q["qid"]]
                if chosen == q["answer"]:
                    st.markdown(f"✅ **Q{idx} Correct** — *{chosen}*\n\n> {q['explanation']}")
                else:
                    st.markdown(f"❌ **Q{idx} Incorrect** — You chose *{chosen}*; Correct answer: **{q['answer']}**\n\n> {q['explanation']}")


# ==============================================================================
# INDIVIDUAL INTERACTIVE LAB RENDERERS (MODULES 1 TO 11)
# ==============================================================================
def _lab_module_1() -> None:
    default_txt = (
        "Could you open the lab window? Dr. Kalam inspired engineering students across India. "
        "The scientist walked near the river bank before teaching computational linguistics."
    )
    text = _text_or_document_input(1, default_txt)
    c1, c2 = st.columns(2)
    with c1:
        win = st.slider("Syntagmatic N-gram Window Size", 2, 4, 2, key="m1_win")
    with c2:
        preset_test = st.selectbox(
            "Quick Test Utterance",
            ["Use Text Box Above", "x = (a + b) * 2", "Could you pass the salt?", "Oh great! The server crashed again."],
            key="m1_preset",
        )
    active_text = text if preset_test == "Use Text Box Above" else preset_test
    res = analyze_linguistic_levels(active_text, window_size=win)

    m1, m2, m3 = st.columns(3)
    m1.metric("Detected Language Type", res["language_type"])
    m2.metric("Word Tokens", res["nlu_frame"]["token_count"])
    m3.metric("Detected NLU Intent", res["nlu_frame"]["intent"])

    st.markdown("**Semantics vs. Pragmatics Analysis**")
    for cue in res["pragmatic_cues"]:
        st.info(cue)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Syntagmatic Relations (Horizontal Sequence)**")
        st.write(res["syntagmatic"][:12])
        st.markdown("**NLU Structured Frame → NLG Output**")
        st.json(res["nlu_frame"])
        st.success(f"NLG Response: {res['nlg_output']}")
    with col_b:
        st.markdown("**Paradigmatic Slots (Substitutable Words by POS)**")
        para_rows = [{"POS Slot": k, "Substitutable Words": ", ".join(v[:8])} for k, v in res["paradigmatic"].items()]
        st.dataframe(pd.DataFrame(para_rows), width="stretch")

    st.markdown("**Morphological Analysis (Prefix / Root / Suffix)**")
    st.dataframe(pd.DataFrame(res["morphology"]), width="stretch")


def _lab_module_2() -> None:
    if st.button("Load Disneyland Reviews Sample (Session 3 Assignment)", key="m2_load_disney"):
        st.session_state["m2_text_area"] = DISNEYLAND_REVIEWS_SAMPLE
    default_txt = DISNEYLAND_REVIEWS_SAMPLE + "\nWe visited the river bank after depositing money at the bank."
    text = _text_or_document_input(2, default_txt)

    c1, c2, c3, c4 = st.columns(4)
    lower = c1.checkbox("Lowercase", value=True, key="m2_low")
    rm_p = c2.checkbox("Remove Punctuation", value=True, key="m2_punct")
    rm_sw = c3.checkbox("Remove Stopwords", value=True, key="m2_sw")
    stem_alg = c4.selectbox("Stemmer Algorithm", ["Porter", "Snowball", "Lancaster"], key="m2_stem")

    res = run_shallow_parsing_pipeline(text, lowercase=lower, remove_punct=rm_p, remove_stopwords=rm_sw, stemmer_name=stem_alg)

    k1, k2, k3 = st.columns(3)
    k1.metric("Raw Tokens", res["raw_count"])
    k2.metric("Preprocessed Tokens", res["filtered_count"])
    k3.metric("Reduction %", f"{round((1 - res['filtered_count'] / max(1, res['raw_count'])) * 100, 1)}%")

    t1, t2, t3 = st.tabs(["Stemming vs. Lemmatization", "POS, Chunks (MWE) & NER", "WSD & UNL Representation"])
    with t1:
        st.dataframe(res["morph_df"], width="stretch")
    with t2:
        ca, cb = st.columns(2)
        with ca:
            st.markdown("**Noun-Phrase Chunks & Multi-Word Expressions (MWE)**")
            st.write(res["chunks_mwe"])
            st.markdown("**POS Tagged Tokens (first 30)**")
            st.write(res["pos_tags"][:30])
        with cb:
            st.markdown("**Named-Entity Recognition (NER)**")
            st.dataframe(res["ner_df"], width="stretch")
    with t3:
        st.markdown("**Word Sense Disambiguation (Simplified Lesk)**")
        if res["wsd_results"]:
            st.dataframe(pd.DataFrame(res["wsd_results"]), width="stretch")
        else:
            st.caption("Include polysemous words like 'bank', 'bat', 'apple', or 'crane' with context to test WSD.")
        st.markdown("**Universal Networking Language (UNL) Semantic Relations**")
        for rel in res["unl_relations"] or ["Add a sentence with clear Subject-Verb-Object structure to inspect UNL relations."]:
            st.code(rel, language="text")


def _lab_module_3() -> None:
    text = _text_or_document_input(3, SAMPLE_DISCOURSE_TEXT)
    c1, c2 = st.columns(2)
    ratio = c1.slider("Summary Compression Ratio", 0.2, 0.9, 0.45, 0.05, key="m3_ratio")
    method = c2.selectbox("Summarization Algorithm", ["TF-IDF", "TextRank (Graph Similarity)"], key="m3_method")

    res = run_deep_parsing_and_ie(text, summary_ratio=ratio, summary_method=method)

    st.markdown("**Automatic Extractive Summary**")
    st.success(res["summary"])

    t1, t2, t3 = st.tabs(["SVO & RDF Ontology Triples", "Syntactic Parse Trees", "Anaphora & Sentence Ranking"])
    with t1:
        st.dataframe(res["triples"], width="stretch")
    with t2:
        for item in res["parse_trees"]:
            st.markdown(f"*{item['sentence']}*")
            st.code(item["tree"], language="lisp")
    with t3:
        ca, cb = st.columns(2)
        with ca:
            st.markdown("**Anaphora Resolution**")
            st.dataframe(res["anaphora"], width="stretch")
        with cb:
            st.markdown("**Sentence Salience Scores**")
            st.dataframe(res["sentence_scores"], width="stretch")


def _lab_module_4() -> None:
    tab_m, tab_c = st.tabs(["1. Markov N-Gram, Entropy & Perplexity", "2. SVM vs. Centroid Classification & K-Means"])
    with tab_m:
        corpus = _text_or_document_input(4, SAMPLE_DISCOURSE_TEXT + "\n" + DISNEYLAND_REVIEWS_SAMPLE, label="Training Corpus (or upload document)")
        test_sent = st.text_input("Test Sentence for Cross-Entropy & Perplexity", value="ISRO launched a spacecraft near the lunar pole.", key="m4_test")
        c1, c2, c3 = st.columns(3)
        n_ord = c1.slider("Markov Order (N-gram)", 1, 4, 2, key="m4_n")
        alpha = c2.select_slider("Laplace Smoothing (α)", options=[0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0], value=1.0, key="m4_alpha")
        gen_len = c3.slider("Generated Words", 8, 35, 18, key="m4_gen")

        res = run_markov_and_entropy(corpus, test_sent, n_order=n_ord, laplace_alpha=alpha, gen_length=gen_len)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Vocabulary Size", res["vocab_size"])
        k2.metric("Shannon Entropy (bits)", res["shannon_entropy"])
        k3.metric("Cross-Entropy (bits)", res["cross_entropy"])
        k4.metric("Perplexity (Lower=Better)", res["perplexity"])
        st.info(f"**Markov Generated Text:** {res['generated_text']}")
        st.dataframe(res["top_ngrams"], width="stretch")

    with tab_c:
        st.caption("Uses built-in 4-category corpus (Space, AI & Tech, Sports, Finance) or upload a CSV with columns `text,label`.")
        up_csv = st.file_uploader("Optional Labeled CSV (`text`, `label`)", type=["csv"], key="m4_cls_csv")
        rows = list(SAMPLE_LABELED_CORPUS)
        if up_csv is not None:
            try:
                df_u = pd.read_csv(up_csv)
                if {"text", "label"}.issubset({c.lower() for c in df_u.columns}):
                    cols = {c.lower(): c for c in df_u.columns}
                    rows = list(zip(df_u[cols["text"]].astype(str), df_u[cols["label"]].astype(str)))
                    st.success(f"Loaded {len(rows)} custom labeled rows.")
            except Exception as exc:
                st.warning(f"Could not parse CSV: {exc}")

        query_txt = st.text_input("Classify Your Custom Sentence", value="The neural network predicts satellite orbit trajectories using gradient descent.", key="m4_q")
        c1, c2, c3, c4 = st.columns(4)
        svm_c = c1.select_slider("SVM C", options=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0], value=1.0, key="m4_c")
        kernel = c2.selectbox("SVM Kernel", ["linear", "rbf"], key="m4_kern")
        max_f = c3.slider("TF-IDF Max Features", 50, 500, 200, 50, key="m4_mf")
        k_cl = c4.slider("K-Means Clusters (k)", 2, 6, 4, key="m4_k")

        cres = run_text_classification_and_clustering(rows, query_txt, svm_c=svm_c, svm_kernel=kernel, max_features=max_f, n_clusters=k_cl)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("SVM Predicted Class", cres["svm_query_pred"])
        m2.metric("Centroid Predicted Class", cres["centroid_query_pred"])
        m3.metric("SVM Fit Acc.", f"{cres['svm_train_acc']}%")
        m4.metric("Centroid Fit Acc.", f"{cres['centroid_train_acc']}%")

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("**SVM Class Probabilities**")
            st.bar_chart(pd.Series(cres["svm_query_probs"]))
            st.markdown("**SVM Confusion Matrix**")
            st.dataframe(cres["confusion_df"], width="stretch")
        with col_r:
            st.markdown("**K-Means Document Clusters (2D PCA)**")
            fig, ax = plt.subplots(figsize=(5.5, 3.8))
            cdf = cres["cluster_df"]
            for cname, grp in cdf.groupby("Cluster"):
                ax.scatter(grp["x"], grp["y"], label=cname, s=55, alpha=0.85)
            ax.set_xlabel("PCA 1")
            ax.set_ylabel("PCA 2")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.25)
            st.pyplot(fig)
            plt.close(fig)


def _lab_module_5() -> None:
    t1, t2, t3 = st.tabs(["1. Word Embeddings (One-Hot vs. Dense)", "2. LSTM & GRU Gate Simulator", "3. Live Sentiment Classifier"])
    with t1:
        default_emb = (
            "Deep neural networks learn dense word embeddings from large language corpora. "
            "Word2Vec and GloVe capture semantic similarity using vector cosine distance. "
            "Rockets and satellites travel in lunar orbit during space exploration missions. "
            "ISRO and NASA engineer spacecraft telemetry and orbital navigation systems."
        )
        txt = _text_or_document_input(5, default_emb, label="Corpus for Distributional Embeddings (PPMI + SVD)")
        c1, c2 = st.columns(2)
        win = c1.slider("Context Window Size", 1, 5, 2, key="m5_win")
        dim = c2.slider("Dense Embedding Dimension", 2, 12, 6, key="m5_dim")
        eres = build_corpus_embeddings(txt, window=win, emb_dim=dim)

        k1, k2 = st.columns(2)
        k1.metric("One-Hot Vector Dimension (Sparse)", eres["one_hot_dim"])
        k2.metric("Dense Embedding Dimension", eres["dense_dim"])

        target_w = st.selectbox("Select Target Word for Cosine Similarity", eres["vocab"], key="m5_tw")
        idx = eres["vocab"].index(target_w)
        sims = eres["sim_matrix"][idx]
        top_df = pd.DataFrame({"Word": eres["vocab"], "Cosine Similarity": np.round(sims, 4)}).sort_values("Cosine Similarity", ascending=False).head(8)

        ca, cb = st.columns(2)
        with ca:
            st.dataframe(top_df, width="stretch")
        with cb:
            fig, ax = plt.subplots(figsize=(5.5, 3.8))
            pdf = eres["proj_df"].head(20)
            ax.scatter(pdf["Dim1"], pdf["Dim2"], color="#1B4F72", s=45)
            for _, row in pdf.iterrows():
                ax.annotate(row["Word"], (row["Dim1"], row["Dim2"]), fontsize=8, xytext=(3, 3), textcoords="offset points")
            ax.set_title("2D Semantic Embedding Space")
            ax.grid(alpha=0.25)
            st.pyplot(fig)
            plt.close(fig)

    with t2:
        st.caption("Adjust input $x_t$, previous states, and gate weights to inspect exact LSTM vs. GRU activations.")
        c1, c2, c3 = st.columns(3)
        x_t = c1.slider("Current Input x_t", -2.0, 2.0, 0.8, 0.1, key="m5_xt")
        h_prev = c2.slider("Previous Hidden h_(t-1)", -2.0, 2.0, 0.5, 0.1, key="m5_hp")
        c_prev = c3.slider("Previous Cell C_(t-1)", -2.0, 2.0, 1.2, 0.1, key="m5_cp")
        w1, w2, w3 = st.columns(3)
        wf = w1.slider("Forget / Reset Weight W_f", -3.0, 3.0, 1.0, 0.2, key="m5_wf")
        wi = w2.slider("Input / Update Weight W_i", -3.0, 3.0, 0.8, 0.2, key="m5_wi")
        wo = w3.slider("Output Weight W_o", -3.0, 3.0, 1.0, 0.2, key="m5_wo")

        g = simulate_lstm_gru_step(x_t, h_prev, c_prev, wf, wi, wo)
        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("**LSTM Cell Outputs**")
            st.metric("Forget Gate f_t", g["lstm_forget_gate"])
            st.metric("Input Gate i_t", g["lstm_input_gate"])
            st.metric("Updated Cell State C_t", g["lstm_cell_state"])
            st.metric("New Hidden State h_t (LSTM)", g["lstm_hidden_state"])
        with col_r:
            st.markdown("**GRU Cell Outputs (2 Gates)**")
            st.metric("Update Gate z_t", g["gru_update_gate"])
            st.metric("Reset Gate r_t", g["gru_reset_gate"])
            st.metric("Candidate Hidden h~_t", g["gru_candidate_h"])
            st.metric("New Hidden State h_t (GRU)", g["gru_hidden_state"])

    with t3:
        rev = st.text_area("Review / Sentence for Sentiment Classification", value="The rides were exciting and staff were friendly, though the food was expensive.", key="m5_sent")
        thr = st.slider("Neutrality Decision Threshold", 0.0, 0.5, 0.1, 0.05, key="m5_thr")
        sres = score_sentiment_text(rev, threshold=thr)
        m1, m2 = st.columns(2)
        m1.metric("Predicted Sentiment", sres["label"])
        m2.metric("Polarity Score (-1 to +1)", sres["polarity"])
        st.write({"Positive Cues": sres["pos_hits"], "Negative Cues": sres["neg_hits"]})


def _lab_module_6() -> None:
    t1, t2, t3 = st.tabs(["1. Self-Attention Heatmap (Q, K, V)", "2. Dynamic Next-Token Softmax Visualizer", "3. Prompt Engineering & Hallucinations"])
    with t1:
        sent = st.text_input("Input Sentence (up to 12 tokens)", value="The Transformer uses self attention to connect distant words", key="m6_sent")
        c1, c2 = st.columns(2)
        dk = c1.select_slider("Key/Query Dimension d_k", options=[4, 8, 16, 32, 64], value=8, key="m6_dk")
        use_scale = c2.checkbox("Divide by sqrt(d_k) Scaling", value=True, key="m6_scale")
        ares = compute_self_attention(sent, d_k=dk, use_scaling=use_scale)

        k1, k2 = st.columns(2)
        k1.metric("Max |Q·K^T| Raw Score", ares["max_raw_abs"])
        k2.metric("Mean Attention Entropy (bits)", ares["entropy_avg"])

        fig, ax = plt.subplots(figsize=(6.2, 4.4))
        im = ax.imshow(ares["attention_weights"], cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(ares["tokens"])))
        ax.set_yticks(range(len(ares["tokens"])))
        ax.set_xticklabels(ares["tokens"], rotation=35, ha="right", fontsize=8)
        ax.set_yticklabels(ares["tokens"], fontsize=8)
        ax.set_title("Scaled Dot-Product Self-Attention Weights")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        st.pyplot(fig)
        plt.close(fig)

    with t2:
        prompt_p = st.text_input("Prompt Prefix", value="Modern Transformer models compute deep contextual", key="m6_soft_p")
        c1, c2, c3 = st.columns(3)
        temp = c1.slider("Temperature (T)", 0.1, 2.0, 0.7, 0.05, key="m6_temp")
        topk = c2.slider("Top-k Candidates", 1, 10, 5, key="m6_topk")
        topp = c3.slider("Top-p (Nucleus)", 0.1, 1.0, 0.9, 0.05, key="m6_topp")

        sdf = compute_next_token_softmax(prompt_p, temperature=temp, top_k=topk, top_p=topp)
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        colors = ["#1B4F72" if flag == "Yes" else "#BDC3C7" for flag in sdf["Kept (Top-k & Top-p)"]]
        ax.bar(sdf["Token"], sdf["Final Sampling Prob"], color=colors)
        ax.set_ylabel("Final Sampling Probability")
        ax.set_title(f"Next-Token Softmax Distribution (T={temp}, Top-k={topk}, Top-p={topp})")
        ax.tick_params(axis="x", rotation=30)
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(sdf, width="stretch")

    with t3:
        sys_p = st.text_area("System Prompt (Grounding & Role)", value="You are a concise PGCP-AI NLP tutor. Summarize strictly using provided facts; do not invent information.", height=80, key="m6_sys")
        usr_p = _text_or_document_input(6, SAMPLE_DISCOURSE_TEXT, label="User Prompt / Document to Summarize or Query")
        llm_temp = st.slider("Generation Temperature", 0.0, 1.5, 0.3, 0.1, key="m6_llm_t")
        if st.button("Run Prompt Evaluation", key="m6_run_llm", type="primary"):
            out, mode = call_groq_or_simulate(sys_p, usr_p, temperature=llm_temp)
            st.caption(f"Execution Engine: {mode}")
            st.markdown(out)


def _lab_module_7() -> None:
    t1, t2, t3, t4 = st.tabs(["1. BERT (MLM & NSP)", "2. Flask NLP API Lab", "3. Speech Processing & DSP", "4. Indian Script & Spell Check"])
    with t1:
        masked = st.text_input("BERT Masked Sentence (include [MASK])", value="BERT learns deep [MASK] representations from unlabeled text.", key="m7_mask")
        ca, cb = st.columns(2)
        sa = ca.text_input("Sentence A (NSP)", value="Transformers use multi-head self-attention layers.", key="m7_sa")
        sb = cb.text_input("Sentence B (NSP)", value="Self-attention layers capture long-range token dependencies.", key="m7_sb")
        bres = simulate_bert_mlm_and_nsp(masked, sa, sb)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**MLM Top-5 Predictions for `[MASK]`**")
            st.dataframe(bres["mlm_df"], width="stretch")
        with c2:
            st.metric("Next Sentence Prediction (NSP)", bres["nsp_label"])
            st.metric("IsNext Probability", bres["nsp_is_next_prob"])
            st.caption(f"Shared semantic keywords: {bres['shared_keywords']}")

    with t2:
        st.markdown("**Simulated Flask REST Endpoint (`POST /predict`)**")
        payload_txt = st.text_input("Test JSON Input Text", value="ISRO launched a new satellite into geostationary orbit.", key="m7_flask_in")
        if st.button("Send Simulated POST /predict Request", key="m7_flask_btn", type="primary"):
            t0 = time.perf_counter()
            cres = run_text_classification_and_clustering(SAMPLE_LABELED_CORPUS, payload_txt)
            ms = round((time.perf_counter() - t0) * 1000, 2)
            resp_json = {
                "http_status": 200,
                "endpoint": "/predict",
                "predicted_class": cres["svm_query_pred"],
                "probabilities": cres["svm_query_probs"],
                "latency_ms": ms,
            }
            st.json(resp_json)
        with st.expander("View & Download Ready-to-Run Flask Deployment Code (`flask_nlp_app.py`)"):
            st.code(FLASK_TEMPLATE_CODE, language="python")
            st.download_button("Download flask_nlp_app.py", data=FLASK_TEMPLATE_CODE, file_name="flask_nlp_app.py", mime="text/x-python")

    with t3:
        c1, c2, c3 = st.columns(3)
        vowel = c1.selectbox("Vowel Formant Preset", ["/a/ (as in father)", "/i/ (as in see)", "/u/ (as in boot)", "/e/ (as in bed)"], key="m7_vow")
        f0 = c2.slider("Fundamental Pitch F0 (Hz)", 85, 280, 140, key="m7_f0")
        noise = c3.slider("Background Noise", 0.0, 0.35, 0.04, 0.01, key="m7_noise")
        sp = synthesize_speech_dsp(fundamental_hz=f0, vowel_preset=vowel, noise_level=noise)

        k1, k2, k3 = st.columns(3)
        k1.metric("Formants (F1, F2, F3 Hz)", str(sp["formants"]))
        k2.metric("Zero-Crossing Rate", sp["zcr"])
        k3.metric("RMS Energy", sp["rms_energy"])

        fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))
        axes[0].plot(sp["time"][:400] * 1000, sp["signal"][:400], color="#1B4F72")
        axes[0].set_title("Time Waveform (first 50ms)")
        axes[0].set_xlabel("Time (ms)")

        axes[1].plot(sp["fft_freqs"], sp["fft_mag"], color="#B03A2E")
        axes[1].set_xlim(0, 3500)
        axes[1].set_title("FFT Acoustic Spectrum")
        axes[1].set_xlabel("Frequency (Hz)")

        axes[2].specgram(sp["signal"], Fs=sp["sr"], NFFT=256, noverlap=128, cmap="viridis")
        axes[2].set_ylim(0, 3500)
        axes[2].set_title("STFT Spectrogram")
        axes[2].set_xlabel("Time (s)")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with t4:
        ind_txt = _text_or_document_input(7, "namaste bharat mumbai pune shiksha — transfromer attetion classfication", label="Enter Romanized Indic text or misspelled NLP terms")
        ires = transliterate_and_spellcheck(ind_txt)
        st.info(f"**Detected Script(s):** {ires['detected_scripts']}")
        st.success(f"**Devanagari Phonetic Transliteration:** {ires['devanagari_transliteration']}")
        st.markdown("**Levenshtein Spell-Checker Suggestions**")
        st.dataframe(ires["spell_suggestions"], width="stretch")


def _lab_module_8() -> None:
    rgb = _image_or_preset_input(8)
    c1, c2, c3, c4 = st.columns(4)
    color_mode = c1.selectbox("Color Space", ["RGB", "Grayscale", "HSV Visualization", "LAB Visualization"], key="m8_cs")
    filt = c2.selectbox("Spatial Filter", ["None", "Gaussian Blur", "Median Filter", "Bilateral Filter", "Sharpen"], key="m8_filt")
    thresh = c3.selectbox("Thresholding", ["None", "Global Binary", "Otsu Automatic", "Adaptive Gaussian"], key="m8_thr")
    morph = c4.selectbox("Morphological Op", ["None", "Erosion", "Dilation", "Opening", "Closing"], key="m8_morph")

    s1, s2, s3, s4 = st.columns(4)
    bright = s1.slider("Brightness", -80, 80, 0, key="m8_br")
    cont = s2.slider("Contrast", 0.4, 2.2, 1.0, 0.1, key="m8_ct")
    ksize = s3.slider("Kernel Size", 3, 13, 5, 2, key="m8_k")
    tval = s4.slider("Binary Threshold", 0, 255, 127, key="m8_tv")

    res = process_opencv_basics(rgb, color_mode, bright, cont, filt, ksize, thresh, tval, morph)

    ca, cb = st.columns(2)
    ca.image(rgb, caption=f"Original Image {res['shape']}", width="stretch")
    cb.image(res["processed_rgb"], caption=f"Processed Output (Mean={res['mean_intensity']}, Thr={res['effective_threshold']})", width="stretch")

    fig, ax = plt.subplots(figsize=(7, 2.4))
    for i, col in enumerate(("red", "green", "blue")):
        hist = np.histogram(rgb[:, :, i], bins=32, range=(0, 256))[0]
        ax.plot(np.linspace(0, 255, 32), hist, color=col, label=col.upper())
    ax.set_title("Input RGB Pixel Intensity Histogram")
    ax.set_xlabel("Pixel Intensity (0-255)")
    ax.legend(fontsize=8)
    st.pyplot(fig)
    plt.close(fig)


def _lab_module_9() -> None:
    rgb = _image_or_preset_input(9)
    t1, t2 = st.tabs(["1. Edge Detection, Corners & Bag of Visual Words", "2. Transfer Learning Simulator"])
    with t1:
        c1, c2, c3, c4 = st.columns(4)
        em = c1.selectbox("Edge Operator", ["Canny", "Sobel Magnitude", "Prewitt", "Laplacian"], key="m9_em")
        clow = c2.slider("Canny Low", 10, 180, 60, key="m9_cl")
        chigh = c3.slider("Canny High", 50, 250, 160, key="m9_ch")
        orb_n = c4.slider("ORB Max Keypoints", 50, 400, 180, 25, key="m9_orb")

        b1, b2 = st.columns(2)
        h_thr = b1.slider("Harris Corner Sensitivity", 0.005, 0.15, 0.02, 0.005, key="m9_ht")
        bovw_k = b2.slider("BoVW Vocabulary Size (k)", 4, 16, 8, key="m9_bovw")

        res = run_edges_and_features(rgb, em, clow, chigh, 3, 0.04, h_thr, orb_n, bovw_k)

        k1, k2, k3 = st.columns(3)
        k1.metric("Edge Pixel Density", f"{res['edge_density_pct']}%")
        k2.metric("Harris Corner Pixel Hits", res["harris_pixel_hits"])
        k3.metric("ORB Keypoints Detected", res["orb_kp_count"])

        col1, col2, col3 = st.columns(3)
        col1.image(res["edges_img"], caption=f"{em} Edges", width="stretch")
        col2.image(res["harris_img"], caption="Harris Corners (Red)", width="stretch")
        col3.image(res["orb_img"], caption="ORB Keypoints (Green)", width="stretch")

        st.markdown("**Bag of Features (Bag of Visual Words) Descriptor Histogram**")
        st.bar_chart(res["bovw_df"].set_index("Visual Word"))

    with t2:
        c1, c2, c3 = st.columns(3)
        bb = c1.selectbox("Pretrained Backbone", ["AlexNet", "ResNet-50", "MobileNetV2", "ViT-Base/16"], index=1, key="m9_bb")
        frz = c2.slider("Frozen Backbone Layers (%)", 0, 95, 80, 5, key="m9_frz")
        ds = c3.select_slider("Target Dataset Images", options=[100, 300, 1000, 5000, 20000], value=1000, key="m9_ds")
        tl = simulate_transfer_learning(bb, frz, ds)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Params", f"{tl['total_params_m']}M")
        m2.metric("Frozen Params", f"{tl['frozen_params_m']}M")
        m3.metric("Trainable Params", f"{tl['trainable_params_m']}M")
        m4.metric("ImageNet Top-1", f"{tl['imagenet_top1']}%")
        st.info(f"**Training Speed:** {tl['estimated_speedup']} | **Guidance:** {tl['overfitting_assessment']}")


def _lab_module_10() -> None:
    rgb = _image_or_preset_input(10)
    t1, t2 = st.tabs(["1. 2D Convolution & ResNet Gradient Flow", "2. Vision Transformer (ViT) Patch Embedding & Attention"])
    with t1:
        c1, c2, c3, c4 = st.columns(4)
        kname = c1.selectbox("3x3 Conv Kernel", list(CONV_KERNELS.keys()), key="m10_kn")
        stride = c2.slider("Stride (S)", 1, 4, 1, key="m10_s")
        pad = c3.slider("Padding (P)", 0, 3, 1, key="m10_p")
        relu = c4.checkbox("Apply ReLU", value=True, key="m10_relu")
        depth = st.slider("Network Depth for Plain CNN vs. ResNet Gradient Comparison", 10, 100, 50, 5, key="m10_d")

        res = run_conv_and_resnet_lab(rgb, kname, stride, pad, relu, depth)
        ca, cb = st.columns(2)
        ca.image(rgb, caption=f"Input Image {res['input_shape']}", width="stretch")
        cb.image(res["feature_map_vis"], caption=f"Output Feature Map {res['actual_shape']} (Formula: {res['output_shape']})", width="stretch")

        st.markdown("**ResNet Identity Skip Connections vs. Plain Deep CNN Gradient Flow**")
        st.line_chart(res["grad_df"].set_index("Layer Depth"))

    with t2:
        c1, c2 = st.columns(2)
        psize = c1.select_slider("ViT Patch Size (P x P on 256x256)", options=[16, 32, 64], value=32, key="m10_ps")
        max_p = (256 // psize) ** 2 - 1
        q_idx = c2.slider("Query Patch Index (Red Box)", 0, max_p, min(max_p // 2, max_p), key="m10_qi")

        vres = run_vit_patch_lab(rgb, patch_size=psize, query_patch_idx=q_idx)
        m1, m2, m3 = st.columns(3)
        m1.metric("Patch Grid", f"{vres['grid_dim']} x {vres['grid_dim']}")
        m2.metric("Total Patch Tokens (N)", vres["num_patches"])
        m3.metric("Flattened Patch Dim (P*P*3)", vres["patch_vector_dim"])

        ca, cb = st.columns(2)
        ca.image(vres["grid_overlay"], caption=f"ViT Patch Grid (Query Patch {vres['query_rc']} in Red)", width="stretch")
        cb.image(vres["attention_overlay"], caption="Simulated Patch Self-Attention Heatmap", width="stretch")


def _lab_module_11() -> None:
    rgb = _image_or_preset_input(11)
    t1, t2, t3 = st.tabs(["1. Live IoU & NMS Simulator (YOLO/R-CNN)", "2. Object/Face Detection, Matching & Inpainting", "3. Detector Architecture Comparison"])
    with t1:
        c1, c2 = st.columns(2)
        conf_t = c1.slider("Confidence Threshold", 0.10, 0.95, 0.45, 0.05, key="m11_conf")
        iou_t = c2.slider("NMS IoU Overlap Threshold", 0.10, 0.95, 0.45, 0.05, key="m11_iou")
        nres = run_nms_simulation(rgb, conf_thresh=conf_t, iou_thresh=iou_t)

        k1, k2, k3 = st.columns(3)
        k1.metric("Raw Candidate Boxes", nres["raw_count"])
        k2.metric("Final Kept Detections", nres["kept_count"])
        k3.metric("Suppressed Overlaps", len(nres["suppressed"]))

        ca, cb = st.columns(2)
        ca.image(nres["before_img"], caption="Before NMS (Raw Proposals)", width="stretch")
        cb.image(nres["after_img"], caption="After Confidence + NMS Filtering", width="stretch")
        if nres["suppressed"]:
            st.caption(f"Suppressed Box IDs & Max IoU: {nres['suppressed']}")

    with t2:
        up_second = st.file_uploader("Optional Second Image for ORB Feature Matching (defaults to rotated version)", type=["jpg", "jpeg", "png"], key="m11_img2")
        sec_img = load_image_from_upload_or_preset(up_second, "Campus Shapes & Objects") if up_second is not None else None

        c1, c2, c3 = st.columns(3)
        lowe = c1.slider("Lowe's Ratio Test Threshold", 0.50, 0.95, 0.75, 0.05, key="m11_lowe")
        min_a = c2.slider("Min Object Contour Area", 200, 4000, 800, 100, key="m11_area")
        inp_r = c3.slider("Inpainting Radius (Recreation)", 1, 15, 5, key="m11_inp")

        ares = run_cv_applications_lab(rgb, sec_img, lowe_ratio=lowe, min_contour_area=min_a, inpaint_radius=inp_r)
        st.image(ares["detected_img"], caption=f"Face/Object Detection — Faces: {ares['faces_found']} | Object Contours: {ares['contours_found']}", width="stretch")
        st.image(ares["match_vis"], caption=f"ORB Image Matching — Verified Good Matches: {ares['good_matches_count']}", width="stretch")

        ca, cb = st.columns(2)
        ca.image(ares["damaged_img"], caption="Simulated Damaged Image (Mask)", width="stretch")
        cb.image(ares["recreated_img"], caption="Image Recreation (OpenCV Telea Inpainting)", width="stretch")

    with t3:
        st.dataframe(DETECTOR_COMPARISON_DF, width="stretch")


LAB_DISPATCH = {
    1: _lab_module_1,
    2: _lab_module_2,
    3: _lab_module_3,
    4: _lab_module_4,
    5: _lab_module_5,
    6: _lab_module_6,
    7: _lab_module_7,
    8: _lab_module_8,
    9: _lab_module_9,
    10: _lab_module_10,
    11: _lab_module_11,
}


def render_module_page(db: DatabaseManager, user: Dict[str, Any], module_id: int) -> None:
    meta = next(m for m in MODULES_BLUEPRINT if m["id"] == module_id)
    st.header(meta["title"])
    st.caption(f"Track: **{meta['track']}** | Syllabus Mapping: **{meta['sessions']}**")

    tab_th, tab_pr, tab_lab, tab_quiz = st.tabs(
        [
            "1. Theory & Concepts",
            "2. Step-by-Step Practical Guide",
            "3. Interactive Live Lab",
            "4. Learning Takeaway & 5 MCQs",
        ]
    )
    with tab_th:
        st.markdown(MODULE_THEORY[module_id])
        st.markdown("**Syllabus Topics Covered:**")
        for t in meta["topics"]:
            st.markdown(f"- {t}")
    with tab_pr:
        st.markdown(MODULE_PRACTICAL_GUIDE[module_id])
        st.info(f"**Google Colab GPU Extension:** {meta['colab_extension']}")
    with tab_lab:
        LAB_DISPATCH[module_id]()
    with tab_quiz:
        render_takeaway_and_quiz(db, user, module_id)
