"""Verified computational engines for NLP Modules 1-7 (CDAC PGCP-AI)."""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from nltk.stem import LancasterStemmer, PorterStemmer, SnowballStemmer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neighbors import NearestCentroid
from sklearn.svm import SVC

from src.utils import (
    safe_alpha_tokens,
    safe_sent_tokenize,
    safe_stopwords,
    safe_word_tokenize,
    simple_heuristic_pos,
    simple_lemmatize,
)


# ==============================================================================
# MODULE 1: Cognitive Science, Linguistic Levels, Artificial vs Natural, NLU/NLG
# ==============================================================================
def analyze_linguistic_levels(text: str, window_size: int = 2) -> Dict[str, Any]:
    tokens = safe_alpha_tokens(text)
    sents = safe_sent_tokenize(text)
    pos_tags = simple_heuristic_pos(tokens)

    w = max(2, min(4, int(window_size)))
    syntagmatic = [" ".join(tokens[i : i + w]) for i in range(max(0, len(tokens) - w + 1))]

    pos_buckets: Dict[str, List[str]] = defaultdict(list)
    for tok, tag in pos_tags:
        low = tok.lower()
        if low not in pos_buckets[tag]:
            pos_buckets[tag].append(low)

    prefixes = ("un", "re", "pre", "dis", "mis", "inter", "trans", "auto", "sub")
    suffixes = ("ing", "tion", "ment", "ness", "able", "ible", "ous", "ful", "less", "ize", "ed", "ly", "es", "s")
    morph_rows = []
    for tok in tokens[:25]:
        low = tok.lower()
        pre = next((p for p in prefixes if low.startswith(p) and len(low) > len(p) + 2), "-")
        rem = low[len(pre) :] if pre != "-" else low
        suf = next((s for s in suffixes if rem.endswith(s) and len(rem) > len(s) + 2), "-")
        root = rem[: -len(suf)] if suf != "-" else rem
        morph_rows.append({"Token": tok, "Prefix": pre, "Root/Stem": root, "Suffix": suf})

    is_logical = bool(re.fullmatch(r"[\s0-9A-Za-z_+\-*/=<>()!&|]+", text.strip())) and any(
        op in text for op in ("=", "==", "->", "&&", "||", "+", "*", "def ", "SELECT ")
    )

    pragmatic_cues = []
    low_text = text.lower()
    if "?" in text and any(k in low_text for k in ("could you", "can you", "would you", "mind")):
        pragmatic_cues.append("Indirect Speech Act: Literally a yes/no question (Semantics), pragmatically a polite request.")
    if any(k in low_text for k in ("bank", "bat", "crane", "bark", "right", "spring", "light")):
        pragmatic_cues.append("Lexical Ambiguity (Polysemy): Meaning depends on surrounding discourse context.")
    if any(k in low_text for k in ("great!", "wonderful", "oh sure")) and any(k in low_text for k in ("late", "broken", "failed", "rain", "closed", "crashed")):
        pragmatic_cues.append("Possible Irony/Sarcasm: Literal positive polarity contrasts with negative situational cue.")
    if not pragmatic_cues:
        pragmatic_cues.append("Direct declarative/informational utterance; literal semantics closely aligns with pragmatic intent.")

    entities = [t for t, tag in pos_tags if tag == "NNP"]
    verbs = [t for t, tag in pos_tags if tag.startswith("VB")]
    nlu_frame = {
        "intent": "Query/Request" if "?" in text else ("Command/Directive" if tokens and pos_tags[0][1].startswith("VB") else "Informational Statement"),
        "detected_entities": list(dict.fromkeys(entities))[:8],
        "key_actions": list(dict.fromkeys(verbs))[:8],
        "sentence_count": len(sents),
        "token_count": len(tokens),
    }
    nlg_output = (
        f"System understood a {nlu_frame['intent'].lower()} spanning {len(sents)} sentence(s) "
        f"with {len(tokens)} words"
        + (f", referencing {', '.join(nlu_frame['detected_entities'][:4])}." if nlu_frame["detected_entities"] else ".")
    )

    return {
        "tokens": tokens,
        "pos_tags": pos_tags,
        "syntagmatic": syntagmatic[:20],
        "paradigmatic": dict(pos_buckets),
        "morphology": morph_rows,
        "language_type": "Artificial / Formal Expression" if is_logical else "Natural Language Utterance",
        "pragmatic_cues": pragmatic_cues,
        "nlu_frame": nlu_frame,
        "nlg_output": nlg_output,
    }


# ==============================================================================
# MODULE 2: Preprocessing, Shallow Parsing, Stemming/Lemma, WSD & UNL
# ==============================================================================
WSD_LEXICON = {
    "bank": {
        "financial_institution": {"money", "loan", "account", "deposit", "credit", "cash", "interest", "branch", "atm", "finance", "withdraw"},
        "river_edge": {"river", "water", "stream", "shore", "mud", "fish", "boat", "flood", "bridge", "trees", "flow"},
    },
    "bat": {
        "flying_mammal": {"cave", "night", "wings", "fly", "animal", "echolocation", "nocturnal", "mammal"},
        "sports_equipment": {"cricket", "baseball", "ball", "hit", "pitch", "swing", "stadium", "player", "runs"},
    },
    "apple": {
        "fruit": {"eat", "pie", "sweet", "red", "orchard", "tree", "juice", "fresh", "bite"},
        "tech_company": {"iphone", "mac", "software", "stock", "silicon", "ceo", "device", "ios", "laptop"},
    },
    "crane": {
        "bird": {"bird", "wings", "wetland", "nest", "flock", "feathers", "migrate", "lake"},
        "construction_machine": {"steel", "lift", "building", "construction", "heavy", "site", "tower", "cargo"},
    },
}


def run_shallow_parsing_pipeline(
    text: str,
    lowercase: bool = True,
    remove_punct: bool = True,
    remove_stopwords: bool = True,
    stemmer_name: str = "Porter",
) -> Dict[str, Any]:
    raw_tokens = safe_word_tokenize(text)
    sw = safe_stopwords()

    filtered = []
    for tok in raw_tokens:
        if remove_punct and not re.match(r"^[A-Za-z0-9]+", tok):
            continue
        norm = tok.lower() if lowercase else tok
        if remove_stopwords and norm.lower() in sw:
            continue
        filtered.append(norm)

    if stemmer_name == "Snowball":
        stemmer = SnowballStemmer("english")
    elif stemmer_name == "Lancaster":
        stemmer = LancasterStemmer()
    else:
        stemmer = PorterStemmer()

    pos_tags = simple_heuristic_pos(safe_alpha_tokens(text))

    morph_table = []
    for tok in filtered[:35]:
        alpha = re.sub(r"[^A-Za-z]", "", tok)
        if not alpha:
            continue
        morph_table.append(
            {
                "Token": tok,
                f"{stemmer_name} Stem": stemmer.stem(alpha.lower()),
                "Lemma": simple_lemmatize(alpha),
            }
        )

    chunks = []
    curr = []
    for tok, tag in pos_tags:
        if tag in ("DT", "JJ", "NN", "NNS", "NNP"):
            curr.append(tok)
        else:
            if len(curr) >= 2:
                chunks.append(" ".join(curr))
            curr = []
    if len(curr) >= 2:
        chunks.append(" ".join(curr))

    ner_entities = []
    loc_cues = {"paris", "india", "mumbai", "pune", "sriharikota", "castle", "mountain", "park", "caribbean", "disneyland"}
    org_cues = {"isro", "drdo", "nasa", "cdac", "google", "spacex", "disney", "microsoft"}
    i = 0
    while i < len(pos_tags):
        tok, tag = pos_tags[i]
        if tag == "NNP":
            span = [tok]
            j = i + 1
            while j < len(pos_tags) and pos_tags[j][1] == "NNP":
                span.append(pos_tags[j][0])
                j += 1
            ent = " ".join(span)
            low_ent = ent.lower()
            if any(c in low_ent for c in org_cues):
                etype = "ORG"
            elif any(c in low_ent for c in loc_cues):
                etype = "LOC / FAC"
            else:
                etype = "PERSON / ENTITY"
            ner_entities.append({"Entity": ent, "Type": etype})
            i = j
        else:
            i += 1

    ctx_words = {w.lower() for w in safe_alpha_tokens(text)}
    wsd_results = []
    for target, senses in WSD_LEXICON.items():
        if target in ctx_words:
            scores = {sense: len(ctx_words.intersection(gloss)) for sense, gloss in senses.items()}
            best = max(scores, key=scores.get)
            wsd_results.append({"Word": target, "Predicted Sense": best, "Overlap Scores": str(scores)})

    unl_triples = []
    sents = safe_sent_tokenize(text)
    for s in sents[:5]:
        sp = simple_heuristic_pos(safe_alpha_tokens(s))
        nouns = [t for t, g in sp if g in ("NN", "NNS", "NNP")]
        verbs = [t for t, g in sp if g.startswith("VB")]
        if verbs and len(nouns) >= 2:
            unl_triples.append(f"agt({simple_lemmatize(verbs[0])}(icl>action), {nouns[0]}(icl>entity))")
            unl_triples.append(f"obj({simple_lemmatize(verbs[0])}(icl>action), {nouns[1]}(icl>entity))")

    return {
        "raw_count": len(raw_tokens),
        "filtered_count": len(filtered),
        "filtered_tokens": filtered,
        "morph_df": pd.DataFrame(morph_table),
        "pos_tags": pos_tags,
        "chunks_mwe": list(dict.fromkeys(chunks))[:20],
        "ner_df": pd.DataFrame(ner_entities).drop_duplicates() if ner_entities else pd.DataFrame(columns=["Entity", "Type"]),
        "wsd_results": wsd_results,
        "unl_relations": unl_triples,
    }


# ==============================================================================
# MODULE 3: Deep Parsing, IE/RDF Triples, Summarization & Anaphora Resolution
# ==============================================================================
def run_deep_parsing_and_ie(
    text: str,
    summary_ratio: float = 0.4,
    summary_method: str = "TF-IDF",
) -> Dict[str, Any]:
    sents = safe_sent_tokenize(text)
    if not sents:
        return {"parse_trees": [], "triples": pd.DataFrame(), "summary": "", "sentence_scores": pd.DataFrame(), "anaphora": pd.DataFrame()}

    parse_trees = []
    triples = []
    for sent in sents[:8]:
        tagged = simple_heuristic_pos(safe_alpha_tokens(sent))
        np_part, vp_part, obj_part = [], [], []
        seen_verb = False
        verb_tok = ""
        for tok, tag in tagged:
            if not seen_verb and tag.startswith("VB"):
                seen_verb = True
                verb_tok = tok
                vp_part.append(f"(V {tok})")
            elif not seen_verb:
                np_part.append(f"({tag} {tok})")
            else:
                vp_part.append(f"({tag} {tok})")
                if tag in ("NN", "NNS", "NNP", "JJ"):
                    obj_part.append(tok)
        tree = f"(S (NP {' '.join(np_part) or 'ε'}) (VP {' '.join(vp_part) or 'ε'}))"
        parse_trees.append({"sentence": sent, "tree": tree})

        subj_tokens = [tok for tok, tag in tagged if tag in ("NNP", "NN", "NNS", "PRP")][:3]
        if verb_tok and subj_tokens and obj_part:
            subj = " ".join(subj_tokens[:2])
            obj = " ".join(obj_part[:4])
            triples.append(
                {
                    "Subject (RDF)": subj,
                    "Predicate (Relation)": simple_lemmatize(verb_tok),
                    "Object (RDF)": obj,
                    "RDF Turtle": f"<{subj.replace(' ', '_')}> <ex:{simple_lemmatize(verb_tok)}> <{obj.replace(' ', '_')}> .",
                }
            )

    n_keep = max(1, min(len(sents), int(math.ceil(len(sents) * float(summary_ratio)))))
    if len(sents) == 1:
        ranked = [(0, 1.0)]
    else:
        vec = TfidfVectorizer(stop_words="english")
        try:
            X = vec.fit_transform(sents)
            if summary_method == "TextRank (Graph Similarity)":
                sim = (X * X.T).toarray()
                np.fill_diagonal(sim, 0.0)
                scores = np.ones(len(sents)) / len(sents)
                row_sums = sim.sum(axis=1, keepdims=True)
                trans = np.divide(sim, row_sums, out=np.zeros_like(sim), where=row_sums > 0)
                for _ in range(15):
                    scores = 0.15 / len(sents) + 0.85 * trans.T.dot(scores)
            else:
                scores = np.asarray(X.sum(axis=1)).ravel()
            ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        except Exception:
            ranked = [(i, float(len(s))) for i, s in enumerate(sents)]

    chosen_idx = sorted(idx for idx, _ in ranked[:n_keep])
    summary_text = " ".join(sents[i] for i in chosen_idx)
    sentence_scores = [
        {"Sentence #": i + 1, "Score": round(float(sc), 4), "Selected": "Yes" if i in chosen_idx else "No", "Text": sents[i][:120]}
        for i, sc in sorted(ranked, key=lambda x: x[0])
    ]

    pronouns_map = {"he": "singular_person", "him": "singular_person", "she": "singular_person", "her": "singular_person", "it": "singular_entity", "its": "singular_entity", "they": "plural", "them": "plural"}
    recent_singular_entity = None
    recent_plural = None
    anaphora_rows = []
    for idx, sent in enumerate(sents, start=1):
        tagged = simple_heuristic_pos(safe_alpha_tokens(sent))
        for tok, tag in tagged:
            low = tok.lower()
            if low in pronouns_map:
                cat = pronouns_map[low]
                resolved = recent_plural if (cat == "plural" and recent_plural) else (recent_singular_entity or "Unresolved (no prior antecedent)")
                anaphora_rows.append({"Sentence #": idx, "Pronoun": tok, "Resolved Antecedent": resolved})
            elif tag == "NNP":
                recent_singular_entity = tok
            elif tag == "NNS":
                recent_plural = tok
            elif tag == "NN" and recent_singular_entity is None:
                recent_singular_entity = tok

    return {
        "parse_trees": parse_trees,
        "triples": pd.DataFrame(triples) if triples else pd.DataFrame(columns=["Subject (RDF)", "Predicate (Relation)", "Object (RDF)", "RDF Turtle"]),
        "summary": summary_text,
        "sentence_scores": pd.DataFrame(sentence_scores),
        "anaphora": pd.DataFrame(anaphora_rows) if anaphora_rows else pd.DataFrame(columns=["Sentence #", "Pronoun", "Resolved Antecedent"]),
    }


# ==============================================================================
# MODULE 4: Statistical NLP (Markov, Entropy, Perplexity), SVM, Centroid, KMeans
# ==============================================================================
def run_markov_and_entropy(
    corpus_text: str,
    test_sentence: str,
    n_order: int = 2,
    laplace_alpha: float = 1.0,
    gen_length: int = 18,
    seed: int = 42,
) -> Dict[str, Any]:
    tokens = [t.lower() for t in safe_alpha_tokens(corpus_text)]
    if len(tokens) < 4:
        tokens = ["natural", "language", "processing", "models", "predict", "next", "words", "using", "probability"]

    vocab = sorted(set(tokens))
    V = len(vocab)
    n = max(1, min(4, int(n_order)))
    alpha = max(1e-6, float(laplace_alpha))

    counts = Counter(tokens)
    total = len(tokens)
    shannon_h = -sum((c / total) * math.log2(c / total) for c in counts.values())

    ngram_counts: Counter = Counter()
    ctx_counts: Counter = Counter()
    transitions: Dict[Tuple[str, ...], List[str]] = defaultdict(list)

    for i in range(len(tokens) - n + 1):
        ng = tuple(tokens[i : i + n])
        ngram_counts[ng] += 1
        if n > 1:
            ctx = ng[:-1]
            ctx_counts[ctx] += 1
            transitions[ctx].append(ng[-1])

    test_toks = [t.lower() for t in safe_alpha_tokens(test_sentence)] or tokens[:5]
    log_prob_sum = 0.0
    eval_steps = 0
    for i in range(len(test_toks)):
        if n == 1:
            c_ng = ngram_counts[(test_toks[i],)]
            prob = (c_ng + alpha) / (total + alpha * V)
            log_prob_sum += math.log2(prob)
            eval_steps += 1
        elif i >= n - 1:
            ng = tuple(test_toks[i - n + 1 : i + 1])
            ctx = ng[:-1]
            prob = (ngram_counts[ng] + alpha) / (ctx_counts[ctx] + alpha * V)
            log_prob_sum += math.log2(prob)
            eval_steps += 1
    if eval_steps == 0:
        eval_steps = 1
        log_prob_sum = math.log2(1.0 / max(V, 1))

    cross_entropy = -log_prob_sum / eval_steps
    perplexity = 2.0 ** min(cross_entropy, 20.0)

    rng = random.Random(seed)
    if n == 1:
        generated = [rng.choice(tokens) for _ in range(gen_length)]
    else:
        start_ctx = rng.choice(list(transitions.keys())) if transitions else tuple(tokens[: n - 1])
        generated = list(start_ctx)
        for _ in range(max(1, gen_length - len(generated))):
            ctx = tuple(generated[-(n - 1) :])
            nxt_pool = transitions.get(ctx)
            nxt = rng.choice(nxt_pool) if nxt_pool else rng.choice(tokens)
            generated.append(nxt)

    top_ngrams = pd.DataFrame(
        [{"N-Gram": " ".join(k), "Count": v, "Prob (Smoothed)": round((v + alpha) / (total + alpha * V), 4)} for k, v in ngram_counts.most_common(12)]
    )

    return {
        "vocab_size": V,
        "token_count": total,
        "shannon_entropy": round(shannon_h, 4),
        "cross_entropy": round(cross_entropy, 4),
        "perplexity": round(perplexity, 3),
        "generated_text": " ".join(generated),
        "top_ngrams": top_ngrams,
    }


def run_text_classification_and_clustering(
    labeled_rows: List[Tuple[str, str]],
    query_text: str,
    svm_c: float = 1.0,
    svm_kernel: str = "linear",
    max_features: int = 250,
    ngram_max: int = 2,
    n_clusters: int = 4,
) -> Dict[str, Any]:
    texts = [t for t, _ in labeled_rows]
    labels = [l for _, l in labeled_rows]

    vec = TfidfVectorizer(stop_words="english", max_features=int(max_features), ngram_range=(1, int(ngram_max)))
    X = vec.fit_transform(texts)
    q_vec = vec.transform([query_text])

    svm = SVC(C=float(svm_c), kernel=svm_kernel, probability=True, random_state=42)
    svm.fit(X, labels)
    svm_preds = svm.predict(X)
    svm_acc = accuracy_score(labels, svm_preds)
    svm_q_pred = svm.predict(q_vec)[0]
    svm_q_probs = dict(zip(svm.classes_, [round(float(p), 4) for p in svm.predict_proba(q_vec)[0]]))

    centroid = NearestCentroid()
    centroid.fit(X, labels)
    cent_preds = centroid.predict(X)
    cent_acc = accuracy_score(labels, cent_preds)
    cent_q_pred = centroid.predict(q_vec)[0]

    k = max(2, min(int(n_clusters), len(texts) - 1))
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    clusters = km.fit_predict(X)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X.toarray())
    cluster_df = pd.DataFrame(
        {
            "x": coords[:, 0],
            "y": coords[:, 1],
            "True Label": labels,
            "Cluster": [f"Cluster {c}" for c in clusters],
            "Snippet": [t[:55] + "..." for t in texts],
        }
    )

    cm = confusion_matrix(labels, svm_preds, labels=list(svm.classes_))
    cm_df = pd.DataFrame(cm, index=svm.classes_, columns=svm.classes_)

    return {
        "svm_train_acc": round(float(svm_acc) * 100, 1),
        "centroid_train_acc": round(float(cent_acc) * 100, 1),
        "svm_query_pred": svm_q_pred,
        "svm_query_probs": svm_q_probs,
        "centroid_query_pred": cent_q_pred,
        "confusion_df": cm_df,
        "cluster_df": cluster_df,
        "feature_count": X.shape[1],
    }


# ==============================================================================
# MODULE 5: Word Embeddings (One-Hot vs SVD/PMI), LSTM/GRU Gates & Sentiment
# ==============================================================================
def build_corpus_embeddings(text: str, window: int = 2, emb_dim: int = 8) -> Dict[str, Any]:
    tokens = [t.lower() for t in safe_alpha_tokens(text) if t.lower() not in safe_stopwords()]
    if len(set(tokens)) < 5:
        tokens = [
            "king", "queen", "prince", "princess", "royal", "throne",
            "neural", "network", "deep", "learning", "vector", "embedding",
            "rocket", "orbit", "planet", "space", "moon", "satellite",
        ] * 3

    vocab = [w for w, _ in Counter(tokens).most_common(40)]
    w2i = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)

    cooc = np.zeros((V, V), dtype=np.float64)
    w = max(1, int(window))
    for i, tok in enumerate(tokens):
        if tok not in w2i:
            continue
        ci = w2i[tok]
        for j in range(max(0, i - w), min(len(tokens), i + w + 1)):
            if i == j or tokens[j] not in w2i:
                continue
            cj = w2i[tokens[j]]
            cooc[ci, cj] += 1.0 / abs(i - j)

    total = cooc.sum() + 1e-9
    row_s = cooc.sum(axis=1, keepdims=True) + 1e-9
    col_s = cooc.sum(axis=0, keepdims=True) + 1e-9
    pmi = np.log2((cooc * total) / (row_s * col_s) + 1e-9)
    ppmi = np.maximum(pmi, 0.0)

    k = max(2, min(int(emb_dim), V - 1))
    svd = TruncatedSVD(n_components=k, random_state=42)
    embeddings = svd.fit_transform(ppmi + np.eye(V) * 0.05)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9
    normed = embeddings / norms
    sim_matrix = normed @ normed.T

    coords_2d = embeddings[:, :2]
    proj_df = pd.DataFrame({"Word": vocab, "Dim1": coords_2d[:, 0], "Dim2": coords_2d[:, 1]})

    return {
        "vocab": vocab,
        "embeddings": embeddings,
        "sim_matrix": sim_matrix,
        "proj_df": proj_df,
        "one_hot_dim": V,
        "dense_dim": k,
    }


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def simulate_lstm_gru_step(
    x_t: float,
    h_prev: float,
    c_prev: float,
    w_forget: float = 0.8,
    w_input: float = 0.7,
    w_output: float = 0.9,
) -> Dict[str, float]:
    """Compute exact 1D scalar LSTM & GRU step equations for pedagogical transparency."""
    combined = x_t + h_prev
    f_t = _sigmoid(w_forget * combined)
    i_t = _sigmoid(w_input * combined)
    c_tilde = math.tanh(0.6 * x_t + 0.4 * h_prev)
    c_t = f_t * c_prev + i_t * c_tilde
    o_t = _sigmoid(w_output * combined)
    h_t_lstm = o_t * math.tanh(c_t)

    z_t = _sigmoid(w_input * combined)
    r_t = _sigmoid(w_forget * combined)
    h_tilde = math.tanh(0.6 * x_t + 0.4 * (r_t * h_prev))
    h_t_gru = (1.0 - z_t) * h_prev + z_t * h_tilde

    return {
        "lstm_forget_gate": round(f_t, 4),
        "lstm_input_gate": round(i_t, 4),
        "lstm_candidate_c": round(c_tilde, 4),
        "lstm_cell_state": round(c_t, 4),
        "lstm_output_gate": round(o_t, 4),
        "lstm_hidden_state": round(h_t_lstm, 4),
        "gru_update_gate": round(z_t, 4),
        "gru_reset_gate": round(r_t, 4),
        "gru_candidate_h": round(h_tilde, 4),
        "gru_hidden_state": round(h_t_gru, 4),
    }


def score_sentiment_text(text: str, threshold: float = 0.05) -> Dict[str, Any]:
    pos_lex = {
        "magical", "exciting", "friendly", "amazed", "great", "clean", "wonderful",
        "loved", "thrilling", "good", "excellent", "happy", "best", "smooth", "fast",
        "brilliant", "accurate", "helpful", "success", "positive", "enjoyed", "awesome",
    }
    neg_lex = {
        "waited", "expensive", "disappointing", "closed", "poorly", "late", "stressed",
        "bad", "worst", "slow", "terrible", "broken", "hate", "boring", "error",
        "failed", "overpriced", "crowded", "rude", "negative", "problem", "horrible",
    }
    toks = [t.lower() for t in safe_alpha_tokens(text)]
    pos_hits = [t for t in toks if t in pos_lex]
    neg_hits = [t for t in toks if t in neg_lex]
    denom = max(1, len(pos_hits) + len(neg_hits))
    polarity = (len(pos_hits) - len(neg_hits)) / denom
    if polarity >= threshold:
        label = "Positive"
    elif polarity <= -threshold:
        label = "Negative"
    else:
        label = "Neutral"
    return {
        "label": label,
        "polarity": round(polarity, 4),
        "pos_hits": pos_hits,
        "neg_hits": neg_hits,
    }


# ==============================================================================
# MODULE 6: Scaled Dot-Product Self-Attention & Dynamic Softmax Sampler
# ==============================================================================
def compute_self_attention(sentence: str, d_k: int = 8, use_scaling: bool = True, seed: int = 42) -> Dict[str, Any]:
    tokens = safe_word_tokenize(sentence)[:12]
    if len(tokens) < 2:
        tokens = ["The", "transformer", "attends", "to", "context"]

    rng = np.random.default_rng(seed)
    n_tok = len(tokens)
    X = np.zeros((n_tok, d_k), dtype=np.float64)
    for i, tok in enumerate(tokens):
        t_seed = abs(hash(tok.lower())) % (2**32)
        t_rng = np.random.default_rng(t_seed)
        X[i] = t_rng.normal(0.0, 1.0, size=d_k)

    W_q = rng.normal(0.0, 0.5, size=(d_k, d_k))
    W_k = rng.normal(0.0, 0.5, size=(d_k, d_k))
    W_v = rng.normal(0.0, 0.5, size=(d_k, d_k))

    Q = X @ W_q
    K = X @ W_k
    V = X @ W_v

    raw_scores = Q @ K.T
    scaled_scores = raw_scores / math.sqrt(d_k) if use_scaling else raw_scores
    shifted = scaled_scores - np.max(scaled_scores, axis=1, keepdims=True)
    exp_s = np.exp(shifted)
    attn_weights = exp_s / np.sum(exp_s, axis=1, keepdims=True)
    context_out = attn_weights @ V

    return {
        "tokens": tokens,
        "raw_scores": raw_scores,
        "scaled_scores": scaled_scores,
        "attention_weights": attn_weights,
        "context_output": context_out,
        "max_raw_abs": round(float(np.max(np.abs(raw_scores))), 3),
        "entropy_avg": round(float(-np.mean(np.sum(attn_weights * np.log2(attn_weights + 1e-12), axis=1))), 4),
    }


def compute_next_token_softmax(
    prompt: str,
    temperature: float = 0.8,
    top_k: int = 6,
    top_p: float = 0.9,
) -> pd.DataFrame:
    """Dynamic next-token Softmax visualizer with Temperature, Top-k, and Top-p filtering."""
    low = prompt.lower()
    if any(k in low for k in ("vision", "image", "cnn", "pixel", "yolo")):
        candidates = [
            ("features", 4.6), ("edges", 4.1), ("patches", 3.7), ("objects", 3.3),
            ("layers", 2.7), ("gradients", 2.2), ("pixels", 1.8), ("tensors", 1.3),
            ("kernels", 0.9), ("noise", 0.3),
        ]
    elif any(k in low for k in ("india", "mumbai", "isro", "space", "moon")):
        candidates = [
            ("mission", 4.7), ("orbit", 4.2), ("technology", 3.6), ("research", 3.1),
            ("launch", 2.6), ("innovation", 2.1), ("data", 1.7), ("engineering", 1.2),
            ("future", 0.8), ("horizon", 0.2),
        ]
    else:
        candidates = [
            ("attention", 4.8), ("context", 4.2), ("tokens", 3.8), ("semantics", 3.2),
            ("language", 2.8), ("models", 2.3), ("vectors", 1.9), ("syntax", 1.4),
            ("probabilities", 0.9), ("patterns", 0.4),
        ]

    toks = [c[0] for c in candidates]
    logits = np.array([c[1] for c in candidates], dtype=np.float64)

    T = max(0.05, float(temperature))
    scaled = logits / T
    scaled = scaled - np.max(scaled)
    raw_probs = np.exp(scaled) / np.sum(np.exp(scaled))

    k = max(1, min(len(toks), int(top_k)))
    order = np.argsort(-raw_probs)
    mask_k = np.zeros(len(toks), dtype=bool)
    mask_k[order[:k]] = True

    cum = 0.0
    mask_p = np.zeros(len(toks), dtype=bool)
    for idx in order:
        if not mask_k[idx]:
            continue
        mask_p[idx] = True
        cum += raw_probs[idx]
        if cum >= float(top_p):
            break

    final_probs = np.where(mask_p, raw_probs, 0.0)
    if final_probs.sum() > 0:
        final_probs = final_probs / final_probs.sum()

    df = pd.DataFrame(
        {
            "Token": toks,
            "Raw Logit": logits,
            "Temp-Scaled Prob": np.round(raw_probs, 4),
            "Kept (Top-k & Top-p)": ["Yes" if m else "Filtered" for m in mask_p],
            "Final Sampling Prob": np.round(final_probs, 4),
        }
    ).sort_values("Raw Logit", ascending=False).reset_index(drop=True)
    return df


# ==============================================================================
# MODULE 7: BERT MLM/NSP, Flask API Sim, Speech DSP, Indian Script & Spell Check
# ==============================================================================
def simulate_bert_mlm_and_nsp(masked_sentence: str, sent_a: str, sent_b: str) -> Dict[str, Any]:
    low = masked_sentence.lower()
    if any(w in low for w in ("transformer", "attention", "bert", "nlp", "language")):
        preds = [("bidirectional", 0.44), ("contextual", 0.27), ("semantic", 0.16), ("neural", 0.09), ("syntactic", 0.04)]
    elif any(w in low for w in ("image", "vision", "camera", "pixel", "object")):
        preds = [("visual", 0.41), ("spatial", 0.28), ("convolutional", 0.17), ("object", 0.10), ("pixel", 0.04)]
    else:
        preds = [("model", 0.39), ("system", 0.26), ("algorithm", 0.18), ("context", 0.11), ("data", 0.06)]

    toks_a = {t.lower() for t in safe_alpha_tokens(sent_a) if t.lower() not in safe_stopwords()}
    toks_b = {t.lower() for t in safe_alpha_tokens(sent_b) if t.lower() not in safe_stopwords()}
    overlap = len(toks_a.intersection(toks_b))
    union = max(1, len(toks_a.union(toks_b)))
    jaccard = overlap / union
    is_next_prob = round(min(0.96, max(0.12, 0.30 + 1.8 * jaccard)), 3)

    return {
        "mlm_df": pd.DataFrame(preds, columns=["Predicted [MASK] Token", "Probability"]),
        "nsp_is_next_prob": is_next_prob,
        "nsp_label": "IsNext" if is_next_prob >= 0.5 else "NotNext",
        "shared_keywords": sorted(toks_a.intersection(toks_b)),
    }


def synthesize_speech_dsp(
    fundamental_hz: float = 140.0,
    vowel_preset: str = "/a/ (as in father)",
    noise_level: float = 0.05,
    duration_sec: float = 0.4,
    sr: int = 8000,
) -> Dict[str, Any]:
    """Generate synthetic speech-like formant wave & compute DSP metrics (FFT, ZCR, energy)."""
    formants = {
        "/a/ (as in father)": (730, 1090, 2440),
        "/i/ (as in see)": (270, 2290, 3010),
        "/u/ (as in boot)": (300, 870, 2240),
        "/e/ (as in bed)": (530, 1840, 2480),
    }
    f1, f2, f3 = formants.get(vowel_preset, (730, 1090, 2440))
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    rng = np.random.default_rng(42)

    env = np.sin(np.pi * t / duration_sec) ** 0.5
    sig = (
        0.55 * np.sin(2 * np.pi * fundamental_hz * t)
        + 0.35 * np.sin(2 * np.pi * f1 * t)
        + 0.20 * np.sin(2 * np.pi * f2 * t)
        + 0.10 * np.sin(2 * np.pi * f3 * t)
    ) * env
    sig = sig + rng.normal(0, noise_level, size=len(t))

    fft_vals = np.abs(np.fft.rfft(sig))
    fft_freqs = np.fft.rfftfreq(len(sig), d=1.0 / sr)

    zcr = float(np.mean(np.abs(np.diff(np.sign(sig)))) / 2.0)
    rms = float(np.sqrt(np.mean(sig ** 2)))

    return {
        "time": t,
        "signal": sig,
        "sr": sr,
        "fft_freqs": fft_freqs,
        "fft_mag": fft_vals,
        "formants": (f1, f2, f3),
        "zcr": round(zcr, 4),
        "rms_energy": round(rms, 4),
    }


def transliterate_and_spellcheck(text: str) -> Dict[str, Any]:
    """Demonstrate phonetic Devanagari transliteration, script detection, and Levenshtein spell suggestions."""
    has_devanagari = any("\u0900" <= ch <= "\u097F" for ch in text)
    has_tamil = any("\u0B80" <= ch <= "\u0BFF" for ch in text)
    has_latin = any("a" <= ch.lower() <= "z" for ch in text)
    detected_scripts = []
    if has_devanagari:
        detected_scripts.append("Devanagari (Hindi/Marathi/Sanskrit)")
    if has_tamil:
        detected_scripts.append("Tamil")
    if has_latin:
        detected_scripts.append("Latin (English/Romanized)")
    if not detected_scripts:
        detected_scripts.append("Numeric / Symbolic")

    phrase_map = {
        "namaste": "नमस्ते", "bharat": "भारत", "mumbai": "मुंबई", "pune": "पुणे",
        "shiksha": "शिक्षा", "vigyan": "विज्ञान", "dhanyavad": "धन्यवाद",
        "swagat": "स्वागत", "vidyarthi": "विद्यार्थी", "computer": "कंप्यूटर",
        "language": "लैंग्वेज", "india": "इंडिया", "hello": "हेलो",
    }
    syllable_map = {
        "ka": "क", "ki": "कि", "ku": "कु", "ga": "ग", "cha": "च", "ja": "ज",
        "ta": "त", "da": "द", "na": "न", "pa": "प", "ba": "ब", "ma": "म",
        "ya": "य", "ra": "र", "la": "ल", "va": "व", "sa": "स", "ha": "ह",
        "a": "अ", "i": "इ", "u": "उ", "e": "ए", "o": "ओ",
    }
    translit_tokens = []
    for tok in safe_alpha_tokens(text):
        low = tok.lower()
        if low in phrase_map:
            translit_tokens.append(phrase_map[low])
        else:
            out = ""
            i = 0
            while i < len(low):
                if i + 3 <= len(low) and low[i : i + 3] in syllable_map:
                    out += syllable_map[low[i : i + 3]]
                    i += 3
                elif i + 2 <= len(low) and low[i : i + 2] in syllable_map:
                    out += syllable_map[low[i : i + 2]]
                    i += 2
                else:
                    out += syllable_map.get(low[i], low[i])
                    i += 1
            translit_tokens.append(out)

    vocab = [
        "natural", "language", "processing", "computer", "vision", "transformer",
        "attention", "classification", "segmentation", "detection", "tokenization",
        "lemmatization", "stemming", "embedding", "convolution", "gradient",
        "network", "machine", "learning", "speech", "phonetics", "ontology",
        "semantic", "pragmatics", "syntax", "morphology", "perceptron", "python",
    ]

    def _lev(a: str, b: str) -> int:
        dp = list(range(len(b) + 1))
        for i, ca in enumerate(a, start=1):
            prev = dp[0]
            dp[0] = i
            for j, cb in enumerate(b, start=1):
                temp = dp[j]
                dp[j] = prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])
                prev = temp
        return dp[-1]

    suggestions = []
    for tok in safe_alpha_tokens(text):
        low = tok.lower()
        if len(low) >= 4 and low not in vocab:
            ranked = sorted(((w, _lev(low, w)) for w in vocab), key=lambda x: x[1])
            if ranked and 1 <= ranked[0][1] <= 2:
                suggestions.append({"Input Word": tok, "Suggested Correction": ranked[0][0], "Edit Distance": ranked[0][1]})

    return {
        "detected_scripts": ", ".join(detected_scripts),
        "devanagari_transliteration": " ".join(translit_tokens),
        "spell_suggestions": pd.DataFrame(suggestions) if suggestions else pd.DataFrame(columns=["Input Word", "Suggested Correction", "Edit Distance"]),
    }


FLASK_TEMPLATE_CODE = """from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

# Load serialized TF-IDF + SVM pipeline once at server startup
# model = joblib.load("nlp_svm_pipeline.joblib")

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "PGCP-AI NLP Flask API"})

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "Missing 'text' field"}), 400
    # label = model.predict([text])[0]
    # conf = float(max(model.predict_proba([text])[0]))
    return jsonify({"input": text, "predicted_label": "AI & Tech", "confidence": 0.94})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
"""
