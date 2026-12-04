"""Relevant academic theory and step-by-step practical lab guides for all 11 PGCP-AI modules."""

from typing import Dict

MODULE_THEORY: Dict[int, str] = {
    1: r"""
### Core Theory — Language in Cognitive Science & Computational Linguistics *(Sessions 1 & 2)*

1. **Language in Cognitive Science:** Language is a structured cognitive faculty enabling humans to map internal mental concepts onto symbolic sequences (spoken, written, or signed). Linguistics studies this system scientifically across sound, word structure, sentence grammar, and real-world meaning.
2. **Artificial vs. Natural Language:**
   - **Artificial Languages** (Python, SQL, First-Order Logic) are engineered with formal, deterministic grammars and unambiguous semantics.
   - **Natural Languages** (English, Hindi, Marathi) evolve organically, exhibiting **lexical ambiguity** (*bank* = river/finance), **structural ambiguity**, metaphor, and context-dependent ellipsis.
3. **Paradigmatic vs. Syntagmatic Relationships:**
   - **Syntagmatic (Horizontal):** How words combine sequentially in a sentence (*The + quick + fox*).
   - **Paradigmatic (Vertical):** Words that can substitute for each other in the same grammatical slot (*fox / dog / robot*).
4. **Form, Function & Meaning and Levels of Linguistic Analysis:**
   - **Phonetics & Phonology:** Physical speech sounds vs. abstract phoneme rules.
   - **Morphology:** Internal word structure (prefixes, roots, suffixes).
   - **Syntax:** Grammatical word order and phrase/clause structure.
   - **Semantics:** Literal, compositional meaning of words and sentences.
   - **Pragmatics & Discourse:** Context-dependent intent (indirect requests, sarcasm) and coherence across multiple sentences.
   - **Lexicology:** Vocabulary structure and lexical relations (synonyms, hypernyms).
5. **AI Sub-Disciplines:** **NLU** (extracting structured intent/entities from text), **NLG** (generating fluent text from structured data), and **NLI** (interactive conversational systems combining both).
""",
    2: r"""
### Core Theory — Shallow Parsing, Preprocessing & NLP Toolkits *(Sessions 3 & 7)*

1. **Why Preprocess Text?** Raw real-world corpora (such as customer reviews from Disneyland or social media) contain mixed casing, punctuation noise, HTML artifacts, stopwords, and inflected word forms that inflate vocabulary size and dilute statistical features.
2. **NLTK & spaCy Workflows:** **NLTK** is ideal for teaching classical linguistics, stemming, WordNet, and parsing algorithms; **spaCy** provides fast, production-ready pipelines for tokenization, POS tagging, dependency parsing, and NER.
3. **Morphological Analysis, Stemming vs. Lemmatization:**
   - **Stemming** (Porter, Snowball, Lancaster) applies heuristic affix-stripping rules. Fast, but may yield non-dictionary stems (*studies → studi*).
   - **Lemmatization** uses morphological analysis and lexicon lookups to return valid dictionary lemmas (*better → good*, *studies → study*).
   - **Morphological Synthesis** is the inverse: generating inflected surface forms from root + grammatical features.
4. **Tokenization, POS Tagging, Chunking, MWE & NER:**
   - **POS Tagging** assigns grammatical categories (`NN`, `VB`, `JJ`, `NNP`).
   - **Chunking (Shallow Parsing)** groups adjacent POS tags into non-overlapping phrases (e.g., Noun Phrases) without full tree nesting.
   - **Multi-Word Expressions (MWE)** and **Named-Entity Recognition (NER)** capture multi-token meanings (*Space Mountain*, *Sleeping Beauty Castle*) and classify entities (`ORG`, `LOC`, `PERSON`).
5. **Word Sense Disambiguation (WSD) & Universal Networking Language (UNL):**
   - **WSD** (e.g., Lesk algorithm) picks the right word sense by maximizing overlap between context words and dictionary glosses.
   - **UNL** encodes sentence meaning as a language-independent semantic hypergraph of Universal Words and relations (`agt`, `obj`, `plc`).
""",
    3: r"""
### Core Theory — Deep Parsing, Information Extraction & Discourse *(Session 4)*

1. **Deep Syntactic Parsing:** Unlike flat chunking, deep parsing constructs complete hierarchical **Constituency Trees** (Context-Free Grammar phrases `S -> NP VP`, parsed via CYK or Recursive Descent) or **Dependency Trees** (directed head → modifier arcs).
2. **Semantic Parsing & Information Extraction (IE):** Maps unstructured text into structured factual tuples—commonly **Subject–Predicate–Object (SVO)** triples—powering enterprise search, compliance auditing, and Knowledge Graphs.
3. **Automatic Summarization:**
   - **Extractive Summarization** scores existing sentences (via **TF-IDF salience** or **Graph-based TextRank** cosine-similarity centrality) and retains the top fraction.
   - **Abstractive Summarization** generates newly phrased summaries using sequence-to-sequence / LLM architectures.
4. **Anaphora Resolution, Pragmatics & Discourse Analysis:** Discourse analysis tracks coherence across sentences. **Anaphora Resolution** links referring expressions (*he*, *she*, *it*, *they*) back to their preceding **antecedent** noun phrase.
5. **Ontology & Semantic Web:** Ontologies formally define domain classes, properties, and axioms. The Semantic Web encodes machine-readable assertions as **RDF Triples** (`<Subject> <Predicate> <Object> .`) queryable via SPARQL.
""",
    4: r"""
### Core Theory — Statistical NLP, Classification & Clustering *(Session 5)*

1. **Probability Theory & Markov N-Gram Models:** A discrete-time Markov model estimates sequence probability using limited history: $P(w_t \mid w_1 \dots w_{t-1}) \approx P(w_t \mid w_{t-n+1} \dots w_{t-1})$. **Laplace (Add-$\alpha$) Smoothing** prevents zero probabilities on unseen test N-grams:
   $$P_{\text{smooth}}(w_t \mid h) = \frac{C(h, w_t) + \alpha}{C(h) + \alpha V}$$
2. **Shannon Entropy & Perplexity:**
   - **Entropy** $H(X) = -\sum p(x) \log_2 p(x)$ quantifies average uncertainty (bits/token).
   - **Perplexity** $PP = 2^{H_{\text{cross}}}$ measures how 'surprised' a language model is by unseen text—**lower perplexity means a better language model**.
3. **Text Classification — SVM vs. Centroid (Rocchio):**
   - **Support Vector Machine (SVM)** learns a maximum-margin separating hyperplane over sparse TF-IDF document vectors; parameter $C$ balances margin width vs. training errors.
   - **Centroid-Based Classification** computes one average prototype vector (centroid) per class and assigns new documents to the nearest centroid—ultra-fast and interpretable.
4. **Document Clustering (K-Means):** Unsupervised grouping of TF-IDF document vectors into $k$ clusters by iteratively minimizing within-cluster squared distance, visualized in 2D via PCA.
""",
    5: r"""
### Core Theory — Deep Learning Sequences, Embeddings, LSTM & GRU *(Sessions 6, 8 & 9)*

1. **ML vs. DL for NLP & Linear Algebra Foundations:** Traditional ML relies on sparse manual features (TF-IDF + SVM), whereas Deep Learning learns hierarchical dense representations. Core linear algebra primitives include **dot products**, **matrix multiplication**, and **cosine similarity** $\cos(\theta) = \frac{u \cdot v}{\|u\|\|v\|}$.
2. **Word Representations — One-Hot vs. Dense Embeddings:**
   - **One-Hot Encoding** yields sparse, orthogonal vectors ($u \cdot v = 0$ for all distinct words).
   - **Word2Vec (CBOW & Skip-gram)** learns dense embeddings by predicting center words from context (CBOW) or context from center words (Skip-gram).
   - **GloVe (Global Vectors)** factorizes global word–word co-occurrence statistics (similar to PPMI + SVD) to capture linear semantic analogies.
3. **Gated Recurrent Architectures (LSTM & GRU):** Standard RNNs suffer from vanishing gradients over long sequences.
   - **LSTM** maintains an explicit Cell State $C_t$ regulated by three sigmoid gates: **Forget ($f_t$)**, **Input ($i_t$)**, and **Output ($o_t$)**, updating $C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$.
   - **GRU** merges cell and hidden states using two gates (**Update $z_t$** and **Reset $r_t$**), achieving comparable accuracy with fewer parameters.
4. **Sentiment Classification & Pretrained Hugging Face Pipelines:** Dense sequence representations feed classification heads for sentiment polarity, or load pretrained Hugging Face models for zero/few-shot generation, summarization, and QA.
""",
    6: r"""
### Core Theory — Seq2Seq, Transformers, Self-Attention & LLMs *(Sessions 8, 9 & 10)*

1. **RNN Seq2Seq & Bottleneck Challenge:** Classical encoder–decoder RNNs compress the entire source sentence into one fixed-size hidden vector, losing early-token detail on long inputs and preventing parallelization.
2. **Transformer & Scaled Dot-Product Self-Attention:** Transformers process all tokens in parallel by projecting each token into Query ($Q$), Key ($K$), and Value ($V$) vectors:
   $$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
   Dividing by $\sqrt{d_k}$ keeps dot-product variance stable so Softmax gradients do not vanish.
3. **Limitations & Transformer-XL:** Vanilla self-attention scales quadratically $O(L^2)$ with sequence length $L$ and fragments long documents into fixed windows. **Transformer-XL** introduces **segment-level recurrence** (caching previous segment states) and **relative positional encodings**.
4. **LLMs, Decoding (Softmax Sampling), Prompt Engineering & Hallucinations:**
   - **Temperature ($T$)** scales logits $z_i / T$ before Softmax (low $T$ = sharper/deterministic; high $T$ = flatter/creative). **Top-$k$** and **Top-$p$ (Nucleus)** truncate low-probability tail tokens.
   - **Hallucinations** arise when LLMs generate fluent but unsupported statements; structured **Prompt Engineering** (role framing, grounding constraints, concise formatting) reduces fabrication.
""",
    7: r"""
### Core Theory — BERT, Flask Deployment, Speech DSP & Indian Language Tech *(Sessions 11, 12 & 13)*

1. **BERT (Bidirectional Encoder Representations from Transformers):** Uses a deep bidirectional Transformer encoder pretrained on two self-supervised tasks: **Masked Language Modeling (MLM)** (predicting `[MASK]` tokens from left+right context) and **Next Sentence Prediction (NSP)** (checking whether sentence B follows sentence A).
2. **NLP Model Deployment using Flask:** In production, trained pipelines (`TfidfVectorizer` + `SVC` or Hugging Face wrappers) are serialized once with `joblib` and served behind stateless Flask REST endpoints (`POST /predict`) exchanging clean JSON payloads.
3. **Speech Processing & Digital Signal Processing (DSP):**
   - **Articulatory Phonetics** studies vocal-tract sound production; **Acoustic Phonetics** analyzes waveform amplitude, fundamental frequency ($F_0$ pitch), and vocal-tract **formants ($F_1, F_2, F_3$)**; **Phonology** studies phoneme patterns.
   - **DSP Features** (FFT spectrum, STFT Spectrogram, Zero-Crossing Rate, MFCCs) feed **Automatic Speech Recognition (ASR)** and **Text-to-Speech (TTS)** synthesis systems.
4. **Applied NLP & Indian Language Script Technology:** Encompasses lexicons/thesauri, spell & grammar checking (Levenshtein edit distance), auto-complete, machine translation, OCR, and **Indic NLP** (script identification across Unicode blocks such as Devanagari `U+0900–U+097F` and phonetic **Transliteration** vs. semantic Translation).
""",
    8: r"""
### Core Theory — Foundations of Computer Vision & OpenCV Processing *(Sessions 14 & 15)*

1. **Computer Vision & Synergy with NLP:** While NLP parses 1D symbolic token sequences, Computer Vision extracts structured meaning from 2D/3D pixel arrays—converging today in multimodal Vision-Language Models.
2. **The Three R's of Computer Vision:**
   - **Reconstruction:** Recovering 3D scene geometry and depth from 2D projections.
   - **Recognition:** Assigning semantic object/scene labels to image regions.
   - **Reorganization:** Grouping pixels into coherent segments, contours, and perceptual surfaces.
3. **Levels of Vision:**
   - **Low-Level:** Pixel-to-pixel operations (noise removal, contrast stretching, color-space conversion).
   - **Mid-Level:** Extracting edges, keypoints, optical flow, and segmented regions.
   - **High-Level:** Semantic reasoning (classification, detection, scene understanding).
4. **OpenCV Fundamentals:**
   - **Color Spaces:** RGB (additive display), Grayscale (intensity), **HSV** (decouples Hue color from Value brightness), and LAB (perceptual lightness).
   - **Spatial Filtering & Morphology:** Gaussian blur smooths Gaussian noise; **Median filter** removes salt-and-pepper noise; **Bilateral filter** smooths while preserving edges; **Otsu/Adaptive thresholding** and **Erosion/Dilation** clean binary masks.
""",
    9: r"""
### Core Theory — Edge Detection, Interest Points, BoVW & Transfer Learning *(Sessions 16 & 17)*

1. **Edge Detection Operators:** Edges correspond to rapid intensity discontinuities (high gradient magnitude):
   - **Sobel & Prewitt:** First-order derivative kernels estimating horizontal ($G_x$) and vertical ($G_y$) gradients.
   - **Laplacian:** Second-order derivative sensitive to fine edges and noise.
   - **Canny Edge Detector:** Optimal multi-stage pipeline — Gaussian smoothing → Gradient magnitude/direction → **Non-Maximum Suppression** (thinning) → **Hysteresis Double-Thresholding**.
2. **Interest Points & Corners:**
   - **Harris Corner Detector** evaluates the local structure tensor eigenvalues: flat regions have two small eigenvalues, edges have one large, and **corners have two large eigenvalues** (intensity shifts in all directions).
   - **ORB (Oriented FAST and Rotated BRIEF)** extracts fast, rotation-invariant keypoints and binary descriptors.
3. **Bag of Features (BoVW) & Instance Recognition:** Extracts local descriptors across training images, clusters them via K-Means into a **Visual Vocabulary**, and represents every image as a histogram of visual-word frequencies for classification or large-scale retrieval.
4. **Transfer Learning:** Reuses pretrained ImageNet CNN/ViT weights. Freezing early layers (generic edge/texture filters) and training only the top classifier head dramatically reduces overfitting and training cost on smaller target datasets.
""",
    10: r"""
### Core Theory — Deep CNNs (AlexNet, ResNet) & Vision Transformers (ViT) *(Session 18)*

1. **2D Convolution Geometry:** Sliding a $K \times K$ filter with padding $P$ and stride $S$ over an $H \times W$ input yields an output feature map of size:
   $$H_{\text{out}} = \left\lfloor\frac{H - K + 2P}{S}\right\rfloor + 1, \quad W_{\text{out}} = \left\lfloor\frac{W - K + 2P}{S}\right\rfloor + 1$$
2. **AlexNet & ImageNet (2012):** Proved deep CNNs outperform hand-crafted descriptors on 1,000-class ImageNet via **ReLU** (faster non-saturating convergence), **Dropout**, overlapping max-pooling, and GPU parallelization.
3. **ResNet (Residual Networks, 2015):** Very deep plain CNNs suffer from vanishing gradients and degradation. ResNet introduces **Identity Skip Connections** ($y = \mathcal{F}(x) + x$), providing an unimpeded gradient highway that enables 50–152+ layer networks.
4. **Vision Transformers (ViT):** Applies standard Transformer encoders directly to images without convolutions:
   - Splits an $H \times W$ image into non-overlapping $P \times P$ patches ($N = HW / P^2$ tokens).
   - Flattens and linearly projects each patch into a $D$-dimensional **Patch Embedding**, adds **Positional Embeddings**, and computes global **Self-Attention** across all image patches from layer 1.
""",
    11: r"""
### Core Theory — Object Detection (YOLO, R-CNN Family) & CV Applications *(Sessions 19 & 20)*

1. **Two-Stage Object Detectors (R-CNN Family):**
   - **R-CNN:** Generates ~2,000 region proposals via Selective Search, runs a CNN on each crop separately (very slow).
   - **Fast R-CNN:** Runs the CNN once over the whole image and extracts region features with RoI Pooling.
   - **Faster R-CNN:** Replaces CPU Selective Search with a learned **Region Proposal Network (RPN)** sharing CNN feature maps.
   - **Mask R-CNN:** Adds a parallel pixel-level binary mask branch + **RoIAlign** for **Instance Segmentation**.
2. **Single-Stage Real-Time Detection (YOLO — You Only Look Once):** Divides the image into an $S \times S$ grid and predicts bounding boxes, objectness confidence, and class probabilities in a single forward pass (45–150+ FPS).
3. **IoU & Non-Maximum Suppression (NMS):**
   - **Intersection over Union (IoU)** measures box overlap: $\text{IoU} = \frac{\text{Area}(A \cap B)}{\text{Area}(A \cup B)}$.
   - **NMS** sorts boxes by confidence, keeps the top box, and suppresses overlapping duplicates whose $\text{IoU} > \tau_{\text{NMS}}$.
4. **Applied Computer Vision:** Includes Face/Object Detection (Haar Cascades / deep detectors), Attribute/Gender prediction pipelines, **Image Matching** (ORB descriptors + Lowe's Ratio Test), Image Mapping/Homography, and **Image Recreation/Inpainting** (reconstructing damaged pixels via Telea/Navier-Stokes or generative models).
""",
}

MODULE_PRACTICAL_GUIDE: Dict[int, str] = {
    1: r"""
### Step-by-Step Practical Lab Process
1. **Provide Input:** Use the default natural-language paragraph, paste your own sentence (try an indirect request like *"Could you open the window?"* or a formal expression like `x = (a + b) * 2`), or upload a `.txt` / `.pdf` / `.docx` file.
2. **Adjust Syntagmatic Window ($n$):** Slide the n-gram window between `2` and `4` to observe linear **Syntagmatic** word combinations vs. vertical **Paradigmatic** POS substitution buckets.
3. **Inspect Linguistic Levels:** Review the automated Morphological Prefix/Root/Suffix breakdown, Artificial vs. Natural language classifier, Pragmatics vs. Semantics diagnostic cues, and the NLU → NLG transformation output.
4. **Reflect & Assess:** Switch to the **Learning Takeaway & 5 MCQs** tab, save your key learning takeaway, and complete the 5 randomized MCQs.
""",
    2: r"""
### Step-by-Step Practical Lab Process
1. **Load Corpus:** Click **"Load Disneyland Reviews Sample"** (directly aligned with the Session 3 lab), type custom text containing ambiguous words (*bank*, *bat*, *apple*, *crane*), or upload a `.txt` / `.csv` / `.pdf` / `.docx` file.
2. **Sweep Preprocessing Toggles:** Turn lowercase, punctuation removal, and stopword filtering ON/OFF and observe how token counts shrink.
3. **Compare Stemmers vs. Lemmatizer:** Switch between **Porter**, **Snowball**, and **Lancaster** stemmers and compare their outputs side-by-side against the **Lemmatizer** column.
4. **Inspect Shallow Parsing & UNL:** Review POS tags, extracted Noun-Phrase Chunks / MWEs, Named Entities (`ORG`, `LOC`), Lesk Word Sense Disambiguation scores, and Universal Networking Language (`agt`/`obj`) relations.
""",
    3: r"""
### Step-by-Step Practical Lab Process
1. **Supply Multi-Sentence Document:** Use the default ISRO / Dr. Kalam discourse sample or upload a news/technical article (`.txt`, `.pdf`, `.docx`).
2. **Tune Summarizer Parameters:** Slide the **Summary Compression Ratio (20%–90%)** and switch between **TF-IDF** and **TextRank (Graph Similarity)** to observe how sentence salience rankings change.
3. **Inspect Deep Parsing & IE:** Examine the bracketed Constituency Parse Trees `(S (NP ...) (VP ...))`, extracted **SVO & RDF Turtle Triples**, and **Anaphora Resolution** table mapping pronouns (*He*, *It*, *They*) to antecedents.
""",
    4: r"""
### Step-by-Step Practical Lab Process
1. **Markov & Entropy Lab:** Enter training text and a test sentence. Vary **Markov Order ($n = 1..4$)** and **Laplace Smoothing ($\alpha$)** to see how Cross-Entropy and Perplexity react (try setting $\alpha$ very small vs. large!) and inspect generated Markov text.
2. **SVM vs. Centroid Classification:** Use the built-in 4-class corpus (or upload a 2-column labeled CSV: `text,label`). Tune **SVM $C$**, **Kernel (`linear`/`rbf`)**, **TF-IDF max features**, and **K-Means $k$**, then test live custom sentences and compare SVM vs. Centroid predictions.
3. **K-Means Clustering:** Drag the **$k$ Clusters slider** and inspect the 2D PCA document scatter plot.
""",
    5: r"""
### Step-by-Step Practical Lab Process
1. **Dense Embeddings Explorer:** Enter a multi-sentence corpus (or upload a file), tune **Context Window** and **Embedding Dimension**, and pick any target word to inspect its nearest Cosine-Similarity neighbors and 2D vector plot (contrasting against One-Hot dimensionality).
2. **LSTM & GRU Gate Simulator:** Drag sliders for input $x_t$, previous hidden state $h_{t-1}$, previous cell state $C_{t-1}$, and gate weights ($W_f, W_i, W_o$). Watch how a low Forget Gate ($f_t \approx 0$) erases $C_{t-1}$ while a high Forget Gate preserves long-term memory.
3. **Sentiment Analyzer:** Enter review text and move the **Decision Threshold** slider to observe Positive / Neutral / Negative boundaries.
""",
    6: r"""
### Step-by-Step Practical Lab Process
1. **Self-Attention Matrix Lab:** Type any sentence (5–10 words), vary **Head Dimension ($d_k$)**, and toggle **$\sqrt{d_k}$ Scaling ON vs. OFF** to watch the attention heatmap and entropy shift live.
2. **Dynamic Next-Token Softmax Visualizer:** Enter a prompt prefix and adjust **Temperature ($T$)**, **Top-$k$**, and **Top-$p$ (Nucleus)** sliders to watch probability mass sharpen, flatten, or truncate in real time.
3. **Prompt Engineering & Hallucination Sandbox:** Modify the System Prompt and User Prompt (e.g., strict grounded summarization vs. open-ended speculative prompt) and compare outputs at low vs. high Temperature.
""",
    7: r"""
### Step-by-Step Practical Lab Process
1. **BERT Pre-Training Simulator:** Enter a sentence containing `[MASK]` and a Sentence A / Sentence B pair to test **Masked Language Modeling (MLM)** predictions and **Next Sentence Prediction (NSP)** coherence scoring.
2. **Flask Deployment Lab:** Type a JSON payload into the live `/predict` endpoint simulator to inspect HTTP status, JSON response, and latency—then download the ready-to-run `flask_nlp_app.py` starter template for Session 11.
3. **Speech DSP Explorer:** Switch vowel presets (`/a/`, `/i/`, `/u/`, `/e/`), tune **Pitch ($F_0$)** and **Noise Level**, and inspect the live Waveform, FFT Spectrum, Formants, Zero-Crossing Rate, and STFT Spectrogram.
4. **Indian Language & Spell Checker:** Enter Romanized Indian words (*namaste bharat mumbai*) or misspelled technical terms (*transfromer attetion*) to test script detection, Devanagari transliteration, and edit-distance correction.
""",
    8: r"""
### Step-by-Step Practical Lab Process
1. **Load Image:** Upload any `.jpg`/`.png` image or choose one of the three built-in synthetic CV test scenes.
2. **Manipulate Low-Level Parameters:** Adjust **Brightness**, **Contrast**, **Color Space** (`RGB`, `Grayscale`, `HSV`, `LAB`), and **Spatial Filter** (`Gaussian`, `Median`, `Bilateral`, `Sharpen`) with varying kernel sizes.
3. **Test Thresholding & Morphology:** Enable **Global Binary**, **Otsu Automatic**, or **Adaptive Gaussian** thresholding, then apply **Erosion / Dilation / Opening / Closing** and observe the live RGB intensity histograms.
""",
    9: r"""
### Step-by-Step Practical Lab Process
1. **Edge Detection Workbench:** Upload an image or pick a preset. Switch between **Canny**, **Sobel**, **Prewitt**, and **Laplacian**; drag Canny Low/High thresholds and observe edge density %.
2. **Corners & Keypoints:** Tune the **Harris** threshold slider to highlight corners in red, and vary **ORB Max Keypoints** & **BoVW Cluster Count ($k$)** to inspect the resulting Bag of Visual Words histogram.
3. **Transfer Learning Simulator:** Pick a backbone (`AlexNet`, `ResNet-50`, `MobileNetV2`, `ViT-Base/16`), vary **% Frozen Layers** and **Target Dataset Size**, and inspect trainable parameters vs. overfitting guidance.
""",
    10: r"""
### Step-by-Step Practical Lab Process
1. **2D Convolution Feature Map Lab:** Pick a 3x3 kernel (`Vertical Edge`, `Horizontal Edge`, `Sharpen`, `Blur`, `Emboss`), change **Stride ($S$)** and **Padding ($P$)**, toggle **ReLU**, and verify the output shape formula $\lfloor(H - K + 2P)/S\rfloor + 1$ live.
2. **ResNet Skip-Connection Lab:** Increase **Network Depth** from `10` to `100` layers and watch Plain CNN gradients vanish exponentially while ResNet skip gradients stay healthy.
3. **Vision Transformer (ViT) Patch Lab:** Change **Patch Size ($P = 16, 32, 64$)** and select different **Query Patch Indices** to inspect how ViT slices the image into $N = (256/P)^2$ tokens and computes patch-to-patch Self-Attention heatmaps.
""",
    11: r"""
### Step-by-Step Practical Lab Process
1. **IoU & NMS Simulator:** Drag **Confidence Threshold** and **NMS IoU Threshold** sliders to watch overlapping raw detector proposals collapse into clean final bounding boxes (and inspect which boxes were suppressed and at what IoU).
2. **Live CV Applications Lab:** Upload a photo (or use built-in scenes) and adjust **Min Contour Area**, **Lowe's Ratio** (for ORB Image Matching against a rotated scene or a second uploaded image), and **Inpainting Radius** (for Image Recreation).
3. **Compare Detector Architectures:** Review the R-CNN → Fast R-CNN → Faster R-CNN → Mask R-CNN → YOLO speed vs. architecture trade-off table.
""",
}
