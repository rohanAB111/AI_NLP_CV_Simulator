"""Syllabus-aligned 55-question MCQ Bank (5 MCQs x 11 Modules) for CDAC PGCP-AI NLP & CV.
Options are dynamically shuffled at runtime by src.utils.get_shuffled_mcqs().
"""

from typing import Any, Dict, List

QUIZ_BANK: Dict[int, List[Dict[str, Any]]] = {
    1: [
        {
            "qid": "m1_q1",
            "question": "Which level of linguistic analysis focuses on how context and speaker intention shape meaning beyond literal dictionary definitions?",
            "options": ["Pragmatics", "Morphology", "Phonology", "Lexicology"],
            "answer": "Pragmatics",
            "explanation": "Semantics studies literal meaning, whereas Pragmatics examines meaning in real-world social and discourse context."
        },
        {
            "qid": "m1_q2",
            "question": "In linguistic analysis, the vertical substitution relationship (e.g., replacing 'cat' with 'dog' in 'The cat sat') is known as:",
            "options": ["Paradigmatic relationship", "Syntagmatic relationship", "Phonetic assimilation", "Anaphoric binding"],
            "answer": "Paradigmatic relationship",
            "explanation": "Paradigmatic relations involve words that can substitute for one another in the same grammatical slot; syntagmatic relations govern linear sequence."
        },
        {
            "qid": "m1_q3",
            "question": "What is a defining difference between artificial (programming/logical) languages and natural languages?",
            "options": [
                "Natural languages exhibit lexical and structural ambiguity, whereas artificial languages are formally unambiguous",
                "Artificial languages rely on acoustic phonetics while natural languages do not",
                "Natural languages lack grammatical rules entirely",
                "Artificial languages cannot be parsed by deterministic finite automata"
            ],
            "answer": "Natural languages exhibit lexical and structural ambiguity, whereas artificial languages are formally unambiguous",
            "explanation": "Programming and logical languages are engineered with strict, unambiguous syntax and semantics; natural languages evolve organically and contain polysemy and structural ambiguity."
        },
        {
            "qid": "m1_q4",
            "question": "Which AI sub-discipline specifically converts structured data or internal semantic representations into fluent human-readable text?",
            "options": [
                "Natural Language Generation (NLG)",
                "Natural Language Understanding (NLU)",
                "Acoustic Phonetics",
                "Optical Character Recognition (OCR)"
            ],
            "answer": "Natural Language Generation (NLG)",
            "explanation": "NLU maps raw text to structured meaning, NLG produces human text from structured representations, and NLI combines both for dialogue."
        },
        {
            "qid": "m1_q5",
            "question": "The study of the internal structure of words—including prefixes, suffixes, roots, and stems—is called:",
            "options": ["Morphology", "Syntax", "Discourse analysis", "Phonetics"],
            "answer": "Morphology",
            "explanation": "Morphology analyzes morphemes (the smallest meaningful units in a language) and how words are formed."
        },
    ],
    2: [
        {
            "qid": "m2_q1",
            "question": "How does Lemmatization primarily differ from Stemming?",
            "options": [
                "Lemmatization uses vocabulary and morphological context to return a valid dictionary base form, whereas stemming heuristically chops affixes",
                "Stemming always produces longer tokens than lemmatization",
                "Lemmatization removes punctuation while stemming tags parts of speech",
                "Stemming requires a pretrained Transformer while lemmatization uses regex only"
            ],
            "answer": "Lemmatization uses vocabulary and morphological context to return a valid dictionary base form, whereas stemming heuristically chops affixes",
            "explanation": "For example, stemming 'studies' may produce 'studi', whereas lemmatization returns the valid lemma 'study'."
        },
        {
            "qid": "m2_q2",
            "question": "Which shallow parsing task groups contiguous POS-tagged tokens into non-overlapping grammatical phrases such as Noun Phrases (NP)?",
            "options": ["Chunking", "Word Sense Disambiguation", "Morphological Synthesis", "Anaphora Resolution"],
            "answer": "Chunking",
            "explanation": "Chunking (shallow parsing) segments sentences into syntactic constituents like NP or VP without constructing a full deep parse tree."
        },
        {
            "qid": "m2_q3",
            "question": "Determining whether the word 'bank' refers to a financial institution or a river edge in a sentence is an example of:",
            "options": [
                "Word Sense Disambiguation (WSD)",
                "Named-Entity Recognition (NER)",
                "Stemming",
                "Tokenization"
            ],
            "answer": "Word Sense Disambiguation (WSD)",
            "explanation": "WSD resolves lexical ambiguity by selecting the correct sense of a polysemous word from its surrounding context."
        },
        {
            "qid": "m2_q4",
            "question": "What is the primary purpose of Universal Networking Language (UNL) in NLP?",
            "options": [
                "Providing a language-independent semantic hypergraph representation for cross-lingual knowledge and translation",
                "Training convolutional neural networks on handwritten scripts",
                "Compressing audio waveforms into Mel spectrograms",
                "Replacing HTTP headers inside Flask web servers"
            ],
            "answer": "Providing a language-independent semantic hypergraph representation for cross-lingual knowledge and translation",
            "explanation": "UNL encodes natural language meaning into universal words and semantic relations (such as agent, object, place) independent of any single source language."
        },
        {
            "qid": "m2_q5",
            "question": "When preprocessing the Disneyland Reviews dataset, identifying 'Space Mountain' and 'Sleeping Beauty Castle' as multi-token locations illustrates:",
            "options": [
                "Multi-Word Expressions (MWE) and Named-Entity Recognition (NER)",
                "Phonological assimilation",
                "Porter stemming",
                "Stopword injection"
            ],
            "answer": "Multi-Word Expressions (MWE) and Named-Entity Recognition (NER)",
            "explanation": "Multi-token proper names act as Multi-Word Expressions and are categorized as Named Entities (LOC/FAC/ORG) by NER."
        },
    ],
    3: [
        {
            "qid": "m3_q1",
            "question": "Resolving what the pronoun 'It' refers to in 'ISRO launched Chandrayaan-3. It landed near the lunar south pole.' is known as:",
            "options": ["Anaphora Resolution", "Stemming", "Lemmatization", "Tokenization"],
            "answer": "Anaphora Resolution",
            "explanation": "Anaphora resolution links referring expressions (like pronouns) back to their antecedent entities across sentences."
        },
        {
            "qid": "m3_q2",
            "question": "In the Semantic Web and Ontologies, structured factual assertions are represented as RDF triples consisting of:",
            "options": [
                "Subject, Predicate, Object",
                "Query, Key, Value",
                "Precision, Recall, F1",
                "Input, Forget, Output"
            ],
            "answer": "Subject, Predicate, Object",
            "explanation": "RDF (Resource Description Framework) encodes knowledge graphs as (Subject, Predicate, Object) triples."
        },
        {
            "qid": "m3_q3",
            "question": "How does extractive automatic summarization differ from abstractive summarization?",
            "options": [
                "Extractive selects and ranks salient existing sentences from the source text, whereas abstractive generates novel paraphrased sentences",
                "Extractive translates the document into another language before shortening it",
                "Abstractive only removes stopwords without changing sentence wording",
                "Extractive requires a GPU Vision Transformer while abstractive uses TF-IDF"
            ],
            "answer": "Extractive selects and ranks salient existing sentences from the source text, whereas abstractive generates novel paraphrased sentences",
            "explanation": "Extractive methods (like TF-IDF scoring or TextRank) score and keep original sentences; abstractive models synthesize new phrasing."
        },
        {
            "qid": "m3_q4",
            "question": "What distinguishes deep syntactic parsing from shallow parsing (chunking)?",
            "options": [
                "Deep parsing builds a complete hierarchical constituency or dependency tree capturing nested clause attachments",
                "Deep parsing ignores word order completely",
                "Shallow parsing always uses RDF triples while deep parsing removes nouns",
                "Deep parsing only counts word frequencies"
            ],
            "answer": "Deep parsing builds a complete hierarchical constituency or dependency tree capturing nested clause attachments",
            "explanation": "Deep parsing resolves full grammatical structure (including nested clauses and head-dependent arcs), unlike flat chunking."
        },
        {
            "qid": "m3_q5",
            "question": "Which NLP task transforms unstructured news articles into structured relational tuples such as (Organization, Acquired, Company)?",
            "options": ["Information Extraction (IE)", "Phonetic Transcription", "Image Inpainting", "Acoustic Modeling"],
            "answer": "Information Extraction (IE)",
            "explanation": "Information Extraction identifies entities, relations, and events to populate structured databases or knowledge graphs."
        },
    ],
    4: [
        {
            "qid": "m4_q1",
            "question": "In a bigram Markov language model, the probability of word w_t depends only on:",
            "options": [
                "The immediately preceding word w_(t-1)",
                "All words from the beginning of the corpus",
                "The length of the document in bytes",
                "The K-Means cluster centroid"
            ],
            "answer": "The immediately preceding word w_(t-1)",
            "explanation": "Under the first-order Markov assumption (bigram model), P(w_t | w_1...w_(t-1)) is approximated by P(w_t | w_(t-1))."
        },
        {
            "qid": "m4_q2",
            "question": "Why is Laplace (add-alpha) smoothing applied in statistical N-gram language models?",
            "options": [
                "To prevent zero probabilities for unseen N-grams in test text and avoid infinite perplexity",
                "To delete rare classes from an SVM classifier",
                "To convert RGB images to grayscale",
                "To increase model training time intentionally"
            ],
            "answer": "To prevent zero probabilities for unseen N-grams in test text and avoid infinite perplexity",
            "explanation": "Without smoothing, a single unseen N-gram assigns probability 0 to the whole sentence, making cross-entropy and perplexity infinite."
        },
        {
            "qid": "m4_q3",
            "question": "What geometric objective does a linear Support Vector Machine (SVM) optimize for text classification?",
            "options": [
                "Maximizing the margin between the separating hyperplane and the closest training support vectors",
                "Computing the mean RGB pixel intensity per class",
                "Minimizing the number of tokens per sentence",
                "Maximizing Shannon entropy across all predictions"
            ],
            "answer": "Maximizing the margin between the separating hyperplane and the closest training support vectors",
            "explanation": "SVMs find the maximum-margin hyperplane in high-dimensional TF-IDF feature space, controlled by regularization parameter C."
        },
        {
            "qid": "m4_q4",
            "question": "How does a Centroid-based (Rocchio) text classifier assign a label to a new document vector?",
            "options": [
                "By selecting the class whose mean prototype vector (centroid) has the highest similarity or shortest distance to the document",
                "By running a recurrent LSTM gate on every character",
                "By picking the class with the fewest training documents",
                "By randomly sampling a class according to bigram probabilities"
            ],
            "answer": "By selecting the class whose mean prototype vector (centroid) has the highest similarity or shortest distance to the document",
            "explanation": "Centroid classifiers summarize each class by the average TF-IDF vector of its documents and classify queries by nearest centroid."
        },
        {
            "qid": "m4_q5",
            "question": "Lower perplexity on a held-out test set indicates that a statistical language model:",
            "options": [
                "Predicts the test sequence with higher average probability and lower uncertainty",
                "Assigns probability zero to every test word",
                "Has a higher number of spelling errors",
                "Cannot be used for text generation"
            ],
            "answer": "Predicts the test sequence with higher average probability and lower uncertainty",
            "explanation": "Perplexity is 2^(cross-entropy); lower perplexity means the model is less 'surprised' by the unseen text."
        },
    ],
    5: [
        {
            "qid": "m5_q1",
            "question": "What major drawback of One-Hot word encoding is solved by dense embeddings such as Word2Vec and GloVe?",
            "options": [
                "One-hot vectors are high-dimensional, sparse, and orthogonal, failing to capture semantic similarity between related words",
                "One-hot vectors require billions of GPU parameters to compute",
                "One-hot vectors only work on images, not text",
                "One-hot vectors always produce negative cosine similarities"
            ],
            "answer": "One-hot vectors are high-dimensional, sparse, and orthogonal, failing to capture semantic similarity between related words",
            "explanation": "Every distinct pair of one-hot vectors has dot product 0, whereas dense Word2Vec/GloVe vectors place semantically similar words close together."
        },
        {
            "qid": "m5_q2",
            "question": "In an LSTM cell, which gate controls how much information from the previous cell state C_(t-1) is retained or discarded?",
            "options": ["Forget gate", "Output gate", "Softmax gate", "Pooling gate"],
            "answer": "Forget gate",
            "explanation": "The forget gate f_t = sigmoid(W_f [h_(t-1), x_t] + b_f) multiplies C_(t-1) element-wise to decide what to forget vs. keep."
        },
        {
            "qid": "m5_q3",
            "question": "How does the GRU (Gated Recurrent Unit) architecture simplify the standard LSTM?",
            "options": [
                "GRU merges the cell state and hidden state and uses only two gates (Update and Reset) instead of three",
                "GRU removes all nonlinear activation functions",
                "GRU replaces recurrence with 2D image convolutions",
                "GRU processes tokens only in reverse order"
            ],
            "answer": "GRU merges the cell state and hidden state and uses only two gates (Update and Reset) instead of three",
            "explanation": "GRUs have fewer parameters than LSTMs while still mitigating vanishing gradients via update and reset gates."
        },
        {
            "qid": "m5_q4",
            "question": "In Word2Vec, how do CBOW and Skip-gram differ in their training objective?",
            "options": [
                "CBOW predicts the target center word from surrounding context words, whereas Skip-gram predicts surrounding context words from a center word",
                "CBOW uses images while Skip-gram uses audio waveforms",
                "Skip-gram ignores word co-occurrence statistics entirely",
                "CBOW is a clustering algorithm while Skip-gram is an edge detector"
            ],
            "answer": "CBOW predicts the target center word from surrounding context words, whereas Skip-gram predicts surrounding context words from a center word",
            "explanation": "CBOW aggregates context embeddings to predict the center token; Skip-gram uses the center token to predict context tokens (often better for rare words)."
        },
        {
            "qid": "m5_q5",
            "question": "Which linear algebra metric is standard for measuring semantic closeness between two word embedding vectors u and v regardless of magnitude?",
            "options": ["Cosine similarity", "Matrix determinant", "Trace of a diagonal matrix", "Hamming weight"],
            "answer": "Cosine similarity",
            "explanation": "Cosine similarity (u · v) / (||u|| ||v||) measures the cosine of the angle between vectors, capturing directional alignment in embedding space."
        },
    ],
    6: [
        {
            "qid": "m6_q1",
            "question": "Why is the dot product QK^T divided by sqrt(d_k) in Scaled Dot-Product Self-Attention?",
            "options": [
                "To prevent large dot-product magnitudes from pushing Softmax into regions with vanishingly small gradients",
                "To reduce the vocabulary size of the tokenizer",
                "To convert continuous embeddings into binary integers",
                "To force every attention weight to equal 0.5"
            ],
            "answer": "To prevent large dot-product magnitudes from pushing Softmax into regions with vanishingly small gradients",
            "explanation": "As dimension d_k grows, dot products grow in variance; dividing by sqrt(d_k) keeps Softmax gradients well-behaved."
        },
        {
            "qid": "m6_q2",
            "question": "What key limitation of basic RNN Seq2Seq models motivated attention mechanisms and the Transformer architecture?",
            "options": [
                "Compressing an entire variable-length source sequence into a single fixed-size context vector creates an information bottleneck",
                "RNNs cannot process English characters",
                "Seq2Seq models always require 2D image inputs",
                "RNNs run completely in parallel across time steps"
            ],
            "answer": "Compressing an entire variable-length source sequence into a single fixed-size context vector creates an information bottleneck",
            "explanation": "Attention lets the decoder directly attend to all encoder states, and Transformers remove sequential recurrence altogether."
        },
        {
            "qid": "m6_q3",
            "question": "How does Transformer-XL overcome the fixed context-length fragmentation problem of vanilla Transformers?",
            "options": [
                "By introducing segment-level recurrence (caching previous segment hidden states) and relative positional encodings",
                "By replacing self-attention with Porter stemming",
                "By dropping all positional information from tokens",
                "By restricting input length to 10 tokens"
            ],
            "answer": "By introducing segment-level recurrence (caching previous segment hidden states) and relative positional encodings",
            "explanation": "Transformer-XL reuses hidden states from previous segments with relative positional encodings to model much longer dependencies."
        },
        {
            "qid": "m6_q4",
            "question": "In LLM decoding, what happens when you decrease the Softmax Temperature T toward 0.1?",
            "options": [
                "The probability distribution sharpens, making the highest-logit token much more likely and output more deterministic",
                "All tokens receive uniform equal probability",
                "The model automatically prevents all grammatical rules",
                "The number of Transformer layers doubles"
            ],
            "answer": "The probability distribution sharpens, making the highest-logit token much more likely and output more deterministic",
            "explanation": "Dividing logits by a small T amplifies differences before Softmax, concentrating probability mass on the top candidate."
        },
        {
            "qid": "m6_q5",
            "question": "What is an LLM hallucination?",
            "options": [
                "Generating fluent, confident-sounding text that is factually incorrect or unsupported by source evidence",
                "A syntax error in Python indentation",
                "Compressing embeddings using PCA",
                "Filtering low-confidence bounding boxes with NMS"
            ],
            "answer": "Generating fluent, confident-sounding text that is factually incorrect or unsupported by source evidence",
            "explanation": "Because LLMs predict plausible next tokens rather than verifying ground truth, they can fabricate facts unless grounded (e.g., via RAG or strict prompting)."
        },
    ],
    7: [
        {
            "qid": "m7_q1",
            "question": "Which two self-supervised pre-training tasks are used to train the original BERT model?",
            "options": [
                "Masked Language Modeling (MLM) and Next Sentence Prediction (NSP)",
                "Image Patch Classification and Bounding Box Regression",
                "K-Means Clustering and Porter Stemming",
                "Speech Synthesis and Canny Edge Detection"
            ],
            "answer": "Masked Language Modeling (MLM) and Next Sentence Prediction (NSP)",
            "explanation": "MLM trains deep bidirectional context by predicting [MASK] tokens, while NSP teaches inter-sentence relationships."
        },
        {
            "qid": "m7_q2",
            "question": "When deploying a trained NLP classifier via Flask, what is the standard pattern for serving predictions to external apps?",
            "options": [
                "Load the serialized model once at startup and expose a POST route (e.g., /predict) accepting and returning JSON",
                "Retrain the model from scratch on every incoming GET request",
                "Store model weights inside browser cookies",
                "Send raw Python tracebacks as the API contract"
            ],
            "answer": "Load the serialized model once at startup and expose a POST route (e.g., /predict) accepting and returning JSON",
            "explanation": "Loading the model once in memory and exposing a stateless JSON POST endpoint ensures low latency and clean integration."
        },
        {
            "qid": "m7_q3",
            "question": "In Digital Signal Processing (DSP) for Speech Processing, what does a Spectrogram visualize?",
            "options": [
                "How the frequency energy distribution of a speech signal evolves over time",
                "The constituency parse tree of a paragraph",
                "The confusion matrix of a decision tree",
                "The pixel coordinates of Harris corners"
            ],
            "answer": "How the frequency energy distribution of a speech signal evolves over time",
            "explanation": "Computed via Short-Time Fourier Transform (STFT), a spectrogram plots time vs. frequency with color representing signal power/energy."
        },
        {
            "qid": "m7_q4",
            "question": "What is the key difference between Transliteration and Translation in Indian Language NLP?",
            "options": [
                "Transliteration converts text phonetically from one script to another (e.g., 'namaste' -> 'नमस्ते'), whereas translation converts meaning across languages",
                "Transliteration summarizes long documents while translation counts words",
                "Translation only works on speech signals while transliteration requires OCR",
                "There is no difference between transliteration and translation"
            ],
            "answer": "Transliteration converts text phonetically from one script to another (e.g., 'namaste' -> 'नमस्ते'), whereas translation converts meaning across languages",
            "explanation": "Transliteration preserves pronunciation across writing systems (e.g., Latin to Devanagari), while translation maps semantic meaning between languages."
        },
        {
            "qid": "m7_q5",
            "question": "Which branch of phonetics specifically studies the physical sound waves (frequency, formants, amplitude) of spoken language?",
            "options": ["Acoustic Phonetics", "Articulatory Phonetics", "Syntax", "Lexicology"],
            "answer": "Acoustic Phonetics",
            "explanation": "Articulatory phonetics studies vocal tract production, whereas Acoustic phonetics analyzes physical sound wave properties."
        },
    ],
    8: [
        {
            "qid": "m8_q1",
            "question": "What are the 'Three R's of Computer Vision'?",
            "options": [
                "Reconstruction, Recognition, and Reorganization",
                "Regression, Regularization, and Randomization",
                "Rotation, Resizing, and Rendering",
                "Retrieval, Ranking, and Reranking"
            ],
            "answer": "Reconstruction, Recognition, and Reorganization",
            "explanation": "The Three R's describe core CV goals: Reconstruction (3D geometry), Recognition (semantic labels), and Reorganization (grouping/segmentation)."
        },
        {
            "qid": "m8_q2",
            "question": "Which vision level encompasses pixel-level operations such as noise smoothing, contrast adjustment, and color-space conversion?",
            "options": ["Low-level vision", "High-level vision", "Discourse vision", "Pragmatic vision"],
            "answer": "Low-level vision",
            "explanation": "Low-level vision transforms images to images (filtering, enhancement); mid-level extracts features/segments; high-level performs semantic interpretation."
        },
        {
            "qid": "m8_q3",
            "question": "Which OpenCV color space separates chromatic color information (Hue & Saturation) from brightness (Value), making color-based segmentation more robust to lighting changes?",
            "options": ["HSV", "Grayscale", "CMYK-only", "Binary"],
            "answer": "HSV",
            "explanation": "HSV decouples Hue (color type) from Value (brightness), simplifying color filtering under uneven illumination."
        },
        {
            "qid": "m8_q4",
            "question": "Which non-linear spatial filter is especially effective at removing 'salt-and-pepper' impulse noise while preserving sharp edges?",
            "options": ["Median filter", "Uniform box brightening", "Histogram stretching", "One-hot encoding"],
            "answer": "Median filter",
            "explanation": "Replacing each pixel with the neighborhood median eliminates extreme outlier pixels without smearing edges like a mean filter."
        },
        {
            "qid": "m8_q5",
            "question": "What does Otsu's thresholding automatically compute for a grayscale image?",
            "options": [
                "An optimal global threshold that minimizes intra-class intensity variance (maximizes inter-class variance) between foreground and background",
                "The exact number of human faces in the photo",
                "The optimal learning rate for AlexNet",
                "The bounding box IoU score"
            ],
            "answer": "An optimal global threshold that minimizes intra-class intensity variance (maximizes inter-class variance) between foreground and background",
            "explanation": "Otsu's method analyzes the grayscale histogram to find the threshold separating bimodal foreground and background peaks."
        },
    ],
    9: [
        {
            "qid": "m9_q1",
            "question": "Which two classic techniques are combined in the final stages of Canny Edge Detection to yield thin, connected edges?",
            "options": [
                "Non-Maximum Suppression and Hysteresis Double-Thresholding",
                "K-Means Clustering and Laplace Smoothing",
                "Skip Connections and Dropout",
                "Tokenization and Lemmatization"
            ],
            "answer": "Non-Maximum Suppression and Hysteresis Double-Thresholding",
            "explanation": "Canny smooths with Gaussian blur, computes gradients, thins edges via NMS, and links weak edges connected to strong edges via double-threshold hysteresis."
        },
        {
            "qid": "m9_q2",
            "question": "How does the Harris Corner Detector distinguish a corner from a flat region or a straight edge?",
            "options": [
                "A corner produces a large intensity change when shifting a small window in ANY direction (both structure tensor eigenvalues are large)",
                "A corner always has RGB value (255, 0, 0)",
                "A corner has zero intensity gradient in both X and Y directions",
                "A corner only occurs on the image border"
            ],
            "answer": "A corner produces a large intensity change when shifting a small window in ANY direction (both structure tensor eigenvalues are large)",
            "explanation": "Flat regions have two small eigenvalues; edges have one large and one small; corners have two large eigenvalues."
        },
        {
            "qid": "m9_q3",
            "question": "In the Bag of Features (Bag of Visual Words / BoVW) pipeline for image recognition, what represents an image for classification?",
            "options": [
                "A frequency histogram counting how often clustered local keypoint descriptors (visual words) appear in the image",
                "A single pixel taken from the image center",
                "The raw JPEG file size in kilobytes",
                "An English caption generated by NLTK"
            ],
            "answer": "A frequency histogram counting how often clustered local keypoint descriptors (visual words) appear in the image",
            "explanation": "BoVW extracts local descriptors (e.g., SIFT/ORB), clusters them via K-Means into a visual vocabulary, and encodes each image as a histogram of visual words."
        },
        {
            "qid": "m9_q4",
            "question": "Why is Transfer Learning (freezing early pretrained CNN layers and training a new classifier head) especially effective on small image datasets?",
            "options": [
                "Early layers already capture universal visual features like edges and textures, preventing overfitting and cutting training time",
                "Freezing layers increases the number of trainable parameters",
                "Pretrained weights eliminate the need for any validation set",
                "Transfer learning only works on grayscale 8x8 images"
            ],
            "answer": "Early layers already capture universal visual features like edges and textures, preventing overfitting and cutting training time",
            "explanation": "General low- and mid-level features transfer smoothly across vision domains while the classifier head adapts to the target classes."
        },
        {
            "qid": "m9_q5",
            "question": "Which first-order derivative operator computes approximate horizontal (Gx) and vertical (Gy) image intensity gradients?",
            "options": ["Sobel operator", "Otsu operator", "Morphological dilation", "Word2Vec CBOW"],
            "answer": "Sobel operator",
            "explanation": "Sobel applies 3x3 (or larger) directional convolution kernels to estimate horizontal and vertical gradients."
        },
    ],
    10: [
        {
            "qid": "m10_q1",
            "question": "What architectural innovation in ResNet enables training very deep CNNs (50 to 152+ layers) without degradation or vanishing gradients?",
            "options": [
                "Residual skip (identity) connections that learn F(x) + x so gradients flow directly backward",
                "Replacing all convolutions with 1x1 mean pooling",
                "Removing activation functions completely",
                "Training without backpropagation"
            ],
            "answer": "Residual skip (identity) connections that learn F(x) + x so gradients flow directly backward",
            "explanation": "Skip connections create an unobstructed gradient highway during backpropagation, solving vanishing gradients in very deep networks."
        },
        {
            "qid": "m10_q2",
            "question": "How does a Vision Transformer (ViT) convert a 2D input image into a sequence suitable for a Transformer encoder?",
            "options": [
                "It splits the image into fixed-size non-overlapping patches, flattens and linearly projects each patch into an embedding, and adds positional embeddings",
                "It runs Canny edge detection and feeds only corner coordinates to an LSTM",
                "It converts every individual RGB channel into an ASCII string",
                "It applies K-Means clustering to collapse the image into one scalar"
            ],
            "answer": "It splits the image into fixed-size non-overlapping patches, flattens and linearly projects each patch into an embedding, and adds positional embeddings",
            "explanation": "For an image of size HxW and patch size P, ViT produces N = (H*W)/(P^2) patch tokens plus positional encodings."
        },
        {
            "qid": "m10_q3",
            "question": "If a 224x224 image is fed into a Vision Transformer with patch size P = 16, how many image patch tokens (excluding [CLS]) are produced?",
            "options": ["196", "14", "64", "1024"],
            "answer": "196",
            "explanation": "(224 / 16) x (224 / 16) = 14 x 14 = 196 non-overlapping patch tokens."
        },
        {
            "qid": "m10_q4",
            "question": "Which breakthrough combination popularized by AlexNet (2012) dramatically accelerated ImageNet CNN training and reduced overfitting?",
            "options": [
                "ReLU non-linearity, Dropout regularization, Data Augmentation, and GPU training",
                "Sigmoid activations with zero padding disabled and CPU-only training",
                "Only 1-layer perceptrons with Porter stemming",
                "Unsupervised K-Means without labeled ImageNet classes"
            ],
            "answer": "ReLU non-linearity, Dropout regularization, Data Augmentation, and GPU training",
            "explanation": "AlexNet demonstrated that ReLU trained much faster than tanh/sigmoid, while Dropout and augmentation curbed overfitting on ImageNet."
        },
        {
            "qid": "m10_q5",
            "question": "For a 2D convolution with input width W=32, kernel K=3, padding P=1, and stride S=2, what is the output width?",
            "options": ["16", "32", "15", "30"],
            "answer": "16",
            "explanation": "Output width = floor((W - K + 2P) / S) + 1 = floor((32 - 3 + 2) / 2) + 1 = floor(31 / 2) + 1 = 15 + 1 = 16."
        },
    ],
    11: [
        {
            "qid": "m11_q1",
            "question": "How does YOLO (You Only Look Once) achieve real-time object detection speeds compared to R-CNN?",
            "options": [
                "YOLO frames detection as a single-stage regression problem predicting bounding boxes and class probabilities simultaneously across an SxS grid in one forward pass",
                "YOLO runs Selective Search to generate 2,000 separate image crops per frame",
                "YOLO only classifies whole images without outputting bounding boxes",
                "YOLO trains a separate SVM per pixel"
            ],
            "answer": "YOLO frames detection as a single-stage regression problem predicting bounding boxes and class probabilities simultaneously across an SxS grid in one forward pass",
            "explanation": "Single-stage prediction eliminates the slow external region proposal pipeline of early R-CNN architectures."
        },
        {
            "qid": "m11_q2",
            "question": "What key component did Faster R-CNN introduce to replace the slow CPU-based Selective Search used in R-CNN and Fast R-CNN?",
            "options": [
                "Region Proposal Network (RPN) sharing convolutional feature maps end-to-end",
                "Canny edge thresholding",
                "Word2Vec Skip-gram embeddings",
                "Naive Bayes text smoothing"
            ],
            "answer": "Region Proposal Network (RPN) sharing convolutional feature maps end-to-end",
            "explanation": "The RPN proposes candidate object regions directly on the shared CNN feature map, making two-stage detection end-to-end trainable and much faster."
        },
        {
            "qid": "m11_q3",
            "question": "What additional output branch does Mask R-CNN add on top of Faster R-CNN?",
            "options": [
                "A pixel-level binary segmentation mask branch (with RoIAlign) for Instance Segmentation",
                "An automatic speech recognition decoder",
                "A Flask JSON serializer",
                "A Markov N-gram generator"
            ],
            "answer": "A pixel-level binary segmentation mask branch (with RoIAlign) for Instance Segmentation",
            "explanation": "Mask R-CNN predicts class labels, bounding boxes, and precise per-instance pixel masks using RoIAlign to avoid quantization misalignment."
        },
        {
            "qid": "m11_q4",
            "question": "What is the role of Non-Maximum Suppression (NMS) in object detectors like YOLO and Faster R-CNN?",
            "options": [
                "Eliminating redundant overlapping bounding boxes for the same object by keeping the highest-confidence box and suppressing neighbors above an IoU threshold",
                "Generating synthetic training images",
                "Converting RGB pixels to HSV",
                "Computing the gradient of the loss function"
            ],
            "answer": "Eliminating redundant overlapping bounding boxes for the same object by keeping the highest-confidence box and suppressing neighbors above an IoU threshold",
            "explanation": "Detectors often emit multiple overlapping boxes around one object; NMS cleans them using confidence ranking and IoU overlap thresholds."
        },
        {
            "qid": "m11_q5",
            "question": "In OpenCV Image Matching, why is Lowe's Ratio Test applied after k-NN descriptor matching (e.g., ORB/SIFT)?",
            "options": [
                "To filter out ambiguous matches where the best and second-best descriptor distances are too close, keeping only distinctive keypoint correspondences",
                "To blur the image before saving it as PNG",
                "To increase the number of false-positive matches",
                "To compute Shannon entropy of a sentence"
            ],
            "answer": "To filter out ambiguous matches where the best and second-best descriptor distances are too close, keeping only distinctive keypoint correspondences",
            "explanation": "Keeping matches where d1 < ratio * d2 (e.g., ratio=0.75) discards repetitive-texture ambiguities and improves geometric matching."
        },
    ],
}
