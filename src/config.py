"""Central configuration, branding, and 11-module PGCP-AI syllabus blueprint."""

APP_TITLE = "PGCP-AI NLP & Computer Vision Interactive Simulation Platform"
APP_SUBTITLE = "CDAC PGCP-AI (120 Hours: 40T + 60L + 20SL) — Live Hands-On Virtual Lab"
DEVELOPER_CREDIT = "Developed by Dr. Rohan Borgalli, AI Trainer and Consultant"

USERS_TABLE = "pgcp_nlp_cv_users"
PROGRESS_TABLE = "pgcp_nlp_cv_progress"
LOCAL_DB_PATH = "pgcp_nlp_cv_simlab.db"

PASS_SCORE_THRESHOLD = 3  # 3 out of 5 MCQs to mark quiz passed

MODULES_BLUEPRINT = [
    {
        "id": 1,
        "track": "NLP",
        "title": "Module 1: Language in Cognitive Science & Computational Linguistics",
        "sessions": "Sessions 1 & 2 (4T + 4L + 2SL)",
        "topics": [
            "Language in Cognitive Science & Definitions of Language",
            "Artificial (Logical/Programming) vs. Natural Language",
            "Paradigmatic & Syntagmatic Relationships; Form, Function & Meaning",
            "Levels of Linguistic Analysis (Phonetics to Pragmatics & Lexicology)",
            "AI Sub-disciplines: NLU, NLG, NLI; Semantics vs. Pragmatics"
        ],
        "streamlit_live": "Linguistic level analyzer, artificial vs. natural parser, paradigmatic/syntagmatic explorer, semantics vs. pragmatics tester, NLU/NLG/NLI simulator.",
        "colab_extension": "Corpus linguistics exploration on multi-domain corpora."
    },
    {
        "id": 2,
        "track": "NLP",
        "title": "Module 2: Shallow Parsing, Preprocessing & NLP Toolkits",
        "sessions": "Sessions 3 & 7 (4T + 8L + 3SL)",
        "topics": [
            "Need for Preprocessing; NLTK & spaCy Python Workflows",
            "Morphological Analysis & Synthesis; Tokenization & POS Tagging",
            "Chunking & Multi-Word Expressions (MWE); Named-Entity Recognition (NER)",
            "Stemming (Porter, Snowball, Lancaster) vs. Lemmatization",
            "Word Sense Disambiguation (WSD) & Universal Networking Language (UNL)",
            "Disneyland Reviews Dataset Preprocessing Lab"
        ],
        "streamlit_live": "Full text/file preprocessing pipeline, live stemmer vs. lemmatizer comparison, POS/Chunk/MWE/NER inspector, Lesk WSD, UNL semantic triple viewer, built-in Disneyland reviews sample.",
        "colab_extension": "Large-scale spaCy custom NER pipeline on full Kaggle Disneyland reviews CSV."
    },
    {
        "id": 3,
        "track": "NLP",
        "title": "Module 3: Deep Parsing, Information Extraction & Discourse",
        "sessions": "Session 4 (2T + 4L + 1SL)",
        "topics": [
            "Syntactic Parsing Techniques & Algorithms (Constituency / Dependency)",
            "Semantic Parsing & Information Extraction (SVO Triples)",
            "Automatic Summarization (Extractive TF-IDF & Graph/TextRank)",
            "Anaphora Resolution, Pragmatics & Discourse Analysis",
            "Ontology & Semantic Web (RDF Subject-Predicate-Object Triples)"
        ],
        "streamlit_live": "Live syntactic phrase-structure viewer, SVO & RDF ontology triple extractor, extractive summarizer with compression & algorithm sliders, anaphora resolution inspector.",
        "colab_extension": "Neural coreference resolution & SPARQL querying over RDF graphs."
    },
    {
        "id": 4,
        "track": "NLP",
        "title": "Module 4: Statistical NLP, Text Classification & Clustering",
        "sessions": "Session 5 (2T + 4L + 1SL)",
        "topics": [
            "Probability Theory, Discrete-Time & Markov Chain N-Gram Models",
            "Shannon Entropy, Cross-Entropy & Perplexity; Statistical Parsing",
            "Text Categorization using Support Vector Machine (SVM)",
            "Centroid-Based (Rocchio) Classification",
            "Document Clustering (K-Means + 2D PCA Projection)"
        ],
        "streamlit_live": "Interactive N-gram Markov generator with Laplace smoothing, Entropy & Perplexity calculator, live SVM vs. Centroid text classifier (tune C, kernel, TF-IDF), K-Means cluster visualizer.",
        "colab_extension": "Hyperparameter grid-search on 20-Newsgroups with cross-validation."
    },
    {
        "id": 5,
        "track": "NLP",
        "title": "Module 5: Deep Learning Sequences — RNN, LSTM, GRU & Embeddings",
        "sessions": "Sessions 6, 8 & 9 (6T + 10L + 4SL)",
        "topics": [
            "ML vs. DL for NLP & Linear Algebra Review (Dot Product, Cosine Similarity)",
            "Word Representations: One-Hot, Word2Vec (CBOW/Skip-gram), GloVe Matrix",
            "Gates in Recurrent Networks: LSTM (Forget/Input/Output) & GRU (Reset/Update)",
            "Sentiment Classification with Tunable Decision Thresholds",
            "Hugging Face Pretrained Pipeline Architecture"
        ],
        "streamlit_live": "Live corpus embedding space builder (One-Hot vs. SVD/PMI dense embeddings + 2D cosine similarity), interactive LSTM & GRU gate equation simulator, live sentiment analyzer.",
        "colab_extension": "GPU training of PyTorch/Keras LSTM & GRU + Hugging Face pretrained model loading."
    },
    {
        "id": 6,
        "track": "NLP",
        "title": "Module 6: Seq2Seq, Transformers, Self-Attention & LLMs",
        "sessions": "Sessions 8, 9 & 10 (6T + 14L + 4SL)",
        "topics": [
            "RNN-Based Sequence-to-Sequence (Seq2Seq) & Bottleneck Challenges",
            "Transformer Architecture & Scaled Dot-Product Self-Attention Math",
            "Transformer Limitations & Transformer-XL (Segment Recurrence)",
            "Large Language Models (LLMs), Hallucinations & Limitations",
            "Prompt Engineering for Summarization/QA & Softmax Token Sampling"
        ],
        "streamlit_live": "Live Q-K-V Self-Attention matrix & heatmap calculator, dynamic Next-Token Softmax visualizer (Temperature, Top-k, Top-p), Prompt Engineering & Hallucination sandbox (Groq API + offline mode).",
        "colab_extension": "Fine-tuning Transformer/LoRA models on custom instruction datasets in GPU Colab."
    },
    {
        "id": 7,
        "track": "NLP",
        "title": "Module 7: BERT, Flask NLP Deployment, Speech & Indian Language Tech",
        "sessions": "Sessions 11, 12 & 13 (6T + 8L + 2SL)",
        "topics": [
            "BERT Architecture & Pre-training Tasks (MLM & NSP)",
            "NLP Model Deployment Techniques using Flask REST APIs",
            "Speech Processing: Articulatory/Acoustic Phonetics, Phonology, DSP, ASR & TTS",
            "NLP Applications: Spell/Grammar Check, Auto-Complete, Translation, QA/Chatbots",
            "OCR, Handwriting & Indian Language Script Technology & Transliteration"
        ],
        "streamlit_live": "Interactive BERT [MASK]/NSP explorer, live Flask JSON API request/response simulator + downloadable flask_nlp_app.py, Speech DSP waveform/FFT/spectrogram lab, Indian script & spell/auto-complete lab.",
        "colab_extension": "Running live Flask server via ngrok/localtunnel & Whisper ASR/gTTS notebooks."
    },
    {
        "id": 8,
        "track": "CV",
        "title": "Module 8: Foundations of Computer Vision & OpenCV Image Processing",
        "sessions": "Sessions 14 & 15 (4T + 4L + 1SL)",
        "topics": [
            "Computer Vision & Synergy with NLP; The Three R's (Reconstruction, Recognition, Reorganization)",
            "Vision Levels: Low-Level, Mid-Level & High-Level Vision",
            "Image Processing with OpenCV: Color Spaces (RGB, HSV, Grayscale) & Histograms",
            "Spatial Filtering (Gaussian, Median, Bilateral), Thresholding & Morphology"
        ],
        "streamlit_live": "Upload JPEG/PNG or use presets in a live OpenCV workbench: tune brightness/contrast, color spaces, blur kernels, Binary/Otsu/Adaptive thresholding, erosion/dilation & RGB histograms.",
        "colab_extension": "Batch image augmentation pipelines with OpenCV & Albumentations."
    },
    {
        "id": 9,
        "track": "CV",
        "title": "Module 9: Edge Detection, Keypoints, Bag of Features & Transfer Learning",
        "sessions": "Sessions 16 & 17 (4T + 4L + 1SL)",
        "topics": [
            "Edge Detection Operators: Sobel, Prewitt, Laplacian & Canny",
            "Interest Points & Corners: Harris Corner Detector, Shi-Tomasi & ORB Keypoints",
            "Bag of Features (BoVW) & Large-Scale Instance Recognition",
            "Image Classification & Transfer Learning (Feature Extraction vs. Fine-Tuning)"
        ],
        "streamlit_live": "Live Edge & Corner Workbench (tune Canny thresholds, Sobel kernel, Harris block/k, ORB keypoints), BoVW visual-word histogram simulator & Transfer Learning layer-freezing trade-off lab.",
        "colab_extension": "Transfer learning with pretrained ResNet/MobileNet on custom image folders."
    },
    {
        "id": 10,
        "track": "CV",
        "title": "Module 10: Deep CNNs (AlexNet, ResNet) & Vision Transformers (ViT)",
        "sessions": "Session 18 (2T + 6L + 1SL)",
        "topics": [
            "AlexNet Architecture (ReLU, Dropout, Overlapping Pooling) & ImageNet Benchmark",
            "ResNet & Residual Skip Connections (Solving Vanishing Gradients)",
            "Vision Transformers (ViT): Image Patch Embeddings & Positional Encoding",
            "Self-Attention Mechanism Applied to Computer Vision"
        ],
        "streamlit_live": "Interactive 2D Convolution kernel & stride/padding feature-map visualizer, ResNet skip-connection gradient flow simulator, and live ViT Image Patch Tokenizer & Patch Self-Attention visualizer.",
        "colab_extension": "GPU training/inference with PyTorch AlexNet, ResNet50 & Hugging Face ViT."
    },
    {
        "id": 11,
        "track": "CV",
        "title": "Module 11: Object Detection (YOLO, R-CNN Family) & CV Applications",
        "sessions": "Sessions 19 & 20 (4T + 4L + 2SL)",
        "topics": [
            "Two-Stage Detectors: R-CNN, Fast R-CNN, Faster R-CNN (RPN) & Mask R-CNN",
            "Single-Stage Detector: YOLO Grid Detection, IoU & Non-Maximum Suppression (NMS)",
            "CV Applications: Face/Object Detection, Gender/Attribute Pipeline Concepts",
            "Image Matching (ORB Feature Matching), Image Mapping & Image Recreation (Inpainting)"
        ],
        "streamlit_live": "Interactive IoU & NMS Bounding-Box Filter simulator (tune confidence & IoU sliders), live OpenCV Face/Contour detector, ORB Image Matching lab, Image Inpainting demo & YOLO vs. R-CNN comparator.",
        "colab_extension": "Running Ultralytics YOLOv8 and Torchvision Faster/Mask R-CNN on custom video/images."
    },
]
