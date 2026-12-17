import streamlit as st
import tensorflow as tf
import json
import re

from pathlib import Path
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="CineSense | Movie Sentiment Analysis",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent

VOCAB_SIZE = 10000
MAX_LENGTH = 200


# ==================================================
# CUSTOM CSS
# ==================================================

st.html("""
<style>

.stApp {
    background-color: #FFFFFF;
}

[data-testid="stHeader"] {
    background-color: #FFFFFF;
}

.block-container {
    max-width: 1350px;
    padding-top: 3rem;
    padding-bottom: 2rem;
}

.brand {
    font-size: 40px;
    font-weight: 900;
    color: #881337;
    letter-spacing: -2px;
}

.brand span {
    color: #B58B40;
}

.tagline {
    color: #6B7280;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 3px;
    margin-bottom: 15px;
}

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(
        110deg, #FFF9F3, #FFFFFF, #FDF2F5
    );
    border: 1px solid #E8D5C5;
    border-radius: 20px;
    padding: 35px;
    margin: 15px 0 25px;
}

.hero h1 {
    font-size: clamp(28px, 4vw, 42px);
    font-weight: 800;
    color: #881337;
    line-height: 1.2;
    max-width: 750px;
    margin: 15px 0;
}

.hero p {
    color: #6B7280;
    font-size: 16px;
    line-height: 1.7;
    max-width: 650px;
    margin-bottom: 0;
}

.hero-label {
    color: #9A7028;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 3px;
}

.film-icon {
    position: absolute;
    right: 35px;
    top: 45px;
    font-size: 110px;
    opacity: 0.12;
    pointer-events: none;
}

.section-label {
    color: #881337;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 8px;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-top: 4px solid #D4A853;
    border-radius: 12px;
    padding: 20px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.04);
}

[data-testid="stMetricValue"] {
    color: #881337;
    font-weight: 800;
    font-size: 30px;
}

.stTextArea textarea,
.stTextInput input {
    background-color: #FFFFFF;
    border: 1px solid #D1D5DB;
    border-radius: 10px;
    font-size: 15px;
}

.stButton > button {
    border-radius: 9px;
    min-height: 45px;
    font-weight: 600;
    transition: 0.2s;
}

.stButton > button:hover {
    box-shadow: 0 4px 12px rgba(136,19,55,0.12);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 25px;
    border-bottom: 1px solid #E5E7EB;
}

.stTabs [data-baseweb="tab"] {
    height: 55px;
    font-size: 16px;
    font-weight: 600;
}

.positive-result {
    background: #F0FDF4;
    border: 1px solid #BBF7D0;
    border-left: 6px solid #16A34A;
    border-radius: 14px;
    padding: 25px;
    margin: 15px 0;
}

.negative-result {
    background: #FEF2F2;
    border: 1px solid #FECACA;
    border-left: 6px solid #DC2626;
    border-radius: 14px;
    padding: 25px;
    margin: 15px 0;
}

.positive-result h2 {
    color: #15803D;
}

.negative-result h2 {
    color: #B91C1C;
}

.example-card {
    background: #FAFAFA;
    border: 1px solid #E5E7EB;
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 8px;
}

.example-card p {
    font-size: 14px;
    color: #4B5563;
    line-height: 1.6;
    margin-bottom: 0;
}

.score-track {
    height: 12px;
    background: #F1F1F1;
    border-radius: 20px;
    overflow: hidden;
    margin-bottom: 20px;
}

.score-positive {
    height: 12px;
    background: #16A34A;
    border-radius: 20px;
}

.score-negative {
    height: 12px;
    background: #DC2626;
    border-radius: 20px;
}

.workflow-step {
    background: #FFFFFF;
    border: 1px solid #E8D5C5;
    border-radius: 10px;
    padding: 15px;
    text-align: center;
    font-weight: 600;
    color: #881337;
    max-width: 500px;
    margin: auto;
}

.workflow-arrow {
    text-align: center;
    font-size: 23px;
    color: #B58B40;
    padding: 5px;
}

.footer {
    text-align: center;
    border-top: 1px solid #E5E7EB;
    padding: 25px;
    margin-top: 40px;
    color: #6B7280;
    font-size: 13px;
}

@media (max-width: 768px) {
    .hero {
        padding: 22px;
    }

    .film-icon {
        display: none;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
}

</style>
""")


# ==================================================
# LOAD TRAINED MODEL AND WORD INDEX
# ==================================================

@st.cache_resource
def load_resources():

    model = tf.keras.models.load_model(
        BASE_DIR / "model/sentiment_model.keras",
        compile=False
    )

    with open(
        BASE_DIR / "model/word_index.json",
        "r",
        encoding="utf-8"
    ) as file:

        word_index = json.load(file)

    return model, word_index


@st.cache_data
def load_metrics():

    with open(
        BASE_DIR / "results/metrics.json",
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


model, word_index = load_resources()
metrics = load_metrics()


# ==================================================
# TEXT PREPROCESSING
# ==================================================

def preprocess_review(review):

    review = review.lower()

    review = re.sub(r"<[^>]+>", " ", review)

    words = re.findall(r"[a-z0-9']+", review)

    encoded_review = [1]

    for word in words:

        index = word_index.get(word)

        if index is not None and index + 3 < VOCAB_SIZE:

            encoded_review.append(index + 3)

        else:

            encoded_review.append(2)

    padded_review = pad_sequences(
        [encoded_review],
        maxlen=MAX_LENGTH,
        padding="pre",
        truncating="pre"
    )

    return padded_review


# ==================================================
# SENTIMENT PREDICTION
# ==================================================

def predict_sentiment(review):

    processed_review = preprocess_review(review)

    positive_score = float(
        model.predict(
            processed_review,
            verbose=0
        )[0][0]
    )

    negative_score = 1 - positive_score

    if positive_score >= 0.5:

        sentiment = "Positive"
        confidence = positive_score

    else:

        sentiment = "Negative"
        confidence = negative_score

    return (
        sentiment,
        confidence,
        positive_score,
        negative_score
    )


# ==================================================
# SESSION STATE
# ==================================================

if "review" not in st.session_state:

    st.session_state.review = ""

if "movie_name" not in st.session_state:

    st.session_state.movie_name = ""

if "result" not in st.session_state:

    st.session_state.result = None


def set_review(text):

    st.session_state.review = text
    st.session_state.movie_name = ""
    st.session_state.result = None


def clear_review():

    st.session_state.review = ""
    st.session_state.movie_name = ""
    st.session_state.result = None


def reset_result():

    st.session_state.result = None


# ==================================================
# WEBSITE HEADER
# ==================================================

st.html("""
<div class="brand">
    Cine<span>Sense.</span>
</div>

<div class="tagline">
    EVERY REVIEW TELLS A STORY
</div>
""")


# ==================================================
# NAVIGATION
# ==================================================

tab1, tab2, tab3 = st.tabs([
    "Sentiment Analyzer",
    "Model Analytics",
    "About Project"
])


# ==================================================
# PAGE 1: SENTIMENT ANALYZER
# ==================================================

with tab1:

    st.html("""
    <div class="hero">

        <div class="hero-label">
            CINEMA MEETS ARTIFICIAL INTELLIGENCE
        </div>

        <h1>
            Beyond the screen.<br>
            Understand the sentiment.
        </h1>

        <p>
            Discover what audiences really feel about movies.
            Analyze reviews using a trained deep learning
            model and explore the sentiment behind every story.
        </p>

        <div class="film-icon">🎬</div>

    </div>
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Dataset",
        "50,000 Reviews"
    )

    col2.metric(
        "Test Accuracy",
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    col3.metric(
        "Powered By",
        "LSTM"
    )

    st.write("")

    left, right = st.columns(
        [2, 1],
        gap="large"
    )

    # REVIEW INPUT

    with left:

        with st.container(border=True):

            st.html("""
            <div class="section-label">
                SENTIMENT WORKSPACE
            </div>
            """)

            st.subheader("Analyze your movie review")

            movie_name = st.text_input(
                "Movie title (optional)",
                key="movie_name",
                placeholder="Enter movie name...",
                on_change=reset_result
            )

            review = st.text_area(
                "Movie review",
                key="review",
                height=220,
                placeholder=(
                    "What did you think about the movie?"
                ),
                on_change=reset_result
            )

            st.caption(
                f"{len(review.split())} words | "
                f"{len(review)} characters"
            )

            col1, col2 = st.columns([3, 1])

            with col1:

                analyze = st.button(
                    "Analyze Sentiment",
                    type="primary",
                    width="stretch"
                )

            with col2:

                st.button(
                    "Clear",
                    on_click=clear_review,
                    width="stretch"
                )

            if analyze:

                if not review.strip():

                    st.warning(
                        "Please enter a movie review."
                    )

                elif not re.search(
                    r"[a-zA-Z]",
                    review
                ):

                    st.warning(
                        "Please enter a meaningful "
                        "English movie review."
                    )

                else:

                    with st.spinner(
                        "Analyzing review..."
                    ):

                        st.session_state.result = (
                            predict_sentiment(review)
                        )

        # DISPLAY PREDICTION

        if st.session_state.result is not None:

            (
                sentiment,
                confidence,
                positive,
                negative

            ) = st.session_state.result

            st.subheader(
                "Sentiment analysis result"
            )

            if movie_name.strip():

                st.text(f"Movie: {movie_name}")

            result_class = (
                "positive-result"
                if sentiment == "Positive"
                else "negative-result"
            )

            result_icon = (
                "✓"
                if sentiment == "Positive"
                else "✕"
            )

            st.html(f"""
            <div class="{result_class}">

                <p>DETECTED SENTIMENT</p>

                <h2>
                    {result_icon} {sentiment} Review
                </h2>

                <p>
                    Model confidence:
                    {confidence * 100:.2f}%
                </p>

            </div>
            """)

            st.markdown(
                "**Sentiment breakdown**"
            )

            st.html(f"""
            <p>
                Positive — {positive * 100:.2f}%
            </p>

            <div class="score-track">

                <div class="score-positive"
                    style="width:{positive * 100}%">
                </div>

            </div>

            <p>
                Negative — {negative * 100:.2f}%
            </p>

            <div class="score-track">

                <div class="score-negative"
                    style="width:{negative * 100}%">
                </div>

            </div>
            """)

            st.caption(
                "These scores represent the model's "
                "prediction confidence, not a guarantee "
                "of correctness."
            )

    # SAMPLE REVIEWS

    with right:

        st.html("""
        <div class="section-label">
            EXPLORE THE ANALYZER
        </div>
        """)

        st.subheader("Try a sample review")

        positive_example = (
            "An absolutely wonderful movie. "
            "The performances were brilliant, "
            "the story was beautiful and "
            "I loved every moment."
        )

        negative_example = (
            "This movie was extremely disappointing. "
            "The acting was terrible, the story was "
            "boring and the ending made no sense."
        )

        mixed_example = (
            "The performances were excellent, "
            "but the story was predictable and "
            "the ending was disappointing."
        )

        # Positive sample

        st.html(f"""
        <div class="example-card">

            <b style="color:#15803D;">
                ★ Positive Review
            </b>

            <p>{positive_example}</p>

        </div>
        """)

        st.button(
            "Use this review",
            key="positive_example",
            on_click=set_review,
            args=(positive_example,),
            width="stretch"
        )

        st.write("")

        # Negative sample

        st.html(f"""
        <div class="example-card">

            <b style="color:#B91C1C;">
                ★ Negative Review
            </b>

            <p>{negative_example}</p>

        </div>
        """)

        st.button(
            "Use this review",
            key="negative_example",
            on_click=set_review,
            args=(negative_example,),
            width="stretch"
        )

        st.write("")

        # Mixed sample

        st.html(f"""
        <div class="example-card">

            <b style="color:#9A7028;">
                ★ Mixed Review
            </b>

            <p>{mixed_example}</p>

        </div>
        """)

        st.button(
            "Use this review",
            key="mixed_example",
            on_click=set_review,
            args=(mixed_example,),
            width="stretch"
        )


# ==================================================
# PAGE 2: MODEL ANALYTICS
# ==================================================

with tab2:

    st.html("""
    <div class="hero">

        <div class="hero-label">
            DEEP LEARNING PERFORMANCE
        </div>

        <h1>Model Analytics</h1>

        <p>
            Explore the performance of our LSTM model
            evaluated on 25,000 unseen IMDb movie reviews.
        </p>

    </div>
    """)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    col2.metric(
        "Precision",
        f"{metrics['precision'] * 100:.2f}%"
    )

    col3.metric(
        "Recall",
        f"{metrics['recall'] * 100:.2f}%"
    )

    col4.metric(
        "F1-Score",
        f"{metrics['f1_score'] * 100:.2f}%"
    )

    st.caption(
        "Precision, recall and F1-score use positive "
        "sentiment as the target class."
    )

    st.divider()

    st.subheader("Training performance")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown(
                "**Accuracy progression**"
            )

            st.image(
                str(
                    BASE_DIR /
                    "results/accuracy_graph.png"
                ),
                width="stretch"
            )

    with col2:

        with st.container(border=True):

            st.markdown(
                "**Loss progression**"
            )

            st.image(
                str(
                    BASE_DIR /
                    "results/loss_graph.png"
                ),
                width="stretch"
            )

    st.divider()

    st.subheader(
        "Classification breakdown"
    )

    cm = metrics["confusion_matrix"]

    tn, fp = cm[0]
    fn, tp = cm[1]

    col1, col2 = st.columns([2, 1])

    with col1:

        with st.container(border=True):

            st.image(
                str(
                    BASE_DIR /
                    "results/confusion_matrix.png"
                ),
                width="stretch"
            )

    with col2:

        st.metric(
            "Correct Predictions",
            f"{tn + tp:,}"
        )

        st.metric(
            "Incorrect Predictions",
            f"{fp + fn:,}"
        )

        st.metric(
            "Total Test Reviews",
            f"{metrics['total_test_reviews']:,}"
        )

    st.divider()

    st.subheader("Confusion matrix summary")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "True Positive",
        f"{tp:,}"
    )

    col2.metric(
        "True Negative",
        f"{tn:,}"
    )

    col3.metric(
        "False Positive",
        f"{fp:,}"
    )

    col4.metric(
        "False Negative",
        f"{fn:,}"
    )

    st.info(
        "The model performs well on both sentiment "
        "classes. The training and validation results "
        "indicate some overfitting, which is a limitation "
        "of the current model."
    )


# ==================================================
# PAGE 3: ABOUT PROJECT
# ==================================================

with tab3:

    st.html("""
    <div class="hero">

        <div class="hero-label">
            BEHIND THE TECHNOLOGY
        </div>

        <h1>About CineSense</h1>

        <p>
            A deep learning mini project for automatic
            movie review sentiment classification.
        </p>

    </div>
    """)

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.subheader(
                "Project objective"
            )

            st.write(
                "To classify English movie reviews "
                "into positive and negative sentiments "
                "using a trained LSTM neural network."
            )

    with col2:

        with st.container(border=True):

            st.subheader(
                "IMDb dataset"
            )

            st.write(
                "50,000 labeled movie reviews containing "
                "an equal distribution of positive "
                "and negative sentiments."
            )

    st.subheader(
        "Dataset distribution"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Training",
        "20,000"
    )

    col2.metric(
        "Validation",
        "5,000"
    )

    col3.metric(
        "Testing",
        "25,000"
    )

    st.divider()

    st.subheader(
        "How the model works"
    )

    st.html("""
    <div style="
        background:#FFF9F3;
        border:1px solid #E8D5C5;
        border-radius:15px;
        padding:25px;
    ">

        <div class="workflow-step">
            Movie Review Input
        </div>

        <div class="workflow-arrow">↓</div>

        <div class="workflow-step">
            Tokenization and Preprocessing
        </div>

        <div class="workflow-arrow">↓</div>

        <div class="workflow-step">
            Sequence Padding — 200 Tokens
        </div>

        <div class="workflow-arrow">↓</div>

        <div class="workflow-step">
            Embedding Layer — 64 Dimensions
        </div>

        <div class="workflow-arrow">↓</div>

        <div class="workflow-step">
            LSTM Layer — 64 Units
        </div>

        <div class="workflow-arrow">↓</div>

        <div class="workflow-step">
            Dropout — 20%
        </div>

        <div class="workflow-arrow">↓</div>

        <div class="workflow-step">
            Dense Layer with Sigmoid
        </div>

        <div class="workflow-arrow">↓</div>

        <div class="workflow-step">
            Positive or Negative Sentiment
        </div>

    </div>
    """)

    st.write("")

    st.subheader(
        "Model configuration"
    )

    st.table({
        "Parameter": [
            "Vocabulary Size",
            "Sequence Length",
            "Embedding Dimensions",
            "LSTM Units",
            "Dropout",
            "Epochs",
            "Batch Size",
            "Optimizer",
            "Loss Function",
            "Trainable Parameters"
        ],

        "Value": [
            "10,000",
            "200",
            "64",
            "64",
            "20%",
            "5",
            "64",
            "Adam",
            "Binary Cross-Entropy",
            "673,089"
        ]
    })

    st.subheader(
        "Technologies used"
    )

    st.write(
        "Python | TensorFlow | Keras | LSTM | "
        "NumPy | Scikit-learn | Matplotlib | Streamlit"
    )

    st.subheader("Limitations")

    st.write(
        "The model is trained on English movie reviews. "
        "Sarcasm, mixed sentiments, unfamiliar vocabulary "
        "and differences in tokenization may affect "
        "prediction accuracy."
    )

    st.divider()

    st.subheader(
        "Developer information"
    )

    st.write("**Name:** Shreya B")

    st.write("**USN:** 4PS24CI042")

    st.write(
        "**Project:** Movie Review Classification Using LSTM"
    )

    st.write(
        "**Subject:** Deep Learning Lab"
    )


# ==================================================
# FOOTER
# ==================================================

st.html("""
<div class="footer">

    <b style="
        color:#881337;
        font-size:20px;
    ">
        CineSense.
    </b>

    <br>

    Every Review Tells a Story

    <br><br>

    Movie Review Classification Using LSTM © 2026

</div>
""")