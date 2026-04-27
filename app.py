"""
app.py — Fake News Detection System (Gradio UI)
================================================
Loads the pre-trained scikit-learn pipeline from `news_detection_pipeline.pkl`
and serves a Gradio interface for real-time fake-news detection.

Run:
    python app.py
"""

import pickle
import pathlib
import pandas as pd
import gradio as gr

# ---------------------------------------------------------------------------
# IMPORTANT: Import custom classes BEFORE loading the pickle file so that
# Python can resolve them during deserialization.
# ---------------------------------------------------------------------------
from utils import TextCombiner, custom_preprocessor  # noqa: F401  (needed by pickle)

# ---------------------------------------------------------------------------
# Model — loaded once at startup for performance
# ---------------------------------------------------------------------------
MODEL_PATH = pathlib.Path(__file__).parent / "news_detection_pipeline.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found at {MODEL_PATH}.\n"
        "Please run the notebook to train and save 'news_detection_pipeline.pkl'."
    )

with open(MODEL_PATH, "rb") as _f:
    model = pickle.load(_f)

print(f"DONE: Model loaded from: {MODEL_PATH}")


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _get_fake_class_index(classes) -> int:
    """Return the index of the 'fake' (positive) class in the model's class list."""
    for idx, cls in enumerate(classes):
        if str(cls).strip().lower() in ("fake", "1"):
            return idx
    # Fallback: numeric classes [0, 1] → fake is index 1
    class_list = list(classes)
    if 1 in class_list:
        return class_list.index(1)
    return 1 if len(class_list) > 1 else 0


def _confidence_bar(pct: float) -> str:
    """Return a simple ASCII progress-bar string for the confidence value."""
    filled = round(pct / 5)          # 20 blocks = 100 %
    bar = "█" * filled + "░" * (20 - filled)
    return f"[{bar}] {pct:.1f}%"


# ---------------------------------------------------------------------------
# Core prediction function
# ---------------------------------------------------------------------------

def detect_news(title: str, text: str):
    """
    Accepts a news title and body text, runs the pipeline, and returns:
      - verdict  : 'Real News ✅' or 'Fake News 🚨'
      - confidence: formatted probability string
    """
    title = title.strip()
    text  = text.strip()

    # --- Input validation ---
    if not title and not text:
        return "⚠️  Please provide a title or article text.", "—"
    if len((title + " " + text).split()) < 5:
        return "⚠️  Input too short — add more context for a reliable result.", "—"

    # --- Build input DataFrame (matches training format) ---
    input_df = pd.DataFrame({"title": [title], "text": [text]})

    # --- Predict ---
    raw_pred = model.predict(input_df)[0]
    is_fake  = str(raw_pred).strip().lower() in ("fake", "1") or raw_pred == 1

    verdict = "🚨  Fake News" if is_fake else "✅  Real News"

    # --- Confidence ---
    confidence_str = "N/A"
    if hasattr(model, "predict_proba"):
        probs     = model.predict_proba(input_df)[0]
        clf       = model.named_steps.get("clf") if hasattr(model, "named_steps") else None
        classes   = clf.classes_ if clf is not None else getattr(model, "classes_", [0, 1])
        fake_idx  = _get_fake_class_index(classes)
        fake_pct  = float(probs[fake_idx]) * 100
        real_pct  = 100.0 - fake_pct

        if is_fake:
            confidence_str = f"Fake probability:  {_confidence_bar(fake_pct)}"
        else:
            confidence_str = f"Real probability:  {_confidence_bar(real_pct)}"

    return verdict, confidence_str


# ---------------------------------------------------------------------------
# Example inputs
# ---------------------------------------------------------------------------
EXAMPLES = [
    [
        "Government announces new education policy",
        "The government has officially announced a new education policy aimed at "
        "improving literacy rates and modernizing the curriculum across the country.",
    ],
    [
        "Shocking secret the government doesn't want you to know",
        "This unbelievable trick will change everything overnight. Experts are stunned "
        "and refuse to comment on this hidden truth that mainstream media is hiding.",
    ],
    [
        "Scientists confirm major climate breakthrough",
        "Researchers published peer-reviewed findings showing a scalable carbon capture "
        "method with independently verified results in the journal Nature.",
    ],
    [
        "New mpox strain identified in England",
        "Health officials say the vaccine is 75-80% effective at protecting against mpox. "
        "Dr Katy Sinka, head of STIs at UKHSA, said genomic testing had allowed it to be detected.",
    ],
]


# ---------------------------------------------------------------------------
# Gradio Interface
# ---------------------------------------------------------------------------
with gr.Blocks(
    title="Fake News Detection System",
    theme=gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="slate",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
    ),
    css="""
    /* ── Layout ── */
    .gradio-container { max-width: 860px !important; margin: auto; }

    /* ── Header ── */
    #header { text-align: center; padding: 28px 0 8px; }
    #header h1 { font-size: 2rem; font-weight: 800; letter-spacing: -0.5px;
                 background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
                 -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    #header p  { color: #94a3b8; font-size: 0.95rem; margin-top: 6px; }

    /* ── Cards ── */
    .card { background: #1e293b; border-radius: 16px; padding: 20px 24px;
            border: 1px solid #334155; margin-bottom: 12px; }

    /* ── Verdict box ── */
    #verdict textarea { font-size: 1.4rem !important; font-weight: 700 !important;
                        text-align: center; }

    /* ── Confidence box ── */
    #confidence textarea { font-family: 'Courier New', monospace !important;
                           font-size: 0.88rem !important; }

    /* ── Predict button ── */
    #predict-btn { background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
                   border: none !important; border-radius: 10px !important;
                   font-weight: 700 !important; font-size: 1rem !important;
                   padding: 12px 0 !important; color: #fff !important;
                   transition: opacity .2s; }
    #predict-btn:hover { opacity: .85; }

    /* ── Clear button ── */
    #clear-btn { border-radius: 10px !important; font-weight: 600 !important; }

    /* ── Examples ── */
    .examples-table td { font-size: 0.82rem !important; }
    """,
) as demo:

    # ── Header ──────────────────────────────────────────────────────────────
    gr.HTML("""
    <div id="header">
      <h1>🔍 Fake News Detection System</h1>
      <p>Powered by a Logistic Regression + TF-IDF pipeline trained on 44 000+ news articles.</p>
    </div>
    """)

    # ── Inputs ──────────────────────────────────────────────────────────────
    with gr.Row():
        with gr.Column(scale=1):
            title_input = gr.Textbox(
                label="📰 News Title / Headline",
                placeholder="e.g. Government announces new climate policy …",
                lines=2,
                elem_id="title-input",
            )
            text_input = gr.Textbox(
                label="📄 Article Body",
                placeholder="Paste the full article or a significant excerpt here …",
                lines=9,
                elem_id="text-input",
            )

            with gr.Row():
                clear_btn   = gr.ClearButton(
                    components=[title_input, text_input],
                    value="🗑  Clear",
                    elem_id="clear-btn",
                )
                predict_btn = gr.Button(
                    "🔍  Analyse Article",
                    variant="primary",
                    elem_id="predict-btn",
                )

    # ── Outputs ─────────────────────────────────────────────────────────────
    with gr.Row():
        verdict_out    = gr.Textbox(
            label="Verdict",
            interactive=False,
            elem_id="verdict",
        )
        confidence_out = gr.Textbox(
            label="Confidence",
            interactive=False,
            elem_id="confidence",
        )

    # ── Examples ────────────────────────────────────────────────────────────
    gr.Examples(
        examples=EXAMPLES,
        inputs=[title_input, text_input],
        label="💡 Try an example",
        examples_per_page=4,
    )

    # ── Info accordion ───────────────────────────────────────────────────────
    with gr.Accordion("ℹ️  About this model", open=False):
        gr.Markdown("""
        **Pipeline:** `TextCombiner` → `TfidfVectorizer` (unigrams + bigrams) → `LogisticRegression`

        **Training data:** ~44 000 news articles (Real + Fake) from the [ISOT Fake News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)

        **Preprocessing:** lowercasing · punctuation removal · spaCy stop-word filtering · lemmatization

        **Label mapping:** `0 = Real`, `1 = Fake`

        > *This tool is for educational purposes. Always verify news through trusted sources.*
        """)

    # ── Wire-up ─────────────────────────────────────────────────────────────
    predict_btn.click(
        fn=detect_news,
        inputs=[title_input, text_input],
        outputs=[verdict_out, confidence_out],
    )
    # Allow pressing Enter in the title box to trigger prediction
    title_input.submit(
        fn=detect_news,
        inputs=[title_input, text_input],
        outputs=[verdict_out, confidence_out],
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",   # Changed to local loopback
        server_port=7860,
        show_error=True,
    )
