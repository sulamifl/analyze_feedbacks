# Russian Review Sentiment Analysis

A machine learning project that classifies Russian-language customer reviews into
**negative**, **neutral/mixed**, or **positive** sentiment. It ships with a Gradio web app
that scores a single review or processes an entire CSV file, returning a summary,
a chart, and a downloadable spreadsheet with predictions.

![App screenshot](image.png)

## Why it matters

Store and cafe owners often read hundreds of reviews by hand. This project automates
the first pass: it shows what share of reviews complain and what share praise, and
helps decide which reviews deserve attention first.

## Dataset

- **Source:** [`mteb/RuReviewsClassification`](https://huggingface.co/datasets/mteb/RuReviewsClassification)
  (reviews of women's clothing and accessories).
- **Size:** 45,000 train, 15,000 validation, 2,048 test examples.
- **Labels:** 0 — negative, 1 — neutral/mixed, 2 — positive. Classes are balanced.
- **Noise:** labels were derived automatically from customer ratings, so some examples
  are mislabeled or genuinely ambiguous.

## Models and results

Two approaches were compared:

- **Baseline:** TF-IDF (50,000 word and bigram features) + logistic regression.
- **Main model:** [`cointegrated/rubert-tiny2`](https://huggingface.co/cointegrated/rubert-tiny2)
  fine-tuned for 3 epochs (batch size 32, learning rate 5e-5, max length 128 tokens);
  training took about 5 minutes on a GPU.

| | Baseline | rubert-tiny2 |
|---|---|---|
| Validation accuracy / macro F1 | 0.74 / 0.74 | 0.76 / 0.76 |
| Test accuracy / macro F1 | 0.75 / 0.75 | 0.77 / 0.77 |

Per-class F1 on the test set (rubert-tiny2): negative 0.74, neutral 0.67, positive 0.89.

The test set was evaluated once, after all model selection was done on validation,
so the numbers are not tuned to the test data. The neural model improves over the
baseline by roughly 1–2 points on both splits; on the 2,048-example test set that
difference is within random variation, so what matters is that the improvement is
consistent across classes and splits.

The fine-tuned model is published on Hugging Face:
[`edelweiss1/rubert-tiny2-ru-reviews-sentiment`](https://huggingface.co/edelweiss1/rubert-tiny2-ru-reviews-sentiment).

## Error analysis

On the validation set, the neural model makes 3,587 errors out of 15,000 examples:

- Negative and positive reviews are almost never confused (~1% of errors).
- About 95% of errors occur between adjacent classes (negative ↔ neutral,
  neutral ↔ positive).
- The neutral class is the hardest (F1 0.67) because mixed reviews are ambiguous
  even for humans.
- Weak spots: polite complaints without emotional words (e.g. about sizing) and
  negation constructions such as "not bad, but could be better".

A manual check of a small sample of errors suggests that about half of them are
questionable labels rather than model mistakes, but the sample is small and the
judgement is subjective.

## Technology stack

- **Python 3.12**
- **PyTorch** — model inference and fine-tuning
- **Hugging Face Transformers** — `rubert-tiny2` tokenizer and sequence-classification model
- **scikit-learn** — TF-IDF baseline and evaluation metrics
- **pandas** — CSV processing and summary tables
- **matplotlib** — sentiment distribution chart
- **Gradio** — interactive web interface
- **Jupyter Notebook** — data exploration, training, and error analysis

## Project structure

```
.
├── app.py                  # Gradio app: single review + CSV analysis
├── requirements.txt        # Python dependencies
├── train_model.ipynb       # Baseline, rubert-tiny2 fine-tuning, evaluation
├── 01_explore.ipynb        # Dataset exploration
├── 02_check_model.ipynb    # Model checks and error analysis
├── sample_reviews.csv      # Example input for the CSV tab
├── NOTES.md                # Detailed working notes
└── README.md
```

The `final_model/` folder is excluded from git; if it is absent, the app downloads
the fine-tuned model from Hugging Face automatically.

## Running locally

```bash
git clone https://github.com/sulamifl/analyze_feedbacks.git
cd analyze_feedbacks
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
python app.py
```

Open the local URL printed by Gradio (usually `http://127.0.0.1:7860`).
On first launch the model is downloaded from Hugging Face, which may take a few minutes.

## Using the app

The interface has two tabs:

1. **Single review** — paste a review and get probabilities for the three classes.
2. **CSV file** — upload a CSV, specify the text column (default: `text`), and receive:
   - a summary table with review counts and shares per class;
   - a bar chart of the sentiment distribution;
   - a preview of the first 20 reviews with predictions and confidence;
   - a downloadable `results.csv` with all predictions (up to 5,000 rows).

The CSV loader supports both UTF-8 (with or without BOM) and Windows-1251 encodings.

## Limitations

- The model was trained on clothing reviews; quality on reviews about cafes, salons,
  or other domains has not been validated and may be lower.
- Automatically generated labels put a ceiling on achievable quality.
- The neutral class is inherently ambiguous and is predicted less reliably.
- This is a learning project: it helps prioritize which reviews to read, but does not
  replace reading them.
