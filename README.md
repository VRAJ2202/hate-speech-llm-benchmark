# Hate Speech & Toxicity Classification

Benchmarking large language models against a fine-tuned transformer baseline on a multi-class hate speech detection task.

---

## Overview

This project evaluates three approaches to classifying tweets into **hate speech / offensive language / neither**:

1. **GPT-4** (zero-shot prompting via OpenAI API)
2. **Gemini** (zero-shot prompting via Google Generative AI API)
3. **BERTweet** (fine-tuned transformer trained on the dataset)

The goal is to quantify the tradeoff between general-purpose LLMs (no training required, but prompt-sensitive) and a smaller domain-specific model (requires training data, but trained directly on social media language).

---

## Dataset

- **Source:** Davidson et al. (2017) hate speech and offensive language dataset
- **Size:** ~27,000 tweets
- **Labels (3-class):**
  - `0` — hate speech
  - `1` — offensive language
  - `2` — neither
- **Annotation:** crowdsourced with majority voting; class imbalance heavily skewed toward offensive language

File: `hate_speech_data.csv`

---

## Approaches

### 1. GPT-4 (`chatgpt.ipynb`)
Zero-shot classification via OpenAI Chat Completions API. Prompts engineered to elicit a single-label response from the three target classes. Outputs parsed and compared against human-annotated ground truth.

### 2. Gemini (`gemini.ipynb`)
Same task, same prompts, evaluated on Google's Gemini API. Used as a head-to-head LLM comparison to surface model-specific failure modes (e.g., over-flagging vs. under-flagging on coded or reclaimed slurs).

### 3. BERTweet (fine-tuned)
A RoBERTa-based encoder pre-trained on 850M English tweets, fine-tuned on this dataset using Hugging Face `Trainer`. Three training checkpoints saved under `bertweet_hate_speech_results/`. Training and eval metrics in `train_results.json` and `eval_results.json`.

---

## Repository Structure

```
.
├── chatgpt.ipynb                       # GPT-4 zero-shot classification
├── gemini.ipynb                        # Gemini zero-shot classification
├── hate_speech_data.csv                # Dataset (~27K tweets, 3-class labels)
├── requirements.txt                    # Python dependencies
└── bertweet_hate_speech_results/       # Fine-tuned BERTweet artifacts
    ├── checkpoint-1/                   # Epoch 1 checkpoint
    ├── checkpoint-2/                   # Epoch 2 checkpoint
    ├── checkpoint-3/                   # Final checkpoint (used for eval)
    ├── all_results.json
    ├── eval_results.json
    ├── train_results.json
    └── training_args.bin
```

---

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/VRAJ2202/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

### 2. Configure API keys

Create a `.env` file (or export directly):

```bash
export OPENAI_API_KEY="sk-..."
export GOOGLE_API_KEY="..."
```

Get keys:
- OpenAI: https://platform.openai.com/api-keys
- Gemini: https://aistudio.google.com/app/apikey

### 3. Run notebooks

```bash
jupyter notebook chatgpt.ipynb
jupyter notebook gemini.ipynb
```

### 4. (Optional) Use the fine-tuned BERTweet

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

ckpt = "bertweet_hate_speech_results/checkpoint-3"
tokenizer = AutoTokenizer.from_pretrained(ckpt)
model = AutoModelForSequenceClassification.from_pretrained(ckpt)
```

---

## Evaluation Methodology

- **Ground truth:** human-annotated crowd labels from the original dataset
- **Metrics:** accuracy, macro/weighted F1, per-class precision and recall, confusion matrix
- **Failure analysis:** inter-model agreement, disagreement clustering on ambiguous and colloquial tweets
- **Quality control:** spot-checking LLM outputs for label drift, prompt sensitivity, and refusal behavior on borderline content

---

## Key Findings

- LLMs (GPT-4, Gemini) handle coded and contextual language well but exhibit **systematic over-flagging** on reclaimed in-group language.
- BERTweet, trained directly on the dataset's annotation distribution, achieves competitive F1 with a fraction of the inference cost.
- The three models disagree most on borderline cases between *offensive* and *neither*, suggesting the boundary itself is annotator-dependent.

*(Replace with your actual numbers from `eval_results.json` before publishing.)*

---

## Citation

If using the dataset, please cite the original paper:

```
Davidson, T., Warmsley, D., Macy, M., & Weber, I. (2017).
Automated Hate Speech Detection and the Problem of Offensive Language.
Proceedings of ICWSM.
```

---

## License

MIT
