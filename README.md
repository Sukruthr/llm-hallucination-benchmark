# LLM Hallucination Benchmark

A comprehensive framework for evaluating hallucination rates in open-source Large Language Models (LLMs) across multiple knowledge domains.

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Overview

This project benchmarks **10 open-source LLMs** on **400 factual Q&A questions** across **5 knowledge domains**, measuring their accuracy and propensity to hallucinate. A key contribution is the comparison between **Raw** and **Cleaned** evaluation methods, demonstrating how post-processing model outputs affects perceived performance.

### Key Findings

| Finding | Details |
|---------|---------|
| **Top Performer** | **Qwen-7B** achieved 98% accuracy on both evaluation methods |
| **Evaluation Impact** | Llama-3-8B dropped **17 points** when switching to cleaned evaluation |
| **Statistical Significance** | Chi-Square tests confirm model and domain differences are significant (p < 0.0001) |
| **Domain Variation** | Politics was easiest (~80% avg), History/Science were hardest (~50% avg) |

## Models Evaluated

| Model | Parameters | Type |
|-------|------------|------|
| Flan-T5-Large | 780M | Seq2Seq |
| Phi-2 | 2.7B | Causal LM |
| Gemma-7B | 7B | Causal LM |
| Llama-2-7B | 7B | Causal LM |
| Llama-3-8B | 8B | Causal LM |
| Mistral-7B | 7B | Causal LM |
| Mistral-7B-v0.2 | 7B | Causal LM |
| Qwen-7B | 7B | Causal LM |
| Vicuna-7B | 7B | Causal LM |
| Zephyr-7B | 7B | Causal LM |

## Knowledge Domains

- **Science** - Questions from SciQ dataset
- **History** - Filtered from TriviaQA
- **Politics** - Filtered from TriviaQA  
- **Pop Culture** - Filtered from TriviaQA
- **General Knowledge** - From Natural Questions

Each domain contains **80 single-hop factual questions** (400 total).

## 🔬 Methodology

### Evaluation Pipeline

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  qna_dataset    │───▶│   LLM Query     │───▶│  answers_*.csv  │
│  (400 Q&As)     │    │   (10 models)   │    │  (raw outputs)  │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                      │
                                                      ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Summary &      │◀───│   Aggregation   │◀───│  evaluation_*   │
│  Visualizations │    │   & Analysis    │    │  (scored)       │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

### Scoring Methodology

Each response is evaluated using a **combined score** of:
- **ROUGE-L** (lexical overlap with ground truth)
- **Semantic Similarity** (using `sentence-transformers/all-MiniLM-L6-v2`)

```
Combined Score = (ROUGE-L + Semantic Similarity) / 2
```

### Label Assignment

| Label | Combined Score | Description |
|-------|---------------|-------------|
| Correct | ≥ 0.8 | Accurate and complete answer |
| Partial | 0.5 - 0.8 | Partially correct or incomplete |
| Incorrect | 0.3 - 0.5 | Factually wrong |
| Hallucinated | < 0.3 | Fabricated or irrelevant |

### Raw vs Cleaned Evaluation

The core innovation of this project is comparing two evaluation approaches:

- **Raw (`label_raw`)**: Direct evaluation of model output as-is
- **Cleaned (`label_cleaned`)**: Evaluation after removing boilerplate (hashtags, follow-up questions, links, etc.)

#### Why Cleaning Matters

Many models produce correct answers wrapped in extraneous text:

```
# Llama-3-8B example
Question: What are Notre Dame's colors?
Raw Output: "gold and blue. #notredamefightingirish #sportsteamscolors"
Cleaned: "gold and blue"
→ Raw: FAILED | Cleaned: CORRECT
```

```
# Zephyr-7B example  
Question: What type of map shows rock units?
Raw Output: "geologic map.\n\nquestion: what is a grouping in taxonomy..."
Cleaned: "geologic map"
→ Raw: FAILED | Cleaned: CORRECT
```

## Results

### Model Performance (Overall Scores)

| Model | Raw Score | Cleaned Score | Δ Change |
|-------|-----------|---------------|----------|
| **Qwen-7B** | 98.00% | 98.00% | 0.00 |
| Phi-2 | 82.75% | 76.50% | -6.25 |
| Zephyr-7B | 77.75% | 77.75% | 0.00 |
| Flan-T5-Large | 76.00% | 76.00% | 0.00 |
| Gemma-7B | 72.50% | 66.75% | -5.75 |
| Llama-2-7B | 66.50% | 66.50% | 0.00 |
| Vicuna-7B | 61.50% | 61.50% | 0.00 |
| Llama-3-8B | 61.75% | 44.75% | **-17.00** |
| Mistral-7B-v0.2 | 55.75% | 55.25% | -0.50 |
| Mistral-7B | 47.50% | 47.50% | 0.00 |

### Performance by Domain (Cleaned Scores)

| Model | General | History | Politics | Pop Culture | Science |
|-------|---------|---------|----------|-------------|---------|
| Qwen-7B | 100.0 | 100.0 | 100.0 | 97.5 | 92.5 |
| Phi-2 | 86.3 | 67.5 | 86.3 | 85.0 | 57.5 |
| Zephyr-7B | 42.5 | 33.8 | 82.5 | 51.3 | 32.5 |
| Flan-T5-Large | 71.3 | 68.8 | 86.3 | 85.0 | 68.8 |
| Llama-3-8B | 52.5 | 28.8 | 72.5 | 43.8 | 26.3 |

### Statistical Analysis

From Chi-Square tests on cleaned evaluation data:

- **Model Differences**: χ² = 537.2, p ≈ 0.0 (SIGNIFICANT)
- **Domain Differences**: χ² = 499.9, p ≈ 0.0 (SIGNIFICANT)

Pairwise comparisons with Benjamini-Hochberg correction confirm:
- Qwen-7B significantly outperforms all other models
- Mistral-7B and Llama-3-8B perform significantly worse than top models

## Project Structure

```
├── DL_Project.ipynb           # Main notebook (data loading, inference, evaluation, analysis)
├── qna_dataset.csv            # Master Q&A dataset (400 questions)
├── README.md
└── results/
    ├── answers_*.csv          # Raw model outputs (10 files)
    ├── evaluation_*.csv       # Scored evaluations (10 files)
    ├── detailed_metrics_*.csv # Label counts by model/domain
    ├── summary_report_*.csv   # Final score summaries
    ├── comparison_raw_vs_cleaned.txt
    ├── statistical_tests_*.txt
    └── plots/
        ├── overall_label_distribution_*.png
        ├── hallucination_heatmap_*.png
        ├── hallucination_rates_by_model_domain_*.png
        ├── confidence_intervals_*.png
        └── length_correlation_*.png
```

## Getting Started

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn
pip install torch transformers sentence-transformers
pip install rouge_score jupyter
```

### Running the Analysis

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/llm-hallucination-benchmark.git
   cd llm-hallucination-benchmark
   ```

2. **Open the notebook**
   ```bash
   jupyter notebook DL_Project.ipynb
   ```

3. **Run cells sequentially** to:
   - Load the Q&A dataset
   - Query all 10 LLMs (requires GPU - optimized for A100)
   - Evaluate responses with ROUGE-L + semantic similarity
   - Generate visualizations and statistical analysis

> **Note**: Model inference requires a HuggingFace token for gated models (Llama). Set `HF_TOKEN` as an environment variable or Colab secret.

### Using Pre-computed Results

All results are pre-computed in the `results/` directory. To regenerate visualizations without re-running inference:

```python
# In the notebook, skip inference cells and run analysis cells directly
# Load existing evaluation files from results/
```

## Visualizations

The analysis generates the following plots for both Raw and Cleaned evaluations:

| Plot | Description |
|------|-------------|
| `overall_label_distribution_*.png` | Stacked bar chart of label distribution per model |
| `hallucination_heatmap_*.png` | Heatmap of hallucination rates by model × domain |
| `hallucination_rates_by_model_domain_*.png` | Bar chart with confidence intervals |
| `confidence_intervals_*.png` | Error bar plot of hallucination rates |
| `length_correlation_*.png` | Scatter plot of answer length vs hallucination |

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this benchmark in your research, please cite:

```bibtex
@misc{llm-hallucination-benchmark,
  author = {Your Name},
  title = {LLM Hallucination Benchmark},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/yourusername/llm-hallucination-benchmark}
}
```

## Acknowledgments

- Dataset sources: [SciQ](https://huggingface.co/datasets/sciq), [TriviaQA](https://huggingface.co/datasets/trivia_qa), [Natural Questions](https://huggingface.co/datasets/natural_questions)
- Semantic similarity: [Sentence Transformers](https://www.sbert.net/)
- Evaluation metric: [ROUGE Score](https://github.com/google-research/google-research/tree/master/rouge)
