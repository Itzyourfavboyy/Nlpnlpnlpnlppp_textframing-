# Paragraph-Level Multi-Label News Framing Classification

**SemEval-2027 Task 9 — Subtask 1: Framing in News**

## Project overview
This project builds a paragraph-level, multi-label text-classification pipeline for identifying framing categories in news articles. A paragraph can receive more than one framing label; paragraphs without a framing label are represented as an empty label set during model training and mapped to `None` for local evaluation, following the convention implemented in this notebook.

The notebook is a trial-data research pipeline. Its scores are preliminary and are **not official leaderboard results**.

## What the notebook does
1. Loads the task archive and discovers raw article and annotation files.
2. Reconstructs paragraph text from article text and annotation character offsets.
3. Checks data integrity, including empty text, invalid offsets, duplicate rows, overlapping spans, and label variants.
4. Explores paragraph lengths and framing-label distributions.
5. Prepares multi-label targets.
6. Trains a majority-label baseline and four TF-IDF/Logistic Regression variants.
7. Evaluates models using article-grouped cross-validation and repeated article-level holdouts.
8. Reports overall and per-label metrics and exports error-analysis tables.
9. Fits the selected traditional model on all available trial data and saves the model and configuration.
10. Includes optional DistilBERT fine-tuning code, which is disabled by default.
11. Includes helpers for generating and validating an official-format prediction file.

## Dataset
The executed notebook run used the **English trial data**:
- Paragraph records loaded: **339**
- Unique articles: **5**
- Observed framing labels: **14**
- Unlabelled paragraphs: **24 (7.08%)**
- Single-label paragraphs: **30.09%**
- Multi-label paragraphs: **62.83%**

The dataset is small. In addition, the notebook detected **226 duplicate full rows** and **226 overlapping paragraph spans**. These records were flagged for inspection and were not automatically removed. The results should therefore be interpreted cautiously. Resolve the duplicate/overlap and annotation issues before making strong claims or treating these scores as final.

Only use task data that you are authorized to share. Do not commit restricted or private dataset files to this repository. If redistribution is not permitted, document where authorized users can obtain the data.

## Methods
The traditional models use one-vs-rest Logistic Regression with TF-IDF features.

| Configuration | Features | Class weighting |
|---|---|---|
| Majority baseline | Per-label majority prediction | Not applicable |
| A — Word unigram | Word unigrams | None |
| B — Word unigram + bigram | Word unigrams and bigrams | None |
| C — Word + character | Word unigrams/bigrams and character 3–5-grams | None |
| D — Balanced word + character | Same features as C | `balanced` |

The Logistic Regression models use `C=1.0`, `max_iter=2000`, the `liblinear` solver, and a fixed random seed as specified in the notebook. The vectorizers use sublinear term frequency and configured feature limits.

## Evaluation
- **Primary metric:** Micro-F1
- **Additional metrics:** Macro-F1, micro-precision, micro-recall, and Hamming loss
- **Main validation:** five-fold `GroupKFold`, grouping paragraphs by article filename to prevent paragraphs from one article appearing in both training and validation folds.
- **Additional validation:** repeated article-level `GroupShuffleSplit` holdouts using the notebook's configured random seeds.

Because there are only five unique articles, the grouped validation estimates are highly uncertain and sensitive to which article is held out.

## Main results
The table below reports the notebook's overall out-of-fold results across the five article-grouped folds.

| Model | Micro-F1 | Macro-F1 | Micro-Precision | Micro-Recall | Hamming Loss |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 0.0475 | 0.0088 | 0.0708 | 0.0357 | 0.1894 |
| A — Word unigram | 0.0593 | 0.0164 | 0.0885 | 0.0446 | 0.1870 |
| B — Word unigram + bigram | 0.0534 | 0.0120 | 0.0796 | 0.0402 | 0.1882 |
| C — Word + character | 0.0653 | 0.0178 | 0.0973 | 0.0491 | 0.1858 |
| D — Balanced word + character | **0.0804** | **0.0276** | **0.1178** | **0.0610** | **0.1845** |

Variant D achieved the highest overall out-of-fold Micro-F1 and Macro-F1 among the tested configurations. Its mean fold Micro-F1 was 0.0711 (standard deviation 0.0303), and mean fold Macro-F1 was 0.0217 (standard deviation 0.0118).

In the separate repeated group-holdout experiment, Variant D achieved mean Micro-F1 0.0856 (standard deviation 0.0176) and mean Macro-F1 0.0284 (standard deviation 0.0084). This is a separate validation protocol and should not be confused with the main out-of-fold score.

## Important limitations and next steps
- Only five unique articles are present in this trial-data run.
- Duplicate rows and overlapping paragraph spans require investigation. The notebook reports them but does not automatically deduplicate or resolve them.
- The label spelling variant `Legality_Constitutionality_and_jurisprudence` was reported as not matching the notebook's known spelling variants; normalize and verify labels before final experiments.
- Class imbalance is substantial; some labels have very few examples.
- The optional DistilBERT implementation is **not reported as an executed experiment** in this run (`RUN_TRANSFORMER` is disabled by default).
- No official test-set/leaderboard score is included.
- The final traditional model is fitted on the available trial data for inference; this training fit is not an independent test evaluation.

Recommended next steps: inspect and resolve duplicate/overlapping annotations, normalize labels, rerun all experiments on the cleaned data, assess thresholds and per-label performance, run the optional Transformer experiment if computationally feasible, and validate predictions on the official test input.

## Repository structure
A suggested GitHub layout is:

```text
SemEval-2027-News-Framing/
├── README.md
├── requirements.txt
├── optional-requirements.txt
├── results/
│   ├── model_comparison_results.csv
│   ├── repeated_group_holdout_summary.csv
│   └── per_label_metrics.csv
├── notebooks/
│   └── SemEval2027_Task9_Subtask1_Complete_Trial_Notebook.ipynb
└── paper/
    └── research_paper.pdf
```

The CSV files included with this documentation package contain the result values captured in the uploaded notebook's saved outputs. Re-run the notebook to regenerate the full result tables and qualitative error analysis.

## Installation
Use Python 3.10 or newer (the saved run used Python 3.13.18). Create and activate a virtual environment, then install the core dependencies:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

For the optional Transformer experiment only:

```bash
pip install -r optional-requirements.txt
```

## Running the notebook
1. Obtain the authorized SemEval-2027 Task 9 data archive.
2. Open the notebook in Google Colab or a local Jupyter environment.
3. In Colab, upload the task ZIP when prompted. In local Jupyter, configure the notebook's data-root and article/annotation directory settings to match your extracted archive.
4. Select the English language filter, as in the reported run.
5. Run the notebook cells in order.
6. Review the data-integrity warnings before interpreting model results.
7. The notebook writes result CSV files, model artifacts, configuration metadata, and prediction helpers as described in its final sections.

To run DistilBERT, install the optional dependencies and explicitly enable `RUN_TRANSFORMER = True` in the notebook. This requires a compatible runtime and downloading the pretrained checkpoint.

## Generated outputs
Depending on which cells are run, the notebook can generate:
- `model_comparison_results.csv`
- `fold_level_results.csv`
- `repeated_group_holdout_results.csv`
- `per_label_metrics.csv`
- `qualitative_error_analysis.csv`
- `final_traditional_model.joblib`
- `framing_label_binarizer.joblib`
- `model_config.json`
- An official-format prediction TSV when the required test input and article files are supplied.

## References
- SemEval-2027 Task 9 official task page: https://propaganda.math.unipd.it/semeval2027task9/
- scikit-learn documentation: https://scikit-learn.org/stable/
- Hugging Face Transformers documentation (optional experiment): https://huggingface.co/docs/transformers/

## Team members and contributions
Replace the placeholders below with the real names and actual contributions of every team member. Contributions should accurately describe each person's work on model/code implementation, optimization experiments, analysis, and writing.

| Team member | Model/code implementation | Optimization experiments | Analysis and writing |
|---|---|---|---|
| [Member 1] | [Specific work] | [Specific experiments] | [Specific analysis/sections] |
| [Member 2] | [Specific work] | [Specific experiments] | [Specific analysis/sections] |
| [Member 3] | [Specific work] | [Specific experiments] | [Specific analysis/sections] |

## Reproducibility and responsibility
The notebook's saved outputs are a record of the uploaded run. Re-run the notebook in the intended submission environment and verify the outputs before submission. The project team is responsible for checking data permissions, code correctness, results, citations, and contribution statements.
