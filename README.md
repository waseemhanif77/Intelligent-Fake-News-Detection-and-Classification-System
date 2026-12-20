# Intelligent Fake News Detection and Classification System Using Machine Learning

A machine-learning semester project that classifies news articles as
**Fake** or **Real** using natural-language processing (NLP) and
classical machine-learning models.

## Project Overview

This project uses text preprocessing and TF-IDF feature extraction to
train and evaluate machine-learning classifiers on the ISOT Fake News
Dataset. It also explores model explainability, cross-dataset
evaluation, ablation testing, repeated runs, statistical testing, and
basic leakage checks.

> **Important:** This system learns patterns from labelled datasets. Its
> prediction is not independent fact-checking and should not be treated
> as proof that a news claim is true or false.

## Team and Course

-   **Course:** Machine Learning
-   **Institution:** University of Management and Technology (UMT),
    Lahore
-   **Section:** V12
-   **Project:** Intelligent Fake News Detection and Classification
    System Using Machine Learning
-   **Team members:** Waseem Haneef and Hammad Ali

## Datasets

### ISOT Fake News Dataset

The main dataset is the ISOT Fake News Dataset, using the `Fake.csv` and
`True.csv` files.

-   Source: [ISOT Fake News Dataset --- University of
    Victoria](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/)
-   The project uses the dataset for binary Fake/Real news
    classification.
-   Dataset files are not included in this repository. Download them
    from the source and place them in the data folder used by the
    notebook.

### LIAR Dataset

LIAR is used for an additional cross-dataset evaluation. It contains
short fact-checked statements, so it differs from the full-length ISOT
news articles. The project maps selected LIAR labels into Fake/Real
classes and excludes the `half-true` class for this binary experiment.

## Workflow

1.  Load the ISOT dataset.
2.  Inspect and clean the data, including handling missing values and
    duplicate records as implemented in the preprocessing notebook.
3.  Prepare the text and target labels.
4.  Split the data into training and testing sets.
5.  Convert text into numerical features using TF-IDF.
6.  Train the baseline classifiers.
7.  Evaluate predictions using accuracy, precision, recall, F1-score,
    and confusion matrices.
8.  Run the additional evaluation and extension experiments described
    below.

## Models

The project compares these six classifiers:

-   Logistic Regression
-   Decision Tree
-   Random Forest
-   Passive Aggressive Classifier
-   XGBoost
-   Gradient Boosting (with dimensionality reduction using Truncated SVD
    in its pipeline)

Each baseline model uses its own fitted text-processing pipeline.

## Deliverable 2: Extensions and Evaluation

The extension and evaluation work includes:

-   Cross-validation and repeated-run evaluation
-   Statistical significance testing (Friedman and pairwise Wilcoxon
    tests with Holm correction)
-   Ablation study of TF-IDF feature configurations
-   Error analysis using confusion matrices and
    false-positive/false-negative counts
-   LIME local explanation for an individual prediction
-   Cross-dataset evaluation on LIAR
-   Basic exact-duplicate and train/test overlap checks
-   A simple prediction interface, where included in the project
    notebook

## Selected Results

The following figures summarize the current recorded experiments.
Results from different experiments use different evaluation setups and
should not be compared as if they came from one identical test run.

### Baseline test-set error analysis

  -----------------------------------------------------------------------------
  Model            Accuracy    Precision       Recall     F1-score       Errors
  ------------ ------------ ------------ ------------ ------------ ------------
  Logistic           98.93%       98.76%       99.27%       99.01%           84
  Regression                                                       

  Decision           99.58%       99.53%       99.69%       99.61%           33
  Tree                                                             

  Random             99.30%       99.13%       99.58%       99.35%           55
  Forest                                                           

  Passive        **99.76%**   **99.72%**   **99.83%**   **99.78%**       **19**
  Aggressive                                                       

  XGBoost            99.68%       99.55%       99.86%       99.71%           25

  Gradient           97.47%       97.40%       97.95%       97.67%          198
  Boosting                                                         
  -----------------------------------------------------------------------------

In this particular held-out test-set run, **Passive Aggressive**
achieved the highest F1-score and the fewest errors.

### Additional experiments

-   The recorded 5-fold cross-validation and three-seed repeated-run
    summaries report approximately **99.71% cross-validation accuracy**
    and **99.73% repeated-run mean accuracy** for XGBoost. These are
    separate experiment summaries, not the same comparison as the
    error-analysis table above.
-   In the recorded ablation study, the unigram-only configuration
    achieved **98.96% accuracy** and **99.05% F1-score**, the best
    result among the tested ablation configurations.
-   On the LIAR cross-dataset test, the recorded Logistic Regression
    result was **53.79% accuracy**, **46.85% precision**, **23.16%
    recall**, and **31.00% F1-score** for the positive class. This lower
    result highlights the difficulty of transferring a model trained on
    full-length news articles to short claims.
-   The Friedman test reported a p-value of **0.015367** for accuracy
    and F1. No individual pairwise comparison remained significant after
    Holm correction. The repeated-run analysis used three seeds and
    should be interpreted as exploratory.

## Error Analysis

The corrected error analysis predicts the test set using each model's
own fitted pipeline. This ensures that each model receives text
transformed by its corresponding fitted TF-IDF vectorizer.

For Passive Aggressive, the confusion matrix was:

                  Predicted Fake   Predicted Real
  ------------- ---------------- ----------------
  Actual Fake              3,570               12
  Actual Real                  7            4,232

This run contained 19 incorrect predictions: 12 false positives and 7
false negatives.

## Limitations

-   High scores on ISOT do not guarantee similar performance on other
    datasets or current real-world news.
-   The LIAR experiment uses short claims rather than full news
    articles, so it represents a different data domain and task format.
-   Exact-duplicate checks do not rule out near-duplicates, source bias,
    topic leakage, or other dataset artefacts.
-   The LIME output is a local explanation for an individual prediction;
    it is not a global explanation of the model.
-   Statistical testing is limited by the small number of repeated
    seeds.
-   Model predictions should be reviewed alongside reliable sources and
    human judgement.

## Repository Contents

The repository is expected to contain the project notebooks, result
files, figures, and documentation used for the deliverables. A suggested
organization is:

``` text
.
├── README.md
├── notebooks/
│   ├── preprocessing_notebook.ipynb
│   └── deliverable_2_extension_and_evaluation.ipynb
├── results/
│   ├── baseline_model_results.csv
│   ├── error_analysis_results.csv
│   ├── ablation_study_results.csv
│   ├── cross_validation_results.csv
│   └── ...
├── figures/
└── docs/
    ├── replication_report.docx
    └── design_decision_log.docx
```

The names above are an organizational suggestion. Keep the actual
filenames used in your repository.

## Requirements

The notebooks use Python and common data-science libraries, including:

-   pandas
-   numpy
-   scikit-learn
-   matplotlib
-   seaborn
-   xgboost
-   lime
-   ipywidgets (for the notebook interface, if used)

Install the main dependencies with:

``` bash
pip install pandas numpy scikit-learn matplotlib seaborn xgboost lime ipywidgets
```

If the notebook reports a missing package, install that package in the
notebook environment and rerun the relevant cells.

## How to Run

1.  Clone or download this repository.
2.  Download the ISOT dataset from the source linked above.
3.  Put the dataset files in the location expected by the notebook, or
    update the dataset path in the first data-loading cell.
4.  Open the `.ipynb` notebooks in Google Colab or Jupyter Notebook.
5.  Run the cells in order, from top to bottom.
6.  Review the generated CSV result files, tables, and figures.

For Google Colab, upload the dataset files when prompted or mount Google
Drive if the notebook is configured to use it.

## References

1.  Jouhar, J., Pratap, A., Tijo, N., & Mony, M. (2024). *Fake News
    Detection using Python and Machine Learning*. Procedia Computer
    Science, 233, 763--771. https://doi.org/10.1016/j.procs.2024.03.265
2.  ISOT Research Lab, University of Victoria. *ISOT Fake News Dataset*.
    https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/
3.  LIAR dataset: Wang, W. Y. (2017). *"Liar, Liar Pants on Fire": A New
    Benchmark Dataset for Fake News Detection*. Proceedings of ACL 2017.
    https://aclanthology.org/P17-2067/

## Disclaimer

This repository is an academic project for educational and research
purposes. Predictions are based on patterns in the training data and are
not a substitute for professional fact-checking.
