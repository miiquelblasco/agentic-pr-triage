# Agentic PR Triage

[Español](README.md) · [Project report in English](docs/memoria.en.md)

Agentic PR Triage ranks pull requests opened by coding agents by their risk of closing without a merge. The ranking helps reviewers decide where to spend their time first.

## The review problem

Coding agents such as GitHub Copilot, Claude Code, OpenAI Codex, Devin, Cursor, and Google Jules can open pull requests faster than a team can review them. A maintainer facing a full queue needs to decide which changes to read first. An early review gives the author time to address problems while the change is still fresh.

## Data and target

- **Source.** AIDev v5, using the curated subset of repositories with more than 100 stars. Six tables cover pull requests, repositories, reviews, comments, events, and commit-level file changes. [AIDev dataset card](https://huggingface.co/datasets/hao-li/AIDev)
- **Filtering.** We retained resolved PRs with commit details, a known merge or close actor, and a human review or comment. A PR merged by its own author also needed at least one recorded review.
- **Final sample.** 140,150 PRs, of which 29% closed without a merge.
- **Target.** `1` for a PR closed without a merge and `0` for a merged PR.
- **Time split.** 112,120 earlier PRs for training and 28,030 for testing, with the cutoff on March 8, 2026. Within training, five-fold `GroupKFold` kept each repository together.
- **Inputs.** 13 features covering the agent, task type, repository language, license, stars, file count, lines added and deleted, description length, and proportions of test, new, renamed, and deleted files. Historical size counts can include changes added after opening.

## Models and results

We compared five classifiers on the same folds with the same preprocessing steps. ROC-AUC measures how well each model ranks PRs by their risk score without choosing a decision threshold.

| Model | Cross-validation ROC-AUC |
|---|---:|
| Random Forest | 0.657 |
| **LightGBM (selected)** | **0.656** |
| HistGradientBoosting | 0.654 |
| Logistic regression | 0.614 |
| Decision tree | 0.605 |
| Majority-class baseline (`DummyClassifier`) | 0.500 |

LightGBM performed close to Random Forest, varied less across folds, trained faster, and produced a smaller model file. After retraining on the full training set, it achieved **0.661 ± 0.023 ROC-AUC** in grouped cross-validation and **0.700** in the March test period. We use 0.66 as the more cautious estimate because the test period was short.

| Share of the queue reviewed first | Share of closures without a merge found |
|---|---:|
| 10% with the highest scores | 23% |
| 20% with the highest scores | 38% |
| **30% with the highest scores** | **50%** |

A random ordering would place about 30% of the closures in the first 30% of the queue.

## What we found

- **Feature importance.** Repository stars had the largest effect on ROC-AUC in the permutation analysis. Lines added, the agent label, and lines deleted were among the next most informative features.
- **Agent and task type.** In training, the closure rate was 43% for Codex and 25% for Copilot. Maintenance tasks were close to 20%, and new features and fixes were close to 30%.
- **Limits of the input data.** Several model families reached similar ROC-AUC scores, and further tuning barely changed the result. The inputs do not include the reviewer's assessment of the change.

## Run the app

Use Python 3.13 and run these commands from the repository root. The shipped model and feature files are enough to start the app. The dependency list pins scikit-learn 1.8.0, the version recorded in the saved model files.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

Paste a public GitHub PR URL and select the agent and task type. Streamlit fetches the PR and repository data through the public GitHub API and builds the 13 input features. The saved pipeline applies its fitted preprocessing and returns a score. The interface shows its **risk percentile** among the 28,030 test PRs. A percentile of 90 means that roughly 90% of those PRs received a lower score.

### Evaluate or retrain

```bash
python src/evaluation.py    # Evaluate the shipped model
python src/training.py      # Retrain and overwrite models/final_model.pkl
```

To rebuild the feature files, run notebooks 01 to 06 in order. The raw AIDev download used in this project was approximately 2.6 GB. Notebooks 07 and 08 cover model selection and evaluation.

## Repository layout

| Path | Contents |
|---|---|
| [`data/train/train_features.parquet`](data/train/train_features.parquet) and [`data/test/test_features.parquet`](data/test/test_features.parquet) | Derived feature tables for training and evaluation |
| [`notebooks/`](notebooks/) | Data collection, processing, exploratory analysis, feature engineering, training, and evaluation |
| [`src/training.py`](src/training.py) and [`src/evaluation.py`](src/evaluation.py) | Train and evaluate the final model |
| [`src/data_processing.py`](src/data_processing.py) and [`app/app.py`](app/app.py) | Build features for new PRs and run the Streamlit app |
| [`models/`](models/) | The five candidate models and the final LightGBM pipeline |
| [`docs/memoria.en.md`](docs/memoria.en.md) | Full project report in English |

### Notebooks and assignment sections

| Assignment section | Project notebooks |
|---|---|
| `01_Fuentes` | `01_Datos` downloads the data, `02_Procesamiento` aggregates it by PR, and `03_Unificacion` joins the tables |
| `02_LimpiezaEDA` | `04_LimpiezaEDA` filters the data, defines the target, and creates the split. `05_EDA` and `06_Features` cover exploration and feature engineering |
| `03_Entrenamiento_Evaluacion` | `07_Entrenamiento` compares models and selects LightGBM. `08_Evaluacion` evaluates the final model on test data |

### Saved models

| File in `models/` | Classifier |
|---|---|
| `trained_model_1.pkl` | Logistic regression |
| `trained_model_2.pkl` | Decision tree |
| `trained_model_3.pkl` | Random Forest |
| `trained_model_4.pkl` | HistGradientBoosting |
| `trained_model_5.pkl` | LightGBM |
| `final_model.pkl` | LightGBM pipeline retrained on the full training set |

## Limitations

- The test covers a short period in March 2026. Some recent PRs were still open when the data was collected.
- Historical change-size features can include commits made after a PR opened. AIDev infers the agent label from public traces of how the PR was created.
- The model's scores are uncalibrated. The app shows a rank relative to the test set.
- The demo reads up to 100 files per PR and sets the renamed and deleted file proportions to zero. Future work includes detecting the agent automatically and monitoring drift as agent behavior changes.

## Data attribution

The two included Parquet files are derived from the curated AIDev v5 subset. We joined the source tables, filtered PRs, and calculated the features used for training and evaluation. The dataset card lists CC BY 4.0 and states that source repository contents retain their original licenses. [AIDev dataset card and license notes](https://huggingface.co/datasets/hao-li/AIDev#license) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Li, H., Zhang, H., and Hassan, A. E. (2025). *The Rise of AI Teammates in Software Engineering (SE) 3.0: How Autonomous Coding Agents Are Reshaping Software Engineering*. [arXiv:2507.15003](https://arxiv.org/abs/2507.15003)
