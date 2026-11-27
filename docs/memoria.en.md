# Project report · Agentic PR Triage

[Español](memoria.md) · [English README](../README.en.md)

## Summary (as of November 26, 2026)

We studied whether the data available when a coding agent opens a pull request (PR) can help estimate its risk of closing without a merge. We started with AIDev v5. After filtering out cases with no recorded human interaction and self-merges without a review, we retained 140,150 PRs. About three in ten closed without a merge. We trained on the earliest 112,120 PRs and held back the most recent 28,030 for the final test. Within training, we grouped cross-validation by repository.

In the exploratory analysis, the clearest differences appeared across agents, task types, and repository popularity. With 13 input features, we compared five classifiers. Random Forest, LightGBM, and HistGradientBoosting all scored around 0.656 ROC-AUC in the initial comparison. We chose LightGBM because it was more stable across repository groups, trained faster, and produced a smaller model file. The final model reached 0.661 in grouped cross-validation and 0.700 in the test set. Reviewing the 30% of PRs with the highest scores first captured about half of all closures without a merge. The Streamlit app applies the model to a new PR and displays its risk percentile.

## 1. The review problem

A coding agent can open a PR as soon as it finishes a task. The maintainers still have to read the change, decide whether it fits the project, and ask for corrections when needed. If a maintainer finds 40 agent-authored PRs waiting on Monday morning, which one should they open first? Some open-source projects have opted to close external PRs automatically. Others, including Apache Airflow, have developed their own triage approach. We focused on a single decision: the order in which to review PRs based on their risk of closing without a merge.

The reviewer is the main user. An early review can surface a fixable problem while the author still has the work fresh in mind. If the PR needs to be closed, the reviewer can communicate the decision promptly. The ranking can also help a developer decide whether to send a change for review, improve it first, or use another agent for that kind of task. An agent provider can examine which types of PRs have low acceptance rates. The current app displays the percentile, and suggestions to help the developer improve a specific PR are future work.

In a trial with reviewers, the time saved could be estimated from the number of closures identified early and the average review time saved per case. This project measures how many eventual closures appear near the top of the queue. Time to first feedback and hours saved would be outcomes to measure in deployment. The tool fits naturally into an existing GitHub review workflow.

## 2. Data

### Source

We used the curated subset of AIDev v5 (AIDev-7.6M), published on Hugging Face as `hao-li/AIDev`. It contains 361,296 agent-authored PRs across about 25,400 repositories with more than 100 stars. The dataset cutoff was March 31, 2026. Version 5 includes the fix for an earlier 30-item truncation in several per-PR resources. [AIDev dataset card](https://huggingface.co/datasets/hao-li/AIDev)

| Table | Approximate rows | Information used |
|---|---:|---|
| `pull_request` | 361,000 | Identifier, agent, title, description, status, and dates |
| `repository` | 25,400 | Language, stars, forks, and license |
| `pr_reviews` | 542,000 | Reviews and review types |
| `pr_comments` | 676,000 | Comments and authors |
| `pr_timeline` | 6.5 million | Merge and close events, actors, and dates |
| `pr_commit_details` | 12.1 million | Files, commits, changed lines, and tests |

### Selecting columns before downloading

Our first download of `pr_commit_details` failed after running for about two hours. In the Hugging Face Data Studio preview, we found that some of the volume came from repeating commit totals on every file row. We downloaded the table again using the `columns` argument of `pd.read_parquet`, keeping `pr_id`, `sha`, `filename`, `author`, `committer`, `status`, `additions`, and `deletions`.

| Columns left out | Reason |
|---|---|
| `commit_stats_additions`, `commit_stats_deletions` | Commit totals repeated per file and recoverable from `additions` and `deletions` |
| `commit_stats_total`, `changes` | Sums that can be derived from the other columns |
| `message` | Repeated text that takes up space and carries information similar to the PR title |
| `patch` | Full diff, large and partly masked |

### Aggregating to one row per PR (`02_Procesamiento`)

Training required one row for each PR. The four detail tables had multiple rows per PR, so we summarized them by `pr_id` before joining them. From reviews, for example, we kept the counts by type and the date of the first review. From merge events, we kept the actor and date while accounting for duplicates with the same actor. For closures, we used the last `closed` event and also kept the number of times the PR was closed.

| Table | Columns created |
|---|---|
| `pr_reviews` | `post_n_rev_approved`, `post_n_rev_commented`, `post_n_rev_dismissed`, `post_n_rev_changes`, `post_bot_reviews`, `post_human_reviews`, `post_total_revs`, `post_first_rev` |
| `pr_timeline` | `post_merged_by`, `post_merged_at`, `post_closed_by`, `post_closed_at`, `post_n_closed` |
| `pr_comments` | `post_bot_comments`, `post_human_comments`, `post_total_comments`, `post_first_comment` |
| `pr_commit_details` | `n_modified`, `n_added`, `n_removed`, `n_renamed`, `n_test_files`, `has_tests`, `pct_test_files`, `n_files`, `n_additions`, `n_deletions`, `n_commits`, `post_n_authors`, `post_n_committers` |

We counted distinct files for each status. The `post_` prefix identifies information available after the PR opens. We kept those fields for preparing and checking the sample and excluded them from the model inputs to avoid leakage.

### Joining the tables (`03_Unificacion`)

We started with `pull_request` and left-joined the four summaries by `pr_id`. We joined `repository` by `repo_id` and gave its columns the `repo_` prefix. The result was `prs_full.parquet`, with one row per PR and 361,296 rows in total. We set missing event counts to zero and kept dates, actors, and commit fields null where the information was missing.

## 3. Cleaning, filtering, and defining the target (`04_LimpiezaEDA`)

### Initial checks

We first checked that `id` was unique. Missing dates and actors were consistent with `merged_at` and `closed_at`, since many reflected events that never took place. The commit fields showed a different pattern: all of them were missing together in 1,398 of the PRs left after removing open cases.

### Filtering the PRs

We needed to know how a PR ended, have details about the change, and identify who merged or closed it. Human interaction was the filter that removed the most rows. Before applying it, 177,872 of 330,133 cases (53.9%) had been resolved with no recorded human review or comment. Of those PRs, 134,287 were merged (75.5%) and 43,585 closed without a merge (24.5%). The author merged 78.6% of the merged PRs. The remaining 21.4% could include both quiet reviews and batch merges, which the available records could not distinguish.

| Step | PRs remaining |
|---|---:|
| Joined table | 361,296 |
| Known outcome | 332,406 |
| Commit details available | 331,008 |
| Merge or close actor known | 330,133 |
| Human review or comment | 152,261 |
| After excluding self-merges without a review | 140,150 |

In the last step we removed 12,111 PRs that the author had merged and that only had comments, around 8% of the cases left at that stage. In some cases the author could have written those comments. Among the PRs that passed the earlier filters, we kept merges by someone else and self-merges with at least one recorded review. This gives us a sample closer to the kind of PR that needs triage, although it excludes cases that a third party may have reviewed without leaving a recorded comment or review.

### Target

We assigned `target = 1` to PRs closed without a merge and `target = 0` to merged PRs. The final split was 70.7% merged and 29.3% closed without a merge. A classifier that always predicts “merged” therefore reaches 70.7% accuracy across the full sample and detects zero closures without a merge. We used ROC-AUC to evaluate the ranking, and looked at recall, precision, and F1 for class 1 when evaluating a fixed decision threshold. We also used class weighting during training.

### Fields excluded from the model

We removed `post_` columns, `state`, `closed_at`, and `merged_at` because they include information from after the prediction point. We also removed identifiers such as `id`, `number`, `user_id`, `user`, `repo_url`, `html_url`, and `repo_full_name`. We kept `repo_id` for grouped cross-validation and `created_at` for the time split.

### Time split

We ordered the PRs by `created_at` and used its 80th percentile, March 8, 2026, as the cutoff. The 112,120 training PRs were 70.3% merged and 29.7% closed without a merge. In the March 8–31 test set, the corresponding shares among the 28,030 PRs were 72.2% and 27.8%. The most recent 20% of the sample fits into about three weeks, reflecting how quickly the volume of agent PRs was growing. Within training, `GroupKFold` keeps each repository together. In each fold, evaluation uses repositories held out from that fold's training data.

## 4. Exploratory analysis (`05_EDA`)

### Numeric features

We started with distributions and used box plots to compare merged PRs with those closed without a merge. The variables had long tails, with skewness between 1.4 and 141. Applying `log1p` reduced the skew of `n_additions`, `n_deletions`, `repo_stars`, and `repo_forks`. It also helped for `n_files` and `n_modified`, although a tail remained visible. `n_renamed` and `n_removed` had many zero values, so we considered using indicators or replacing them. `pct_test_files` was already between zero and one and kept that scale in the analysis.

The two classes overlapped substantially. Repository stars showed the clearest difference, with a median of about 3,300 for PRs closed without a merge and 2,000 for merged PRs. Adding new files (`n_added`) was also associated with closure without a merge. Among closed PRs, more cases had just one commit. We also saw a spike at 30 that could reflect data collection. Since `n_commits` can include follow-up commits in response to a review, we excluded it from the model.

### Categorical and Boolean features

Against an overall closure rate close to 30%, the agents showed the largest differences. Codex was at 43%, Cursor at 37%, and Claude Code at 33%, compared with 25% for Copilot and 24% for Devin. Sample size matters here. Copilot and Claude Code accounted for about 95,000 training PRs together, while Jules had roughly 1,200. Some differences may reflect who uses each agent or what tasks they assign. We explored part of that question by grouping the PRs by task type later on.

Closure rates varied by repository language, from 23% for C# to 48% for Zig. We left possible links to repository popularity for later study. Because the language variable has many categories, we grouped the less frequent values when encoding it. Forks had a 38% closure rate compared with 30% in the rest of the sample, but they accounted for only 0.8% of the PRs. Closure rates were similar for PRs with tests (29.4%) and those without them (29.9%).

### Correlations

We used a correlation matrix to find features that repeated part of the same information. `n_files` correlated with `n_modified` (0.92), `n_added` (0.72), and `n_test_files` (0.72). This led us to separate how large a PR is from what kinds of files it changes. `repo_stars` and `repo_forks` correlated at 0.96, and `has_tests` and `pct_test_files` at 0.69.

Repository popularity had the highest linear correlation with the target, at about 0.18–0.19. The other correlations were close to zero. Pearson correlation measures linear relationships and is sensitive to long tails. We kept that in mind when testing tree-based models that can capture interactions. We focused detailed exploration on candidate model inputs, since the `post_` columns had already served their purpose in preparing the sample.

## 5. Feature engineering and selection (`06_Features`)

We applied the same feature rules to training and test. In the same notebook, we did a narrower exploratory pass on the training data to check the proportions and study the new features.

### File proportions

Before dividing the file counts by PR size, we checked that `n_modified`, `n_added`, `n_renamed`, and `n_removed` summed to `n_files` in every case we checked. We kept `n_files` as a size measure and represented the composition with `pct_added_files`, `pct_renamed_files`, and `pct_removed_files`. The modified-file proportion (`pct_modified`) follows from the other three.

In 1,401 PRs the file count was zero. Dividing by it produced missing values, an issue that had already affected `pct_test_files` in the initial processing. We set these proportions to zero and checked their descriptive statistics. We kept added and deleted lines as absolute counts. Their correlation with each other was 0.35, and their correlation with `n_files` was around 0.14.

### Task type (`task_type`)

Some titles followed the *Conventional Commits* format, such as `fix:` and `feat(ui):`. Others started with a verb like `Add` or `Fix`. In both cases, the first word gave us a clue about the task. To decide how many words to examine, we ranked them by frequency and calculated cumulative coverage. The first 10 covered about 75% of titles and the first 30 covered 84%. The curve flattened after that and project names started to appear, so we used 30 as a starting point for the dictionary.

We mapped the words to seven task types (`fix`, `feat`, `docs`, `refactor`, `perf`, `chore`, and `test`). Ambiguous words like `make` and `run`, as well as words outside the dictionary, landed in `other`. That category accounted for 21.8% of the training set. Once the feature was in place, we compared closure rates. The rates for `chore`, `docs`, and `refactor` were near 20% (20.7% when pooled). The rates for `feat`, `fix`, and `perf` were between about 30% and 33%.

Breaking the results down by agent showed that Codex still had high closure rates across several types of task. Claude Code and Copilot looked similar for maintenance, but their rates for `feat` were 37% and 23%, respectively. The gap for `fix` went in the same direction. This suggests an interaction that trees can learn from the two original variables. Some combinations for Cursor and Jules had too few cases for an equally confident interpretation.

### PR description

We created `body_len` by counting characters in the description and assigned zero when there was no description. The median was about 1,800 characters.

### Features removed

| Reason | Columns |
|---|---|
| Possible information from after the PR opened | `n_commits` |
| Redundancy | `repo_forks`, `n_test_files`, `has_tests` |
| Counts replaced by proportions or recoverable from other values | `n_added`, `n_renamed`, `n_removed`, `n_modified` |
| Rare in the sample | `repo_is_forked` |
| Text already used to derive features | `title`, `body` |

The remaining nine numeric features were `n_files`, `n_additions`, `n_deletions`, `body_len`, `repo_stars`, `pct_test_files`, `pct_added_files`, `pct_renamed_files`, and `pct_removed_files`. The four categorical features were `agent`, `task_type`, `repo_language`, and `repo_license`. These 13 features were the pipeline inputs. `repo_id`, `created_at`, and `target` were kept separately. Section 9 explains a limitation of the historical size counts.

## 6. Model selection and validation (`07_Entrenamiento`)

We tested the five classifiers on the same sample of 30,000 training PRs and the same five `GroupKFold` splits. Each pipeline uses a `ColumnTransformer` with three branches. For sizes and counts, we imputed the median, applied `log1p`, and scaled with `StandardScaler`. For proportions, we imputed the median and scaled. We filled missing categorical values with `desconocido` and used `OneHotEncoder` to group levels with fewer than 100 PRs. We fit preprocessing on each fold's training data and applied it to that fold's validation data. In the notebook check, the 13 inputs expanded to 79 columns.

We used `GridSearchCV` with ROC-AUC and applied class weighting (`class_weight='balanced'`). For each pair of PRs with different outcomes, ROC-AUC gives one point when the PR that closed without a merge is ranked higher and half a point for a tie. The `DummyClassifier` always predicts the majority class, “merged”. It assigns every PR the same risk score, so every pair ties and it scores 0.500.

| Model | Validation ROC-AUC | Best settings in the first search |
|---|---:|---|
| Random Forest | 0.657 | `max_depth=10`, `n_estimators=300` |
| LightGBM | 0.656 | `learning_rate=0.05`, `max_depth=3`, `n_estimators=200` |
| HistGradientBoosting | 0.654 | `learning_rate=0.1`, `max_depth=3` |
| Logistic regression | 0.614 | `C=0.01` |
| Decision tree | 0.605 | `max_depth=20`, `min_samples_leaf=200` |
| Baseline (`DummyClassifier`) | 0.500 | Majority class |

The three ensembles scored between 0.654 and 0.657, a smaller gap than the typical variation across folds. They all beat logistic regression by about four AUC points. That is consistent with nonlinear relationships or interactions such as agent and task type. Simpler settings generally worked better, with stronger regularization, shallower trees, or fewer iterations. Several of the best values were on the edge of the original grid.

### Final model · LightGBM

We selected LightGBM because it had similar AUC to Random Forest, less variation across folds (0.022 versus 0.028), a shorter training time, and a smaller file (0.3 MB versus 16 MB). We tried a narrower grid around the initial result, with `learning_rate` from 0.02 to 0.05, `max_depth` from 2 to 4, and `n_estimators` from 100 to 300. We chose `learning_rate=0.05`, `max_depth=3`, and `n_estimators=300`. Nearby settings in the two searches performed worse and the extra tuning barely moved the AUC.

We retrained LightGBM on all 112,120 training PRs. It achieved 0.713 AUC in training and 0.661 ± 0.023 in cross-validation, a gap consistent with some overfitting. We saved the best model from each search in `trained_model_1.pkl` through `trained_model_5.pkl` and the final pipeline in `final_model.pkl`.

## 7. Test evaluation (`08_Evaluacion`)

After selecting the final model, we evaluated it on the 28,030 PRs from March 8 to 31. In this period, 27.8% closed without a merge.

| Measure | Result |
|---|---:|
| Test ROC-AUC | 0.700 |
| Cross-validation ROC-AUC | 0.661 |
| Test ROC-AUC for repositories seen in training (82% of PRs) | 0.703 |
| Test ROC-AUC for new repositories (18% of PRs) | 0.689 |
| Class 1 recall at a threshold of 0.5 | 62% |
| Class 1 precision at a threshold of 0.5 | 42% |

The time-based test scored a little higher than cross-validation. The difference between seen and new repositories in the test was 0.014. Scores also varied across folds (±0.023). The test covers a short period and excludes recent PRs that would take longer to resolve. We therefore use 0.66 as the more cautious estimate when discussing new repositories. At a threshold of 0.5, class weighting favors flagging more PRs as high-risk. The model recovered 62% of the closures and 42% of the flagged PRs belonged to that class. In the review queue, we use the scores directly to establish the order.

### Value for reviewers

Suppose the team can only look at part of the queue first. We ranked the test PRs from highest to lowest risk and counted how many eventual closures appeared near the top. This lets us compare different ways of using the same amount of review time.

| First part of the queue reviewed | Share of closures found | Closure rate within that part |
|---|---:|---:|
| Highest-risk 10% | 23% | 65% |
| Highest-risk 20% | 38% | 53% |
| Highest-risk 30% | 50% | 46% |

By starting with the highest-risk 30%, a reviewer finds about half the closures, compared with an expected 30% under random ordering. In the highest-risk 10%, the closure rate was 65% against an overall test rate near 28%. With the same number of initial reviews, the team can spot sooner a larger share of the cases that will eventually close without a merge.

### Permutation importance in the test set

To understand which features LightGBM uses, we shuffled one test column at a time and measured the resulting decrease in ROC-AUC. We repeated this five times per feature and compared the average decreases. The largest drop came from `repo_stars`, followed by `n_additions`, `agent`, `n_deletions`, `repo_license`, and `n_files`. `task_type` also contributed useful information, while `body_len`, `pct_removed_files`, and `pct_renamed_files` changed the score very little.

In the exploratory analysis, size measures alone hardly separated the outcomes. Several became useful once the model combined them with other features. Permutation importance tells us how much the ranking relies on these variables. Determining whether a feature raises or lowers the estimated score, or causes a PR to close, would take a different analysis.

## 8. Predicting the risk of a new PR (`app/app.py`)

In the Streamlit app we paste the URL of a GitHub PR and select the agent and task type. The person who ran the agent knows those two fields, so the app asks for them directly. In `src/data_processing.py`, `obtener_pr()` fetches the PR and repository through the GitHub API. `crear_features()` then builds the 13 inputs using the rules from notebooks 02 and 06. For example, it counts the characters in the description and calculates the proportions of test and newly added files. The saved LightGBM pipeline applies its fitted preprocessing and calculates a score.

The app compares that score with those of the 28,030 test PRs. A percentile of 90 means that roughly 90% of the reference PRs received a lower score. We display that relative position because the model scores are uncalibrated and the training used class weighting.

The demo uses the public API without a token, with a limit of 60 requests per hour, and reads a maximum of 100 files per PR. It sets `pct_renamed_files` and `pct_removed_files` to zero. These two features had some of the smallest effects in the permutation analysis. For a PR that has already closed, the GitHub response can reflect changes made after its review.

## 9. Limitations and next steps

The human-interaction filter can only use activity that GitHub recorded. Some merges by a third party may have followed a quiet review, while others may have been batch merges. Also, `post_human_reviews` and `post_human_comments` count activity by any person, including the author. When the `user` field identifies the bot, a self-merge can be hidden. AIDev infers the agent label from accounts, labels, or signatures.

The main timing limitation concerns the historical size features. They summarize all commits, including those added in response to a review. The downloaded columns did not allow us to reconstruct a PR as it existed at opening, so we excluded `n_commits`. The `committed` events in `pr_timeline` would be a starting point for dating changes and recalculating the features. Repository stars and forks also reflect the time of data collection.

The test covers a short period in March 2026. Some recent PRs that would eventually close were still open when the data was collected. AUC varied by about 0.02–0.03 across repository groups, and coding agents change quickly. Keeping the model useful would require monitoring data drift and retraining on new PRs. In the app we could try detecting the agent automatically and explore what happens when we simulate a different agent or a smaller PR before turning those simulations into suggestions for the author.

## Data attribution

The Parquet files included in this repository are derived from AIDev v5. We joined the source tables, filtered PRs, and calculated the features used for training and evaluation. The dataset card lists CC BY 4.0 and states that source repository contents retain their original licenses. [AIDev dataset card and license notes](https://huggingface.co/datasets/hao-li/AIDev#license) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Li, H., Zhang, H., and Hassan, A. E. (2025). *The Rise of AI Teammates in Software Engineering (SE) 3.0: How Autonomous Coding Agents Are Reshaping Software Engineering*. [arXiv:2507.15003](https://arxiv.org/abs/2507.15003)
