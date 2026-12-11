# Explainable Machine Learning for Ten-Year Coronary Heart Disease Risk Estimation

## An end-to-end exploratory, predictive, and software implementation study

**Academic project report**  
**Project:** Cardiovascular Risk Prediction  
**Dataset:** Heart disease / Framingham-style tabular dataset  
**Outcome:** `TenYearCHD`  
**Report date:** 11 December 2026

---

## Abstract

Cardiovascular disease (CVD) remains a major global health burden, and prevention depends in part on identifying modifiable and non-modifiable risk factors early. This project implements an end-to-end machine-learning demonstration for estimating the probability of a binary outcome named `TenYearCHD`. The work connects exploratory data analysis (EDA), leakage-conscious preprocessing, model comparison, post-hoc explainability, a REST API, and a React user interface. It is an engineering and educational prototype, not a clinically validated prognostic instrument.

The supplied comma-separated dataset contains 4,238 records and 16 columns: 15 candidate predictors and the binary outcome. The outcome is imbalanced: 644 positive records (15.20%) and 3,594 negative records (84.80%). The EDA found 645 missing cells (0.95% of all cells), concentrated in glucose (388 records; 9.16%), education (105; 2.48%), blood-pressure medication (53; 1.25%), and total cholesterol (50; 1.18%). No duplicate records were found. A stratified 80/20 split produced 3,390 training and 848 test observations. Median imputation, optional categorical imputation and one-hot encoding, and Logistic Regression scaling were placed inside scikit-learn pipelines to keep transformations fitted on training data.

Four models were compared using accuracy, precision, recall, F1, and ROC AUC. Logistic Regression had the highest holdout ROC AUC (0.6995) and accuracy (0.848); XGBoost had the highest recall (0.116) and F1 (0.166), although its ROC AUC was 0.578. Recall was low for all models, with Logistic Regression identifying only 7.0% of positive holdout cases at the default 0.5 threshold. SHAP analysis of the selected Logistic Regression pipeline ranked age, cigarettes per day, systolic blood pressure, sex, and glucose highest by mean absolute contribution. A model-serving FastAPI endpoint and responsive React interface were also implemented. The report emphasizes the distinction between predictive association and clinical risk estimation, the need for external validation and calibration, and the ethical risks of presenting experimental risk scores as medical advice.

**Keywords:** cardiovascular disease; coronary heart disease; machine learning; risk prediction; exploratory data analysis; Logistic Regression; class imbalance; SHAP; FastAPI; React.

---

## 1. Introduction

Cardiovascular diseases comprise disorders of the heart and blood vessels, including coronary heart disease (CHD), stroke, and peripheral arterial disease. The World Health Organization (WHO) identifies CVD as the leading global cause of death; its fact sheet estimates 19.8 million CVD deaths in 2022, approximately 32% of all global deaths [1]. Many relevant risks are associated with measurable factors such as age, tobacco exposure, blood pressure, blood lipids, blood glucose, and body composition. Earlier identification can support conversations about prevention and management, but accurate individual risk estimation requires carefully developed and validated models.

Clinical risk prediction has a long history. The Framingham Heart Study helped establish multivariable approaches for relating conventional cardiovascular risk factors to future events [2, 3]. Contemporary machine learning expands the set of available modeling techniques, but a more flexible algorithm is not automatically more clinically useful. A model must be evaluated for discrimination, calibration, clinical utility, subgroup performance, and transportability. Data provenance, outcome definition, sample selection, and missingness can matter as much as algorithm choice.

This project was developed as an applied cardiovascular-risk prediction system. It contains notebooks for EDA, model training and evaluation, and SHAP explainability; figures generated during analysis; a serialized model pipeline; a FastAPI prediction endpoint; and a React/Vite user interface. The requested outcome is `TenYearCHD`, and the user interface presents an estimated probability and an illustrative risk band. This report documents the implementation and empirical results while distinguishing them from the evidence needed for clinical deployment.

The central question is deliberately narrow: **How do four standard classifiers perform on the supplied tabular dataset under a single stratified 80/20 holdout evaluation, and how can the selected model be exposed and explained in a small software prototype?** The project does not claim that its probability is a calibrated, validated estimate of an individual’s absolute ten-year risk. The dataset file does not include a data dictionary or a provenance statement, and no prospective or external validation cohort is included. These limits shape every interpretation that follows.

### 1.1 Contributions

The work makes five practical contributions:

1. A reproducible EDA notebook that reports schema, duplicates, constants, numeric summaries, IQR-based outlier counts, missingness, class balance, Pearson correlations, and numeric distributions.
2. A comparison of Logistic Regression, Random Forest, XGBoost, and Gradient Boosting using a fixed stratified holdout split.
3. A saved scikit-learn pipeline that bundles preprocessing with its classifier, and SHAP global and local explanations of the selected model.
4. A FastAPI endpoint with a typed request contract that loads the pipeline and returns an estimated positive-class percentage and illustrative risk category.
5. A React interface that collects the model inputs, calls the API, displays a color-coded gauge, and presents general risk-dependent guidance with explicit educational and non-diagnostic disclaimers.

### 1.2 Organization

The remainder of this report reviews related work, defines the prediction task, details the methodology and dataset, interprets the analyses and model results, documents the software implementation, and discusses limitations, ethics, conclusions, and future work. Figures are referenced by their filenames in `outputs/figures/`; the Markdown source links to the checked-in figure assets.

---

## 2. State of the art

### 2.1 Cardiovascular risk estimation

Traditional cardiovascular risk scores use regression-based models to combine information from several predictors. The Framingham framework is a prominent example: risk equations convert population data into estimates associated with defined outcomes and time horizons [2, 3]. Risk equations can be useful because they provide a structured summary, but their performance depends on the population, baseline event rate, measurement practices, and outcome definition. Even a well-performing model in its development setting may be miscalibrated when transported to a different setting.

Clinical prediction should be judged by more than whether a model ranks cases above non-cases. Discrimination describes the ability to order individuals by outcome risk, commonly summarized by the area under the receiver operating characteristic curve (ROC AUC). Calibration assesses agreement between predicted and observed risks. A score can have acceptable ranking while systematically over- or underestimating absolute risk. Decision-curve analysis or other utility assessment is needed to understand whether acting on predictions could improve decisions at clinically relevant thresholds. Reporting guidance such as TRIPOD emphasizes transparent description of data, predictors, modeling, validation, and performance [4].

### 2.2 Conventional machine learning

Logistic Regression is a generalized linear model for binary outcomes. It estimates a linear relationship between predictors and log-odds, with a sigmoid transformation mapping the linear predictor to a probability. It is an appropriate baseline for tabular binary classification and is comparatively interpretable, although coefficient interpretation depends on feature scaling, coding, and model assumptions [5].

Tree ensembles provide alternative functional forms. Random Forests aggregate decorrelated decision trees built from resampled observations and feature subsets, often reducing variance relative to an individual tree [6]. Gradient boosting builds an additive ensemble sequentially, with later learners correcting residual errors from earlier learners [7]. XGBoost extends gradient-boosted trees with regularization, efficient split finding, and system-level optimizations [8]. These methods can capture nonlinearities and interactions without specifying them manually, but tuning, sample size, class imbalance, calibration, and evaluation design remain important.

Machine learning methods are not automatically superior to established regression models. Their value must be demonstrated empirically in the intended population, against suitable baselines, with appropriate validation and clinical-use analyses. A comparison on one small random split provides an initial benchmark, not a general statement of comparative clinical performance.

### 2.3 Explainable artificial intelligence

Post-hoc explanation methods aim to describe how a fitted model uses its inputs. SHAP (SHapley Additive exPlanations) defines additive feature attributions using principles related to Shapley values from cooperative game theory [9]. Global summaries, such as mean absolute SHAP values, aggregate contribution magnitudes across a dataset. Local explanations decompose a single prediction relative to a background expectation. For a linear classifier, SHAP values are naturally expressed in the model’s output space; in this project, that is log-odds.

Explanations are not causal effects, evidence of biological mechanisms, or proof of fairness. They depend on the chosen model, feature representation, background distribution, and assumptions about feature dependence. Correlated predictors can share or redistribute attribution. A plausible explanation does not establish that the prediction is correct or clinically useful.

### 2.4 Clinical AI, transparency, and risk

Health-related machine learning must be evaluated as a sociotechnical system. WHO guidance on ethics and governance of AI for health stresses human autonomy, safety, transparency, accountability, inclusiveness, and public benefit [10]. Obermeyer et al. demonstrated how a healthcare algorithm could reproduce racial inequity when a proxy outcome represented healthcare spending rather than health need [11]. That example illustrates why predictor and label validity, subgroup performance, and deployment context cannot be assumed from aggregate accuracy.

The present project is therefore framed as a prototype. It deliberately avoids claiming clinical readiness, gives a clear non-diagnostic warning, and labels the risk categories as illustrative. The prototype’s practical purpose is to demonstrate an end-to-end software workflow and expose shortcomings that a formal validation program would need to address.

---

## 3. Problem definition

### 3.1 Prediction task

Let \(X \in \mathbb{R}^{15}\) denote the vector of supplied patient features and let \(Y \in \{0,1\}\) denote `TenYearCHD`. The modeled quantity is the estimated conditional probability, written as `p_hat(X) = estimated Pr(Y = 1 | X)`.

The classification decision used for precision, recall, and F1 is \(\hat{Y}=1\) if \(\hat{p}(X) \geq 0.5\), and 0 otherwise. ROC AUC evaluates the ranking of probability scores across thresholds. The label name suggests a ten-year horizon, but the repository’s CSV does not provide a data dictionary or documentation of event ascertainment, follow-up, censoring, or sampling. Consequently, this report uses “TenYearCHD” as the supplied binary target name rather than asserting independently verified outcome semantics.

### 3.2 Scope and non-goals

The scope is supervised binary classification, a single train/test experiment, post-hoc explanation, and an API/UI demonstration. It is not a prospective cohort study, a clinical decision-support validation, a causal analysis, a diagnostic system, or a recommendation to prescribe or withhold treatment. The returned percentage is a model output. It should not be equated with an individual’s clinically established absolute risk without validation and calibration against an appropriate target population.

### 3.3 Operational success criteria

For the engineering prototype, success means that: (a) the candidate models train on the available data; (b) the requested metrics are calculated on the holdout; (c) the selected pipeline can be serialized and loaded; (d) a validated request schema reaches the model and returns the documented response; and (e) a user can submit all feature fields through a responsive web form. These are software and experimental criteria, not thresholds for medical acceptability. No minimum clinical sensitivity, calibration, net benefit, or fairness criterion was specified or met through this work.

---

## 4. Methodology

### 4.1 Workflow

The workflow follows the order of the repository artifacts:

1. Load and inspect the dataset in `notebooks/eda.ipynb`.
2. Describe data quality, missingness, outcome balance, correlations, and numeric distributions.
3. Separate the outcome from predictors and perform an 80/20 stratified split using random state 42.
4. Construct model-specific preprocessing pipelines and train four classifiers.
5. Evaluate predicted classes and probabilities using accuracy, precision, recall, F1, and ROC AUC.
6. Select the model with the highest holdout ROC AUC and serialize the complete pipeline.
7. Recreate the same split in the SHAP notebook, compute explanations for the fitted model, and save global and local plots.
8. Serve the serialized pipeline through a FastAPI POST endpoint and connect a React form through the Vite development proxy.

The data loading code prefers `data/heart.csv`, but the repository contains `data/heart_disease.csv`; both notebooks and API documentation accommodate that naming discrepancy. No functionality is altered by the report.

### 4.2 Split strategy

The holdout split uses `train_test_split(test_size=0.20, random_state=42, stratify=y)`. Stratification preserves approximate outcome proportions in both subsets. The resulting training set has 3,390 rows and the test set 848 rows. The positive outcome prevalence is approximately 15.2% in each subset. The test set is used to compare four models and to select the best model, which means it serves both evaluation and selection roles. This can make the winning score optimistic; a separate validation set or nested cross-validation would provide a stronger estimate.

### 4.3 Preprocessing and leakage control

The numeric pipeline uses median imputation. Logistic Regression additionally uses `StandardScaler`; tree-based models use imputation without scaling. Non-numeric columns, if present, are imputed using the most frequent value and one-hot encoded with unknown categories ignored. In the supplied data all 15 features are parsed as numeric, so the categorical branch is not exercised. Every transformation is a pipeline step fitted only on the training data, preventing information from the holdout from being used to estimate imputation or scaling parameters.

Missing feature values are not removed globally and are not imputed before the split. This is a desirable design choice for an honest holdout, although the use of one median imputation strategy is a modeling assumption. Missingness may be informative; no missingness mechanism analysis or imputation sensitivity study is included.

### 4.4 Models and settings

The candidate estimators and notable settings are summarized in Table 1. Unspecified estimator parameters use the library defaults in the project environment. Hyperparameter tuning, feature selection, probability calibration, and class weighting were not performed.

**Table 1. Candidate models and implementation settings**

| Model | Preprocessing | Explicit estimator settings |
|---|---|---|
| Logistic Regression | Median numeric imputation; standard scaling | `max_iter=2000`, `random_state=42` |
| Random Forest | Median numeric imputation | `n_estimators=300`, `n_jobs=-1`, `random_state=42` |
| XGBoost | Median numeric imputation | `n_estimators=300`, `eval_metric="logloss"`, `tree_method="hist"`, `n_jobs=-1`, `random_state=42` |
| Gradient Boosting | Median numeric imputation | `random_state=42`; remaining parameters default |

### 4.5 Evaluation measures

Accuracy is the proportion of correct class labels. Precision is the fraction of predicted positive cases that are true positives. Recall (sensitivity) is the fraction of actual positives that are identified. F1 is the harmonic mean of precision and recall. ROC AUC is the probability that a randomly selected positive case receives a higher score than a randomly selected negative case, with ties handled conventionally. Accuracy, precision, recall, and F1 use the default 0.5 probability threshold. ROC AUC does not depend on that single threshold. These metrics represent different dimensions of predictive performance and should be interpreted in the context of intended use [15].

No confidence intervals, resampling distributions, calibration measures, confusion matrices, threshold selection, decision curves, or subgroup results were generated in the current workflow. Therefore, the reported metrics are point estimates from one split. In an imbalanced outcome, accuracy can remain high while sensitivity is poor; all measures must be interpreted together. Calibration is essential when a score is presented as an absolute probability [16]. Decision-curve analysis is one framework for relating model predictions to potential clinical net benefit at explicit decision thresholds [17].

---

## 5. Dataset

### 5.1 Structure and variables

The file contains 4,238 observations and 16 columns. The 15 predictors are `male`, `age`, `education`, `currentSmoker`, `cigsPerDay`, `BPMeds`, `prevalentStroke`, `prevalentHyp`, `diabetes`, `totChol`, `sysBP`, `diaBP`, `BMI`, `heartRate`, and `glucose`. The target is `TenYearCHD`. The supplied fields are numeric; fields that represent binary conditions are integer-coded, while education is parsed as a floating-point column because it contains missing values.

The variable names and structure resemble a commonly circulated Framingham CHD dataset, but the repository contains no formal provenance file, cohort description, data dictionary, license, or codebook. Interpretations of unit conventions and original study design should therefore be confirmed against an authoritative source before scientific reuse. The local CSV itself is the authoritative source for the descriptive counts reported here.

**Table 2. Predictor groups**

| Group | Variables |
|---|---|
| Demographic / socioeconomic | `age`, `male`, `education` |
| Tobacco exposure | `currentSmoker`, `cigsPerDay` |
| Medical history / treatment | `BPMeds`, `prevalentStroke`, `prevalentHyp`, `diabetes` |
| Clinical measurements | `totChol`, `sysBP`, `diaBP`, `BMI`, `heartRate`, `glucose` |
| Outcome | `TenYearCHD` |

### 5.2 Target distribution

There are 3,594 negative outcomes (84.80%) and 644 positive outcomes (15.20%). This represents substantial class imbalance: the majority class is roughly 5.6 times as common as the positive class. A classifier that always predicts no event would already achieve 84.8% accuracy while having zero sensitivity. This illustrates why accuracy alone is insufficient and why minority-class recall, threshold analysis, and probabilistic calibration matter.

**Figure 1. Class distribution for `TenYearCHD`.**  
![TenYearCHD class distribution](../outputs/figures/ten_year_chd_distribution.png)

*Source: `outputs/figures/ten_year_chd_distribution.png`, generated by `notebooks/eda.ipynb`.*

### 5.3 Dataset representativeness and context

The project does not document how the data were sampled, whether participants are independent, when predictors were measured relative to outcome onset, or how follow-up and censoring were handled. No demographic composition beyond a binary sex field is reported. The dataset contains no explicit race, ethnicity, geographic, socioeconomic context beyond education category, or treatment pathway information. Absence of such columns does not establish absence of bias; it limits what can be assessed. Any use beyond educational software demonstration requires verification of provenance, permissible use, and intended population.

---

## 6. Data preprocessing

### 6.1 Quality assessment

The EDA found zero duplicate rows and no constant columns. Duplicate column names were checked. Numeric descriptive statistics and IQR outlier counts were generated for the numerical fields. IQR flags identify values lying outside \(Q_1 - 1.5\,IQR\) and \(Q_3 + 1.5\,IQR\); this is a screening convention rather than a clinical range check. The project does not automatically remove flagged values, which avoids silently discarding legitimate extreme measurements.

The checks are structural and univariate. They do not prove that values are clinically plausible, that repeated observations are absent at a patient level, or that units are consistent. A production analysis would require a data dictionary and domain review, range and logical consistency checks, provenance verification, and an audit of record linkage and sampling.

### 6.2 Missing values

The dataset has 645 missing cells out of 67,808 cells, equivalent to 0.95% of all table entries. Missing values are unevenly distributed across features.

**Table 3. Variables with missing observations**

| Variable | Missing | Percent of rows |
|---|---:|---:|
| `glucose` | 388 | 9.16% |
| `education` | 105 | 2.48% |
| `BPMeds` | 53 | 1.25% |
| `totChol` | 50 | 1.18% |
| `cigsPerDay` | 29 | 0.68% |
| `BMI` | 19 | 0.45% |
| `heartRate` | 1 | 0.02% |
| All other fields, including target | 0 | 0.00% |

The target contains no missing labels, so every record can be assigned to a class for the experiment. Imputation is performed inside model pipelines: median for numeric variables and most frequent value for categorical variables. Since all supplied predictors are numeric in the current file, the categorical branch is available for future schema changes but does not contribute to the current fitted artifact.

Median imputation is simple and robust to skew but does not reflect imputation uncertainty and can attenuate relationships. The report cannot infer whether missingness is missing completely at random, at random conditional on observed data, or not at random from marginal counts. A sensitivity analysis comparing complete-case and alternative imputation strategies should be part of future validation.

### 6.3 Scaling and feature representation

Standardization is applied only to Logistic Regression because its optimization and coefficient magnitudes can be sensitive to feature scales. Tree models split on feature values and generally do not need standard scaling. Binary indicators remain numeric; education categories are also treated numerically, implicitly imposing an ordered, approximately monotonic spacing in the linear model. That assumption should be tested by representing education as a categorical predictor or by comparing alternative encodings.

---

## 7. Exploratory analysis

### 7.1 Numerical distributions

The EDA notebook produces a grid of histograms for all 16 numerical columns, including the numeric binary target. The grid makes central tendency, spread, discreteness, and potential skew or tails visible. Discrete low-cardinality variables are plotted as discrete histograms. The target distribution plot is also generated separately for clearer class-balance inspection.

**Figure 2. Distributions of numerical variables.**  
![Numerical variable distributions](../outputs/figures/numerical_variable_distributions.png)

*Source: `outputs/figures/numerical_variable_distributions.png`.*

The current analysis uses marginal plots. It does not show distributions by outcome, investigate nonlinear effects, or test whether transformations improve performance. Such follow-up analysis is warranted for variables with clinically plausible nonlinear associations and for highly skewed measures. Histograms are descriptive, not a substitute for data quality adjudication.

### 7.2 Correlations

Pearson correlations are calculated for numerical columns using pairwise complete observations. Among the largest positive predictor correlations are systolic and diastolic blood pressure (approximately \(r=0.784\)), current smoking and cigarettes per day (\(r=0.770\)), prevalent hypertension and systolic blood pressure (\(r=0.697\)), and diabetes and glucose (\(r=0.618\)). These associations are substantively plausible but also indicate redundancy and correlated features. Correlation does not establish causality and may affect the distribution of model coefficients and SHAP attribution.

The largest observed correlations with `TenYearCHD` are age (\(r=0.225\)), systolic blood pressure (\(r=0.216\)), prevalent hypertension (\(r=0.178\)), diastolic blood pressure (\(r=0.145\)), and glucose (\(r=0.126\)). These are modest linear associations. Pearson correlation is not a measure of model importance, does not account for confounding, and can miss nonlinear relationships.

**Figure 3. Pearson correlation matrix.**  
![Correlation matrix](../outputs/figures/correlation_matrix.png)

*Source: `outputs/figures/correlation_matrix.png`.*

The feature-feature correlations are relevant to interpretation. For example, systolic pressure, diastolic pressure, and a hypertension indicator contain overlapping information. In a linear model, coefficients are conditional associations given other features; in SHAP, correlated inputs can share attribution. Neither a large correlation nor a large SHAP value should be interpreted as a causal effect.

---

## 8. Model development

### 8.1 Training design

The `notebooks/modeling.ipynb` notebook reads the preferred `data/heart.csv` path and falls back to the available `data/heart_disease.csv`. It validates that the target exists, has no missing labels, and is binary encoded as 0/1. It removes the target from predictors and performs a reproducible stratified 80/20 split. All preprocessing and estimators are combined in scikit-learn `Pipeline` objects, which ensures that the serialized object can accept raw feature columns and repeat its own transformations.

### 8.2 Logistic Regression

The baseline logistic model uses median imputation and standardization. The classifier is configured for up to 2,000 iterations and a fixed random state. It has the highest ROC AUC among the four tested models in this single holdout comparison and is selected as the best model. That selection is metric-specific: XGBoost achieves the greatest recall and F1 at the default threshold, but does not rank examples as well under ROC AUC on this split. The model-selection criterion should be chosen in advance based on the intended utility, not inferred after viewing results.

### 8.3 Tree ensembles

The Random Forest uses 300 trees and parallel execution. XGBoost uses 300 boosting rounds, histogram split finding, and log-loss evaluation. Gradient Boosting uses the scikit-learn default learning and tree parameters apart from the fixed random state. The tree models are not scaled. No search over depth, learning rate, minimum leaf size, class weights, or other hyperparameters is performed. Their scores therefore reflect these fixed configurations rather than each method’s attainable best performance.

### 8.4 Serialized artifact

The selected object is the complete fitted pipeline, not only the classifier. It includes the preprocessor and classifier so a caller can provide the original named input features. The artifact is written to `outputs/models/best_model.pkl`. Repository ignore rules exclude model pickle files; thus the training notebook and generated figures are versioned, but the binary model artifact is not guaranteed to be present in a fresh checkout. The backend fails explicitly if the artifact is missing. Re-running the training notebook or supplying a separately governed artifact is therefore necessary before deployment.

---

## 9. Evaluation

### 9.1 Holdout results

Table 4 reproduces the model comparison saved in `notebooks/modeling.ipynb`. Metrics are rounded to three decimal places. The test set has 848 rows and approximately 15.2% positive labels.

**Table 4. Holdout metrics (stratified 80/20 split; classification threshold 0.5)**

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | **0.848** | **0.500** | 0.070 | 0.122 | **0.700** |
| Random Forest | 0.843 | 0.300 | 0.023 | 0.043 | 0.645 |
| XGBoost | 0.822 | 0.288 | **0.116** | **0.166** | 0.578 |
| Gradient Boosting | 0.838 | 0.346 | 0.070 | 0.116 | 0.671 |

**Figure 4. Model metric comparison.**  
![Model metric comparison](../outputs/figures/model_metric_comparison.png)

*Source: `outputs/figures/model_metric_comparison.png`.*

**Figure 5. ROC curves on the holdout set.**  
![Model ROC curves](../outputs/figures/model_roc_curves.png)

*Source: `outputs/figures/model_roc_curves.png`.*

### 9.2 Interpretation

Logistic Regression has the largest ROC AUC (0.6995) and accuracy (0.848), followed by Gradient Boosting (AUC 0.671). The observed AUCs indicate limited-to-moderate discrimination on this holdout; they are not evidence of clinical utility. XGBoost produces the greatest recall (0.116) and F1 (0.166), but has the lowest AUC (0.578). Across all models, recall remains low at a fixed 0.5 threshold. In particular, Logistic Regression identifies approximately 7% of actual positive holdout examples at that cutoff, meaning most positives are not flagged as positive by the default classification rule.

The 0.848 accuracy of Logistic Regression is only modestly above the 0.848 majority-class prevalence baseline; given rounding, its raw accuracy essentially matches a trivial always-negative classifier. Its 0.500 precision is based on few predicted positive cases, while the very low recall reveals a threshold trade-off. This is an important distinction: the score may rank some positive cases higher than negatives, but its default threshold does not deliver useful sensitivity for screening. Threshold choice should be based on validated clinical consequences, not on maximizing an arbitrary generic metric.

### 9.3 Statistical and clinical interpretation

The reported estimates have sampling uncertainty that is not quantified. No confidence intervals or repeated-split variability are reported. Moreover, the same test split is used to choose the highest-AUC model and report its performance, creating selection optimism. The test set is not an external validation set. There is no calibration curve, calibration slope or intercept, Brier score, net benefit, or clinically justified operating threshold. The evaluation therefore supports software and method comparison only. It does not support clinical deployment or the claim that the returned percentage is a reliable absolute risk.

### 9.4 Error analysis required

A robust next evaluation would report the confusion matrix at pre-specified thresholds, sensitivity and specificity with confidence intervals, precision-recall curves (more informative for a rare positive class), calibration plots and summary statistics, and decision-curve analysis. False negatives and false positives should be examined with clinical stakeholders. Subgroup metrics should be estimated where ethically and legally appropriate and sufficiently powered. These analyses are necessary to determine whether the output could plausibly inform a real decision.

---

## 10. Explainable AI with SHAP

### 10.1 Global importance

The selected classifier is Logistic Regression, with a linear SHAP explainer applied to the classifier after transforming data through the fitted preprocessor. The background sample consists of up to 100 training examples selected with random state 42. SHAP values are computed across the 848 holdout observations and expressed in the classifier’s log-odds output space. Global feature importance is the mean absolute SHAP value across test rows.

The five largest mean absolute contributions are age (0.4917), cigarettes per day (0.2586), systolic blood pressure (0.2442), male (0.2152), and glucose (0.0980). Total cholesterol (0.0770) and prevalent hypertension (0.0702) follow. These values reflect this model’s fitted weights, standardized inputs, and background reference; magnitudes are not comparable to coefficients or probabilities without careful transformation.

**Figure 6. Global SHAP importance (mean absolute contribution).**  
![Global SHAP feature importance](../outputs/figures/shap_global_importance.png)

**Figure 7. SHAP beeswarm plot across the holdout set.**  
![Global SHAP beeswarm](../outputs/figures/shap_global_beeswarm.png)

The beeswarm visualizes both magnitude and direction of contribution under the model and background used. Age and cigarettes per day, for example, show wider ranges of contributions than low-ranking features. The figure must not be interpreted as showing that changing a feature by a given amount will cause risk to change. The model is associational, and many predictors are correlated. SHAP feature rankings do not resolve confounding, bias, measurement error, or outcome validity.

### 10.2 Local examples

The local notebook selects the highest- and lowest-probability rows in the holdout, rather than selecting representative or clinically adjudicated cases. The highest-risk example is row index 2007, with an observed positive outcome and predicted probability of approximately 0.661. The lowest-risk example is row index 962, also with an observed positive outcome, but predicted probability of approximately 0.016. The latter is a false negative at the default 0.5 threshold and demonstrates why example-level explanation cannot substitute for error analysis.

**Figure 8. Highest-risk holdout example waterfall.**  
![SHAP local high-risk explanation](../outputs/figures/shap_local_highest_risk.png)

**Figure 9. Lowest-risk holdout example waterfall.**  
![SHAP local low-risk explanation](../outputs/figures/shap_local_lowest_risk.png)

Each waterfall decomposes a model output into a baseline expectation and feature contributions for one case. It explains how the fitted model reached a score, not whether the score is correct or what intervention should be taken. Since the model’s probability is a sigmoid transform of log-odds, additive SHAP contributions in log-odds do not add directly to percentage-point risk changes.

### 10.3 Explanation limitations

The explanation set and model are tied to the project’s fixed holdout split and preprocessing. Correlated predictors may exchange attribution depending on the explainer’s dependence assumptions. The explanation does not include uncertainty intervals or counterfactual analysis. It is not a fairness audit and does not establish that a feature is medically appropriate. SHAP is used here as a transparent diagnostic view of a model, not as a certification or validation procedure.

---

## 11. Backend implementation

The backend is implemented in `backend/app.py` using FastAPI and Pydantic. At import time it resolves the repository root, checks that `outputs/models/best_model.pkl` exists, loads the serialized pipeline, and verifies that the model’s feature names match the expected 15-feature request schema. Missing artifacts and schema mismatches raise explicit errors rather than silently falling back to another model.

The `POST /predict` endpoint accepts age, sex, education, smoking variables, medication and history indicators, cholesterol, systolic and diastolic pressure, BMI, heart rate, and glucose. Pydantic validates the age range, binary values, positive measurement ranges, and rejects unexpected fields. Measurements other than age and sex may be null or omitted; the saved pipeline performs its configured imputation. The endpoint forms a one-row pandas DataFrame in the model’s expected feature order and retrieves the positive-class probability.

The response contains a `risk_percentage` from 0 to 100 and a `risk_level`. The demo thresholds are Low for probabilities below 10%, Medium for probabilities from 10% to less than 20%, and High for probabilities of 20% or greater. These thresholds are application labels selected for the prototype, not medically validated risk categories. The API description documents this limitation. CORS is restricted by default to local Vite development origins and can be configured through `FRONTEND_ORIGINS`.

The API was exercised using the FastAPI test client and a live Uvicorn process. Tests confirmed a successful prediction response, schema errors for invalid binary values and extra fields, nullable-feature handling, the OpenAPI endpoint, and CORS preflight for the Vite origin. This verifies the software contract in the local environment, not production security or clinical correctness.

---

## 12. Frontend implementation

The frontend is a React 18 application bundled with Vite. Its single-page workflow presents a responsive form for all 15 model features, sends a JSON POST request to `/api/predict`, and displays a probability and a risk category. In development, the Vite server proxies `/api` to the FastAPI service on port 8000. `VITE_API_BASE_URL` supports configuration for a separately hosted frontend; the backend CORS allowlist must also be configured for that origin.

The UI groups inputs in a two-column grid on larger viewports and collapses to a single column on small screens. Age and sex are required; other fields may be left unspecified and are sent as null for model imputation. Select controls constrain binary variables to yes/no choices. The results panel uses green for Low, yellow for Medium, and red for High. A semicircular gauge presents the estimated percentage. Recommendation text varies by category and is intentionally general: it encourages routine healthy behaviors or discussion with a healthcare professional, and does not prescribe medication.

The interface includes loading, error, and empty-result states, form clearing, accessible labels and announcements, and reduced-motion handling. It also states that the estimate is educational, non-diagnostic, and not a substitute for clinical advice. A Vite build could not be run in the development environment because Node.js and npm were not installed; therefore, the frontend source was reviewed and the backend/API contract was tested, but browser rendering and production bundling remain unverified. This distinction is important for reproducibility.

---

## 13. Results

The project delivered an integrated prototype consisting of three notebooks, nine saved figures, a model pipeline-generation workflow, the FastAPI backend, and the React frontend. The `notebooks/eda.ipynb` notebook reported 4,238 rows, 16 columns, no duplicate records, and 645 missing cells. The `notebooks/modeling.ipynb` notebook trained four models and selected Logistic Regression by holdout ROC AUC. The resulting reported ROC AUC was 0.6995; accuracy was 0.848, precision 0.500, recall 0.070, and F1 0.122.

The SHAP analysis for the selected pipeline ranked age, cigarettes per day, systolic blood pressure, sex, and glucose highest in mean absolute log-odds attribution. The local analysis illustrated one high estimated probability (0.661) and a low estimated probability (0.016) for a positive observed case. These explanations are useful for inspecting model behavior and errors, but not for causal or treatment claims.

The software interface translates model output into a percentage and demo band, with a gauge and general guidance. This communication layer makes the system tangible while increasing the responsibility to prevent over-interpretation. The output should be described as a model estimate from an experimental dataset, not a personalized clinical prognosis.

**Table 5. Project results at a glance**

| Dimension | Result |
|---|---|
| Dataset size | 4,238 rows; 15 predictors; one binary target |
| Positive class | 644 / 4,238 (15.20%) |
| Missingness | 645 cells (0.95% overall); glucose largest (9.16% of rows) |
| Holdout | 848 rows; stratified 80/20; random state 42 |
| Selected model | Logistic Regression pipeline |
| Best ROC AUC | 0.6995 on the single holdout |
| Highest recall among candidates | XGBoost, 0.116 at threshold 0.5 |
| Highest mean absolute SHAP | Age, 0.4917 log-odds contribution magnitude |
| API response | `risk_percentage`, `risk_level` |
| Risk categories | Demo-only cutoffs: <10%, 10–<20%, ≥20% |
| Frontend build | Not verified; Node.js/npm unavailable in the environment |

---

## 14. Limitations

### 14.1 Data limitations

The dataset has no committed data dictionary, authoritative provenance, recruitment details, time origin, follow-up description, censoring information, or outcome adjudication protocol. The binary outcome name alone does not establish the precise endpoint definition. Representativeness and currentness are unknown. Missingness is summarized but its mechanism is not investigated. The code treats every input as a numeric predictor; education’s category semantics and all measurement units require confirmation. No independent patient grouping or duplicate identity analysis is possible from the available fields.

### 14.2 Modeling limitations

The experiment uses one random split and no external validation. The test set is used both to compare/select the winning model and to report its metrics, which risks optimistic selection bias. No hyperparameter search, resampling confidence intervals, class weighting, threshold optimization, probability calibration, subgroup analysis, or decision-curve analysis is performed. The positive class is uncommon, and recall is poor for every model at the default threshold. The highest accuracy is close to the majority-class baseline and must not be presented as evidence of screening value.

### 14.3 Explanation limitations

SHAP outputs are model and background dependent. The global summaries aggregate attributions and do not establish causal importance, while local waterfalls explain only the score generated by the model. The selected model is linear on log-odds, so its explanation is conditioned on its feature coding, scaling, and imputation. Correlated measurements can make individual attributions unstable or ambiguous.

### 14.4 Software and deployment limitations

The pickle artifact is ignored by Git and is not included in the repository’s versioned source; a clean deployment must reproduce it or obtain a controlled artifact. Model loading is synchronous at application import. The project does not implement authentication, rate limiting, monitoring, audit logging, consent management, secure persistence controls, model/version metadata, or operational rollback. No frontend production build or browser test was performed because Node.js/npm were unavailable. API tests establish a local contract, not production readiness.

### 14.5 Clinical limitations

Risk bands were selected as demo thresholds and are not guideline cutoffs. The probability has not been calibrated or validated in a target population. The recommendations are generic, not personalized clinical care. No clinical stakeholder review, prospective evaluation, or human-factors study was performed. The software must not be used to diagnose disease, reassure a patient that they are safe, or make treatment decisions.

---

## 15. Ethical considerations

### 15.1 Safety and communication

A probability display can appear authoritative, especially when paired with a red/green gauge. A model score may create false reassurance or anxiety. The interface therefore labels the result educational, includes explicit non-diagnostic language, and recommends professional discussion rather than treatment actions. These safeguards reduce—but do not eliminate—misinterpretation. The user experience should be tested with intended users, including people with different levels of health and numerical literacy.

### 15.2 Bias and fairness

Aggregate performance can hide unequal error rates across groups. The dataset contains a binary `male` feature and limited socioeconomic representation through education, but it does not provide adequate variables to evaluate many protected or clinically relevant subgroups. No fairness analysis is possible from the current reported results. Adding demographic variables or collecting sensitive information would require clear purpose limitation, legal basis, consent, data minimization, and careful governance. Removing a sensitive attribute does not guarantee fairness because correlated variables may act as proxies.

### 15.3 Privacy and governance

The current interface sends entered values to the local API and does not persist them in application code. A production deployment must verify logging and hosting behavior, use transport encryption, minimize retained data, restrict access, document retention, and maintain incident response procedures. Health-related information may receive special legal protections depending on jurisdiction. Model files and training data also require access control, provenance tracking, versioning, and supply-chain review.

### 15.4 Human oversight and accountability

No score should replace clinician judgment or patient preference. Any future deployment would need named owners for model development, monitoring, user communication, and incident handling. Users should be able to understand the output’s intended use, limitations, and model version. Clinical escalation pathways and a process for correcting erroneous input must be available. Accountability cannot be delegated to an explanation algorithm.

### 15.5 Intended-use restriction

The prototype is appropriate for software demonstration, research development, and methodological discussion only. It is not established for screening, diagnosis, triage, treatment selection, or population health policy. Use outside this scope would require further evidence, regulatory and legal review, and clinical governance.

---

## 16. Conclusions

This project demonstrates a complete engineering path from tabular cardiovascular data to an exploratory analysis, four-model benchmark, SHAP explanations, a prediction API, and a responsive web form. Its strengths include explicit preprocessing inside pipelines, a reproducible stratified split, saved analysis figures, a feature-validated backend, and clear user-facing disclaimers.

On the single holdout, Logistic Regression has the highest ROC AUC at 0.6995, while XGBoost has the greatest recall (0.116) and F1 (0.166) at the default threshold. The recall of all models is poor, and accuracy is close to the majority-class baseline. The result is a baseline benchmark, not a clinically useful risk model. SHAP identifies age, cigarettes per day, systolic blood pressure, sex, and glucose as the largest contributors to this fitted Logistic Regression model, but these attributions are descriptive and non-causal.

The FastAPI and React components make the model accessible as a software demonstration. Their existence does not imply medical validation. Before any clinical or public deployment, the dataset provenance and outcome must be verified, performance must be independently assessed, risk estimates calibrated, clinically meaningful thresholds justified, subgroup behavior evaluated, and governance safeguards implemented.

---

## 17. Future work

The following work is recommended in priority order:

1. **Verify data provenance and target definition.** Obtain a formal codebook, original cohort reference, license, units, timing of predictors, event definition, and follow-up/censoring details.
2. **Establish a rigorous validation design.** Use repeated stratified cross-validation or nested cross-validation for model selection, then evaluate once on an independent temporal or external cohort.
3. **Strengthen imbalanced-outcome evaluation.** Report precision-recall curves, confusion matrices, sensitivity/specificity, confidence intervals, and operating points selected with clinical stakeholders.
4. **Assess calibration and utility.** Plot calibration, compute calibration intercept/slope and Brier score, recalibrate where justified, and perform decision-curve or net-benefit analysis.
5. **Improve preprocessing choices.** Compare complete-case analysis with multiple imputation or missingness-indicator strategies; investigate the missingness mechanism; encode education appropriately; audit ranges and logical constraints.
6. **Tune fairly and transparently.** Pre-register a search space, apply tuning only within training folds, compare against clinically established baselines, and report variability rather than a single best score.
7. **Evaluate equity and transportability.** If the data and governance permit, measure calibration and error rates across adequately powered subgroups, and test performance across institutions, time periods, and demographic settings.
8. **Improve explainability practice.** Examine explanation stability across resamples and correlated-feature handling; include uncertainty and counterfactual caveats; obtain clinical review of explanation displays.
9. **Harden software.** Pin environment dependencies, version the model and feature schema, automate tests, include health checks and observability, secure deployment, and add API contract and browser-based UI tests.
10. **Conduct human-factors and clinical studies.** Assess comprehension, automation bias, anxiety, accessibility, and whether the system improves decisions without causing harm.

---

## 18. References

1. World Health Organization. **Cardiovascular diseases (CVDs)**. Fact sheet. Updated 31 July 2025. https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-(cvds)
2. D’Agostino RB Sr, Vasan RS, Pencina MJ, et al. General cardiovascular risk profile for use in primary care: the Framingham Heart Study. *Circulation*. 2008;117(6):743–753. doi: [10.1161/CIRCULATIONAHA.107.699579](https://doi.org/10.1161/CIRCULATIONAHA.107.699579).
3. Wilson PWF, D’Agostino RB, Levy D, Belanger AM, Silbershatz H, Kannel WB. Prediction of coronary heart disease using risk factor categories. *Circulation*. 1998;97(18):1837–1847. doi: [10.1161/01.CIR.97.18.1837](https://doi.org/10.1161/01.CIR.97.18.1837).
4. Collins GS, Reitsma JB, Altman DG, Moons KGM. Transparent Reporting of a multivariable prediction model for Individual Prognosis Or Diagnosis (TRIPOD): the TRIPOD statement. *Annals of Internal Medicine*. 2015;162(1):55–63. doi: [10.7326/M14-0697](https://doi.org/10.7326/M14-0697).
5. Hosmer DW Jr, Lemeshow S, Sturdivant RX. *Applied Logistic Regression*. 3rd ed. Hoboken, NJ: Wiley; 2013.
6. Breiman L. Random forests. *Machine Learning*. 2001;45:5–32. doi: [10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324).
7. Friedman JH. Greedy function approximation: a gradient boosting machine. *The Annals of Statistics*. 2001;29(5):1189–1232. doi: [10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451).
8. Chen T, Guestrin C. XGBoost: A scalable tree boosting system. In: *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*. 2016:785–794. doi: [10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785).
9. Lundberg SM, Lee SI. A unified approach to interpreting model predictions. In: *Advances in Neural Information Processing Systems 30*. 2017. https://arxiv.org/abs/1705.07874.
10. World Health Organization. *Ethics and Governance of Artificial Intelligence for Health: WHO Guidance*. Geneva: WHO; 2021. https://www.who.int/publications/i/item/9789240029200.
11. Obermeyer Z, Powers B, Vogeli C, Mullainathan S. Dissecting racial bias in an algorithm used to manage the health of populations. *Science*. 2019;366(6464):447–453. doi: [10.1126/science.aax2342](https://doi.org/10.1126/science.aax2342).
12. Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*. 2011;12:2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html.
13. FastAPI. *FastAPI documentation*. https://fastapi.tiangolo.com/.
14. React. *React documentation*. https://react.dev/.
15. Steyerberg EW, Vickers AJ, Cook NR, et al. Assessing the performance of prediction models: a framework for traditional and novel measures. *Epidemiology*. 2010;21(1):128–138. doi: [10.1097/EDE.0b013e3181c30fb2](https://doi.org/10.1097/EDE.0b013e3181c30fb2).
16. Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. *BMC Medicine*. 2019;17:230. doi: [10.1186/s12916-019-1466-7](https://doi.org/10.1186/s12916-019-1466-7).
17. Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. *Medical Decision Making*. 2006;26(6):565–574. doi: [10.1177/0272989X06295361](https://doi.org/10.1177/0272989X06295361).

---

## Appendix A. Reproducibility and project artifacts

The report’s numerical results were transcribed from the checked-in analysis notebooks and their executed outputs. The principal artifacts are:

| Artifact | Role |
|---|---|
| `notebooks/eda.ipynb` | Data quality, missingness, class distribution, correlations, and distributions |
| `notebooks/modeling.ipynb` | Split, pipeline definitions, model comparison, figures, and model serialization |
| `notebooks/shap_explainability.ipynb` | Global feature importance and local SHAP explanations |
| `outputs/figures/ten_year_chd_distribution.png` | Outcome count visualization |
| `outputs/figures/numerical_variable_distributions.png` | Numerical feature histogram grid |
| `outputs/figures/correlation_matrix.png` | Pearson correlation heatmap |
| `outputs/figures/model_metric_comparison.png` | Metric comparison chart |
| `outputs/figures/model_roc_curves.png` | Holdout ROC curves |
| `outputs/figures/shap_global_importance.png` | Mean absolute SHAP ranking |
| `outputs/figures/shap_global_beeswarm.png` | Distribution and direction of global SHAP values |
| `outputs/figures/shap_local_highest_risk.png` | Local explanation for the maximum predicted holdout risk |
| `outputs/figures/shap_local_lowest_risk.png` | Local explanation for the minimum predicted holdout risk |
| `backend/app.py` | FastAPI model-serving endpoint |
| `frontend/src/App.jsx` and `frontend/src/styles.css` | React form, result view, gauge, and recommendations |

The model artifact `outputs/models/best_model.pkl` is excluded by repository ignore rules. Its generation is documented in the modeling notebook; reproducibility requires an environment compatible with the serialized scikit-learn and XGBoost versions. Exact package versions should be locked for a maintained research release.

## Appendix B. Interpretation of the risk bands

The interface maps the model’s probability to illustrative bands: **Low** below 10%, **Medium** from 10% to below 20%, and **High** at or above 20%. These cutoffs are software demonstration values. They are not derived from a clinical guideline, decision analysis, calibration study, or stakeholder consensus. They must not be interpreted as a diagnosis, as a threshold for medical treatment, or as equivalent to a validated clinical risk category.
