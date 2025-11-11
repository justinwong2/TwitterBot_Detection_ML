# Twitter Bot Detection using RoBERTa & XGBoost Ensemble

A machine learning project for identifying bot accounts on Twitter, achieving **94.66% AUC**.

**Task**: Binary classification to distinguish between human accounts (0) and bot accounts (1)

## Dataset

- **Training**: 26,206 Twitter accounts (balanced mix of bots and humans)
- **Test**: 11,232 Twitter accounts
- **Final Predictions**: 3,287 predicted bots (29.3% of test set)

## Key Results

- **Mean Cross-Validation AUC**: **0.9466 ± 0.0027** (94.66%)

## Technical Approach

### 1. Two-Stage Ensemble Architecture

**Stage 1: Deep Learning Text Classification**
- Fine-tuned Cardiff NLP Twitter-RoBERTa-base for user description analysis
- 5-fold stratified cross-validation for robust training
- Out-of-fold (OOF) predictions to prevent data leakage
- **Mean Fold AUC**: 0.8224 ± 0.0057

**Stage 2: Gradient Boosting Classification**
- XGBoost with GridSearchCV optimization across 162 hyperparameter combinations
- Integrates RoBERTa text scores with 67 engineered features
- **Optimal hyperparameters**: 300 estimators, max depth 8, learning rate 0.05

### 2. Advanced Feature Engineering (68 Total Features)

Engineered domain-specific features that capture bot behavioral patterns:

**Behavioral Ratio Features**
- **followers_friends_ratio**: Asymmetric follow patterns (common in bots)
- **followers_statuses_ratio**: Engagement quality indicator
- **favourites_per_day**: Activity pattern analysis

**Time-Based Features**
- **account_age_days**: Account maturity
- **average_tweets_per_day**: Tweet frequency patterns

**Text Analysis Features** (via Twitter-RoBERTa)
- **description_score**: Bot probability from fine-tuned transformer (0-1)
- **description_characters**: Profile description length
- **has_description**: Profile completeness indicator

**Categorical Encodings**
- 48 one-hot encoded languages (e.g., lang_en, lang_es, lang_pt)
- 67+ one-hot encoded geographic locations after cleaning

**Original Twitter Metadata**
- Profile settings: default_profile, default_profile_image, verified
- Social metrics: followers_count, friends_count, statuses_count, favourites_count

### 3. Data Preprocessing & Cleaning

**Text Normalization**
- URL standardization (→ "http")
- Mention replacement (→ "@user")
- Lowercase conversion and whitespace normalization

**Geographic Data Standardization**
- Comprehensive mapping of 100+ location variants (US states/cities, countries)
- Standardization of unknown/invalid locations → "unknown"

### 4. Machine Learning Pipeline

```
Data Loading → Text Cleaning → Feature Engineering → RoBERTa Fine-tuning →
Feature Scaling → XGBoost GridSearch → Model Training → Validation → Predictions
```

- **Cross-validation**: Stratified 5-fold to maintain class balance
- **Optimization**: GridSearchCV with AUC-ROC scoring
- **Validation**: Out-of-fold predictions for unbiased RoBERTa feature integration

## Tech Stack

**Deep Learning & NLP**
- PyTorch (CUDA 12.8 support)
- HuggingFace Transformers (RoBERTa fine-tuning)
- Datasets & Accelerate (efficient data loading)

**Machine Learning**
- XGBoost (histogram tree method)
- scikit-learn (preprocessing, metrics, cross-validation)
- imbalanced-learn (class imbalance handling)
- optuna (hyperparameter optimization)
- pandas, numpy, scipy (data manipulation)

**Experiment Tracking**
- MLflow (model management and tracking)

**Visualization**
- matplotlib, seaborn, plotly

---

**Author**: Student ID e1121317 | BT4012 Fraud Analytics Kaggle Competition 1
