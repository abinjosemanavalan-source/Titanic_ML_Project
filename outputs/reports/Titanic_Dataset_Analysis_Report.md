# Titanic Survival Prediction – Dataset Analysis Report

**Prepared for:** Beginner Machine Learning Engineer (First Kaggle Project)  
**Dataset:** Titanic – Machine Learning from Disaster (`train.csv`, `test.csv`, `gender_submission.csv`)  
**Scope:** Phases 1–8 (Dataset Inspection, Data Understanding, EDA, Data Quality, ML Preparation, Feature Engineering, Model Recommendation, Final Report). *No final model has been trained yet, and original Kaggle files have not been modified.*

---

## 1. Project Overview

The **Titanic – Machine Learning from Disaster** competition is a classic **binary classification** problem. The goal is to predict whether a passenger survived (`Survived = 1`) or did not survive (`Survived = 0`) the 1912 Titanic shipwreck using passenger demographic, ticket, and family information.

In Machine Learning, this is called **supervised learning**:
- We learn patterns from labeled historical data (`train.csv`, where we know `Survived`).
- We then use our trained model to predict `Survived` for unseen passengers (`test.csv`, where `Survived` is hidden).

---

## 2. Dataset Information

### 2.1 Files in the Project Folder
| File Name | Format | Size (Bytes) | Rows | Columns | Duplicate Rows | Purpose |
|---|---|---:|---:|---:|---:|---|
| `train.csv` | CSV | 61,194 | 891 | 12 | 0 | Training data with passenger features and known `Survived` labels |
| `test.csv` | CSV | 28,629 | 418 | 11 | 0 | Test data for Kaggle submission (same features minus `Survived`) |
| `gender_submission.csv` | CSV | 3,258 | 418 | 2 | 0 | Example Kaggle submission file (predicts all females survive, all males do not) |
| `titanic-tutorial.ipynb` | Jupyter Notebook | 24,009 | — | — | — | Reference tutorial notebook in the workspace |

### 2.2 Column Data Types & Feature Classification (`train.csv`)
| Column | Data Type | Feature Category | Non-Null Count | Missing Count (%) | Unique Values |
|---|---|---|---:|---:|---:|
| `PassengerId` | `int64` | Identifier | 891 | 0 (0.00%) | 891 |
| `Survived` | `int64` | Target (Binary) | 891 | 0 (0.00%) | 2 (`0`, `1`) |
| `Pclass` | `int64` | Categorical (Ordinal) | 891 | 0 (0.00%) | 3 (`1`, `2`, `3`) |
| `Name` | `str` | Text / High Cardinality | 891 | 0 (0.00%) | 891 |
| `Sex` | `str` | Categorical (Nominal) | 891 | 0 (0.00%) | 2 (`male`, `female`) |
| `Age` | `float64` | Numerical (Continuous) | 714 | 177 (19.87%) | 88 |
| `SibSp` | `int64` | Numerical (Discrete) | 891 | 0 (0.00%) | 7 |
| `Parch` | `int64` | Numerical (Discrete) | 891 | 0 (0.00%) | 7 |
| `Ticket` | `str` | Text / High Cardinality | 891 | 0 (0.00%) | 681 |
| `Fare` | `float64` | Numerical (Continuous) | 891 | 0 (0.00%) | 248 |
| `Cabin` | `str` | Text / High Cardinality | 204 | 687 (77.10%) | 147 |
| `Embarked` | `str` | Categorical (Nominal) | 889 | 2 (0.22%) | 3 (`S`, `C`, `Q`) |

---

## 3. Feature Explanations (Beginner-Friendly)

1. **`PassengerId`**: A sequential ID number (`1` to `891` in train, `892` to `1309` in test).
   - *Influence on survival?* None. It is just a row number.
   - *Useful for prediction?* No — drop before training (keep only for building the final Kaggle submission file).
2. **`Survived`**: Our **target variable** (`0` = Did not survive, `1` = Survived).
3. **`Pclass`**: Ticket class (`1` = 1st Class / Upper, `2` = 2nd Class / Middle, `3` = 3rd Class / Lower).
   - *Influence on survival?* Strong. 1st-class passengers had better cabin locations near lifeboats and higher priority.
   - *Preprocessing:* Already numeric (`1, 2, 3`), though treating it as categorical/ordinal works well.
4. **`Name`**: Full name of the passenger, including social title (e.g., `Mr.`, `Mrs.`, `Miss.`, `Master.`).
   - *Influence on survival?* Raw name is unique per person and not useful directly, **but** the extracted **Title** carries strong signal about age, gender, and social status.
   - *Preprocessing:* Extract `Title`, then drop raw `Name`.
5. **`Sex`**: Gender (`male` or `female`).
   - *Influence on survival?* Very strong due to the "women and children first" evacuation protocol.
   - *Preprocessing:* Must be encoded into numbers (e.g., `female = 1, male = 0` or One-Hot Encoding).
6. **`Age`**: Passenger age in years (fractional values like `0.42` represent infants under 1 year old).
   - *Influence on survival?* Moderate-to-strong, especially for young children who had higher survival rates.
   - *Preprocessing:* Impute 177 missing values in `train.csv` (and 86 in `test.csv`).
7. **`SibSp`**: Number of siblings or spouses traveling with the passenger (`0` to `8`).
   - *Influence on survival?* Moderate; best used combined with `Parch` to measure total family size.
8. **`Parch`**: Number of parents or children traveling with the passenger (`0` to `6` in train, up to `9` in test).
   - *Influence on survival?* Moderate; best combined with `SibSp`.
9. **`Ticket`**: Alphanumeric ticket code (`681` unique values in `train.csv`).
   - *Influence on survival?* Raw ticket text is noisy, but shared ticket numbers indicate people traveling together (families or groups).
   - *Preprocessing:* Optionally extract `TicketGroupSize`, otherwise drop raw `Ticket`.
10. **`Fare`**: Amount paid for the ticket in British pounds (`0.00` to `512.33`).
    - *Influence on survival?* Strong; higher fares correlate with 1st-class cabins and higher survival.
    - *Preprocessing:* Impute 1 missing value in `test.csv`; consider log transformation (`log1p`) for linear models because `Fare` is heavily right-skewed.
11. **`Cabin`**: Cabin identifier (e.g., `C85`, `E46`).
    - *Influence on survival?* Having a recorded cabin strongly correlates with 1st/2nd class and higher survival. The first letter indicates the ship's **Deck**.
    - *Preprocessing:* Too many missing values (`77.10%` in train) to use raw values; extract `Deck` (with `"Unknown"` for missing) or a binary `HasCabin` flag.
12. **`Embarked`**: Port where the passenger boarded (`S` = Southampton, `C` = Cherbourg, `Q` = Queenstown).
    - *Influence on survival?* Moderate (passengers from Cherbourg were more likely to be in 1st class).
    - *Preprocessing:* Impute 2 missing values in `train.csv` with the mode (`S`), then One-Hot Encode.

---

## 4. Data Quality Findings

| Check | `train.csv` Result | `test.csv` Result | Assessment & Recommendation |
|---|---|---|---|
| **Duplicate Rows** | 0 exact duplicates | 0 exact duplicates | Clean; no deduplication needed. |
| **Duplicate IDs / Names** | 0 duplicate `PassengerId` or `Name` | 0 duplicate `PassengerId` or `Name` | Clean; each row is a distinct passenger. |
| **Target Class Balance** | `0`: 549 (61.62%), `1`: 342 (38.38%) | N/A | Mildly imbalanced (~62/38), not severe. Use **stratified** train/validation splitting. |
| **Outliers (`Fare`)** | 116 IQR outliers (13.02%), max = `512.33` | Max = `512.33` | Valid luxury/group tickets, not errors. Use median/IQR-robust methods or `log1p(Fare)` for linear models. |
| **Outliers (`Age`)** | 11 IQR outliers (1.54%), max = `80.0` | Max = `76.0` | Valid elderly passengers. Keep as-is. |
| **Zero `Fare` Values** | 15 rows with `Fare = 0.0` | 2 rows with `Fare = 0.0` | Likely crew/complimentary tickets or missingness encoded as 0. Keep or flag; do not blindly delete. |
| **Fractional `Age < 1`** | 7 infants (e.g., `0.42`, `0.67`, `0.75`, `0.83`, `0.92`) | Min = `0.17` | Valid representation of babies under 1 year old. Keep as-is. |
| **Data Leakage Risk** | High risk if `test.csv` is used during imputation/scaling/encoding | — | **Never** compute medians, modes, scalers, or group counts using `test.csv` or before train/val split. |

---

## 5. Missing Value Analysis

See `outputs/missing_values_report.csv` and `outputs/graphs/09_missing_values.png`.

| Column | `train.csv` Missing | `train.csv` % | `test.csv` Missing | `test.csv` % | Recommended Strategy |
|---|---:|---:|---:|---:|---|
| `Cabin` | 687 | 77.10% | 327 | 78.23% | Do not drop rows; extract `Deck` (with `"Unknown"`) or `HasCabin` (`0`/`1`). |
| `Age` | 177 | 19.87% | 86 | 20.57% | Impute using **median Age** (ideally grouped by `Title` + `Pclass` learned on training data only) + optional `Age_is_missing` flag. |
| `Embarked` | 2 | 0.22% | 0 | 0.00% | Impute with **most frequent value (mode = `'S'`)** learned on training data. |
| `Fare` | 0 | 0.00% | 1 | 0.24% | Impute with **median Fare** (ideally by `Pclass` learned on training data). |

---

## 6. Exploratory Data Analysis (EDA)

All 9 visualizations are saved in `outputs/graphs/`:

1. **Overall Survival (`01_survival_distribution.png`):** Out of 891 passengers in `train.csv`, **342 (38.38%) survived** and **549 (61.62%) did not survive**.
2. **Sex (`02_survival_by_sex.png`):** **74.20%** of females survived (233 / 314) compared to only **18.89%** of males (109 / 577). `Sex` is the single strongest predictor.
3. **Passenger Class (`03_survival_by_pclass.png`):** Survival drops sharply with class: **1st Class: 62.96%** (136 / 216), **2nd Class: 47.28%** (87 / 184), **3rd Class: 24.24%** (119 / 491).
4. **Age Groups (`04_survival_by_age_group.png`):** Among 714 passengers with known ages, **Children (0–12) had the highest survival rate at 57.97%** (40 / 69), Teens (13–18) at 42.86%, Adults (36–60) at 40.00%, Young Adults (19–35) at 38.27%, and Seniors (60+) at 22.73%.
5. **Ticket Fare (`05_survival_by_fare.png`):** Survival increases steadily across fare quartiles: **Q1 (Lowest): 19.73%**, **Q2: 30.36%**, **Q3: 45.50%**, **Q4 (Highest): 58.11%**.
6. **Embarkation Port (`06_survival_by_embarked.png`):** Cherbourg (`C`) passengers had the highest survival at **55.36%** (93 / 168), followed by Queenstown (`Q`) at **38.96%** (30 / 77), and Southampton (`S`) at **33.70%** (217 / 644). (The 2 passengers with missing `Embarked` both survived.)
7. **Family Size (`07_survival_by_family_size.png`):**
   - Traveling **alone** (`FamilySize = 1`): **30.35%** survival (163 / 537).
   - Traveling in **small families** (`FamilySize` 2–4): **55.28%–72.41%** survival (peaking at `FamilySize = 4` with 72.41%).
   - Traveling in **large families** (`FamilySize >= 5`): survival drops sharply to **0%–33.33%**.
8. **Correlation Heatmap (`08_correlation_heatmap.png`):**
   - `Survived` correlates negatively with `Pclass` (`r = -0.34`) and positively with `Fare` (`r = +0.26`).
   - `Pclass` and `Fare` are strongly negatively correlated (`r = -0.55`).
9. **Missing Values (`09_missing_values.png`):** Highlights `Cabin` (~77–78% missing), `Age` (~20% missing), `Embarked` (0.22% in train), and `Fare` (0.24% in test).

---

## 7. Important Patterns Discovered

- **"Women and Children First"**: `Sex` and `Age` (especially young children) strongly separate survivors from non-survivors.
- **Socioeconomic Status Matters**: Higher `Pclass` and higher `Fare` gave substantially better survival odds.
- **Sweet Spot for Family Size**: Small families (2–4 members) survived at much higher rates than solo travelers or very large families (5+ members).
- **Missingness Itself Carries Information**: Passengers with a recorded `Cabin` (`Deck != Unknown`) survived at much higher rates (~47%–76% across major decks) than those with missing `Cabin` (29.99%).

---

## 8. Feature Engineering & Selection Recommendations

We evaluated five candidate engineered features on `train.csv`:

| Engineered Feature | How It's Built | Observed Signal in `train.csv` | Recommendation |
|---|---|---|---|
| **`Title`** | Extracted from `Name` (e.g., `Mr`, `Miss`, `Mrs`, `Master`, rare titles grouped) | `Mrs`: **79.20%**, `Miss`: **69.78%**, `Master`: **57.50%**, `Mr`: **15.67%** | **KEEP** — captures both gender and age/status; helps impute `Age` accurately. |
| **`FamilySize`** | `SibSp + Parch + 1` | Size 2–4: **55%–72%** survival vs Size 1: **30.35%** vs Size 5+: **0%–33%** | **KEEP** — captures non-linear family survival pattern cleanly. |
| **`IsAlone`** | `1` if `FamilySize == 1` else `0` | Alone: **30.35%** vs With Family: **50.56%** | **KEEP** — simple, low-noise binary signal. |
| **`Deck`** (or `HasCabin`) | First letter of `Cabin` (`Unknown` if missing) | `Unknown`: **29.99%** vs `B/D/E`: **74%–76%**, `C`: **59.32%** | **KEEP** (or use `HasCabin` to avoid sparse rare decks like `T`). |
| **`TicketGroupSize`** | Count of passengers sharing the same `Ticket` | Size 2–3: **57%–70%** vs Size 1: **29.80%** | **OPTIONAL** — useful, but must be computed carefully without test leakage; `FamilySize` covers much of this signal. |

**Features to Drop Before Modeling:** `PassengerId`, raw `Name`, raw `Ticket`, raw `Cabin`.

---

## 9. Data Preprocessing Recommendations (ML Pipeline)

To prevent **data leakage**, all preprocessing statistics (medians, modes, encoders, scalers) must be fit **only on the training split** inside a `scikit-learn` `Pipeline` / `ColumnTransformer`:

1. **Train-Validation Split First**: Use `StratifiedKFold` (e.g., 5-fold cross-validation) or `train_test_split(..., stratify=y, test_size=0.2, random_state=42)` so the 38.4% survival ratio is preserved in every split.
2. **Feature Engineering**: Create `Title` (grouping rare titles into `"Rare"`), `FamilySize`, `IsAlone`, and `HasCabin` / `Deck`.
3. **Missing Value Imputation**:
   - `Age`: Median imputation (optionally grouped by `Title` & `Pclass` learned on train fold) + `Age_is_missing` indicator.
   - `Embarked`: Most frequent (`SimpleImputer(strategy="most_frequent")`).
   - `Fare`: Median (`SimpleImputer(strategy="median")`).
4. **Categorical Encoding**: Use `OneHotEncoder(handle_unknown="ignore")` for `Sex`, `Embarked`, `Title`, `Deck`, and `Pclass`.
5. **Numerical Scaling**: Use `StandardScaler` on `Age`, `Fare` (or `log1p(Fare)`), and `FamilySize` — **required** for Logistic Regression, optional for tree-based models.

---

## 10. Recommended ML Algorithms

| Algorithm | How It Works (Simple) | Advantages | Disadvantages |
|---|---|---|---|
| **1. Logistic Regression** | Learns a weighted linear combination of features to output survival probability. | Fast, easy to interpret (feature weights), great baseline, less prone to overfitting. | Assumes linear relationships; requires feature scaling and one-hot encoding; misses complex interactions unless engineered. |
| **2. Decision Tree** | Splits passengers step-by-step using yes/no rules (e.g., `Sex == female?`). | Very intuitive to visualize, handles non-linear patterns and interactions naturally, no scaling needed. | Easily **overfits** the training data if tree depth is not limited (`max_depth`). |
| **3. Random Forest** | Trains many Decision Trees on random subsets of data/features and averages their votes. | High accuracy, handles non-linear patterns & interactions well, much less overfitting than a single tree, no scaling needed. | Harder to interpret than a single tree; slightly slower than Logistic Regression (still very fast on 891 rows). |

**Best Starting Model:**
1. Start with **Logistic Regression** as your **simple, clean baseline** to verify your pipeline and cross-validation score.
2. Then move to **Random Forest** as your **primary model** — it typically achieves the strongest beginner performance on the Titanic dataset with minimal tuning.

---

## 11. Proposed Model Development Workflow

1. **Set up Cross-Validation**: Use 5-fold `StratifiedKFold` on `train.csv`.
2. **Build Preprocessing Pipeline**: Combine imputation, encoding, and scaling in `ColumnTransformer`.
3. **Train Baseline Model**: Fit Logistic Regression and record mean CV accuracy.
4. **Add Engineered Features**: Add `Title`, `FamilySize`, `IsAlone`, `HasCabin` and verify CV score improves.
5. **Train & Compare Tree Models**: Evaluate Decision Tree and Random Forest using the same CV folds.
6. **Tune Hyperparameters**: Lightly tune Random Forest (`n_estimators`, `max_depth`, `min_samples_leaf`) using `GridSearchCV`.
7. **Generate Submission**: Retrain the best pipeline on all 891 `train.csv` rows, predict on `test.csv`, and save `submission.csv` (`PassengerId`, `Survived`) for Kaggle.

