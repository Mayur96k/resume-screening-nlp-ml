# 📄 Résumé Screening with NLP & Machine Learning

**Classifies a résumé into one of 25 job categories using TF-IDF features and a Linear SVM, with an interactive Streamlit app for recruiters.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Linear%20SVM-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Accuracy](https://img.shields.io/badge/CV%20accuracy-87%25-1baf7a)

![Résumé screening app](docs/images/app_screenshot.png)

> [!NOTE]
> All data used in this project is **publicly available** (a public Kaggle résumé dataset). No real candidate data is included in this repository.

---

## 📌 Problem

Recruiters often receive hundreds of résumés for a single opening, and sorting them by role by hand is slow and inconsistent. This project automates the first triage step: given the text of a résumé, it predicts the **job category** it best fits (e.g. *Java Developer*, *Data Science*, *HR*, *Civil Engineer*) and shows the top matches, so recruiters can route applications to the right hiring team faster.

*Originally built as my CDAC (Centre for Development of Advanced Computing) final project; rebuilt with a reproducible training pipeline and a rigorous evaluation.*

## ✨ Features

- **Paste text or upload a PDF/TXT** résumé
- **Top-3 job categories** with match scores
- **One reusable pipeline** (text cleaning, TF-IDF, classifier) shared by training and the app
- **Reproducible training** script with model comparison, metrics and charts
- **Automated tests** for text cleaning and model predictions

## 📊 Results

| Model | Accuracy | Macro-F1 |
|---|---|---|
| **Linear SVM** (selected) | **87 %** ± 4 % | **0.84** |
| Logistic Regression | 83 % ± 7 % | 0.76 |
| Complement Naive Bayes | 80 % ± 5 % | 0.73 |
| K-Nearest Neighbors | 75 % ± 8 % | 0.67 |

*3-fold stratified cross-validation on 166 unique résumés. Full results in [`reports/`](reports/).*

![Model comparison](docs/images/model_comparison.png)

### Why the accuracy is 87 % and not 99 %

The public dataset has **962 rows but only 166 unique résumés**: **796 rows are exact duplicates**. If duplicates are kept, the same résumé lands in both the training and test sets and the model looks almost perfect (**99 %** in cross-validation), but that only measures memorisation. This project **removes duplicates before training**, so the 87 % reflects how the model performs on résumés it has never seen.

**Per-category results:** 14 of 25 categories are recognised perfectly. The hardest are *Web Designing*, *Testing* and *DevOps Engineer*, whose résumés share many skills with neighbouring IT roles and have only 4–7 unique examples each.

![Unique résumés per category](docs/images/category_distribution.png)

## 🏗️ How it works

```mermaid
flowchart LR
    A["Résumé<br/>text / PDF / TXT"] --> B["Cleaning<br/>URLs, punctuation,<br/>non-ASCII, lower-case"]
    B --> C["TF-IDF<br/>unigrams + bigrams<br/>sublinear tf, stop words"]
    C --> D["Linear SVM<br/>25 classes,<br/>balanced weights"]
    D --> E["Top-3 categories<br/>+ match scores"]
```

**Training** (`src/train.py`)
1. Load `UpdatedResumeDataSet.csv` and **remove duplicate résumés** (962 → 166).
2. Clean the text (`src/preprocessing.py`), the same function the app uses.
3. Compare four models with **stratified 3-fold cross-validation** (accuracy and macro-F1).
4. Fit the best model on all unique résumés and save one file: `models/resume_classifier.joblib`.
5. Write metrics (`reports/`) and charts (`docs/images/`).

**Prediction** (`app/streamlit_app.py`): loads the saved pipeline, cleans the input, and ranks the 25 categories.

## 🚀 Getting started

```bash
git clone https://github.com/Mayur96k/resume-screening-nlp-ml.git
cd resume-screening-nlp-ml
pip install -r requirements.txt

streamlit run app/streamlit_app.py     # open http://localhost:8501
```

The trained model is included, so the app works straight away.

**Retrain the model:** download the dataset (see [`data/README.md`](data/README.md)), then run:

```bash
python src/train.py   # trains, evaluates, saves model + reports + charts
pytest -q             # runs the tests
```

## 📁 Project structure

```
resume-screening-nlp-ml/
├── app/
│   └── streamlit_app.py          # recruiter-facing web app
├── src/
│   ├── preprocessing.py          # text cleaning (shared by training and app)
│   └── train.py                  # de-duplication, model comparison, training
├── models/
│   └── resume_classifier.joblib  # trained pipeline (TF-IDF + Linear SVM)
├── reports/                      # metrics.json, model comparison, per-category recall
├── notebooks/
│   └── 01_exploration_and_modelling.ipynb   # original exploration notebook
├── data/README.md                # how to get the dataset
├── docs/images/                  # screenshots and charts
├── tests/test_model.py
└── requirements.txt
```

## 🧰 Tech stack

**Python** · **scikit-learn** (TF-IDF, Linear SVM, cross-validation) · **pandas / NumPy** · **Streamlit** · **pypdf** · **Matplotlib** · **pytest**

## ⚠️ Limitations & responsible use

- Trained on a **small public dataset** (166 unique résumés, 3–13 per category), so results on real-world résumés will vary.
- It predicts a **category**, not candidate quality or job fit, and it does not read experience level, education or seniority.
- Screening tools can reproduce bias present in their training data. Use this as **decision support only**: a person should always review candidates.
- Scanned PDFs (images) contain no extractable text and cannot be classified.

## 🗺️ Roadmap

- [ ] Match a résumé against a **specific job description** (similarity score), not only a category
- [ ] Larger and more recent training data; transformer embeddings (e.g. sentence-transformers)
- [ ] Explain predictions by highlighting the most influential keywords
- [ ] Docker image and a hosted demo

## 👤 Author

**Mayur Jagtap**: Data & AI Engineer
[GitHub](https://github.com/Mayur96k) · mayurjagtap96k@gmail.com
