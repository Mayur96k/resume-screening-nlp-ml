# Data

This project uses the public **`UpdatedResumeDataSet.csv`** résumé dataset from Kaggle (962 rows, 2 columns: `Category`, `Resume`, 25 job categories). It is widely mirrored on Kaggle and Hugging Face; search for the file name to download it.

1. Download `UpdatedResumeDataSet.csv`.
2. Place it in this folder: `data/UpdatedResumeDataSet.csv`.
3. Run `python src/train.py`.

The CSV is not committed to the repository (see `.gitignore`).

> **Data quality note:** only **166 of the 962 rows are unique résumés**; the rest are exact duplicates. `src/train.py` removes them before training so that evaluation is not inflated by the same résumé appearing in both training and test folds.
