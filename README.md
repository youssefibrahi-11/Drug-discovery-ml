# Drug Discovery — BBBP Classification

## Project overview
Binary classification using the BBBP (Blood-Brain Barrier Penetration) dataset and RDKit molecular descriptors. Target `p_np`: `1` = BBB-penetrating; `0` = non-penetrating. This predicts the BBBP dataset label, not therapeutic effectiveness or clinical outcomes.

## Project files
- `BBBP_Drug_Discovery_Final_Executed.ipynb` — expanded notebook. Run all cells from a fresh runtime to regenerate current metrics and the model artifact.
- `app.py` — Streamlit app accepting SMILES and displaying molecular properties and the model prediction.
- `requirements.txt` — Python dependencies.
- `README.md` — setup and run instructions.
- `SUBMISSION_STATUS.md` — final pre-submission checks.

## Models included
Course-relevant classification algorithms represented in the supplied sections: Logistic Regression; Gaussian, Multinomial, and Bernoulli Naive Bayes; Decision Tree; and SVM. Additional comparisons: KNN, Random Forest, Extra Trees, AdaBoost, Gradient Boosting, and HistGradientBoosting.

MultinomialNB is preceded by MinMaxScaler to ensure non-negative inputs. BernoulliNB is preceded by Binarizer. Both transformations are inside the estimator pipeline, so they are fitted/applied within each cross-validation fold. The full notebook uses scaffold-aware splits and cross-validation.

## Newer-model bonus
HistGradientBoosting and Extra Trees are included as newer/additional ensemble approaches beyond a basic single decision tree. They are trained and evaluated in the notebook. Bonus acceptance is at the instructor/TA's discretion; no project file can guarantee the awarded mark.

## Setup
Use Python 3.10 or 3.11 recommended. From this folder:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
```

## Train and export model
1. Open `BBBP_Drug_Discovery_Final_Executed.ipynb` in Jupyter or Google Colab.
2. Ensure internet access for the dataset download, or place the course-approved `BBBP.csv` beside the notebook.
3. Restart the runtime and run every cell in order. The notebook outputs were cleared after adding the two Naive Bayes variants and Extra Trees; old results are deliberately not presented as new results.
4. Verify no errors, zero scaffold overlap, and review the fresh model-comparison, tuning, and final-test metrics.
5. The final notebook cell exports `bbbp_best_model_pipeline.joblib`. Copy that file into this folder beside `app.py`.

## Run GUI
The GUI requires the exported model file:

```bash
streamlit run app.py
```

The app generates the same RDKit descriptor names and reindexes them to the fitted pipeline's training feature names. Missing descriptor values are left as NaN for the fitted imputer. Test with valid input such as `CCO`, an invalid string, and blank input. The app reports model estimates only; it is not a clinical tool.

## Important data and evaluation notes
- BBBP has about two thousand compounds; acknowledge this is a modest-sized benchmark dataset relative to the requirement wording “large”.
- The negative-class recall in the previous executed version was notably lower than positive-class recall. Use the newly rerun results to discuss this limitation accurately.
- Never claim clinical validation or guaranteed real-world BBB penetration.
