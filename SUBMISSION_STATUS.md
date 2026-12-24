# Submission status — Drug Discovery BBBP

## Included
- Expanded training notebook with the supplied course-relevant classifiers: Logistic Regression, GaussianNB, MultinomialNB, BernoulliNB, Decision Tree, and SVM.
- Additional models: KNN, Random Forest, Extra Trees, AdaBoost, Gradient Boosting, HistGradientBoosting.
- Scaffold-aware split and cross-validation, leakage-safe preprocessing, imbalance handling, GridSearchCV, evaluation, and pipeline export code.
- Streamlit GUI source, README, requirements.

## Must be completed on the project runtime before submission
1. Run the entire expanded notebook from a fresh runtime. The notebook outputs have been cleared after adding MultinomialNB, BernoulliNB, and Extra Trees; old output tables are not valid evidence for the expanded model set.
2. Verify all 11 baseline models run successfully and inspect their fresh results.
3. Verify GridSearchCV completes for the top three models selected from training cross-validation.
4. Verify the held-out test metrics and scaffold overlap.
5. Generate `bbbp_best_model_pipeline.joblib` from the final notebook cell and place it beside `app.py`.
6. Run `streamlit run app.py` and test valid, invalid, and empty SMILES inputs.

## Not included by request
- Cover sheet (the team will print and complete the university form separately).
- GitHub repository history/contribution evidence (the team reports this is already uploaded).

## Bonus caution
- GUI bonus: the application source is included, but the GUI is not operational until the fitted `.joblib` artifact is generated and the app is run-tested.
- Newer-model bonus: HistGradientBoosting and Extra Trees are included as candidates. The instructor/TA determines whether they satisfy the course's bonus interpretation.
- No honest review can guarantee a 100% grade or bonus award.
