EduLens: Student Performance & Dropout Analytics
================================================

What it does
  Upload a class CSV (Academic Records "MTech" or Classroom Engagement "xAPI"), press
  Run Analysis, and get a class overview, two risk tiers and an intervention list.
  K-Means uses K = 2, so every student is placed in one of 2 tiers:
      High-Performing   and   At-Risk
  (K = 2 gave the most stable clusters, see robustness_checks.py.)
  Intervention list = every student in the At-Risk tier OR with Grade F.
  Tiers are relative to the class and support faculty decisions; they do not predict outcomes.

Pages (12, shown as a row of buttons at the top; upload and Run Analysis are in the sidebar)
   1. Data Validation        File checks, preview and processing details
   2. Class Overview         Quick summary of the class
   3. Performance            Grades, scores and engagement indicators
   4. At-Risk Students       Students needing attention (filterable list)
   5. Cluster Analysis       How students were grouped
   6. Model Evaluation       Clustering quality (Silhouette, Davies-Bouldin, Calinski-Harabasz)
   7. Correlation Analysis   Pearson and Spearman between indicators
   8. Classifier Comparison  Five models that learn the groups, with imbalance handling
   9. Explainability         Which indicators define the groups (SHAP)
  10. Indicator Summary      Indicators compared across tiers or grades
  11. Student Details        One student's profile
  12. Export Reports         CSV downloads (student results, intervention list, class summary)
  Both roles (Faculty Member, Course Coordinator) see all 12 pages. Faculty may download all
  three files; Course Coordinator may download the intervention list and class summary only.

UCI student dropout data (real outcome prediction, separate from K-Means)
  Upload data/student_outcomes.csv (UCI "Predict Students' Dropout and Academic Success", semicolon-separated,
  37 columns incl. Target) and press Run Analysis. The app then shows 4 pages instead of the 12 K-Means pages:
      Student Table      every student, predicted outcome, dropout chance; click a row to open the profile
      Student Profile    one student: predicted outcome, chance of each outcome, where the student stands, details
      Model Performance  cross-validation, hold-out test, confusion matrix, most important columns, limitations
      Data Validation    file checks, outcome counts, which columns each prediction uses
  Two predictions are made for every student, each by a model that did not train on that student:
      At admission (strict)   22 admission columns. Debtor and Tuition fees up to date are NOT used (they can
                              change after admission). Hold-out macro-F1 0.537.
      After the 1st semester  admission columns + the six 1st-semester columns. Hold-out macro-F1 0.658.
  Second-semester columns are never used or shown. K-Means tiers are not used for this file.
  The first Run Analysis trains the models (about 1 to 3 minutes) and saves them to outputs/outcome_model/; the same
  file later loads in a second. `python outcome_model.py data/student_outcomes.csv` does the same from the command
  line (add --extended for the optional "after registration" scenario that also uses Debtor and Tuition fees).

Files
  app.py                 Streamlit app (login, button navigation, 12 pages; hands UCI files to uci_dashboard.py)
  uci_dashboard.py       The 4 UCI pages and the glue that runs / loads the outcome model
  outcome_model.py       Supervised Dropout / Enrolled / Graduate prediction (cross-validation, hold-out, importance)
  pipeline.py            Preprocessing and K-Means (N_CLUSTERS = 2)
  analysis.py            Correlation, imbalance, classifiers, SHAP, run_dashboard_analysis()
  run_backend.py         Saves every table and plot for the report to outputs/<dataset>/
  robustness_checks.py   Row 159, redundant-feature and stability checks
  make_user.py           Creates an account entry (password hash) for .streamlit/secrets.toml
  test_backend_only.py   Backend + data checks
  test_edulens.py        UI checks (login, navigation, all 12 pages, roles)
  test_outcome_model.py  Outcome model checks (leakage guard, strict early set, CV / hold-out separation)
  test_uci_dashboard.py  UCI file reading, student table, profile, click-through, all 4 pages

Tests
  python test_backend_only.py     expect 41/41 passed
  python test_edulens.py          expect 56/56 passed (Streamlit AppTest, no browser needed)
  python test_outcome_model.py    expect all checks PASS (a few minutes)
  python test_uci_dashboard.py    expect all checks PASS (about 2 minutes)
  test_edulens.py cannot drive the file uploader, so it places the analysis in session state.
  Upload, the look of the button bar and file downloads still need one manual check in the browser.

Backend usage in the app (Correlation, Classifier Comparison and Explainability pages)
    from analysis import run_dashboard_analysis
    extra = run_dashboard_analysis(A["X_scaled"], A["df"]["kmeans_label"], A["features"], A["df"])
    A["extra"] = extra          # computed once per analysis run, then only displayed
  Keys: correlation, balance, classifiers, best, explanation, notes, errors, seconds, settings
  If extra["errors"] has a section name, the page shows a short message instead of the table.

