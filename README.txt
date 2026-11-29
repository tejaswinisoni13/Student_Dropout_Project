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

Files
  app.py                 Streamlit app (login, button navigation, 12 pages)
  pipeline.py            Preprocessing and K-Means (N_CLUSTERS = 2)
  analysis.py            Correlation, imbalance, classifiers, SHAP, run_dashboard_analysis()
  run_backend.py         Saves every table and plot for the report to outputs/<dataset>/
  robustness_checks.py   Row 159, redundant-feature and stability checks
  make_user.py           Creates an account entry (password hash) for .streamlit/secrets.toml
  test_backend_only.py   Backend + data checks
  test_edulens.py        UI checks (login, navigation, all 12 pages, roles)

Tests
  python test_backend_only.py     expect 41/41 passed
  python test_edulens.py          expect 56/56 passed (Streamlit AppTest, no browser needed)
  test_edulens.py cannot drive the file uploader, so it places the analysis in session state.
  Upload, the look of the button bar and file downloads still need one manual check in the browser.

Backend usage in the app (Correlation, Classifier Comparison and Explainability pages)
    from analysis import run_dashboard_analysis
    extra = run_dashboard_analysis(A["X_scaled"], A["df"]["kmeans_label"], A["features"], A["df"])
    A["extra"] = extra          # computed once per analysis run, then only displayed
  Keys: correlation, balance, classifiers, best, explanation, notes, errors, seconds, settings
  If extra["errors"] has a section name, the page shows a short message instead of the table.
