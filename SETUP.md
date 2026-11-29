# EduLens setup

## What you get
EduLens groups students into **2 tiers** (High-Performing and At-Risk) with K-Means (K = 2).
The intervention list contains every At-Risk student plus every student with Grade F.
Tiers are relative to the class; they support faculty decisions and do not predict outcomes.

## Folder structure
```
edulens/
├── app.py                      # Streamlit app (login, 12 pages)
├── pipeline.py                 # preprocessing + K-Means (N_CLUSTERS = 2)
├── analysis.py                 # correlation, imbalance, classifiers, SHAP
├── run_backend.py              # saves all tables/plots to outputs/
├── robustness_checks.py        # row 159, redundant features, stability
├── make_user.py                # creates a password hash for a new account
├── requirements.txt
├── test_backend_only.py        # backend checks (expect 41/41)
├── test_edulens.py             # UI checks (expect 56/56)
├── Mtechlabeldataset_sample.csv, xAPI-Edu-Data_sample.csv
├── .gitignore                  # keeps secrets.toml and .venv out of GitHub
└── .streamlit/
    ├── config.toml             # theme
    └── secrets.toml            # YOUR real accounts - never commit it
```

## Pages (12)
Navigation is a row of buttons at the top; upload and **Run Analysis** are in the sidebar.

| # | Page | Purpose |
|---|------|---------|
| 1 | Data Validation | File checks, preview, processing details |
| 2 | Class Overview | Quick summary of the class |
| 3 | Performance | Grades, scores, engagement indicators |
| 4 | At-Risk Students | Students needing attention |
| 5 | Cluster Analysis | How students were grouped |
| 6 | Model Evaluation | Clustering quality |
| 7 | Correlation Analysis | Pearson / Spearman between indicators |
| 8 | Classifier Comparison | Models that learn the groups |
| 9 | Explainability | Indicators that define the groups (SHAP) |
| 10 | Indicator Summary | Indicators compared across groups |
| 11 | Student Details | One student's profile |
| 12 | Export Reports | CSV downloads |

## Roles
| Role | Pages | Downloads |
|---|---|---|
| Faculty Member | all 12 | student results, intervention list, class summary |
| Course Coordinator | all 12 | intervention list and class summary only |

An account can sign in only under roles listed in its `roles = [...]`. Permissions live in the `ROLES` dictionary at the top of app.py.

## Create a login
1. `python make_user.py` (username, display name, role numbers, password of at least 10 characters, typed twice, hidden).
2. Paste the printed `[edulens.users.<name>]` block into `.streamlit/secrets.toml`. One block per account; delete a block to remove an account.
3. Keep `.streamlit/secrets.toml` out of git (listed in `.gitignore`).

Only a salted PBKDF2-SHA256 hash (600,000 iterations) is stored. On Streamlit Community Cloud, paste the same TOML into the app's *Secrets* box.

## Run and test
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt     # includes shap, imbalanced-learn, matplotlib
streamlit run app.py
python test_backend_only.py         # expect 41/41 passed
python test_edulens.py              # expect 56/56 passed
python run_backend.py               # tables and plots for the report -> outputs/
python robustness_checks.py         # stability and row-159 checks -> outputs/robustness/
```
Minimum 4 student records (K = 2 needs more than 2); 30 or more recommended.

## Limits to know about
- Sessions last for the browser session only: refreshing or closing the browser signs the user out.
- The 5-failed-attempts lock (30 s) is per browser session, not server-wide rate limiting. Use HTTPS if exposed beyond the college network.
- There is no password-reset screen; generate a new hash with make_user.py.
- Classifier scores reflect how learnable the K-Means groups are, not independent prediction.
