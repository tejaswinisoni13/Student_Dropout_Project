"""
EduLens UI test (Streamlit AppTest, no browser needed).

    python test_edulens.py          (expect: all checks PASS, exit code 0)

What it covers
  1. Config     : K = 2 (tiers High-Performing + At-Risk only), 12 pages, ROUTES / ROLES consistent.
  2. Login      : wrong password, wrong role, correct login, logout.
  3. Navigation : the button navbar (nav_0 ... nav_11), active page is the filled (primary) button.
  4. No data    : every page opens without an exception and tells the user to upload + Run Analysis.
  5. With data  : both sample datasets, every one of the 12 pages, no exception and no st.error.
  6. K = 2      : no "Moderate" tier anywhere in the data or in the At-Risk page filter.
  7. Roles      : Faculty vs Course Coordinator on the Export Reports page.

Note: AppTest cannot drive st.file_uploader, so the analysis is built with the same
app.build_analysis() that the Run Analysis button calls and placed in session state.
The upload widget and the real look of the navbar still need one manual check in the browser.
"""
import sys
import warnings

import pandas as pd
from streamlit.testing.v1 import AppTest

import app as E
import make_user

warnings.filterwarnings("ignore")

PW = "correct-horse-battery"
HASH = make_user.make_hash(PW)
SECRETS = {"users": {
    "prof_test": {"name": "Prof. Test", "roles": ["Faculty Member", "Course Coordinator"], "password_hash": HASH},
    "coord_only": {"name": "Coord Only", "roles": ["Course Coordinator"], "password_hash": HASH}}}
DATASETS = {"mtech": "Mtechlabeldataset_sample.csv", "xapi": "xAPI-Edu-Data_sample.csv"}
EXPECTED_PAGES = ["Data Validation", "Class Overview", "Performance", "At-Risk Students", "Cluster Analysis",
                  "Model Evaluation", "Correlation Analysis", "Classifier Comparison", "Explainability",
                  "Indicator Summary", "Student Details", "Export Reports"]

results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))


def new_app():
    at = AppTest.from_file("app.py", default_timeout=120)
    at.secrets["edulens"] = SECRETS
    return at.run()


def errs(at):
    return [str(e.value) for e in at.error]


def exc(at):
    return [str(e.value) for e in at.exception]


def login(user="prof_test", role="Faculty Member", pw=PW):
    at = new_app()
    at.selectbox[0].select(role)
    at.text_input[0].set_value(user)
    at.text_input[1].set_value(pw)
    at.button[0].click()          # the form's Sign in button
    return at.run()


def signed_in(user="prof_test", role="Faculty Member", analysis=None, upload=None):
    """Start the app already signed in (no login form on the page tree).

    After the real login form runs st.rerun(), Streamlit 1.41's AppTest keeps the old form
    widgets in its tree and the next run() fails with a KeyError. That is a test-tool quirk,
    not an app bug, so the login form is only used in the login tests and everything else
    starts from a signed-in session state.
    """
    at = AppTest.from_file("app.py", default_timeout=120)
    at.secrets["edulens"] = SECRETS
    at.session_state["authenticated"] = True
    at.session_state["username"] = user
    at.session_state["user"] = {"prof_test": "Prof. Test", "coord_only": "Coord Only"}[user]
    at.session_state["role"] = role
    at.session_state["page"] = "Data Validation"
    if analysis is not None:
        at.session_state["analysis"] = analysis
        at.session_state["upload"] = upload
    return at.run()


def goto(at, page):
    i = EXPECTED_PAGES.index(page)
    at.button(key=f"nav_{i}").click()
    return at.run()


def page_text(at):
    """All markdown + caption text currently on screen (headers, callouts, cards)."""
    return " ".join(str(m.value) for m in at.markdown) + " " + " ".join(str(c.value) for c in at.caption)


# ---------------------------------------------------------------- 1. config
check("K is 2", E.N_CLUSTERS == 2, E.N_CLUSTERS)
check("tiers are High-Performing and At-Risk only", E.TIERS == ["High-Performing", "At-Risk"], E.TIERS)
check("not-at-risk tier is High-Performing (no Moderate at K=2)", E.NOT_AT_RISK_TIER == "High-Performing")
check("12 pages defined", len(E.PAGES) == 12, len(E.PAGES))
check("page names and order match the 12 expected pages", E.PAGE_NAMES == EXPECTED_PAGES, E.PAGE_NAMES)
check("every page has a route", set(E.ROUTES) == set(E.PAGE_NAMES) and all(callable(f) for f in E.ROUTES.values()))
check("both roles can open all 12 pages", all(r["pages"] == E.PAGE_NAMES for r in E.ROLES.values()))
check("coordinator may not download student results", "results" not in E.ROLES["Course Coordinator"]["exports"])

# ---------------------------------------------------------------- 2. login
at = new_app()
check("login page loads without exception", not exc(at), exc(at))
check("not signed in at start", at.session_state["authenticated"] is False)
check("no nav buttons before login", not any(str(b.key or "").startswith("nav_") for b in at.button))

at = login(pw="wrong-password-here")
check("wrong password rejected", at.session_state["authenticated"] is False and any("Incorrect" in e for e in errs(at)), errs(at))

at = login(user="coord_only", role="Faculty Member")
check("role not granted to the account is rejected", at.session_state["authenticated"] is False, errs(at))

at = login()
check("correct login works", at.session_state["authenticated"] is True and not exc(at), exc(at) + errs(at))
check("login lands on Data Validation", at.session_state["page"] == "Data Validation", at.session_state["page"])

# ---------------------------------------------------------------- 3. navbar
nav = [b for b in at.button if str(b.key or "").startswith("nav_")]
check("navbar has 12 buttons", len(nav) == 12, len(nav))
check("navbar labels follow PAGES order", [b.label for b in nav] == EXPECTED_PAGES, [b.label for b in nav])
check("only the active page button is filled (primary)",
      [b.label for b in nav if b.proto.type == "primary"] == ["Data Validation"],
      [b.label for b in nav if b.proto.type == "primary"])
check("Run Analysis button is in the sidebar", any(b.key == "run_analysis" for b in at.sidebar.button))

at = signed_in()
check("signed-in start has no exception and shows 12 nav buttons",
      not exc(at) and len([b for b in at.button if str(b.key or "").startswith("nav_")]) == 12, exc(at))
at = goto(at, "Export Reports")
nav = [b for b in at.button if str(b.key or "").startswith("nav_")]
check("clicking a nav button switches page", at.session_state["page"] == "Export Reports")
check("active highlight follows the click", [b.label for b in nav if b.proto.type == "primary"] == ["Export Reports"])

at = at.sidebar.button(key="run_analysis").click().run()
check("Run Analysis without a file shows a clear message", any("upload a CSV" in str(m.value) for m in at.markdown) or
      any("upload a CSV" in t for t in errs(at)), page_text(at)[:200])

# ---------------------------------------------------------------- 4. no data
at = signed_in()
bad = []
for p in EXPECTED_PAGES:
    at = goto(at, p)
    if exc(at) or at.session_state["page"] != p:
        bad.append((p, exc(at)))
    elif "No dataset uploaded" not in page_text(at) and p != "Data Validation":
        bad.append((p, "no upload hint"))
check("all 12 pages open without data and show the upload hint", not bad, bad)

# ---------------------------------------------------------------- 5-7. with data
for key, f in DATASETS.items():
    raw, err = E.read_csv_bytes(open(f, "rb").read())
    A = E.build_analysis(f, raw)
    df = A["df"]

    check(f"{key}: only two tiers in the data", set(df["cluster"].unique()) <= {"High-Performing", "At-Risk"},
          df["cluster"].unique().tolist())
    check(f"{key}: K=2 reported by the backend", A["metrics"]["n_clusters"] == 2)

    UP = {"name": f, "raw": raw, "error": None, "val": E.validate_upload(raw)}
    at = signed_in(analysis=A, upload=UP)   # what the uploader + Run Analysis would have stored
    bad = []
    for p in EXPECTED_PAGES:
        at = goto(at, p)
        if exc(at) or errs(at) or at.session_state["page"] != p:
            bad.append((p, exc(at), errs(at)))
    check(f"{key}: all 12 pages render without exception or st.error", not bad, bad)

    # tier wording on the pages
    at = goto(at, "Class Overview")
    txt = page_text(at)
    check(f"{key}: Overview shows At-Risk and High-Performing, no Moderate tier", "At-Risk tier" in txt and
          "High-Performing" in txt and "Moderate tier" not in txt)
    at = goto(at, "At-Risk Students")
    tier_filter = [m for m in at.multiselect if m.label == "Risk tier"]
    check(f"{key}: At-Risk page tier filter offers exactly 2 tiers",
          len(tier_filter) == 1 and list(tier_filter[0].options) == E.TIERS,
          [list(m.options) for m in tier_filter])

    # cross-page buttons
    at = goto(at, "Data Validation")
    cont = [b for b in at.button if b.label == "Continue to Class Overview"]
    check(f"{key}: Data Validation has the 'Continue to Class Overview' button", len(cont) == 1)
    check(f"{key}: Data Validation mentions K = 2", "K = 2" in page_text(at))
    if cont:
        at = cont[0].click().run()
        check(f"{key}: 'Continue to Class Overview' changes page", at.session_state["page"] == "Class Overview")
    at = goto(at, "Class Overview")
    rev = [b for b in at.button if b.label == "Review students needing attention"]
    check(f"{key}: Overview has the 'Review students' button", len(rev) == 1)
    if rev:
        at = rev[0].click().run()
        check(f"{key}: 'Review students' opens At-Risk Students", at.session_state["page"] == "At-Risk Students")
        check(f"{key}: navbar highlight follows the shortcut button",
              [b.label for b in at.button if str(b.key or "").startswith("nav_") and b.proto.type == "primary"]
              == ["At-Risk Students"])

    # results survive page changes; logout clears them
    check(f"{key}: analysis stays in session while moving between pages", at.session_state["analysis"] is not None)

    # roles on Export Reports
    at = goto(at, "Export Reports")
    check(f"{key}: Faculty sees no 'Not available' card", "Not available for the" not in page_text(at))
    at.sidebar.button(key="logout_btn").click()
    at = at.run()
    check(f"{key}: logout clears sign-in and results", at.session_state["authenticated"] is False and
          at.session_state["analysis"] is None)

    at = signed_in("coord_only", "Course Coordinator", A, UP)
    at = goto(at, "Export Reports")
    check(f"{key}: Coordinator sees 'Not available' for student results (only)",
          page_text(at).count("Not available for the Course Coordinator role") == 1, page_text(at)[:150])
    check(f"{key}: Coordinator export page has no exception", not exc(at), exc(at))

fails = [r for r in results if not r[1]]
print(f"\n{len(results) - len(fails)}/{len(results)} passed")
for n, _, d in fails:
    print("FAILED:", n, d)
sys.exit(1 if fails else 0)
