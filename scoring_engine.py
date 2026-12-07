import os
from functools import lru_cache
import numpy as np
import joblib

# Load classifier using an absolute path so it works regardless of CWD
_HERE = os.path.dirname(os.path.abspath(__file__))
classifier = joblib.load(os.path.join(_HERE, "complaint_severity_classifier.pkl"))

_SEVERE_KEYWORDS = (
    "death",
    "fraud",
    "corruption",
    "tampering",
    "mafia",
    "convicted",
)

_SEVERITY_CACHE: dict[str, str] = {}


# ---------------- GRV ----------------
def calculate_grv(complaints_row):

    severe = 0
    mild = 0
    low = 0

    complaint_fields = [
        complaints_row.complaint_1,
        complaints_row.complaint_2,
        complaints_row.complaint_3,
        complaints_row.complaint_4,
        complaints_row.complaint_5,
        complaints_row.complaint_6,
    ]

    non_empty = [t for t in complaint_fields if t]
    if not non_empty:
        return 0.0

    to_predict = []
    for text in non_empty:
        if text not in _SEVERITY_CACHE:
            lowered = text.lower()
            if any(kw in lowered for kw in _SEVERE_KEYWORDS):
                _SEVERITY_CACHE[text] = "Severe"
            else:
                to_predict.append(text)

    if to_predict:
        unique_to_predict = list(dict.fromkeys(to_predict))
        preds = classifier.predict(unique_to_predict)
        for txt, pred in zip(unique_to_predict, preds):
            _SEVERITY_CACHE[txt] = str(pred)

    for text in non_empty:
        prediction = _SEVERITY_CACHE[text]
        if prediction == "Severe":
            severe += 1
        elif prediction == "Mild":
            mild += 1
        elif prediction == "Low":
            low += 1

    severe = min(severe, 5)
    mild = min(mild, 5)
    low = min(low, 5)

    score = (severe * 15.0) + (mild * 5.0) + (low * 1.0)
    score = min(score, 50)

    return -score


# ---------------- FIN ----------------
def calculate_fin(financial_row):

    projects_completed = financial_row.projectscompleted
    if not projects_completed or projects_completed <= 0:
        return "NEW"

    roe_values = []

    for year in range(2020, 2025):
        pat = getattr(financial_row, f"pat_{year}", None)
        nw = getattr(financial_row, f"networth_{year}", None)

        if pat is not None and nw is not None and nw != 0:
            roe = (pat / nw) * 100
            roe_values.append(roe)

    if len(roe_values) <= 1:
        return "NEW"

    avg_roe = np.mean(roe_values)
    fin_score = avg_roe / projects_completed

    fin_score = max(min(fin_score, 50), -50)

    return fin_score


# ---------------- OTP ----------------
def calculate_otp(otp_row):

    projects_completed = otp_row.projectscompleted

    if not projects_completed or projects_completed <= 0:
        return 0

    on_time_count = (
        (otp_row.p1_ontime or 0) +
        (otp_row.p2_ontime or 0) +
        (otp_row.p3_ontime or 0) +
        (otp_row.p4_ontime or 0) +
        (otp_row.p5_ontime or 0)
    )

    score = (on_time_count / projects_completed) * 48
    return min(score, 48)


# ---------------- DLY ----------------
def calculate_dly(delay_row):

    max_delay = 0

    for i in range(1, 6):
        est = getattr(delay_row, f"p{i}_estimateddays", None)
        gov = getattr(delay_row, f"p{i}_govtconsenteddelaydays", None)
        actual = getattr(delay_row, f"p{i}_actualdays", None)

        # Skip if any value missing
        if est is None or gov is None or actual is None:
            continue

        denom = est + gov

        if denom == 0:
            continue

        delay_percent = ((actual - denom) / denom) * 100

        if delay_percent > max_delay:
            max_delay = delay_percent

    max_delay = min(max_delay, 24)
    return -max(max_delay, 0)


# ---------------- COV ----------------
def calculate_cov(cost_row):

    max_cov = 0

    for i in range(1, 6):
        est = getattr(cost_row, f"p{i}_estimatedcost_cr", None)
        gov = getattr(cost_row, f"p{i}_govtconsentedextracost_cr", None)
        actual = getattr(cost_row, f"p{i}_actualcost_cr", None)

        # Skip if any value missing
        if est is None or gov is None or actual is None:
            continue

        denom = est + gov

        if denom == 0:
            continue

        cov_percent = ((actual - denom) / denom) * 100

        if cov_percent > max_cov:
            max_cov = cov_percent

    max_cov = min(max_cov, 24)
    return -max(max_cov, 0)
def calculate_confidence(projects_completed, financial_row):

    if projects_completed is None:
        projects_completed = 0

    # Count financial years available (same logic as ETL)
    financial_years = 0

    for year in range(2020, 2025):
        pat = getattr(financial_row, f"pat_{year}", None)
        nw = getattr(financial_row, f"networth_{year}", None)

        if pat is not None and nw is not None:
            financial_years += 1

    min_val = 2
    max_val = 5

    proj_factor = min(max(projects_completed, min_val), max_val)
    fin_factor = min(max(financial_years, min_val), max_val)

    proj_norm = (proj_factor - 2) / 3
    fin_norm = (fin_factor - 2) / 3

    confidence = 0.25 + 0.75 * ((proj_norm + fin_norm) / 2)

    return round(confidence, 2)