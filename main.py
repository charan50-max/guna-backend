import os
import threading
import time
import traceback
from contextlib import asynccontextmanager
from datetime import datetime
from sqlalchemy import func, text

from scoring_engine import (
    calculate_grv,
    calculate_fin,
    calculate_otp,
    calculate_dly,
    calculate_cov,
    calculate_confidence
)
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from starlette.requests import Request
from sqlalchemy.orm import Session
from pydantic import BaseModel
from database import SessionLocal, engine, Base
import models


def build_display_metrics(fin, otp_score, dly, cov, grv, confidence):
    """Convert raw internal scores to user-friendly 0-100 ratings.

    This is purely for display – the underlying scoring logic is unchanged.
    Each metric is rescaled so that 100 = best possible and 0 = worst.
    """
    # FIN: raw range roughly -50 to +50  →  0-100
    fin_rating = round(max(0, min(100, (fin + 50) * 100 / 100)), 1)
    # OTP: raw range 0 to 48  →  0-100
    otp_rating = round(max(0, min(100, otp_score * 100 / 48)), 1)
    # DLY: raw range -24 to 0 (0 = no delay = best)  →  0-100
    dly_rating = round(max(0, min(100, (dly + 24) * 100 / 24)), 1)
    # COV: raw range -24 to 0 (0 = no overrun = best)  →  0-100
    cov_rating = round(max(0, min(100, (cov + 24) * 100 / 24)), 1)
    # GRV: raw range -50 to 0 (0 = no complaints = best)  →  0-100
    grv_rating = round(max(0, min(100, (grv + 50) * 100 / 50)), 1)
    # Confidence: raw 0.25-1.0  →  percentage
    conf_pct = round(confidence * 100)

    return {
        "FIN": {"rating": fin_rating, "label": "Financial Health",
                "desc": "Based on 5-year Return on Equity trend. Higher means stronger financials."},
        "OTP": {"rating": otp_rating, "label": "On-Time Delivery",
                "desc": "Percentage of past projects delivered on schedule."},
        "DLY": {"rating": dly_rating, "label": "Schedule Adherence",
                "desc": "How well the contractor stays within agreed timelines. 100 = no delays."},
        "COV": {"rating": cov_rating, "label": "Budget Control",
                "desc": "How well the contractor stays within approved budgets. 100 = no cost overruns."},
        "GRV": {"rating": grv_rating, "label": "Complaint Record",
                "desc": "Based on severity of past complaints. 100 = clean record."},
        "Confidence": {"rating": conf_pct, "label": "Data Confidence",
                       "desc": "How much verified historical data is available. More data = more reliable score."},
    }

# ═══════════════════════════════════════════
#  IN-MEMORY CACHES (bulk-loaded to eliminate N+1 remote DB round-trips)
# ═══════════════════════════════════════════
_CACHE_LOCK = threading.Lock()
_CONTRACTOR_CACHE_TS: float = 0.0
_CONTRACTOR_BY_ID: dict[str, dict] = {}
_CONTRACTOR_BY_GSTIN: dict[str, dict] = {}
_CONTRACTOR_TTL_SEC = 300.0

_STATES_CACHE: tuple[float, list[dict]] | None = None
_STATES_TTL_SEC = 300.0

_STATS_CACHE: tuple[float, dict] | None = None
_STATS_TTL_SEC = 15.0


def _invalidate_stats_cache() -> None:
    global _STATS_CACHE
    with _CACHE_LOCK:
        _STATS_CACHE = None


def _invalidate_all_caches() -> None:
    global _CONTRACTOR_CACHE_TS, _STATES_CACHE, _STATS_CACHE
    with _CACHE_LOCK:
        _CONTRACTOR_CACHE_TS = 0.0
        _CONTRACTOR_BY_ID.clear()
        _CONTRACTOR_BY_GSTIN.clear()
        _STATES_CACHE = None
        _STATS_CACHE = None


def _compute_entry_from_joined_row(master, complaints, delay, financial, cost, otp) -> dict:
    cid = master.companyid
    gstin = master.gstin
    pc = master.projectscompleted

    clist = []
    if complaints is not None:
        for i in range(1, 7):
            txt = getattr(complaints, f"complaint_{i}", None)
            if txt:
                clist.append(txt)

    if pc in (None, 0, 1):
        guna_payload = {"GUNA_Score": "NEW"}
    else:
        comp_obj = complaints if complaints is not None else models.ContractorComplaints()
        dly_obj = delay if delay is not None else models.DelayProjects()
        fin_obj = financial if financial is not None else models.Financials(
            companyid=cid,
            gstin=gstin,
            projectscompleted=pc,
        )
        cost_obj = cost if cost is not None else models.CostOverrun()
        otp_obj = otp if otp is not None else models.OTPFrequency(
            companyid=cid,
            gstin=gstin,
            projectscompleted=pc or 0,
            p1_ontime=0,
            p2_ontime=0,
            p3_ontime=0,
            p4_ontime=0,
            p5_ontime=0,
        )

        grv = calculate_grv(comp_obj)
        fin = calculate_fin(fin_obj)
        if fin == "NEW":
            guna_payload = {"GUNA_Score": "NEW"}
        else:
            otp_score = calculate_otp(otp_obj)
            dly = calculate_dly(dly_obj)
            cov = calculate_cov(cost_obj)
            guna_score = fin + otp_score + dly + cov + grv
            normalized_score = (guna_score + 100) / 2
            confidence = calculate_confidence(pc, fin_obj)
            guna_payload = {
                "CompanyID": cid,
                "FIN": round(float(fin), 2),
                "OTP": round(float(otp_score), 2),
                "DLY": round(float(dly), 2),
                "COV": round(float(cov), 2),
                "GRV": round(float(grv), 2),
                "GUNA_Score": round(float(guna_score), 2),
                "Normalized_GUNA_Score": round(float(normalized_score), 2),
                "Confidence": confidence,
                "display_metrics": build_display_metrics(fin, otp_score, dly, cov, grv, confidence),
            }

    return {
        "companyid": cid,
        "gstin": gstin,
        "projectscompleted": pc,
        "state_code": gstin[:2] if gstin and len(gstin) >= 2 else None,
        "complaints": clist,
        "guna_score": guna_payload,
    }


def _ensure_contractor_cache(db: Session) -> tuple[dict[str, dict], dict[str, dict]]:
    global _CONTRACTOR_CACHE_TS, _CONTRACTOR_BY_ID, _CONTRACTOR_BY_GSTIN
    now = time.monotonic()
    if _CONTRACTOR_BY_ID and (now - _CONTRACTOR_CACHE_TS) < _CONTRACTOR_TTL_SEC:
        return _CONTRACTOR_BY_ID, _CONTRACTOR_BY_GSTIN

    rows = (
        db.query(
            models.ContractorMaster,
            models.ContractorComplaints,
            models.DelayProjects,
            models.Financials,
            models.CostOverrun,
            models.OTPFrequency,
        )
        .outerjoin(
            models.ContractorComplaints,
            models.ContractorComplaints.companyid == models.ContractorMaster.companyid,
        )
        .outerjoin(
            models.DelayProjects,
            models.DelayProjects.companyid == models.ContractorMaster.companyid,
        )
        .outerjoin(
            models.Financials,
            models.Financials.companyid == models.ContractorMaster.companyid,
        )
        .outerjoin(
            models.CostOverrun,
            models.CostOverrun.companyid == models.ContractorMaster.companyid,
        )
        .outerjoin(
            models.OTPFrequency,
            models.OTPFrequency.companyid == models.ContractorMaster.companyid,
        )
        .all()
    )

    by_id: dict[str, dict] = {}
    by_gstin: dict[str, dict] = {}
    for master, complaints, delay, financial, cost, otp in rows:
        entry = _compute_entry_from_joined_row(master, complaints, delay, financial, cost, otp)
        by_id[entry["companyid"]] = entry
        if entry["gstin"]:
            by_gstin[entry["gstin"].strip().upper()] = entry

    with _CACHE_LOCK:
        _CONTRACTOR_BY_ID = by_id
        _CONTRACTOR_BY_GSTIN = by_gstin
        _CONTRACTOR_CACHE_TS = time.monotonic()

    return by_id, by_gstin


def _get_contractor_entry(company_id: str, db: Session) -> dict | None:
    by_id, _ = _ensure_contractor_cache(db)
    entry = by_id.get(company_id)
    if entry is not None:
        return entry
    # Single-row fallback if added after cache load
    row = (
        db.query(
            models.ContractorMaster,
            models.ContractorComplaints,
            models.DelayProjects,
            models.Financials,
            models.CostOverrun,
            models.OTPFrequency,
        )
        .outerjoin(models.ContractorComplaints, models.ContractorComplaints.companyid == models.ContractorMaster.companyid)
        .outerjoin(models.DelayProjects, models.DelayProjects.companyid == models.ContractorMaster.companyid)
        .outerjoin(models.Financials, models.Financials.companyid == models.ContractorMaster.companyid)
        .outerjoin(models.CostOverrun, models.CostOverrun.companyid == models.ContractorMaster.companyid)
        .outerjoin(models.OTPFrequency, models.OTPFrequency.companyid == models.ContractorMaster.companyid)
        .filter(models.ContractorMaster.companyid == company_id)
        .first()
    )
    if not row:
        return None
    entry = _compute_entry_from_joined_row(*row)
    with _CACHE_LOCK:
        _CONTRACTOR_BY_ID[entry["companyid"]] = entry
        if entry["gstin"]:
            _CONTRACTOR_BY_GSTIN[entry["gstin"].strip().upper()] = entry
    return entry


def _prewarm_on_startup() -> None:
    try:
        Base.metadata.create_all(bind=engine)
        db = SessionLocal()
        try:
            _ensure_contractor_cache(db)
        finally:
            db.close()
    except Exception:
        traceback.print_exc()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_prewarm_on_startup, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=500)

# ── CORS: explicit production origins + dev. Wildcard "*" is not valid with
#    allow_credentials=True in browsers; fetch here does not need cookies.
def _cors_origins():
    raw = os.environ.get("CORS_ORIGINS", "").strip()
    if raw:
        return [o.strip() for o in raw.split(",") if o.strip()]
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "https://guna-portal.vercel.app",
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


# ── Global exception handler so CORS headers are included on 500 errors ──
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    traceback.print_exc()
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": str(exc)},
    )

# Dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ═══════════════════════════════════════════
#  STATS (used by React home page)
# ═══════════════════════════════════════════
@app.get("/stats/summary")
def stats_summary(db: Session = Depends(get_db)):
    global _STATS_CACHE
    now = time.monotonic()
    if _STATS_CACHE is not None and (now - _STATS_CACHE[0]) < _STATS_TTL_SEC:
        return _STATS_CACHE[1]

    c_cnt, t_cnt, b_cnt = db.execute(
        text(
            "SELECT "
            "(SELECT COUNT(*) FROM contractor_master), "
            "(SELECT COUNT(*) FROM tenders), "
            "(SELECT COUNT(*) FROM tender_bidders)"
        )
    ).one()
    payload = {
        "contractors": int(c_cnt),
        "tenders": int(t_cnt),
        "bids": int(b_cnt),
    }
    with _CACHE_LOCK:
        _STATS_CACHE = (time.monotonic(), payload)
    return payload


@app.get("/states")
def list_states(db: Session = Depends(get_db)):
    global _STATES_CACHE
    now = time.monotonic()
    if _STATES_CACHE is not None and (now - _STATES_CACHE[0]) < _STATES_TTL_SEC:
        return _STATES_CACHE[1]

    rows = db.query(models.State).order_by(models.State.state_no).all()
    payload = [
        {"state_no": str(s.state_no), "state_name": s.state_name}
        for s in rows
    ]
    with _CACHE_LOCK:
        _STATES_CACHE = (time.monotonic(), payload)
    return payload


# ═══════════════════════════════════════════
#  CONTRACTOR ENDPOINTS
# ═══════════════════════════════════════════

# ---------- MASTER ----------
@app.get("/contractor/{company_id}/master")
def get_master(company_id: str, db: Session = Depends(get_db)):
    entry = _get_contractor_entry(company_id, db)
    if not entry:
        return None
    return {
        "companyid": entry["companyid"],
        "gstin": entry["gstin"],
        "projectscompleted": entry["projectscompleted"],
    }

# ---------- COMPLAINTS ----------
@app.get("/contractor/{company_id}/complaints")
def get_complaints(company_id: str, db: Session = Depends(get_db)):
    return db.query(models.ContractorComplaints)\
             .filter(models.ContractorComplaints.companyid == company_id)\
             .first()

# ---------- DELAY ----------
@app.get("/contractor/{company_id}/delay")
def get_delay(company_id: str, db: Session = Depends(get_db)):
    return db.query(models.DelayProjects)\
             .filter(models.DelayProjects.companyid == company_id)\
             .first()

# ---------- FINANCIALS ----------
@app.get("/contractor/{company_id}/financials")
def get_financials(company_id: str, db: Session = Depends(get_db)):
    return db.query(models.Financials)\
             .filter(models.Financials.companyid == company_id)\
             .first()

# ---------- COST ----------
@app.get("/contractor/{company_id}/cost")
def get_cost(company_id: str, db: Session = Depends(get_db)):
    return db.query(models.CostOverrun)\
             .filter(models.CostOverrun.companyid == company_id)\
             .first()

# ---------- OTP ----------
@app.get("/contractor/{company_id}/otp")
def get_otp(company_id: str, db: Session = Depends(get_db)):
    return db.query(models.OTPFrequency)\
             .filter(models.OTPFrequency.companyid == company_id)\
             .first()

# ---------- GUNA SCORE ----------
@app.get("/contractor/{company_id}/guna_score")
def get_guna_score(company_id: str, db: Session = Depends(get_db)):
    try:
        entry = _get_contractor_entry(company_id, db)
        if not entry:
            return {"GUNA_Score": "NEW", "error": "Contractor not found"}
        return entry["guna_score"]
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"GUNA_Score": "ERROR", "error": f"Score computation failed: {str(e)}"},
        )

# ---------- CONTRACTOR SEARCH BY GSTIN ----------
@app.get("/contractor/by-gstin/{gstin}")
def contractor_by_gstin(gstin: str, db: Session = Depends(get_db)):
    clean = gstin.strip().upper()
    _, by_gstin = _ensure_contractor_cache(db)
    entry = by_gstin.get(clean)

    if not entry:
        contractor = db.query(models.ContractorMaster).filter(
            models.ContractorMaster.gstin == clean
        ).first()
        if not contractor:
            raise HTTPException(status_code=404, detail="No contractor found with that GSTIN.")
        entry = _get_contractor_entry(contractor.companyid, db)

    return {
        "companyid": entry["companyid"],
        "gstin": entry["gstin"],
        "projectscompleted": entry["projectscompleted"],
        "state_code": entry["state_code"],
        "complaints": entry["complaints"],
        "guna_score": entry["guna_score"],
    }

# ---------- CONTRACTOR BIDS ----------
@app.get("/contractor/{company_id}/bids")
def contractor_bids(company_id: str, db: Session = Depends(get_db)):
    joined = (
        db.query(models.TenderBidder, models.Tender)
        .outerjoin(models.Tender, models.Tender.tender_id == models.TenderBidder.tender_id)
        .filter(models.TenderBidder.companyid == company_id)
        .all()
    )
    return [
        {
            "tender_id": b.tender_id,
            "bid_value": b.bid_value,
            "description": tender.description if tender else None,
            "state_code": tender.state_code if tender else None,
        }
        for b, tender in joined
    ]


# ═══════════════════════════════════════════
#  OFFICIAL ENDPOINTS
# ═══════════════════════════════════════════

class LoginBody(BaseModel):
    password: str

@app.post("/api/auth/official")
def official_login(body: LoginBody):
    if body.password == "admin123":
        return {"ok": True}
    raise HTTPException(status_code=401, detail="Incorrect password.")

@app.get("/officials")
def list_officials(db: Session = Depends(get_db)):
    rows = db.query(models.Official).all()
    return [
        {
            "official_id": o.official_id,
            "name": o.name,
            "department": o.department,
            "state_code": o.state_code,
        }
        for o in rows
    ]

@app.post("/official/create")
def create_official(name: str, department: str, state_code: str, db: Session = Depends(get_db)):

    official = models.Official(
        name=name,
        department=department,
        state_code=state_code
    )

    db.add(official)
    db.commit()
    db.refresh(official)

    return {
        "official_id": official.official_id,
        "name": official.name,
        "department": official.department,
        "state_code": official.state_code,
    }


# ═══════════════════════════════════════════
#  TENDER ENDPOINTS
# ═══════════════════════════════════════════

@app.get("/tenders")
def list_tenders(db: Session = Depends(get_db)):
    rows = db.query(models.Tender).all()
    return [
        {
            "tender_id": t.tender_id,
            "state_code": t.state_code,
            "description": t.description,
            "official_id": t.official_id,
            "created_at": str(t.created_at) if t.created_at else None,
        }
        for t in rows
    ]

def generate_tender_id(state_code: str, db: Session):

    year = datetime.now().year

    # Count tenders for same state and year
    count = db.query(models.Tender)\
        .filter(models.Tender.state_code == state_code)\
        .filter(models.Tender.tender_id.contains(str(year)))\
        .count()

    sequence = str(count + 1).zfill(4)

    return f"{state_code}{year}{sequence}"

@app.post("/tender/create/{official_id}")
def create_tender(official_id: int, description: str, db: Session = Depends(get_db)):

    official = db.query(models.Official).filter_by(official_id=official_id).first()

    if not official:
        return {"error": "Official not found"}

    tender_id = generate_tender_id(official.state_code, db)

    tender = models.Tender(
        tender_id=tender_id,
        official_id=official_id,
        state_code=official.state_code,
        description=description
    )

    db.add(tender)
    db.commit()
    db.refresh(tender)
    _invalidate_stats_cache()

    return {
        "tender_id": tender.tender_id,
        "state_code": tender.state_code,
        "description": tender.description,
        "official_id": tender.official_id,
        "created_at": str(tender.created_at) if tender.created_at else None,
    }

# ---------- BIDDERS FOR A TENDER ----------
@app.get("/tender/{tender_id}/bidders")
def tender_bidders(tender_id: str, db: Session = Depends(get_db)):
    bidders = db.query(models.TenderBidder).filter_by(tender_id=tender_id).all()
    return [
        {"companyid": b.companyid, "bid_value": b.bid_value}
        for b in bidders
    ]

@app.get("/tender/{tender_id}/evaluate/{company_id}")
def evaluate_contractor_for_tender(tender_id: str, company_id: str, db: Session = Depends(get_db)):

    tender = db.query(models.Tender).filter_by(tender_id=tender_id).first()
    entry = _get_contractor_entry(company_id, db)

    if not tender:
        return {"error": "Tender not found"}

    if not entry:
        return {"error": "Contractor not found"}

    base = entry["guna_score"]

    if "Normalized_GUNA_Score" not in base:
        return base

    raw_score = base["Normalized_GUNA_Score"]

    cg = entry["gstin"] or ""
    contractor_state = cg[:2] if len(cg) >= 2 else ""
    tender_state = tender.state_code or ""

    bonus_applied = False

    if contractor_state and contractor_state == tender_state:
        raw_score += 2
        bonus_applied = True

    normalized = (raw_score + 100) / 2

    return {
        "TenderID": tender_id,
        "CompanyID": company_id,
        "Base_Raw_Score": base["Normalized_GUNA_Score"],
        "State_Bonus_Applied": bonus_applied,
        "Final_Raw_Score": round(raw_score, 2),
        "Final_Normalized_Score": round(normalized, 2),
        "Confidence": base["Confidence"]
    }

@app.post("/tender/{tender_id}/bid/{company_id}")
def submit_bid(tender_id: str, company_id: str, bid_value: float, db: Session = Depends(get_db)):

    if bid_value <= 0:
        return {"error": "Bid must be greater than zero"}

    tender = db.query(models.Tender).filter_by(tender_id=tender_id).first()
    entry = _get_contractor_entry(company_id, db)

    if not tender or not entry:
        return {"error": "Invalid tender or contractor"}

    # Check for existing bid
    existing = db.query(models.TenderBidder).filter_by(
        tender_id=tender_id, companyid=company_id
    ).first()
    if existing:
        return {"error": "You have already bid on this tender."}

    bidder = models.TenderBidder(
        tender_id=tender_id,
        companyid=company_id,
        bid_value=bid_value
    )

    db.add(bidder)
    db.commit()
    _invalidate_stats_cache()

    return {"message": "Bid submitted successfully"}


# ═══════════════════════════════════════════
#  FINAL TABLE (scoring + ranking)
# ═══════════════════════════════════════════
import statistics

@app.get("/tender/{tender_id}/final_table")
def final_tender_table(tender_id: str, db: Session = Depends(get_db)):
    try:
        # Single OUTER JOIN query fetches both the tender and all its bidders in 1 DB round-trip
        joined_rows = (
            db.query(models.Tender, models.TenderBidder)
            .outerjoin(models.TenderBidder, models.TenderBidder.tender_id == models.Tender.tender_id)
            .filter(models.Tender.tender_id == tender_id)
            .all()
        )
        if not joined_rows:
            return {"error": "Tender not found"}

        tender = joined_rows[0][0]
        bidders = [b for _, b in joined_rows if b is not None]

        if len(bidders) == 0:
            return {"error": "No bidders"}

        by_id, _ = _ensure_contractor_cache(db)
        contractors_data = []

        # ---- Collect Aggregate Scores ----
        for b in bidders:
            entry = by_id.get(b.companyid) or _get_contractor_entry(b.companyid, db)
            if not entry:
                continue

            base = entry["guna_score"]
            if base.get("GUNA_Score") == "NEW" or "Normalized_GUNA_Score" not in base:
                continue

            tech_score = base["Normalized_GUNA_Score"]

            # ---- State Bonus ----
            gstin = entry["gstin"]
            if gstin and len(gstin) >= 2 and gstin[:2] == tender.state_code:
                tech_score += 1

            contractors_data.append({
                "companyid": b.companyid,
                "gstin": gstin,
                "score": tech_score,
                "confidence": base["Confidence"],
                "bid": b.bid_value,
                "display_metrics": base.get("display_metrics")
            })

        # ---- Handle NEW case ----
        known_scores = [c["score"] for c in contractors_data]

        if len(known_scores) == 0:
            return {"error": "All contractors NEW — cannot compute rankings"}

        # ---- Outlier Filtering (Abnormally Low GUNA Score / Abnormally High Bid) ----
        filtered_contractors = []
        if len(contractors_data) >= 2:
            eligible_contractors = []
            for idx, c in enumerate(contractors_data):
                others = [o for j, o in enumerate(contractors_data) if j != idx]
                rest_avg_score = sum(o["score"] for o in others) / len(others)
                rest_avg_bid = sum(o["bid"] for o in others) / len(others)

                too_low_guna = (rest_avg_score - c["score"]) > 5.0
                too_high_bid = rest_avg_bid > 0 and (c["bid"] - rest_avg_bid) > (0.15 * rest_avg_bid)

                if too_low_guna or too_high_bid:
                    reasons = []
                    if too_low_guna:
                        reasons.append("Abnormally low GUNA score")
                    if too_high_bid:
                        reasons.append("Abnormally high bid")
                    c["filtered"] = True
                    c["filter_reason"] = " & ".join(reasons)
                    filtered_contractors.append(c)
                else:
                    c["filtered"] = False
                    c["filter_reason"] = None
                    eligible_contractors.append(c)

            if len(eligible_contractors) > 0:
                contractors_data = eligible_contractors
            else:
                # If all would be filtered, keep all as eligible so table is never empty
                for c in contractors_data:
                    c["filtered"] = False
                    c["filter_reason"] = None
                filtered_contractors = []

        median_score = statistics.median([c["score"] for c in contractors_data])

        for c in contractors_data:
            if c["score"] == "NEW":
                c["score"] = median_score

        min_bid = min(c["bid"] for c in contractors_data)

        # ══════════════════════════════════════════════════════════
        #  GEOMETRIC-MEAN RANKING  (optimal quality ↔ bid balance)
        # ══════════════════════════════════════════════════════════
        #
        #  q_norm  = GUNA score / 100                    (0 → 1)
        #  v_norm  = lowest_bid / this_bid               (0 → 1)
        #  q_adj   = q_norm × (0.70 + 0.30 × confidence) (reward verified data)
        #
        #  final   = (q_adj ^ 0.5) × (v_norm ^ 0.5) × 100
        #
        #  The geometric mean ensures BOTH quality AND affordability
        #  must be strong — a very cheap but poor-quality bid cannot
        #  win, nor can a high-quality but very expensive one.
        # ══════════════════════════════════════════════════════════

        FLOOR = 0.05          # prevent zeros from collapsing the product
        W_QUALITY = 0.5       # equal weight = true balance
        W_VALUE   = 0.5

        for c in contractors_data:
            # ── Quality dimension ──
            q_norm = max(c["score"] / 100, FLOOR)

            # ── Value dimension (linear — no artificial squaring) ──
            v_norm = max(min_bid / c["bid"], FLOOR) if c["bid"] > 0 else FLOOR

            # ── Confidence adjustment: full confidence keeps 100 % of quality;
            #    low confidence (0.25) retains 77.5 % — verified data deserves
            #    more trust, so incomplete records face a meaningful discount ──
            q_adj = min(q_norm * (0.70 + 0.30 * c["confidence"]), 1.0)

            # ── Geometric mean ──
            combined = (q_adj ** W_QUALITY) * (v_norm ** W_VALUE)

            c["quality_pct"] = round(q_adj * 100, 1)
            c["value_pct"]   = round(v_norm * 100, 1)
            c["final_score"] = round(combined * 100, 2)

        # ---- Sort Descending ----
        ranked = sorted(contractors_data, key=lambda x: x["final_score"], reverse=True)

        for i, r in enumerate(ranked, start=1):
            r["rank"] = i

        # ---- Map keys to what the React frontend expects ----
        results = []
        for r in ranked:
            results.append({
                "rank": r["rank"],
                "companyid": r["companyid"],
                "gstin": r["gstin"],
                "norm_guna_score": round(r["score"], 2),
                "bid": r["bid"],
                "quality_pct": r["quality_pct"],
                "value_pct": r["value_pct"],
                "confidence": r["confidence"],
                "risk_adj_score": r["final_score"],
                "display_metrics": r.get("display_metrics"),
                "filtered": False,
                "filter_reason": None,
            })

        for f in filtered_contractors:
            results.append({
                "rank": None,
                "companyid": f["companyid"],
                "gstin": f["gstin"],
                "norm_guna_score": round(f["score"], 2),
                "bid": f["bid"],
                "quality_pct": 0.0,
                "value_pct": 0.0,
                "confidence": f["confidence"],
                "risk_adj_score": 0.0,
                "display_metrics": f.get("display_metrics"),
                "filtered": True,
                "filter_reason": f.get("filter_reason"),
            })

        return {
            "TenderID": tender_id,
            "Total_Bidders": len(results),
            "Results": results
        }
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"error": f"Final table computation failed: {str(e)}"},
        )


# ═══════════════════════════════════════════
#  GRIEVANCES
# ═══════════════════════════════════════════

class GrievanceBody(BaseModel):
    company_id: str
    tender_id: str
    issue_text: str

@app.get("/grievances")
def list_grievances(db: Session = Depends(get_db)):
    rows = db.query(models.Grievance).order_by(models.Grievance.created_at.desc()).all()
    return [
        {
            "id": g.id,
            "company_id": g.company_id,
            "tender_id": g.tender_id,
            "issue_text": g.issue_text,
            "status": g.status,
            "created_at": str(g.created_at) if g.created_at else None,
        }
        for g in rows
    ]

@app.post("/grievances")
def create_grievance(body: GrievanceBody, db: Session = Depends(get_db)):
    company_id = body.company_id.strip()
    tender_id = body.tender_id.strip()
    issue_text = body.issue_text.strip()

    if not company_id or not tender_id or not issue_text:
        raise HTTPException(status_code=400, detail="All grievance fields are required")
    if len(company_id) > 64 or len(tender_id) > 64 or len(issue_text) > 2000:
        raise HTTPException(status_code=400, detail="Grievance input exceeds maximum length")

    combined = f"{company_id} {tender_id} {issue_text}".lower()
    if any(token in combined for token in ("http://", "https://", ".onion", "www.")):
        raise HTTPException(status_code=400, detail="URLs are not allowed in grievance submissions")

    g = models.Grievance(
        company_id=company_id,
        tender_id=tender_id,
        issue_text=issue_text,
    )
    db.add(g)
    db.commit()
    db.refresh(g)
    return {"id": g.id}

@app.patch("/grievances/{grievance_id}/resolve")
def resolve_grievance(grievance_id: int, db: Session = Depends(get_db)):
    g = db.query(models.Grievance).filter_by(id=grievance_id).first()
    if not g:
        raise HTTPException(status_code=404, detail="Grievance not found")
    g.status = "Resolved"
    db.commit()
    return {"id": g.id, "status": g.status}


# ═══════════════════════════════════════════
#  RESET
# ═══════════════════════════════════════════

@app.delete("/reset_system")
def reset_system(db: Session = Depends(get_db)):

    db.query(models.TenderBidder).delete()
    db.query(models.Tender).delete()
    db.query(models.Official).delete()

    db.commit()
    _invalidate_all_caches()

    return {"message": "System reset complete"}