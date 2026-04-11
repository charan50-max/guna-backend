import os
import traceback
from datetime import datetime
from sqlalchemy import func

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
from fastapi.responses import JSONResponse
from starlette.requests import Request
from sqlalchemy.orm import Session
from pydantic import BaseModel
from database import SessionLocal, engine, Base
import models

# ── Ensure all tables exist (including Grievance) ──
Base.metadata.create_all(bind=engine)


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

app = FastAPI()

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
    allow_methods=["*"],
    allow_headers=["*"],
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
    return {
        "contractors": db.query(models.ContractorMaster).count(),
        "tenders": db.query(models.Tender).count(),
        "bids": db.query(models.TenderBidder).count(),
    }


# ═══════════════════════════════════════════
#  CONTRACTOR ENDPOINTS
# ═══════════════════════════════════════════

# ---------- MASTER ----------
@app.get("/contractor/{company_id}/master")
def get_master(company_id: str, db: Session = Depends(get_db)):
    return db.query(models.ContractorMaster)\
             .filter(models.ContractorMaster.companyid == company_id)\
             .first()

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
        master = db.query(models.ContractorMaster).filter_by(companyid=company_id).first()
        complaints = db.query(models.ContractorComplaints).filter_by(companyid=company_id).first()
        delay = db.query(models.DelayProjects).filter_by(companyid=company_id).first()
        financial = db.query(models.Financials).filter_by(companyid=company_id).first()
        cost = db.query(models.CostOverrun).filter_by(companyid=company_id).first()
        otp = db.query(models.OTPFrequency).filter_by(companyid=company_id).first()

        if not master:
            return {"GUNA_Score": "NEW", "error": "Contractor not found"}

        if master.projectscompleted in (None, 0, 1):
            return {"GUNA_Score": "NEW"}

        # Missing satellite rows (common after partial seed / Supabase) — use empty stubs so
        # scoring helpers do not raise; formulas unchanged.
        if complaints is None:
            complaints = models.ContractorComplaints()
        if delay is None:
            delay = models.DelayProjects()
        if financial is None:
            financial = models.Financials(
                companyid=company_id,
                gstin=master.gstin,
                projectscompleted=master.projectscompleted,
            )
        if cost is None:
            cost = models.CostOverrun()
        if otp is None:
            pc = master.projectscompleted or 0
            otp = models.OTPFrequency(
                companyid=company_id,
                gstin=master.gstin,
                projectscompleted=pc,
                p1_ontime=0,
                p2_ontime=0,
                p3_ontime=0,
                p4_ontime=0,
                p5_ontime=0,
            )

        grv = calculate_grv(complaints)
        fin = calculate_fin(financial)

        if fin == "NEW":
            return {"GUNA_Score": "NEW"}

        otp_score = calculate_otp(otp)
        dly = calculate_dly(delay)
        cov = calculate_cov(cost)

        guna_score = fin + otp_score + dly + cov + grv
        normalized_score = (guna_score + 100) / 2
        confidence = calculate_confidence(master.projectscompleted, financial)

        return {
            "CompanyID": company_id,
            "FIN": round(fin, 2),
            "OTP": round(otp_score, 2),
            "DLY": round(dly, 2),
            "COV": round(cov, 2),
            "GRV": round(grv, 2),
            "GUNA_Score": round(guna_score, 2),
            "Normalized_GUNA_Score": round(normalized_score, 2),
            "Confidence": confidence,
            "display_metrics": build_display_metrics(fin, otp_score, dly, cov, grv, confidence)
        }
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"GUNA_Score": "ERROR", "error": f"Score computation failed: {str(e)}"},
        )

# ---------- CONTRACTOR SEARCH BY GSTIN ----------
@app.get("/contractor/by-gstin/{gstin}")
def contractor_by_gstin(gstin: str, db: Session = Depends(get_db)):
    contractor = db.query(models.ContractorMaster).filter(
        models.ContractorMaster.gstin == gstin
    ).first()
    if not contractor:
        raise HTTPException(status_code=404, detail="No contractor found with that GSTIN.")

    complaints = db.query(models.ContractorComplaints).filter_by(
        companyid=contractor.companyid
    ).first()
    clist = []
    if complaints:
        for i in range(1, 7):
            txt = getattr(complaints, f"complaint_{i}", None)
            if txt:
                clist.append(txt)

    return {
        "companyid": contractor.companyid,
        "gstin": contractor.gstin,
        "projectscompleted": contractor.projectscompleted,
        "state_code": contractor.gstin[:2] if contractor.gstin else None,
        "complaints": clist,
    }

# ---------- CONTRACTOR BIDS ----------
@app.get("/contractor/{company_id}/bids")
def contractor_bids(company_id: str, db: Session = Depends(get_db)):
    bids = db.query(models.TenderBidder).filter_by(companyid=company_id).all()
    result = []
    for b in bids:
        tender = db.query(models.Tender).filter_by(tender_id=b.tender_id).first()
        result.append({
            "tender_id": b.tender_id,
            "bid_value": b.bid_value,
            "description": tender.description if tender else None,
            "state_code": tender.state_code if tender else None,
        })
    return result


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
    contractor = db.query(models.ContractorMaster).filter_by(companyid=company_id).first()

    if not tender:
        return {"error": "Tender not found"}

    if not contractor:
        return {"error": "Contractor not found"}

    # Get base guna score
    base = get_guna_score(company_id, db)

    if "Normalized_GUNA_Score" not in base:
        return base

    raw_score = base["Normalized_GUNA_Score"]

    cg = contractor.gstin or ""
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
    contractor = db.query(models.ContractorMaster).filter_by(companyid=company_id).first()

    if not tender or not contractor:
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

    return {"message": "Bid submitted successfully"}


# ═══════════════════════════════════════════
#  FINAL TABLE (scoring + ranking)
# ═══════════════════════════════════════════
import statistics

@app.get("/tender/{tender_id}/final_table")
def final_tender_table(tender_id: str, db: Session = Depends(get_db)):
    try:
        tender = db.query(models.Tender).filter_by(tender_id=tender_id).first()
        if not tender:
            return {"error": "Tender not found"}

        bidders = db.query(models.TenderBidder)\
                    .filter_by(tender_id=tender_id)\
                    .all()

        if len(bidders) == 0:
            return {"error": "No bidders"}

        contractors_data = []

        # ---- Collect Aggregate Scores ----
        for b in bidders:

            base = get_guna_score(b.companyid, db)

            # Handle JSONResponse returned by error-catching get_guna_score
            if hasattr(base, 'body'):
                continue

            if base.get("GUNA_Score") == "NEW" or "Normalized_GUNA_Score" not in base:
                continue

            tech_score = base["Normalized_GUNA_Score"]

            contractor = db.query(models.ContractorMaster)\
                           .filter_by(companyid=b.companyid)\
                           .first()

            if not contractor:
                continue

            # ---- State Bonus ----
            gstin = contractor.gstin
            if gstin and len(gstin) >= 2 and gstin[:2] == tender.state_code:
                tech_score += 1

            contractors_data.append({
                "companyid": b.companyid,
                "gstin": contractor.gstin,
                "score": tech_score,
                "confidence": base["Confidence"],
                "bid": b.bid_value,
                "display_metrics": base.get("display_metrics")
            })

        # ---- Handle NEW case ----
        known_scores = [c["score"] for c in contractors_data]

        if len(known_scores) == 0:
            return {"error": "All contractors NEW — cannot compute rankings"}

        median_score = statistics.median(known_scores)

        for c in contractors_data:
            if c["score"] == "NEW":
                c["score"] = median_score

        max_score = max(c["score"] for c in contractors_data)
        min_score = min(c["score"] for c in contractors_data)
        min_bid = min(c["bid"] for c in contractors_data)

        ws = 0.6
        wb = 0.4

        # ---- Base Score ----
        for c in contractors_data:
            score_norm = c["score"] / 100
            bid_norm = (min_bid / c["bid"]) ** 2 if c["bid"] > 0 else 0

            base_score = ws * score_norm + wb * bid_norm

            c["base_score"] = base_score

        # ---- Cost Per Point ----
        cost_per_point_list = []

        for c in contractors_data:
            score_diff = c["score"] - min_score
            bid_diff = c["bid"] - min_bid

            if score_diff > 0:
                cpp = bid_diff / score_diff
                c["cost_per_point"] = cpp
                cost_per_point_list.append(cpp)
            else:
                c["cost_per_point"] = 0

        avg_cpp = sum(cost_per_point_list) / len(cost_per_point_list) if cost_per_point_list else 0
        threshold_multiplier = 1.5
        max_allowed_cpp = avg_cpp * threshold_multiplier

        # ---- Final Score ----
        for c in contractors_data:
            penalty_factor = 1.0

            if c["cost_per_point"] > max_allowed_cpp and max_allowed_cpp != 0:
                excess_ratio = c["cost_per_point"] / max_allowed_cpp
                penalty_factor = 1 / excess_ratio

            final_score = c["base_score"] * penalty_factor

            # Multiply by 100 (as requested)
            c["final_score"] = final_score * 100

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
                "quality_pct": round(r.get("base_score", 0) * 100, 1),
                "value_pct": round(((min_bid / r["bid"]) ** 2) * 100, 1) if r["bid"] > 0 else 0,
                "confidence": r["confidence"],
                "risk_adj_score": round(r["final_score"], 2),
                "display_metrics": r.get("display_metrics"),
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
    g = models.Grievance(
        company_id=body.company_id,
        tender_id=body.tender_id,
        issue_text=body.issue_text,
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

    return {"message": "System reset complete"}