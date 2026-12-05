# GUNA Backend Core — Algorithmic Tender Evaluation System

**Graded Unified Norms for Accreditation (GUNA) Engine**

A FastAPI + SQLAlchemy + Scikit-Learn backend designed to evaluate government tender bids using multi-dimensional historical performance metrics, financial stability indicators, and NLP-driven grievance severity classification.

---

## Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **API Framework** | FastAPI + Uvicorn | Asynchronous REST API & OpenAPI docs |
| **ORM & Database** | SQLAlchemy + PostgreSQL (Supabase) | Relational persistence & connection pooling |
| **ML / NLP** | Scikit-Learn + Joblib | Pre-trained `complaint_severity_classifier.pkl` for GRV scoring |
| **Validation** | Pydantic | Request body validation |

---

## End-to-End Scoring & Ranking Pipeline

```mermaid
flowchart LR
    A[Contractor Master & Satellite Tables] --> B[5-Pillar Scoring Engine]
    B --> B1["FIN: 5-Yr RoE (-50 to +50)"]
    B --> B2["OTP: On-Time % (0 to 48)"]
    B --> B3["DLY: Max Delay (-24 to 0)"]
    B --> B4["COV: Max Cost Overrun (-24 to 0)"]
    B --> B5["GRV: NLP Complaint Severity (-50 to 0)"]

    B1 & B2 & B3 & B4 & B5 --> C["Normalized GUNA Score (0–100)"]
    C --> D["State Bonus (+1 if GSTIN prefix == tender.state_code)"]
    D --> E["Confidence Discount: q_adj = q_norm * (0.70 + 0.30 * confidence)"]
    F[Bid Value] --> G["Value Score: v_norm = min_bid / bid"]
    E & G --> H["Geometric Mean: sqrt(q_adj * v_norm) * 100"]
    H --> I[Ranked Final Table]
```

---

## Tender ID Design, GSTIN Role & Local Contractor Preference

### 1. How Tender IDs Are Designed (`generate_tender_id`)
Every tender ID is a deterministic **10-digit identifier** generated from the issuing official's `state_code`, the current year, and a zero-padded 4-digit sequence per state and year:

```mermaid
flowchart LR
    T["Tender ID: 1920260001"] --> S["19 — State Code (Maharashtra)"]
    T --> Y["2026 — Publication Year"]
    T --> Q["0001 — Per-State Yearly Sequence"]
```

### 2. Role of GSTIN IDs
A contractor's **GSTIN** serves three core functions across GUNA:
1. **Jurisdiction Identification**: The first 2 digits (`gstin[:2]`) identify the contractor's registered home state (e.g., `19` = Maharashtra, `20` = Karnataka, `21` = Gujarat, `22` = Goa).
2. **Public Verification**: Enables anyone to verify a contractor's projects and complaint history via `GET /contractor/by-gstin/{gstin}`.
3. **Workspace Authentication**: Paired with `companyid` to verify contractor identity on the frontend.

### 3. How Local Contractors Are Favoured
To encourage regional participation without compromising merit or affordability, GUNA applies a **State Bonus** when a bidder's home state matches the tender's state:

```mermaid
flowchart TD
    A["Compare gstin[:2] vs tender.state_code"] --> B{Match?}
    B -- Yes (Local Contractor) --> C["Apply State Bonus (+1 in final_table, +2 in single evaluate)"]
    B -- No (Out-of-State) --> D["No Bonus (+0)"]
    C & D --> E["Proceed to Confidence & Geometric-Mean Ranking"]
```

This keeps the advantage restrained—a local contractor with a strong track record gains a slight edge over an identical out-of-state bidder, while poor quality or uncompetitive pricing still cannot win.

---

## Database Schema (PostgreSQL / Supabase)

```mermaid
erDiagram
    STATES {
        int state_no PK
        string state_name
    }
    OFFICIALS {
        int official_id PK
        string name
        string department
        string state_code
    }
    TENDERS {
        string tender_id PK
        int official_id FK
        string state_code
        datetime created_at
        text description
    }
    CONTRACTOR_MASTER {
        string companyid PK
        int projectscompleted
        string gstin
    }
    TENDER_BIDDERS {
        int id PK
        string tender_id FK
        string companyid FK
        float bid_value
    }
    GRIEVANCES {
        int id PK
        string company_id
        string tender_id
        text issue_text
        string status
        datetime created_at
    }

    OFFICIALS ||--o{ TENDERS : issues
    TENDERS ||--o{ TENDER_BIDDERS : receives
    CONTRACTOR_MASTER ||--o{ TENDER_BIDDERS : submits
```

*Satellite scoring tables keyed by `companyid`: `financials`, `otp_frequency`, `delay_5projects_detailed`, `cost_overrun`, and `contractor_complaints`.*

---

## Mathematical Formulation

### 1. The 5 Pillars
- **Financial Health (`FIN`)**: Clamped to $[-50, +50]$ using the 5-year Return on Equity ($\text{PAT} / \text{Net Worth}$) trend.
- **On-Time Performance (`OTP`)**: Clamped to $[0, 48]$ based on the ratio of on-time projects.
- **Schedule Adherence (`DLY`)**: Clamped to $[-24, 0]$ using the worst-case delay beyond government-consented extensions.
- **Budget Control (`COV`)**: Clamped to $[-24, 0]$ using the worst-case cost overrun beyond approved extra cost.
- **Complaint Record (`GRV`)**: Clamped to $[-50, 0]$ using a **Critical Keyword Guardrail** (`death`, `fraud`, `corruption`, `tampering`, `mafia`, `convicted` → `Severe`) plus `complaint_severity_classifier.pkl` (`Severe = -15.0`, `Mild = -5.0`, `Low = -1.0`).

### 2. Geometric-Mean Composite Ranking & Confidence Score Impact

- **Standalone GUNA Score**: `Normalized_GUNA_Score` (`0–100`) is **not** discounted by confidence; it reflects pure 5-pillar historical performance.
- **Tender Evaluation Impact**: During final tender ranking (`/tender/{tender_id}/final_table`), `Confidence` ($\in [0.25, 1.0]$) acts as a **data-trust multiplier** on the quality dimension:

$$Q_{\text{adj}} = \min\left(Q_{\text{norm}} \times (0.70 + 0.30 \times \text{Confidence}),\ 1.0\right)$$

  - **Full Confidence (`1.0` / 100%)**: Retains **100%** of `Q_norm` ($0.70 + 0.30 = 1.00$).
  - **Minimum Confidence (`0.25` / 25%)**: Retains **77.5%** of `Q_norm` ($0.70 + 0.075 = 0.775$) — a **22.5% quality discount** for incomplete historical records.

$$V_{\text{norm}} = \frac{\text{Minimum Bid}}{\text{Contractor Bid}}$$

$$\text{Final Score} = \sqrt{Q_{\text{adj}}} \times \sqrt{V_{\text{norm}}} \times 100$$

### 3. Outlier Filtering & Transparency
Before ranking, `/tender/{tender_id}/final_table` evaluates each bidder against the rest of the pool (`N ≥ 2`):

```mermaid
flowchart TD
    A["All Eligible-History Bidders"] --> B{"rest_avg_score - score > 5.0?"}
    B -- Yes --> F["Mark Filtered: Abnormally low GUNA score"]
    B -- No --> C{"bid - rest_avg_bid > 15%?"}
    C -- Yes --> F2["Mark Filtered: Abnormally high bid"]
    C -- No --> E["Rank via Geometric Mean (1..K)"]
    E --> G["Final Table Output"]
    F & F2 --> H["Append at Bottom (rank: null, filtered: true)"] --> G
```

Filtered bidders are **never hidden**—they appear at the bottom of the evaluation table with `rank: null` and their `filter_reason` for public auditability.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/stats/summary` | Total contractors, tenders, and bids |
| `GET` | `/states` | State code to state name mapping from `states` table |
| `GET` | `/tenders` | List all published tenders |
| `POST` | `/tender/create/{official_id}` | Create a new tender (`{state_code}{year}{seq}`) |
| `GET` | `/tender/{tender_id}/bidders` | List bids submitted for a tender |
| `POST` | `/tender/{tender_id}/bid/{company_id}` | Submit a bid (`bid_value` query param) |
| `GET` | `/tender/{tender_id}/final_table` | Compute & return ranked GUNA evaluation table |
| `GET` | `/contractor/by-gstin/{gstin}` | Public contractor profile & complaints by GSTIN |
| `GET` | `/contractor/{company_id}/master` | Master contractor record |
| `GET` | `/contractor/{company_id}/guna_score` | 5-pillar GUNA score & `display_metrics` |
| `GET` | `/contractor/{company_id}/bids` | Bid history for a contractor |
| `GET` | `/officials` | List registered officials |
| `POST` | `/official/create` | Register a new official |
| `POST` | `/api/auth/official` | Official portal sign-in |
| `GET` / `POST` | `/grievances` | List or file contractor grievances |
| `PATCH` | `/grievances/{grievance_id}/resolve` | Mark a grievance as `Resolved` |

---

## Local Setup

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
uvicorn main:app --reload
```
