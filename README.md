# GUNA Backend Core — Algorithmic Tender Evaluation System

**Government Unified Numeric Assessment (GUNA) Engine**

A high-performance algorithmic backend designed to evaluate government tender bids using multi-dimensional historical performance metrics, financial stability indicators, and natural language processing (NLP) for grievance severity classification.

---

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Tackling Systemic Issues in Public Procurement](#tackling-systemic-issues-in-public-procurement)
3. [The GUNA Scoring Architecture](#the-guna-scoring-architecture)
4. [Mathematical Formulation: The 5 Pillars](#mathematical-formulation-the-5-pillars)
5. [The Geometric Mean Ranking Algorithm](#the-geometric-mean-ranking-algorithm)
6. [System Architecture & Tech Stack](#system-architecture--tech-stack)
7. [API Endpoints](#api-endpoints)
8. [Setup & Deployment](#setup--deployment)
9. [Future Research Directions](#future-research-directions)

---

## Executive Summary

The GUNA backend serves as the computational brain of a transparent public procurement ecosystem. Diverging from archaic "Lowest Bidder (L1)" paradigms, this system enforces a **data-driven composite evaluation** that synthesizes historical execution records, financial viability, and bid competitiveness into a single, tamper-proof ranking mathematically optimized for fair and utilitarian outcomes.

## Tackling Systemic Issues in Public Procurement

Traditional procurement systems suffer from the **L1 Trap**, where contractors win by underbidding, subsequently recovering costs through intentional delays, compromised material quality, or protracted litigation. The GUNA backend rectifies this through:

1. **Holistic Track-Record Quantification**: Translates disparate historical data (delays, cost overruns, balance sheets) into normalized numerical metrics.
2. **Algorithmic Accountability**: Hardcoded mathematical bounds prevent subjective human intervention and rent-seeking behavior.
3. **NLP-Driven Grievance Auditing**: Employs a machine learning classifier to objectively quantify the severity of textual complaints against contractors, ensuring past disputes directly impact future contract eligibility.
4. **Data Verification Confidence Weighting**: Discounts the "quality" score of contractors with incomplete or unverified historical data, heavily favoring those with proven track records.

---

## The GUNA Scoring Architecture

The system evaluates contractors dynamically using a weighted aggregation of five specific dimensions. 

`Raw GUNA Score = FIN + OTP + DLY + COV + GRV`

The raw score is then normalized to a robust `0-100` scale.

### Mathematical Formulation: The 5 Pillars

#### 1. Financial Health (FIN) 
Calculated using the 5-year Return on Equity (RoE) trend to gauge capital stability.
* **Formula**: $\frac{1}{N_{proj}} \sum_{t=1}^{5} \left( \frac{Profit\_After\_Tax_t}{Net\_Worth_t} \right) \times 100$
* **Range**: Clamped between `[-50, +50]`.

#### 2. On-Time Performance (OTP)
Rewards consistency in delivering projects within originally stipulated timelines.
* **Formula**: $(\frac{\text{On-Time Projects}}{\text{Total Projects}}) \times 48$
* **Range**: Clamped between `[0, 48]`.

#### 3. Delay Record (DLY)
Quantifies schedule slippage by isolating the worst developmental delay among recent projects, penalizing severe historical tardiness.
* **Calculation**: $\delta = \frac{\text{Actual Days} - (\text{Estimated Days} + \text{Approved Extensions})}{\text{Estimated Days} + \text{Approved Extensions}} \times 100$
* **Score**: Uses the maximum positive deviation $\delta_{max}$. Maps to a negative penalty constraint.
* **Range**: Clamped between `[-24, 0]`.

#### 4. Cost Overrun (COV)
Evaluates financial variance by observing the worst-case budgetary overrun among previous contracts.
* **Calculation**: $\gamma = \frac{\text{Actual Cost} - (\text{Estimated Base} + \text{Approved Extra})}{\text{Estimated Base} + \text{Approved Extra}} \times 100$
* **Score**: Uses the maximum positive deviation $\gamma_{max}$.
* **Range**: Clamped between `[-24, 0]`.

#### 5. Grievance Record (GRV) (ML-Driven)
Leverages a Pre-trained Scikit-Learn text classifier to categorize textual complaints into `Severe`, `Mild`, and `Low` severities, assigning progressive penalties.
* **Formula**: $-(N_{severe} \times 7.5 + N_{mild} \times 2.0 + N_{low} \times 0.5)$
* *(Caps applied to $N$ frequencies to prevent outlier skewing)*
* **Range**: Clamped between `[-50, 0]`.

---

## The Geometric Mean Ranking Algorithm

To derive the absolute best candidate for a public tender, GUNA abandons flawed linear weighting which can be exploited by extreme bids. Instead, it utilizes an adjusted **Geometric Mean** to find the optimal Pareto-efficient balance between subjective Quality and objective Value.

### Confidence Weighting
Data integrity heavily influences trust. A `confidence` float `[0.25, 1.0]` is derived based on the completeness of project and financial history.
* **Discounted Quality ($Q_{adj}$)**: $Q_{norm} \times (0.70 + 0.30 \times Confidence)$
* *This mechanism ensures a contractor with a perfect data history ($1.0$) retains 100% of their quality score, whereas incomplete histories face up to a 22.5% penalty decay.*

### Final Optimization
* **Value Profile ($V_{norm}$)**: $\frac{Minimum\_Bid}{Current\_Bid}$
* **Composite Ranking Formula**:
  $$\text{Final Score} = \sqrt{Q_{adj}} \times \sqrt{V_{norm}} \times 100$$
  
*The geometric product guarantees that a low-bid strategy with terrible quality mathematically converges towards zero, just as a flawless quality rating paired with an exploitative bid will plummet in ranking.*

---

## System Architecture & Tech Stack

The backend is built for high concurrency and robust failure isolation.

* **Core Framework**: FastAPI (Asynchronous, High-throughput API routing).
* **Language Runtime**: Python 3.11+
* **Data Persistence**: PostgreSQL (Hosted via Supabase connection pooler).
* **ORM Layer**: SQLAlchemy 2.0+ (Secure parameterization preventing SQLi).
* **Machine Learning**: `scikit-learn` & `joblib` (In-memory NLP model deserialization).
* **Data Validation**: Pydantic V2 (Enforcing stringent I/O schema integrity).
* **Server Gateway**: Uvicorn (ASGI spec).

---

## API Endpoints

### Analytical / Scoring
* `GET /contractor/{company_id}/guna_score`: Returns raw and normalized composite GUNA scores + confidence intervals.
* `GET /tender/{tender_id}/final_table`: Executes the geometric mean ranking algorithm processing all bidders and sorting by ultimate efficiency.

### Resource Management
* `POST /tender/create/{official_id}`: Issues mathematical identifiers for new tenders.
* `POST /tender/{tender_id}/bid/{company_id}`: Registers financial proposals.
* `POST /grievances`: Submits immutable dispute records for system auditing.

*(For a comprehensive list, review the swagger implementation at `/docs` upon local deployment).*

---

## Setup & Deployment

### Local Development
```bash
# 1. Environment prep
python -m venv venv
source venv/bin/activate  # UNIX
# venv\Scripts\activate   # Windows

# 2. Dependency injection
pip install -r requirements.txt

# 3. Environmental Binding (.env)
export DATABASE_URL="postgresql://user:pass@host:port/postgres"

# 4. Invoke ASGI Server
uvicorn main:app --reload
```

### Production Deployment (Render / Docker equivalent)
The application adheres to twelve-factor app principles and is stateless. 
* Target: `pip install -r requirements.txt && uvicorn main:app --host 0.0.0.0 --port $PORT`
* Ensure the `.pkl` classifier file is present in the deployment bundle.
* Define `CORS_ORIGINS` & `DATABASE_URL` as system environment variables.

---

## Future Research Directions

1. **Transformer-Based Grievance Processing**: Upgrading the classical ML classifier to a fine-tuned LLM encoder (e.g., RoBERTa) to isolate semantic nuances in contractor disputes.
2. **Non-Linear Anomaly Detection**: Implementing Isolation Forests to flag structurally identical bidding cartels and synthetic financial representations dynamically.
3. **Temporal Penalty Decay**: Introducing half-life decay functions so that older historical infractions penalize the GRV and DLY scores less severely over multi-year operational horizons.
