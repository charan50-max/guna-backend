# GUNA Backend

FastAPI backend for the Government Unified Numeric Assessment (GUNA) Tender Evaluation System.

## Overview

This service provides the REST API that powers the GUNA portal. It handles contractor scoring, tender management, bid submission, grievance tracking, and the final ranking algorithm.

## Tech Stack

- Python 3.11+
- FastAPI
- SQLAlchemy (ORM)
- PostgreSQL (via Supabase in production)
- scikit-learn (complaint severity classifier)

## Project Structure

```
guna_system/
  main.py                           # FastAPI application and all API endpoints
  models.py                         # SQLAlchemy ORM models
  database.py                       # Database connection (reads DATABASE_URL env var)
  scoring_engine.py                 # GUNA scoring calculations (FIN, OTP, DLY, COV, GRV)
  complaint_severity_classifier.pkl # Pre-trained ML model for complaint classification
  requirements.txt                  # Python dependencies
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | /stats/summary | Contractor, tender, and bid counts |
| GET | /tenders | List all tenders |
| GET | /officials | List all officials |
| POST | /official/create | Register a new official |
| POST | /tender/create/{official_id} | Create a new tender |
| GET | /tender/{id}/bidders | List bidders for a tender |
| GET | /tender/{id}/final_table | Compute final ranked results |
| GET | /contractor/{id}/guna_score | Get GUNA score for a contractor |
| GET | /contractor/by-gstin/{gstin} | Lookup contractor by GSTIN |
| GET | /contractor/{id}/bids | List bids placed by a contractor |
| POST | /tender/{id}/bid/{company_id} | Submit a bid |
| GET | /grievances | List all grievances |
| POST | /grievances | File a new grievance |
| PATCH | /grievances/{id}/resolve | Mark a grievance as resolved |
| POST | /api/auth/official | Official login |

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| DATABASE_URL | Yes | PostgreSQL connection string (Supabase) |

## Local Development

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

The server starts at http://127.0.0.1:8000. API docs are available at /docs.

## Deployment (Render)

1. Connect this repository to Render as a Web Service.
2. Set the build command to: `pip install -r requirements.txt`
3. Set the start command to: `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. Add the DATABASE_URL environment variable pointing to your Supabase PostgreSQL instance.
