import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql://postgres.deulcvnfoafrxjuqiqpn:Navimumbai%40400709@aws-1-ap-northeast-1.pooler.supabase.com:6543/postgres?sslmode=require"
)

# Render/Supabase sometimes provide "postgres://" which SQLAlchemy 1.4+ rejects
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

# Supabase uses a connection pooler (port 6543). Keep pool small to avoid
# exceeding the pooler's connection limit on the free tier.
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
)
SessionLocal = sessionmaker(bind=engine)

Base = declarative_base()