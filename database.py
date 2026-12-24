import os
from typing import Annotated
from fastapi import Depends
from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session,DeclarativeBase
from dotenv import load_dotenv
from typing import Annotated

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")
# engine = create_engine(DATABASE_URL)
engine = create_engine(DATABASE_URL, pool_pre_ping=True) # pool_pre_ping checks the connection first, so a dropped database connection does not crash the app
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
# Base = declarative_base()
class Base(DeclarativeBase):
    pass
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

DB = Annotated[Session, Depends(get_db)]
    