from sqlalchemy import Column, Integer, String, Text, DateTime, func
from database import Base
from pgvector.sqlalchemy import Vector  

class Document(Base):
    __tablename__ = "documents"
    id = Column(Integer, primary_key=True, index=True,autoincrement=True)
    filename = Column(String, nullable=False)
    text_content = Column(Text, nullable=False)      
    embedding = Column(Vector(384), nullable=False)    
    created_at = Column(DateTime, default=func.now())  