from sqlalchemy import Column, Integer, String, ForeignKey, Text,DateTime,func
from sqlalchemy.orm import relationship
from database import Base
from pgvector.sqlalchemy import Vector 

class VideoSummary(Base):
    __tablename__ = "video_summaries"
    id = Column(Integer, primary_key=True, index=True)
    video_id = Column(String(11), nullable=False, index=True)
    video_url = Column(String(255), nullable=False)
    raw_transcript = Column(Text, nullable=True)
    detailed_notes = Column(Text, nullable=False)
    summary_embedding = Column(Vector(384), nullable=True)
