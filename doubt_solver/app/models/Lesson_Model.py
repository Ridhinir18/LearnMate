from sqlalchemy import Column, Integer, String, ForeignKey, Text,DateTime,func
from sqlalchemy.orm import relationship
from database import Base
from pgvector.sqlalchemy import Vector  

class Lesson(Base):
    __tablename__ = "lessons"
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, nullable=False)
    content = Column(Text, nullable=True) 
    section_id = Column(Integer, ForeignKey("sections.id"),nullable=False)
    section = relationship("Section", back_populates="lessons")
    lesson_embedding = Column(Vector(384), nullable=True)