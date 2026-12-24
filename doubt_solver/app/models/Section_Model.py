from sqlalchemy import Column, Integer, String, ForeignKey, Text,DateTime,func
from sqlalchemy.orm import relationship
from database import Base
from pgvector.sqlalchemy import Vector  

class Section(Base):
    __tablename__ = "sections"
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, nullable=False)
    course_id = Column(Integer, ForeignKey("courses.id"), nullable=False)
    section_embedding = Column(Vector(384), nullable=True)
    course = relationship("Course", back_populates="sections")
    lessons = relationship("Lesson", back_populates="section", cascade="all, delete-orphan")