from sqlalchemy import Column, Integer, String, ForeignKey, Text,DateTime,func
from sqlalchemy.orm import relationship
from database import Base
from pgvector.sqlalchemy import Vector  

class Course(Base):
    __tablename__ = "courses"
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, nullable=False)
    course_embedding = Column(Vector(384), nullable=True)
    sections = relationship("Section", back_populates="course", cascade="all, delete-orphan")
