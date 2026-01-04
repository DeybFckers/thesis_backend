#models.py
from sqlalchemy import Column, String, LargeBinary
from database import Base

class FaceTemplate(Base):
    __tablename__ = "face_templates"

    user_id = Column(String, primary_key=True, index=True)
    encrypted_template = Column(LargeBinary, nullable=False)
