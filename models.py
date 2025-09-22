# backend/models.py
from typing import Optional
from datetime import datetime
from sqlmodel import SQLModel, Field

class Checkin(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    team_id: str
    title: str
    created_by: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    status: str = Field(default="open")  # "open" | "closed"
    summary: Optional[str] = None

class CheckinQuestion(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    checkin_id: int = Field(foreign_key="checkin.id")
    idx: int
    text: str

class CheckinResponse(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    checkin_id: int = Field(foreign_key="checkin.id")
    question_id: int = Field(foreign_key="checkinquestion.id")
    user_name: str
    text: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
