# backend/schemas.py
from typing import List, Optional
from pydantic import BaseModel

class CheckinCreate(BaseModel):
    title: str
    questions: List[str]
    created_by: str

class CheckinListItem(BaseModel):
    id: int
    title: str
    status: str
    created_at: str
    question_count: int
    response_count: int
    summary: Optional[str] = None

class CheckinDetail(BaseModel):
    id: int
    title: str
    status: str
    created_at: str
    summary: Optional[str]
    questions: List[dict]
    responses_count: int
    my_responses: List[dict] = []

class ResponseCreate(BaseModel):
    question_id: int
    user_name: str
    text: str
