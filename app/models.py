from pydantic import BaseModel
from typing import List, Optional, Any

class ExamLog(BaseModel):
    """
    Mewakili log jawaban dari seorang peserta ujian.
    """
    question_id: int
    difficulty: str  # 'easy', 'medium', 'hard'
    is_correct: bool
    topic: str
    answer_time_seconds: Optional[float] = None

class DDAInput(BaseModel):
    """
    Input untuk DDA, berisi histori pengerjaan ujian peserta.
    """
    user_id: str
    session_logs: List[ExamLog]

class DDAResponse(BaseModel):
    """
    Output dari DDA, merekomendasikan soal berikutnya.
    """
    next_difficulty: str
    next_topic: str


class RestartLog(BaseModel):
    created_at: str
    dda_difficulty: Optional[str] = None
    non_dda_difficulty: Optional[str] = None
    previous_score: Optional[float] = None
    payload: Optional[List[Any]] = []
    used_dda: Optional[bool] = True

class AnalysisInput(BaseModel):
    workout_id: Optional[int] = None
    restart_logs: List[RestartLog]

class AnalysisResponse(BaseModel):
    summary: dict
    graphs: dict
