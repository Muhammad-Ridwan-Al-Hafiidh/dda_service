from pydantic import BaseModel
from typing import List, Optional, Any, Dict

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
    topic_levels: Optional[Dict[str, int]] = None  # Track level per topik

class DDAResponse(BaseModel):
    """
    Output dari DDA, merekomendasikan soal berikutnya.
    """
    next_difficulty: str
    next_topic: str
    recommended_topic_level: Optional[int] = None


class RestartLog(BaseModel):
    created_at: str
    dda_difficulty: Optional[str] = None
    non_dda_difficulty: Optional[str] = None
    previous_score: Optional[float] = None
    payload: Optional[List[Any]] = []
    used_dda: Optional[bool] = True
    dda_topic: Optional[str] = None
    non_dda_topic: Optional[str] = None
    topic_levels: Optional[Dict[str, int]] = None  # Snapshot topik levels saat restart

class AnalysisInput(BaseModel):
    workout_id: Optional[int] = None
    restart_logs: List[RestartLog]

class AnalysisResponse(BaseModel):
    summary: dict
    graphs: dict
