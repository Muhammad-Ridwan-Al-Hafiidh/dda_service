from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .models import DDAInput, DDAResponse, AnalysisInput, AnalysisResponse
from .rl_agent import agent
import random
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
from typing import Dict

app = FastAPI(
    title="Dynamic Difficulty Adjustment (DDA) Service",
    description="Layanan yang memberikan rekomendasi soal ujian berdasarkan Reinforcement Learning.",
    version="1.0.0"
)

# Allow CORS from the laramint app (adjust origins as needed)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/recommend", response_model=DDAResponse)
async def get_recommendation(dda_input: DDAInput):
    # 1. Agen belajar dari jawaban terakhir
    agent.update_q_table(dda_input)

    # 2. Agen memilih difficulty berikutnya
    next_difficulty = agent.choose_action(dda_input)

    # 3. Pilih topik berikutnya (logika sederhana untuk contoh ini)
    available_topics = list(set(log.topic for log in dda_input.session_logs)) if dda_input.session_logs else ["general"]
    next_topic = random.choice(available_topics)

    return DDAResponse(next_difficulty=next_difficulty, next_topic=next_topic)


def _plot_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return 'data:image/png;base64,' + base64.b64encode(buf.read()).decode('utf-8')


def extract_topics_from_payload(payload):
    """Extract topics dari payload WorkOutQuiz items"""
    topics = []
    if not payload:
        return topics
    
    # payload adalah list of WorkOutQuiz dicts dengan question_id
    # Dari browser, tidak ada topic field di WorkOutQuiz
    # Jadi return empty list - akan dihandle di client side
    return topics


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze(input: AnalysisInput):
    # Convert restart logs to DataFrame
    logs = []
    for l in input.restart_logs:
        # Gunakan non_dda_difficulty untuk Non-DDA, dda_difficulty untuk DDA
        if l.used_dda:
            difficulty = l.dda_difficulty if l.dda_difficulty is not None else 'n/a'
        else:
            difficulty = l.non_dda_difficulty if l.non_dda_difficulty is not None else 'n/a'
        
        logs.append({
            'created_at': l.created_at,
            'difficulty': difficulty,
            'previous_score': l.previous_score if l.previous_score is not None else None,
            'payload': l.payload,
            'used_dda': l.used_dda if hasattr(l, 'used_dda') else True
        })

    if len(logs) == 0:
        return AnalysisResponse(summary={'total_restarts': 0}, graphs={})

    df = pd.DataFrame(logs)
    try:
        df['created_at'] = pd.to_datetime(df['created_at'])
    except Exception:
        pass

    summary: Dict = {}
    summary['total_restarts'] = len(df)
    summary['by_difficulty'] = df['difficulty'].value_counts().to_dict()
    if 'previous_score' in df.columns:
        summary['avg_previous_score'] = df['previous_score'].dropna().mean() if not df['previous_score'].dropna().empty else None
        summary['avg_previous_score_by_difficulty'] = df.groupby('difficulty')['previous_score'].mean().dropna().to_dict()

    if 'used_dda' in df.columns:
        try:
            summary['used_dda_rate'] = float(df['used_dda'].astype(bool).mean())
        except Exception:
            summary['used_dda_rate'] = None

    graphs = {}

    # Pie chart: difficulty distribution
    try:
        counts = df['difficulty'].value_counts()
        fig1, ax1 = plt.subplots(figsize=(6,4))
        counts.plot.pie(ax=ax1, autopct='%1.1f%%', startangle=90)
        ax1.set_ylabel('')
        ax1.set_title('Restart by Difficulty')
        graphs['difficulty_pie'] = _plot_to_base64(fig1)
    except Exception:
        graphs['difficulty_pie'] = ''

    # Time series: previous_score over time
    try:
        if 'previous_score' in df.columns:
            df_ts = df.dropna(subset=['previous_score']).sort_values('created_at')
            fig2, ax2 = plt.subplots(figsize=(8,3))
            if not df_ts.empty:
                ax2.plot(df_ts['created_at'], df_ts['previous_score'], marker='o', linestyle='-')
                ax2.set_xlabel('Time')
                ax2.set_ylabel('Previous Score')
                ax2.set_title('Previous Score Over Restarts')
                ax2.grid(True)
            graphs['score_timeseries'] = _plot_to_base64(fig2)
        else:
            graphs['score_timeseries'] = ''
    except Exception:
        graphs['score_timeseries'] = ''

    return AnalysisResponse(summary=summary, graphs=graphs)


@app.get("/")
async def root():
    return {"message": "DDA Service is running. Use the /recommend endpoint to get recommendations."}

@app.post('/admin/clear')
async def clear_data(clear_q_table: bool = True):
    """
    Admin: clear in-memory DDA service state.
    This clears the RL agent Q-table when `clear_q_table` is true.
    Calling this will NOT delete any external DB records (Laravel).
    """
    if clear_q_table:
        try:
            agent.q_table[:] = 0
        except Exception:
            pass
    return {"cleared": {"q_table": bool(clear_q_table)}}
