from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .models import DDAInput, DDAResponse, AnalysisInput, AnalysisResponse
from .rl_agent import agent
import random
import pandas as pd
import numpy as np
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

def _select_next_topic(dda_input: DDAInput) -> str:
    """
    Pilih topik secara deterministik (tidak random):
    1) Jika topic_levels ada, pilih topik dengan level terendah.
    2) Jika tidak ada, pilih topik dengan akurasi terendah dari session_logs.
    3) Fallback ke topik terakhir atau "general".
    """
    if dda_input.topic_levels:
        valid_levels = {
            str(topic): int(level)
            for topic, level in dda_input.topic_levels.items()
            if topic is not None and str(topic).strip() != ""
        }
        if valid_levels:
            return sorted(valid_levels.items(), key=lambda x: (x[1], x[0]))[0][0]

    if dda_input.session_logs:
        topic_stats = {}
        for log in dda_input.session_logs:
            topic = (log.topic or "general").strip() or "general"
            if topic not in topic_stats:
                topic_stats[topic] = {"correct": 0, "total": 0}
            topic_stats[topic]["total"] += 1
            if log.is_correct:
                topic_stats[topic]["correct"] += 1

        if topic_stats:
            weakest_topic = min(
                topic_stats.items(),
                key=lambda x: (
                    (x[1]["correct"] / x[1]["total"]) if x[1]["total"] > 0 else 0,
                    x[0]
                )
            )[0]
            return weakest_topic

        last_topic = (dda_input.session_logs[-1].topic or "general").strip()
        return last_topic if last_topic else "general"

    return "general"


@app.post("/recommend", response_model=DDAResponse)
async def get_recommendation(dda_input: DDAInput):
    # 1. Agen belajar dari jawaban terakhir dengan topic levels
    agent.update_q_table(dda_input)

    # 2. Pilih topik secara deterministik agar sesuai topic bank soal peserta
    next_topic = _select_next_topic(dda_input)

    # 3. Pilih difficulty berikutnya berdasarkan state (accuracy, topic_level)
    next_difficulty = agent.choose_action(dda_input, next_topic)

    # 4. Dapatkan insight topic level yang direkomendasikan
    _, topic_level = agent.get_topic_recommendation(dda_input, next_topic)

    return DDAResponse(
        next_difficulty=next_difficulty,
        next_topic=next_topic,
        recommended_topic_level=topic_level
    )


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
            topic = l.dda_topic if l.dda_topic is not None else 'n/a'
        else:
            difficulty = l.non_dda_difficulty if l.non_dda_difficulty is not None else 'n/a'
            topic = l.non_dda_topic if l.non_dda_topic is not None else 'n/a'
        
        logs.append({
            'created_at': l.created_at,
            'difficulty': difficulty,
            'topic': topic,
            'previous_score': l.previous_score if l.previous_score is not None else None,
            'payload': l.payload,
            'used_dda': l.used_dda if hasattr(l, 'used_dda') else True,
            'topic_levels': l.topic_levels if l.topic_levels else {}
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
    
    # NEW: Topic distribution
    summary['by_topic'] = df['topic'].value_counts().to_dict()
    
    # NEW: Average topic level from latest topic_levels
    all_topic_levels = []
    for tl in df['topic_levels']:
        if tl and isinstance(tl, dict):
            all_topic_levels.extend(tl.values())
    if all_topic_levels:
        summary['avg_topic_level'] = float(np.mean(all_topic_levels))
        summary['max_topic_level'] = int(np.max(all_topic_levels))
    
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

    # NEW: Pie chart for topics
    try:
        topic_counts = df['topic'].value_counts()
        if not topic_counts.empty:
            fig_topic, ax_topic = plt.subplots(figsize=(6,4))
            topic_counts.plot.pie(ax=ax_topic, autopct='%1.1f%%', startangle=90, colormap='Set3')
            ax_topic.set_ylabel('')
            ax_topic.set_title('Restart by Topic')
            graphs['topic_pie'] = _plot_to_base64(fig_topic)
        else:
            graphs['topic_pie'] = ''
    except Exception:
        graphs['topic_pie'] = ''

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

