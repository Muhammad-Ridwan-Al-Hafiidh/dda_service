"""
Skrip kecil untuk mengirim contoh request ke service DDA.
Jalankan setelah server uvicorn berjalan:

python run_recommend.py
"""
import requests
import json

url = "http://127.0.0.1:8001/recommend"
payload = {
    "user_id": "student_123",
    "session_logs": [
        {"question_id": 1, "difficulty": "easy", "is_correct": True, "topic": "algebra", "answer_time_seconds": 12.3},
        {"question_id": 2, "difficulty": "medium", "is_correct": False, "topic": "algebra", "answer_time_seconds": 25.0},
        {"question_id": 3, "difficulty": "medium", "is_correct": True, "topic": "geometry", "answer_time_seconds": 18.7}
    ]
}

resp = requests.post(url, json=payload)
print('status:', resp.status_code)
print(resp.json())
