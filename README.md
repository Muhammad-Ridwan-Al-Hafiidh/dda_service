# DDA Service (FastAPI)

Simple Dynamic Difficulty Adjustment microservice using a Q-learning agent.

Quickstart:

1. Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Run the service (bind to port 8001 so it doesn't conflict with the main app):

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
```

3. Test the endpoint:

```powershell
python run_recommend.py
```

Integration notes:
- Call `POST http://127.0.0.1:8001/recommend` with JSON body matching `DDAInput`.
- The response contains `next_difficulty` and `next_topic`.
