# AI-Powered Chatbot for Automated Customer Support

**Multimedia University of Kenya** | BSc Computer Technology  
Group Project — CIT 2023/2024

---

## Project Overview
An AI-powered chatbot for e-commerce customer support, built with:
- **Backend**: Python 3.12 + FastAPI
- **NLP**: NLTK (tokenization, lemmatization, intent classification)
- **ML Model**: Feedforward neural network (numpy, TensorFlow-style)
- **Database**: SQLite (prototype) → PostgreSQL (production)
- **Frontend**: HTML5 + CSS3 + Vanilla JavaScript
- **Auth**: bcrypt password hashing
- **API**: REST endpoints

## Project Structure (Appendix B)
```
AI-Chatbot-System/
├── backend/
│   ├── routes/chatbot_routes.py   # REST API endpoints
│   ├── services/
│   │   ├── nlp_service.py         # NLTK NLP pipeline
│   │   └── response_engine.py     # Response generation
│   ├── models/ml_model.py         # ML intent classifier
│   └── database/db.py             # SQLite operations
├── frontend/
│   └── index.html                 # Web interface (HTML/JS/CSS)
├── data/training_data.json        # Intent training data
├── logs/                          # System logs (auto-generated)
├── main.py                        # FastAPI entry point
└── requirements.txt
```

## Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the server
```bash
python main.py
```
Or with uvicorn directly:
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Open in browser
```
http://localhost:8000
```

## API Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | /api/chat | Send message, get AI response |
| POST | /api/auth/register | Register new user |
| POST | /api/auth/login | Login |
| GET | /api/admin/stats | Performance metrics |
| GET | /api/admin/logs | System logs |
| GET | /api/admin/intents | Trained intents list |
| GET | /api/session/{id}/history | Chat history |
| GET | /api/health | Health check |

## Group Members
- Lumbasi Maxwell Kanyo - CIT-222-110/2023
- Rodney Kuria - CIT-222-014/2023
- Peter Mutunga - CIT-222-095/2023
- Anderson Ndungu - CIT-222-019/2023 (Group Leader)
- Kiplangat Wayne - CIT-222-094/2023
- Edina Naitore - CIT-222-001/2022
- Mercy Chebet - CIT-222-029/2023
- Collins Kamiri - CIT-222-008/2023
- Philemon Ngaina - CIT-222-117/2023
