from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from .routes import hardware, processing

app = FastAPI(title="Underwater Image Processing API")

# Setup CORS for the React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(hardware.router, prefix="/api/hardware", tags=["Hardware"])
app.include_router(processing.router, prefix="/api/processing", tags=["Processing"])

@app.get("/")
def read_root():
    return {"status": "Control Center API is running."}
