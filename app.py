from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from engine import ResearchAgent, DEMO_SOURCES, parse_sources

ROOT=Path(__file__).resolve().parent
app=FastAPI(title="ResearchLens AI",version="1.0.0")
agent=ResearchAgent()
class SearchRequest(BaseModel):
    question:str=Field(min_length=3,max_length=500)
    corpus:str|None=Field(default=None,max_length=100_000)

@app.get("/")
def home():
    return FileResponse(ROOT/"index.html")
@app.get("/api/demo")
def demo():
    return {"corpus":"\n\n".join(f"## {s.title}\n{s.text}" for s in DEMO_SOURCES)}
@app.post("/api/search")
def search(request:SearchRequest):
    try:
        result=agent.search(request.question,parse_sources(request.corpus) if request.corpus is not None else DEMO_SOURCES)
        result["demo"]=request.corpus is None
        return result
    except ValueError as e:
        raise HTTPException(status_code=400,detail=str(e)) from e
