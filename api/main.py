"""API : uvicorn api.main:app"""
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.assistant import Assistant
from src.scenario import Engine, Scenario

app = FastAPI(title="Moteur de décision des ventes", version="1.0")


@lru_cache
def engine():
    return Engine()


@lru_cache
def assistant():
    return Assistant(engine())


class ScenarioIn(BaseModel):
    target: str = "ALL"
    price_pct: float = Field(0, ge=-30, le=30)
    demand_pct: float = Field(0, ge=-90, le=200)
    budget_pct: float = Field(0, ge=-90, le=200)
    margin: float | None = Field(None, ge=1, le=90)
    order_line: float | None = Field(None, ge=0, le=100)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/health")
def health():
    return dict(status="ok", week=engine().week, products=len(engine().items))


@app.post("/scenario")
def scenario(s: ScenarioIn):
    try:
        return engine().run(Scenario(**s.model_dump()))
    except KeyError as e:
        raise HTTPException(404, e.args[0])


@app.post("/ask")
def ask(q: Question):
    return assistant().ask(q.question)
