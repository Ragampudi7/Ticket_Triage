"""FastAPI service: classify, store and report on support tickets."""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from app import db, model

REVIEW_THRESHOLD = 0.5  # below this, a human should check the prediction


class TicketIn(BaseModel):
    text: str = Field(max_length=2000)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 5:
            raise ValueError("text must have at least 5 characters")
        return v


def db_path() -> str:
    return os.getenv("TICKET_DB", "tickets.db")


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init(db_path())
    app.state.model = model.train()  # trains in well under a second
    yield


app = FastAPI(title="Support Ticket Triage API", lifespan=lifespan)


@app.post("/tickets", status_code=201)
def create_ticket(ticket: TicketIn):
    category, confidence = model.predict(app.state.model, ticket.text)
    review = confidence < REVIEW_THRESHOLD
    ticket_id = db.insert(db_path(), ticket.text, category, confidence, review)
    return {"id": ticket_id, "category": category,
            "confidence": round(confidence, 3), "needs_review": review}


@app.get("/tickets")
def list_tickets(category: str | None = None):
    return db.fetch(db_path(), category)


@app.get("/stats")
def get_stats():
    return db.stats(db_path())
