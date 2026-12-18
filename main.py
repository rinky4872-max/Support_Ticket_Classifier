
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# Create FastAPI application
app = FastAPI(
    title="Intelligent Support Ticket Classifier",
    description="Predict ticket category, priority and support team",
    version="1.0"
)

# Load saved ML model
model = joblib.load("ticket_model.joblib")

# Define input format
class TicketRequest(BaseModel):
    ticket: str


# Priority assignment

def assign_priority(ticket):

    ticket = ticket.lower()

    high_keywords = [
        "urgent",
        "emergency",
        "immediately",
        "not received",
        "20 days",
        "10 days",
        "15 days",
        "critical"
    ]

    medium_keywords = [
        "delayed",
        "late",
        "waiting",
        "pending"
    ]

    if any(word in ticket for word in high_keywords):
        return "High"

    elif any(word in ticket for word in medium_keywords):
        return "Medium"

    else:
        return "Low"


# Team assignment
def assign_team(category):

    teams = {
        "Delivery": "Logistics Team",
        "Refund": "Refund Team",
        "Payment": "Payments Team",
        "Product": "Product Support Team",
        "Account": "Account Support Team"
    }

    return teams.get(category, "General Support Team")


# API endpoint
@app.post("/predict")
def predict_ticket(request: TicketRequest):

    ticket = request.ticket.strip()

    if not ticket:
        return {"error": "Ticket cannot be empty"}

    category = model.predict([ticket])[0]

    priority = assign_priority(ticket)

    team = assign_team(category)

    return {
        "ticket": ticket,
        "category": category,
        "priority": priority,
        "assigned_team": team
    }
