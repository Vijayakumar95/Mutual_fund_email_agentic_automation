import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import json
import uuid

# Import the agent and its state from email_agent.py
from email_agent import app, AgentState, ExtractedEntities, unmask_response

app_fastapi = FastAPI(title="Email Processing Agent API")

# --- Pydantic Models for API Request and Response ---
class EmailProcessRequest(BaseModel):
    email_content: str
    email_id: str = str(uuid.uuid4()) # Generate a new UUID if not provided
    # pii_mappings can be optionally provided if masking was done externally
    pii_mappings: dict = {}

class EmailProcessResponse(BaseModel):
    email_id: str
    classified_intent: str
    extracted_entities: ExtractedEntities
    action_taken: str
    final_response: str
    unmasked_response: str # Redundant but kept for consistency with agent state

# --- Helper function for masking (if needed for external emails) ---
# For this example, we assume incoming emails are already masked or don't contain PII
# If unmasked emails are expected, a PII masking step would be needed here.

@app_fastapi.post("/process_email", response_model=EmailProcessResponse)
async def process_email_endpoint(request: EmailProcessRequest):
    """
    Processes a single incoming email using the autonomous email response agent.
    """
    print(f"\n--- Received request for Email ID: {request.email_id} ---")
    
    # For API, we assume the incoming email_content is already masked if PII is a concern.
    # If not, a masking step would be integrated here.
    masked_content = request.email_content # Assuming content is already masked or no PII

    initial_state = {
        "email_id": request.email_id,
        "masked_content": masked_content,
        "pii_mappings": request.pii_mappings # Use provided PII mappings
    }

    try:
        final_state = app.invoke(initial_state)

        # Ensure extracted_entities is an instance of ExtractedEntities
        extracted_entities_data = final_state.get('extracted_entities', {})
        extracted_entities_instance = ExtractedEntities(**extracted_entities_data)

        return EmailProcessResponse(
            email_id=final_state.get('email_id', request.email_id),
            classified_intent=final_state.get('intent', 'unknown'),
            extracted_entities=extracted_entities_instance,
            action_taken=final_state.get('action_taken', 'No specific action.'),
            final_response=final_state.get('response', 'Could not process.'),
            unmasked_response=final_state.get('unmasked_response', 'Could not process.')
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing email: {e}")

if __name__ == "__main__":
    print("Starting FastAPI server...")
    print("Access the API documentation at: http://127.0.0.1:8000/docs")
    uvicorn.run(app_fastapi, host="127.0.0.1", port=8000)
