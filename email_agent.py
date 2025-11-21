
import pandas as pd
import json
from typing import TypedDict, Optional

from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from pydantic import BaseModel, Field
from langchain_ollama.chat_models import ChatOllama

# --- Pydantic Models for Structured Extraction ---
class ExtractedEntities(BaseModel):
    """Data model for extracted entities from an email."""
    folio_number: Optional[str] = Field(description="The folio number mentioned in the email, which is a placeholder like 'PII_FOLIO_NUMBER_1'")
    pan_number: Optional[str] = Field(description="The PAN number mentioned in the email, which is a placeholder like 'PII_PAN_1'")
    distributor_id: Optional[str] = Field(description="The distributor ID mentioned in the email, which is a placeholder like 'PII_DISTRIBUTOR_ID_1'")
    amount: Optional[float] = Field(description="The transaction amount mentioned in the email")

# --- Agent State Definition ---
class AgentState(TypedDict):
    """
    Represents the state of our email processing agent.
    """
    email_id: str
    masked_content: str
    pii_mappings: dict
    intent: Optional[str]
    extracted_entities: Optional[dict]
    response: Optional[str]
    action_taken: Optional[str] # To describe the action taken by the specialized agent
    unmasked_response: Optional[str] # To hold the final, user-facing response

# --- Node Definitions ---

def classify_intent(state: AgentState) -> dict:
    """
    This node uses a local LLM via Ollama to classify the email's intent.
    """
    print("--- Classifying Intent using Ollama ---")
    try:
        llm = ChatOllama(model="gemma3:4b", temperature=0)
    except Exception as e:
        print(f"\n--- ERROR: Could not connect to Ollama. Please ensure it's running. Details: {e} ---")
        return {"intent": "ollama_connection_error"}

    prompt = ChatPromptTemplate.from_template(
        """Analyze the following email content and classify its primary intent.
        Choose ONLY one from the following categories, considering the keywords and typical phrases:
        [account_statement_request (keywords: statement, folio, month, year), 
        distributor_payout_query (keywords: distributor, commission, payout, discrepancy, ID), 
        general_inquiry (keywords: question, query, contact, update details, tax, exit load, assistance), 
        redemption_request (keywords: redeem, redemption, amount, process, investment), 
        complaint_escalation (keywords: complaint, delay, issue, incorrect, escalate), 
        kyc_compliance_issue (keywords: KYC, FATCA, update, documents, incomplete, PAN), 
        sip_modification (keywords: SIP, update, modify, start, stop, amount), 
        fund_performance_query (keywords: performance, NAV, historical, fund, scheme)]

        If the email does not clearly fit any of these, classify it as 'general_inquiry'.

        Email Content:
        "{email_content}"

        Return only the single category name and nothing else.
        Classification:"""
    )
    
    classification_chain = prompt | llm | StrOutputParser()
    intent = classification_chain.invoke({"email_content": state['masked_content']})
    intent = intent.strip().replace('[', '').replace(']', '')
    
    print(f"Intent Found: {intent}")
    return {"intent": intent}

def extract_entities(state: AgentState) -> dict:
    """
    This node uses the LLM to extract structured entities from the email content.
    """
    print("--- Extracting Entities using Ollama ---")
    
    llm = ChatOllama(model="gemma3:4b", format="json", temperature=0)
    parser = JsonOutputParser(pydantic_object=ExtractedEntities)

    prompt = ChatPromptTemplate.from_template(
        """From the email content below, extract the relevant entities.
        Follow the JSON schema provided. If a value is not present, leave it as null.
        
        JSON Schema:
        {schema}

        Email Content:
        "{email_content}"
        
        Extracted JSON:"""
    )
    
    extraction_chain = prompt | llm | parser
    
    entities = extraction_chain.invoke({
        "schema": parser.get_format_instructions(),
        "email_content": state['masked_content']
    })
    
    print(f"Extracted Entities: {entities}")
    return {"extracted_entities": entities}

    print(f"Intent Found: {intent}")
    return {"intent": intent}

def get_account_statement_node(state: AgentState) -> dict:
    print("--- Handling Account Statement Request ---")
    entities = state.get("extracted_entities", {})
    folio = entities.get("folio_number", "your account")
    response = f"Your request for an account statement for {folio} has been noted. It will be processed shortly."
    action = f"Generated and emailed account statement for {folio}."
    return {"response": response, "action_taken": action}

def handle_distributor_payout_node(state: AgentState) -> dict:
    print("--- Handling Distributor Payout Query ---")
    entities = state.get("extracted_entities", {})
    distributor_id = entities.get("distributor_id", "your distributor ID")
    response = f"We have received your query regarding distributor payout for ID {distributor_id}. Our team will investigate and get back to you."
    action = f"Initiated investigation for distributor payout discrepancy for ID {distributor_id}."
    return {"response": response, "action_taken": action}

def general_inquiry_node(state: AgentState) -> dict:
    print("--- Handling General Inquiry ---")
    response = "Thank you for your query. We will get back to you shortly or escalate to a human agent if needed."
    action = "Provided general acknowledgment; potentially escalated for human review."
    return {"response": response, "action_taken": action}

def process_redemption_node(state: AgentState) -> dict:
    print("--- Processing Redemption Request ---")
    entities = state.get("extracted_entities", {})
    folio = entities.get("folio_number", "your account")
    amount = entities.get("amount")
    amount_str = f" for the amount of ₹{amount}" if amount else ""
    response = f"Your redemption request for {folio}{amount_str} has been received and will be processed within the stipulated timeline."
    action = f"Acknowledged and initiated redemption process for {folio}{amount_str}."
    return {"response": response, "action_taken": action}

def handle_complaint_node(state: AgentState) -> dict:
    print("--- Handling Complaint/Escalation ---")
    entities = state.get("extracted_entities", {})
    folio = entities.get("folio_number", "your account")
    response = f"We are sorry for the inconvenience regarding {folio}. Your complaint has been registered and escalated to our customer support team for urgent resolution."
    action = f"Registered and escalated complaint for {folio}."
    return {"response": response, "action_taken": action}

def update_kyc_node(state: AgentState) -> dict:
    print("--- Handling KYC/Compliance Issue ---")
    entities = state.get("extracted_entities", {})
    folio = entities.get("folio_number", "your account")
    response = f"We have received your request to update KYC/compliance details for {folio}. This requires human review and approval. Our team will contact you with the necessary steps and required documents."
    action = f"Initiated KYC/compliance update process for {folio}; pending human review and approval."
    return {"response": response, "action_taken": action}

def modify_sip_node(state: AgentState) -> dict:
    print("--- Handling SIP Modification ---")
    entities = state.get("extracted_entities", {})
    folio = entities.get("folio_number", "your account")
    amount = entities.get("amount")
    amount_str = f" to ₹{amount}" if amount else ""
    response = f"Your request to modify SIP details for {folio}{amount_str} has been received. We will process this change shortly."
    action = f"Acknowledged and initiated SIP modification for {folio}{amount_str}."
    return {"response": response, "action_taken": action}

def get_fund_performance_node(state: AgentState) -> dict:
    print("--- Handling Fund Performance Query ---")
    entities = state.get("extracted_entities", {})
    fund_name = entities.get("fund_name", "the requested fund") # Assuming fund_name can be extracted
    response = f"We are compiling the historical performance and current NAV for {fund_name}. This information will be sent to you shortly."
    action = f"Retrieved fund performance data for {fund_name}."
    return {"response": response, "action_taken": action}

def consolidate_response(state: AgentState) -> dict:
    """
    Consolidates the response and action taken from the specialized nodes.
    """
    print("--- Consolidating Response ---")
    # The response and action_taken should already be set by the previous specialized node
    return {"response": state.get("response"), "action_taken": state.get("action_taken")}



def unmask_response(state: AgentState) -> dict:
    """
    Replaces PII placeholders in the final response with their original values.
    """
    print("--- Unmasking Final Response ---")
    unmasked_resp = state["response"]
    pii_map = state["pii_mappings"]

    for placeholder, original_value in pii_map.items():
        unmasked_resp = unmasked_resp.replace(placeholder, original_value)

    print(f"Final Unmasked Response: {unmasked_resp}")
    return {"unmasked_response": unmasked_resp}

# --- Graph Definition ---
workflow = StateGraph(AgentState)

workflow.add_node("classify_intent", classify_intent)
workflow.add_node("extract_entities", extract_entities)
workflow.add_node("get_account_statement_node", get_account_statement_node)
workflow.add_node("handle_distributor_payout_node", handle_distributor_payout_node)
workflow.add_node("general_inquiry_node", general_inquiry_node)
workflow.add_node("process_redemption_node", process_redemption_node)
workflow.add_node("handle_complaint_node", handle_complaint_node)
workflow.add_node("update_kyc_node", update_kyc_node)
workflow.add_node("modify_sip_node", modify_sip_node)
workflow.add_node("get_fund_performance_node", get_fund_performance_node)
workflow.add_node("consolidate_response", consolidate_response)
workflow.add_node("unmask_response", unmask_response) # Re-adding this node

workflow.set_entry_point("classify_intent")

def route_email(state: AgentState):
    intent = state.get("intent")
    if intent == "account_statement_request":
        return "get_account_statement_node"
    elif intent == "distributor_payout_query":
        return "handle_distributor_payout_node"
    elif intent == "general_inquiry":
        return "general_inquiry_node"
    elif intent == "redemption_request":
        return "process_redemption_node"
    elif intent == "complaint_escalation":
        return "handle_complaint_node"
    elif intent == "kyc_compliance_issue":
        return "update_kyc_node"
    elif intent == "sip_modification":
        return "modify_sip_node"
    elif intent == "fund_performance_query":
        return "get_fund_performance_node"
    else:
        # Fallback for unhandled or error intents
        return "general_inquiry_node"

workflow.add_edge("classify_intent", "extract_entities")
workflow.add_conditional_edges(
    "extract_entities",
    route_email,
    {
        "get_account_statement_node": "get_account_statement_node",
        "handle_distributor_payout_node": "handle_distributor_payout_node",
        "general_inquiry_node": "general_inquiry_node",
        "process_redemption_node": "process_redemption_node",
        "handle_complaint_node": "handle_complaint_node",
        "update_kyc_node": "update_kyc_node",
        "modify_sip_node": "modify_sip_node",
        "get_fund_performance_node": "get_fund_performance_node",
    },
)

# All specialized nodes will lead to the consolidate_response node
workflow.add_edge("get_account_statement_node", "consolidate_response")
workflow.add_edge("handle_distributor_payout_node", "consolidate_response")
workflow.add_edge("general_inquiry_node", "consolidate_response")
workflow.add_edge("process_redemption_node", "consolidate_response")
workflow.add_edge("handle_complaint_node", "consolidate_response")
workflow.add_edge("update_kyc_node", "consolidate_response")
workflow.add_edge("modify_sip_node", "consolidate_response")
workflow.add_edge("get_fund_performance_node", "consolidate_response")

workflow.add_edge("consolidate_response", "unmask_response")
workflow.add_edge("unmask_response", END)

app = workflow.compile()

# --- Main Execution Block ---
if __name__ == "__main__":
    try:
        masked_df = pd.read_csv("C:/Users/MJ665GV/Downloads/node-v22.17.0-win-x64/node-v22.17.0-win-x64/ML_CASE_STUDY/masked_emails_new.csv")
        with open("C:/Users/MJ665GV/Downloads/node-v22.17.0-win-x64/node-v22.17.0-win-x64/ML_CASE_STUDY/pii_mappings_new.json", 'r') as f:
            pii_mappings = json.load(f)
    except FileNotFoundError:
        print("Error: Make sure 'masked_emails_new.csv' and 'pii_mappings_new.json' are in the correct directory.")
        exit()

    if not masked_df.empty:
        processed_results = []
        
        # Process all emails in the DataFrame
        for index, sample_email in masked_df.iterrows():
            email_id = sample_email['Email_ID']
            
            initial_state = {
                "email_id": email_id,
                "masked_content": sample_email['Masked_Email_Content'],
                "pii_mappings": pii_mappings.get(email_id, {})
            }
            
            print("\n" + "="*50)
            print(f"--- Starting Agent for Email ID: {email_id} ---")
            # print(f"Masked Content:\n{initial_state['masked_content'].encode('utf-8').decode('cp1252', 'ignore')}") # Removed for cleaner output
            
            final_state = app.invoke(initial_state)
            
            processed_results.append({
                "Email_ID": email_id,
                "Original_Category": sample_email['Category'],
                "Masked_Email_Content": sample_email['Masked_Email_Content'],
                "Classified_Intent": final_state.get('intent'),
                "Action_Taken": final_state.get('action_taken'),
                "Final_Response": final_state.get('unmasked_response')
            })
            
            print("\n--- Agent Finished ---")
            print(f"Classified Intent: {final_state.get('intent')}")
            print(f"Action Taken: {final_state.get('action_taken')}")
            print(f"Final Response: {final_state.get('unmasked_response')}")
            print("="*50 + "\n")

        # Save all processed results to a new CSV
        output_df = pd.DataFrame(processed_results)
        output_csv_path = "C:/Users/MJ665GV/Downloads/node-v22.17.0-win-x64/node-v22.17.0-win-x64/ML_CASE_STUDY/processed_emails_output.csv"
        output_df.to_csv(output_csv_path, index=False)
        print(f"All processed emails saved to {output_csv_path}")

    else:
        print("The masked emails CSV is empty.")
