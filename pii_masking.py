
import pandas as pd
import re
import json

def mask_pii_and_create_mappings(input_csv_path, masked_csv_path, mappings_json_path):
    """
    Reads a CSV file, masks PII in the 'Email_Content' column,
    and creates a mapping of the original PII to its masked placeholder.

    Args:
        input_csv_path (str): Path to the input CSV file.
        masked_csv_path (str): Path to save the CSV with masked data.
        mappings_json_path (str): Path to save the PII mappings as a JSON file.
    """
    try:
        df = pd.read_csv(input_csv_path)
    except FileNotFoundError:
        print(f"Error: The file {input_csv_path} was not found.")
        return

    pii_patterns = {
        'FOLIO_NUMBER': r'(?!DIST)\b[a-zA-Z]{4}-\d{6}\b',
        'DISTRIBUTOR_ID': r'DIST-\d{6}',
        'PAN': r'[A-Z]{5}[0-9]{4}[A-Z]{1}',
        'EMAIL': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    }

    pii_mappings = {}
    masked_contents = []

    for index, row in df.iterrows():
        email_id = row['Email_ID']
        content = str(row['Email_Content'])
        
        current_email_mappings = {}
        pii_counters = {pii_type: 1 for pii_type in pii_patterns}

        for pii_type, pattern in pii_patterns.items():
            # Use a function for substitution to handle multiple matches
            def replace_and_map(match):
                original_pii = match.group(0)
                placeholder = f"PII_{pii_type}_{pii_counters[pii_type]}"
                
                # Store mapping
                current_email_mappings[placeholder] = original_pii
                
                pii_counters[pii_type] += 1
                return placeholder

            content = re.sub(pattern, replace_and_map, content)

        if current_email_mappings:
            pii_mappings[email_id] = current_email_mappings
        
        masked_contents.append(content)

    df['Masked_Email_Content'] = masked_contents

    # Save the masked DataFrame to a new CSV
    # We keep the original content for now but can drop it later if needed
    df.to_csv(masked_csv_path, index=False)
    print(f"Masked data saved to {masked_csv_path}")

    # Save the mappings to a JSON file
    with open(mappings_json_path, 'w') as f:
        json.dump(pii_mappings, f, indent=4)
    print(f"PII mappings saved to {mappings_json_path}")


if __name__ == "__main__":
    INPUT_CSV = 'C:/Users/MJ665GV/Downloads/node-v22.17.0-win-x64/node-v22.17.0-win-x64/ML_CASE_STUDY/mutual_fund_emails_dataset.csv'
    MASKED_CSV = 'C:/Users/MJ665GV/Downloads/node-v22.17.0-win-x64/node-v22.17.0-win-x64/ML_CASE_STUDY/masked_emails_new.csv'
    MAPPINGS_JSON = 'C:/Users/MJ665GV/Downloads/node-v22.17.0-win-x64/node-v22.17.0-win-x64/ML_CASE_STUDY/pii_mappings_new.json'
    
    mask_pii_and_create_mappings(INPUT_CSV, MASKED_CSV, MAPPINGS_JSON)
