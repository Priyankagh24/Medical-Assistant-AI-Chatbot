import requests
from config import API_URL


def upload_pdfs_api(files):
    files_payload = [("files", (f.name, f.read(), "application/pdf")) for f in files]
    print(f"[DEBUG] Hitting: {API_URL}/upload_pdfs/ with {len(files_payload)} file(s)")
    response = requests.post(f"{API_URL}/upload_pdfs/", files=files_payload)
    print(f"[DEBUG] Response: {response.status_code} - {response.text}")
    return response


def ask_question(question):
    return requests.post(f"{API_URL}/ask/", data={"question": question})