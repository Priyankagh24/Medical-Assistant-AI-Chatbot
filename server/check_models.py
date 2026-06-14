import requests

# key = "AIzaSyCFPQSYpJdcWcJFhQA-E0n_uSPxqotDQSE"
key = os.getenv("GOOGLE_API_KEY")
r = requests.get(f"https://generativelanguage.googleapis.com/v1beta/models?key={key}")
models = r.json().get("models", [])
for m in models:
    if "embed" in m["name"].lower():
        print(m["name"], "-", m.get("supportedGenerationMethods", []))