
import requests

url = "http://127.0.0.1:8000/predict"

ticket_data = {
    "ticket": "My order has not arrived for ten days"
}

response = requests.post(url, json=ticket_data)

print("Status Code:", response.status_code)
print("Prediction:", response.json())
