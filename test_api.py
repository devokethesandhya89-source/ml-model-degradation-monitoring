
import requests

BASE_URL = "http://127.0.0.1:8081"

endpoints = [
    "/monitoring/baseline",
    "/monitoring/degradation",
    "/monitoring/drift"
]

for endpoint in endpoints:
    print("\n" + "=" * 50)
    print("API:", endpoint)
    print("=" * 50)

    response = requests.get(BASE_URL + endpoint)

    print("Status Code:", response.status_code)

    if response.status_code == 200:
        print(response.json())
    else:
        print(response.text)
