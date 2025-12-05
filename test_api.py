import requests

# URL of your running API
url = "http://127.0.0.1:8000/predict"

print("---  Testing Iris API Locally ---")

# Case 1: Valid Prediction (Should be 'setosa')
payload_1 = {"features": [5.1, 3.5, 1.4, 0.2]}
try:
    response = requests.post(url, json=payload_1)
    print(f"\n Test 1 (Valid Input): {response.status_code}")
    print(f"   Response: {response.json()}")
except Exception as e:
    print(f" Test 1 Failed: {e}")

# Case 2: Invalid Input (String instead of number - Validation Check)
payload_2 = {"features": ["invalid", 3.5, 1.4, 0.2]}
try:
    response = requests.post(url, json=payload_2)
    # We expect a 422 Unprocessable Entity error from FastAPI
    if response.status_code == 422:
        print(f"\n Test 2 (Input Validation): {response.status_code} (Caught correctly)")
    else:
        print(f"\n Test 2 Failed: Expected 422, got {response.status_code}")
except Exception as e:
    print(f" Test 2 Failed: {e}")