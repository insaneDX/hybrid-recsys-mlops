import requests
import json

# The URL for your Dockerized API, accessible via localhost:8000
API_URL = "http://localhost:8000"

# A sample request body. You'll need to use a user_id that exists in your data.
request_body = {
    "user_id": "user_1"  # Replace with a valid user_id from your dataset
}

print("Attempting to connect to the recommendation API...")

try:
    # Send a POST request to the API
    response = requests.post(API_URL, json=request_body)

    # Check if the request was successful
    if response.status_code == 200:
        print("Success! Received a 200 OK response.")
        
        # Parse and print the JSON response
        recommendations = response.json()
        print("\n--- API Response ---")
        print(json.dumps(recommendations, indent=2))
        
        # You can add more specific checks here
        if "ranked_recommendations" in recommendations and len(recommendations["ranked_recommendations"]) > 0:
            print("\nAPI successfully returned ranked recommendations!")
        else:
            print("\nWarning: No recommendations were found for this user.")

    else:
        print(f"Error: API returned a status code of {response.status_code}")
        print("Response body:")
        print(response.text)

except requests.exceptions.ConnectionError as e:
    print("Error: Could not connect to the API. Make sure the 'serve' container is running.")
    print(f"Details: {e}")
except json.JSONDecodeError:
    print("Error: Failed to decode the JSON response. The server may have returned an invalid response.")

print("Test complete")