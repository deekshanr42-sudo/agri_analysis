import requests
import os

class GeminiAPI:
    def __init__(self, api_key):
        self.api_key = api_key
        self.base_url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-pro:generateContent"

    def get_recommendations(self, location, season, ph, yield_qty, market_data):
        prompt = (
            f"You are an expert agricultural advisor. Based on the following user data: "
            f"Location: {location}, Season: {season}, Soil pH: {ph}, Yield: {yield_qty}kg, "
            f"and the following market data: {market_data[:1000]} ... (truncated), "
            f"recommend the best crops for the user to grow. Return a list of crop names only."
        )
        headers = {"Content-Type": "application/json"}
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.7, "maxOutputTokens": 256}
        }
        params = {"key": self.api_key}
        response = requests.post(self.base_url, headers=headers, params=params, json=payload)
        if response.status_code == 200:
            result = response.json()
            # Parse Gemini response for crop list
            try:
                text = result['candidates'][0]['content']['parts'][0]['text']
                crops = [line.strip('- ').strip() for line in text.split('\n') if line.strip()]
                return crops
            except Exception:
                return ["Could not parse Gemini response"]
        else:
            return [f"Gemini API error: {response.status_code}"]
