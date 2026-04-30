from flask import Flask, request, jsonify
import os
import pandas as pd
from models import recommend_crop, load_or_create_market_data
from geminiapi import GeminiAPI

app = Flask(__name__)

@app.route('/api/recommend', methods=['POST'])
def recommend():
    data = request.json
    location = data.get('location')
    season = data.get('season')
    ph = data.get('ph')
    yield_qty = data.get('yield')
    # Load market data
    market_df = load_or_create_market_data(os.path.join(os.path.dirname(__file__), 'Market_data.csv'))
    # Try Gemini API if key is set, else fallback to local model
    gemini_api_key = os.environ.get('GEMINI_API_KEY')
    recommendations = []
    if gemini_api_key:
        gemini = GeminiAPI(gemini_api_key)
        # Pass a sample of market data for context
        market_sample = market_df.head(50).to_dict(orient='records')
        try:
            recommendations = gemini.get_recommendations(location, season, ph, yield_qty, str(market_sample))
        except Exception as e:
            recommendations = [f"Gemini API error: {str(e)}"]
    else:
        recommendations = recommend_crop(ph)
    return jsonify({'recommendations': recommendations})


# Serve dashboard.html at root
from flask import send_from_directory

@app.route('/')
def serve_dashboard():
    return send_from_directory(os.path.dirname(__file__), 'dashboard.html')

# Serve static files
@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory(os.path.join(os.path.dirname(__file__), 'static'), filename)

if __name__ == '__main__':
    app.run(debug=True)
