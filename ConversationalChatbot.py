
from flask import Flask, request, jsonify, render_template
import json
import requests

from ConversationalRAGmodel import chatbot, generate_response_with_openai 

# Initialize Flask App
app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')  # Serve the HTML page

@app.route('/conversationalchat', methods=['POST'])
def chat():
    try:
        user_query = request.json.get('message')  # Get the 'message' from the request
        if not user_query:
            return jsonify({"error": "Missing 'message' parameter"}), 400

        if user_query.strip().lower() == "exit":
            return jsonify({"response": "Goodbye! Conversational Chat session ended."})

        # Process the query with your RAG chatbot model
        response = chatbot(user_query)  # Replace with your RAG model logic
        print(f"Conversational chatbot: {response}")
        return jsonify({"response": response})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Run the Flask app
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)


