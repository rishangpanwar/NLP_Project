# app.py - The Python Backend Server

from flask import Flask, request, jsonify
from flask_cors import CORS  # Import CORS
from transformers import pipeline
import fitz  # PyMuPDF

# 1. Initialize the Flask App and enable CORS
app = Flask(__name__)
# CORS is needed to allow the frontend HTML to send requests to this server
CORS(app)

# 2. Load the NLP Model
# We use a pre-trained question-answering model from Hugging Face's library.
# This model is optimized for speed and accuracy.
# The first time you run this, it will download the model files (a few hundred MB).
try:
    qa_pipeline = pipeline(
        "question-answering",
        model="distilbert-base-cased-distilled-squad",
        tokenizer="distilbert-base-cased-distilled-squad"
    )
except Exception as e:
    print(f"Error loading model: {e}")
    qa_pipeline = None

# 3. Define the API Endpoint for analyzing text and files
@app.route('/analyze', methods=['POST'])
def analyze():
    """
    This function handles the core logic of the application.
    It receives data from the frontend, processes it, and returns the answer.
    """
    if qa_pipeline is None:
        return jsonify({"error": "Model is not available."}), 500

    # --- Step A: Extract Context and Question ---

    context = ""
    # Check if a PDF file was uploaded
    if 'pdf_file' in request.files:
        file = request.files['pdf_file']
        
        # Ensure a file was actually uploaded
        if file.filename == '':
            return jsonify({"error": "No PDF file selected."}), 400

        try:
            # Read the PDF content using PyMuPDF (fitz)
            doc = fitz.open(stream=file.read(), filetype="pdf")
            for page in doc:
                context += page.get_text()
            doc.close()
        except Exception as e:
            return jsonify({"error": f"Error processing PDF file: {str(e)}"}), 500
    
    # If no file, fall back to text context from the form
    else:
        data = request.form
        if 'context' not in data:
            return jsonify({"error": "No context provided."}), 400
        context = data['context']

    # Get the question from the form data
    if 'question' not in request.form:
        return jsonify({"error": "No question provided."}), 400
    question = request.form['question']

    # Basic validation
    if not context.strip() or not question.strip():
        return jsonify({"error": "Context and question cannot be empty."}), 400

    # --- Step B: Use the NLP Model to Find the Answer ---
    
    try:
        result = qa_pipeline(question=question, context=context)
        
        # The model returns a dictionary with the answer, score, start, and end positions.
        # We only need the answer and the score.
        return jsonify({
            "answer": result['answer'],
            "score": result['score']
        })
    except Exception as e:
        # Handle cases where the model might fail
        return jsonify({"error": f"An error occurred during analysis: {str(e)}"}), 500

# 4. Run the Flask App
if __name__ == '__main__':
    # Runs the server on http://127.0.0.1:5000
    # The 'debug=True' setting allows the server to auto-reload when you save changes.
    app.run(debug=True, port=5000)