#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Conversational RAG model


# In[2]:


#!pip install transformers huggingface_hub faiss-cpu accelerate sentence_transformers pandas numpy openpyxl openai typing flask fastapi pydantic


# In[3]:


import os
import faiss
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel, pipeline
from sentence_transformers import SentenceTransformer
import torch
import json
from datetime import datetime
import openai
from huggingface_hub import login
import base64
import requests
import logging
from datetime import datetime
import sqlite3
from typing import List, Dict
# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel


# In[4]:


# Set your OpenAI API key
API_KEY = '' #Enter your OpenAI API key here

# Define the OpenAI API URL
API_URL = "https://api.openai.com/v1/chat/completions"

#print(openai.__version__)


# In[5]:


hfg_token = " " #Enter your Hugging Face API key here
login(token=hfg_token)
os.environ["HUGGINGFACE_TOKEN"] = hfg_token


# In[6]:


# Logging Configuration
logging.basicConfig(level=logging.WARNING)
logging.getLogger('transformers').setLevel(logging.ERROR)
logging.getLogger('sentence_transformers').setLevel(logging.ERROR)

logger = logging.getLogger(__name__)


# In[7]:


print(faiss.get_num_gpus()) 


# In[8]:


data = pd.read_excel('') #Enter the path to your Excel file here


# In[9]:


data.columns = data.columns.str.replace(' ', '')


# In[10]:


data = data.replace(r'[^A-Za-z0-9_ ]', '', regex=True)


# In[11]:


data.head()


# In[12]:


questions = data['Question']
questions.head(20)


# In[13]:


# Convert the DataFrame to JSON format
qna_data = data.to_dict(orient="records")

with open("qna_data.json", "w") as f:
    json.dump(qna_data, f)


# In[14]:


# New model with chat history sqlite and intent detection


# In[15]:


# Step 1: Initialize Models
embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Step 2: Initialize FAISS and SQLite
dimension = embedding_model.get_sentence_embedding_dimension()
faiss_index = faiss.IndexFlatL2(dimension)




# SQLite Database for Chat History

def init_db():
    conn = sqlite3.connect("qna_chathist.db", check_same_thread=False)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            user_query TEXT NOT NULL,
            bot_response TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn

db_conn = init_db()


# In[18]:


# Initialize FAISS on GPU
#res = faiss.StandardGpuResources()  # Initialize GPU resources
faiss_index = faiss.IndexFlatL2(dimension)  # CPU index
#gpu_index = faiss.index_cpu_to_gpu(res, 0, faiss_index)  # Transfer to GPU

# Prepare embeddings and metadata
questions = [item['Question'] for item in qna_data]
answers = [item['Answer'] for item in qna_data]



# In[19]:


# Step 3: Load Predefined Q&A into FAISS
qa_data = []  # List to hold Q&A pairs

def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """Normalize embeddings to unit vectors."""
    norms = np.linalg.norm(embeddings)
    return embeddings / np.maximum(norms, 1e-9)


def add_to_faiss(questions: List[str], answers: List[str]):
    global qa_data
    embeddings = embedding_model.encode(questions, convert_to_numpy=True)
    embeddings = normalize_embeddings(embeddings)  # Normalize embeddings
    faiss_index.add(embeddings)  # Add to FAISS
    qa_data.extend([{"question": q, "answer": a} for q, a in zip(questions, answers)])
    logger.info("Added predefined Q&A data to FAISS index.")

add_to_faiss(questions, answers)

# print('faiss_index.ntotal:', faiss_index.ntotal)
# print(faiss_index.d)


# In[20]:


# Step 4: Chat History Functions
def store_in_history(user_query: str, bot_response: str):
    """Store chat history in SQLite."""
    try:
        cursor = db_conn.cursor()
        cursor.execute("INSERT INTO chat_history (user_query, bot_response) VALUES (?, ?)", (user_query, bot_response))
        db_conn.commit()
        logger.info("Stored interaction in history.")
    except sqlite3.Error as e:
        logger.error(f"Failed to store interaction: {e}")

def get_chat_history(max_turns: int = 10) -> List[Dict[str, str]]:
    """Retrieve the last `max_turns` chat history from SQLite."""
    try:
        cursor = db_conn.cursor()
        cursor.execute("""
            SELECT user_query, bot_response 
            FROM chat_history 
            ORDER BY rowid DESC 
            LIMIT ?
        """, (max_turns,))
        rows = cursor.fetchall()
        # Reverse to maintain chronological order (oldest first)
        history = [{"user_query": row[0], "bot_response": row[1]} for row in reversed(rows)] 
        logger.info(f"Retrieved {len(history)} past interactions.")
        return history
    except sqlite3.Error as e:
        logger.error(f"Failed to retrieve chat history: {e}")
        return []

# Step 5: Retrieve Context from FAISS

def retrieve_context(user_query: str, top_k: int = 3):
    """Retrieve the most similar Q&A pairs from FAISS GPU index using cosine similarity."""
    try:
        query_embedding = embedding_model.encode(user_query, convert_to_numpy=True).astype('float32')
        query_embedding = normalize_embeddings(query_embedding)  # Normalize query
        similarities, indices = faiss_index.search(np.array([query_embedding]), top_k)
        #print('retrieve_context similarities, indices: ', similarities, indices)
        
        context = [qa_data[idx] for idx in indices[0] if idx < len(qa_data)]
        logger.info(f"Retrieved {len(context)} similar Q&A pairs for intent detection.")
        return context, similarities[0]
    except Exception as e:
        logger.error(f"Failed to retrieve context from FAISS: {e}")
        return [], []


def determine_intent(user_query: str, threshold: float = 0.7) -> bool:
    """
    Determine if the user query matches a predefined intent in the FAISS vector database.
    
    Args:
        user_query (str): The user's input query.
        threshold (float): Cosine similarity threshold for intent matching.
    
    Returns:
        bool: True if an intent is detected, False otherwise.
    """
    retrieved_context, similarities = retrieve_context(user_query,1)
    #print('determine_intent retrieved_context, similarities: ', retrieved_context, similarities)
    
    if len(similarities) == 0:
        return False
    
    # Since we're using cosine similarity, similarities range from -1 to 1
    # We consider similarity > threshold as a match
    is_matched = any(sim > threshold for sim in similarities)
    logger.info(f"Intent matched: {is_matched} with similarities {similarities}")
    return is_matched
    
# Step 6: Summarize Chat History
def summarize_history(history: List[Dict[str, str]], max_turns: int = 3) -> str:
    """Summarize the last few chat turns."""
    
    if not history:
        return ""

    recent_history = history[:max_turns]
    #print('recent_history: ', recent_history)

    # Create a conversation history string
    conversation_history = "\n".join([f"User: {h['user_query']}\nBot: {h['bot_response']}" for h in recent_history])

    # Prompt for summarization
    prompt = f"Summarize the following conversation, extracting all relevant information:\n\n{conversation_history}\n\nSummary:"

    try:
        headers = {
            'Authorization': f'Bearer {API_KEY}',
            'Content-Type': 'application/json'
        }
        payload = {
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ]
        }
    
        # Make the API request
        response = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload)
        response.raise_for_status()
    
        # Extract the description from the response
        summary = response.json()['choices'][0]['message']['content'].strip()
        logger.info("Chat history summarized successfully.")
        return summary
    except Exception as e:
        logger.error(f"Summarization Error: {e}")
        return conversation_history  # Fallback to full conversation_history if summarization fails




# In[21]:


# Step 7 Generate Response using OpenAI API
def generate_response_with_openai(prompt: str, max_tokens: int = 200) -> str:
    """Generate a response using the OpenAI API."""

# Define the headers and payload for the API request
    try:             
        # Define the headers and payload for the API request
        headers = {
            'Authorization': f'Bearer {API_KEY}',
            'Content-Type': 'application/json'
        }
        payload = {
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant that answers in a human way."},
                {"role": "user", "content": prompt}
            ]
        }
    
        # Make the API request
        response = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload)
        response.raise_for_status()
    
        # Extract the description from the response
        description = response.json()['choices'][0]['message']['content'].strip()
        return description

    except Exception as e:
        print(f"Error in generating description: {str(e)}")
        return None
# In[22]:


# Step 8: Chatbot Logic
def chatbot(user_query: str):
    """Handles user interaction with RAG and history-aware LLM."""

    chat_history_summary = summarize_history(get_chat_history(),15)
    #print('chat_history_summary: ', chat_history_summary)

    # Intent Detection
    is_intent_matched = determine_intent(user_query,0.6)

    if is_intent_matched:
        # Use RAG-based retrieval
        retrieved_context, distances = retrieve_context(user_query)  # Unpack both values correctly
        #print('retrieved_context, distances:', retrieved_context, distances)
        
        context_text = "\n".join([f"Q: {c['question']}\nA: {c['answer']}" for c in retrieved_context])
        # Here is a summary of our conversation so far:
        #         {chat_history_summary}
        prompt = f"""Here is some relevant information:
                {context_text}
                
                Question: {user_query}
                Answer:"""
    else:
        # General LLM prompt
        
        prompt = f"""Here is a summary of our conversation so far:
                {chat_history_summary}
                
                Question: {user_query}
                Answer:"""

    # Generate response
    response = generate_response_with_openai(prompt) #generate_response(prompt)

    # Store interaction in history
    store_in_history(user_query, response)

    return response



