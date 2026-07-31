"""
Gunicorn Production Configuration File for Render Deployment.
This file is automatically detected by Gunicorn when executing `gunicorn app:app`.
"""

import os

# Bind to 0.0.0.0:$PORT provided dynamically by Render
port = os.getenv("PORT", "5001")
bind = f"0.0.0.0:{port}"

# Single worker process to keep memory usage under 512MB on Render free tier
workers = 1
threads = 2

# Extended worker timeout for long RAG / LLM generation requests
timeout = 120

# Worker recycling parameters to prevent long-term memory leaks
max_requests = 1000
max_requests_jitter = 50

# Log configuration
accesslog = "-"
errorlog = "-"
loglevel = "info"
