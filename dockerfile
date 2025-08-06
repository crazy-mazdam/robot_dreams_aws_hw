# Use lightweight Python base
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Copy files into container
COPY . .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Run training
ENTRYPOINT ["python", "test_ml_script.py"]