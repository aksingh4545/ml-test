# 🚀 End-to-End ML Model Deployment (FastAPI + Docker + AWS)

This guide walks through the complete process of deploying a trained machine learning model—from local development to production on AWS.

---

# 📌 Overview

Pipeline:

**Train → Validate → Package (.pkl) → API (FastAPI) → Containerize (Docker) → Push to AWS → Deploy (ECS/Fargate)**

---

# 🧠 Step 1: Model Training & Export

Train your model and save it as a `.pkl` file.

```python
import pickle

# after training model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
```

---

# ⚡ Step 2: Build API using FastAPI

Install dependencies:

```bash
pip install fastapi uvicorn scikit-learn
```

### `main.py`

```python
from fastapi import FastAPI
import pickle

app = FastAPI()

# Load trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

@app.get("/")
def home():
    return {"message": "Model API is running"}

@app.post("/predict")
def predict(data: list):
    prediction = model.predict([data])
    return {"prediction": prediction.tolist()}
```

Run locally:

```bash
uvicorn main:app --reload
```

Test:
👉 http://127.0.0.1:8000/docs

---

# 📦 Step 3: Project Structure

```
project/
│── model.pkl
│── main.py
│── requirements.txt
│── Dockerfile
```

---

# 🐳 Step 4: Dockerize the Application

### `requirements.txt`

```
fastapi
uvicorn
scikit-learn
```

### `Dockerfile`

```dockerfile
FROM python:3.10

WORKDIR /app

COPY . /app

RUN pip install --no-cache-dir -r requirements.txt

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

# ▶️ Step 5: Build & Run Docker Container

```bash
docker build -t model-api .
docker run -p 8000:8000 model-api
```

Test:
👉 http://localhost:8000/docs

---

# ☁️ Step 6: Deploy to AWS

We will use:

* Amazon ECR
* Amazon ECS
* AWS Fargate

---

## 🔐 6.1 Configure AWS CLI

```bash
aws configure
```

Enter:

* Access Key
* Secret Key
* Region (e.g., ap-south-1)
* Output format: json

---

## 📦 6.2 Create ECR Repository

```bash
aws ecr create-repository --repository-name model-api
```

---

## 🔑 6.3 Authenticate Docker to ECR

```bash
aws ecr get-login-password --region ap-south-1 \
| docker login --username AWS --password-stdin <account-id>.dkr.ecr.ap-south-1.amazonaws.com
```

---

## 📤 6.4 Tag & Push Image

```bash
docker tag model-api:latest <repo-url>
docker push <repo-url>
```

---

## ⚙️ Step 7: Deploy using ECS + Fargate

### 7.1 Create Cluster

* Go to ECS Console
* Create Cluster (Networking only / Fargate)

---

### 7.2 Create Task Definition

* Launch type: Fargate
* Add container:

  * Image: ECR image URL
  * Port: 8000
* Memory/CPU: (e.g., 512MB / 0.25 vCPU)

---

### 7.3 Run Service

* Create Service
* Select cluster & task
* Desired tasks: 1
* Add Load Balancer (recommended)

---

# 🌍 Step 8: Access Your API

Once deployed, AWS provides:

* Public Load Balancer URL

Test endpoints:

```
GET  /
POST /predict
```

---

# 📊 Step 9: Monitoring & Scaling

Use AWS tools:

* CloudWatch logs
* Auto-scaling in ECS
* Health checks

---

# 🔄 Step 10: Updating the Model

1. Retrain model
2. Replace `model.pkl`
3. Rebuild Docker image
4. Push to ECR
5. Update ECS service

---

# ⚠️ Best Practices

* Use environment variables (no hardcoding secrets)
* Add input validation in API
* Enable logging
* Use versioning for models
* Handle errors gracefully

---

# 🧭 Final Architecture

```
User Request
     ↓
Load Balancer
     ↓
ECS (Fargate Service)
     ↓
Docker Container
     ↓
FastAPI
     ↓
Model (.pkl)
     ↓
Prediction Response
```

---

# ✅ Done!

You now have a fully deployed ML model in production 🚀

---

If you want to go further:

* CI/CD pipeline (GitHub Actions)
* Custom domain + HTTPS
* Model monitoring & drift detection
