# OrthoScan AI — Docker Containerization & Web Deployment Guide
**Course:** DSC4019 – Digital Image Processing Mini Project  
**Candidate:** Anish Inamadar (M.Tech Data Science)  
**Submission Target:** 22 Dec 2026  

---

## 1. Unified Architecture (Frontend + Backend Merged)

The system is designed with a **monolithic single-port architecture**:
- **Backend (Python / Flask / Gunicorn):** Executes DIP operations (OpenCV, NumPy, Scipy, Scikit-Image) and serves JSON REST endpoints under `/api/*`.
- **Frontend (HTML5 / CSS3 / Vanilla JavaScript):** Bundled into `frontend/` and served statically by Flask from the root `/` endpoint.

When containerized into a single Docker image, **both the frontend and backend run seamlessly on one single port** (e.g. `5000` or `$PORT` provided by cloud hosts).

---

## 2. Local Docker Build & Execution

### Prerequisites
- Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) on Windows/macOS/Linux.

### Build the Image
Open your terminal in the project directory (`s:\CODE\DIP`) and run:
```bash
docker build -t orthoscan-ai:latest .
```

### Run the Container
```bash
docker run -d -p 5000:5000 --name orthoscan-container orthoscan-ai:latest
```
Open your browser at: **`http://localhost:5000`**

### Or Using Docker Compose
```bash
docker compose up --build
```
To stop the container:
```bash
docker compose down
```

---

## 3. Deployment Options

### Option A: Direct Docker Container Cloud Hosts (Recommended for OpenCV & DIP)
Because Digital Image Processing relies on heavy binary C-extensions (`opencv-python`, `scipy`, `scikit-image`) and processes multi-megabyte image arrays, deploying a **Docker container** to one of the following platforms is the most reliable, zero-headache approach:

| Platform | Free Tier | Deploy Process |
| :--- | :--- | :--- |
| **Render** (`render.com`) | Free Web Service tier | Push code to GitHub -> Click "New Web Service" -> Choose Docker -> Deploy. |
| **Railway** (`railway.app`) | Free trial credits | Connect GitHub repo -> Auto-detects `Dockerfile` -> Deploys in ~2 minutes. |
| **Google Cloud Run** | Generous monthly free tier | Run `gcloud run deploy --source .` -> Scales to zero when idle. |
| **Hugging Face Spaces** | 100% Free CPU Tier | Create new Space with SDK="Docker" -> Push Git repo. |

---

### Option B: Deploying to Vercel

Vercel is primarily built for serverless frontend applications (Next.js, React, static HTML) and has two architectural limitations for heavy computer vision tasks:
1. **Serverless Bundle Size Limit:** Vercel functions have an uncompressed limit (~250MB), which can easily exceed when bundling OpenCV, SciPy, NumPy, and Scikit-Learn together.
2. **Serverless Execution Timeout:** Complex 2D-FFT or bilateral filters on high-res images can risk timeouts on free serverless plans (10s limit).

#### How to use Vercel smoothly with this project:

**Recommended Hybrid Pattern:**
1. Host your Dockerized Python DIP API on **Render** or **Railway** (free URL e.g. `https://orthoscan-api.onrender.com`).
2. Host the `frontend/` folder on **Vercel** with zero server load, and configure `app.js` to send requests to your Render backend URL.

**Direct Vercel Deployment (Alternative):**
If you prefer direct Vercel deployment without Docker, create `vercel.json` and convert `server.py` into an `api/index.py` serverless function with lightweight dependencies (`opencv-python-headless`).
