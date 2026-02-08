# Abalone AlphaZero Web Deployment

Deploy the Abalone AlphaZero agent as a web application using GCP Cloud Run + Firebase Hosting.

## Architecture

```
┌─────────────────┐         ┌──────────────────┐
│ Firebase        │ <-----> │ Cloud Run        │
│ Hosting         │  HTTPS  │ (Docker)         │
│ (Static HTML/JS)│         │ PyTorch + MCTS   │
└─────────────────┘         └──────────────────┘
```

## Prerequisites

1. **Google Cloud SDK** installed and configured
2. **Docker** installed
3. **Model checkpoint**: `checkpoints_alphazero/best.pth.tar` (or stripped version)
4. **Firebase CLI** (optional, for frontend hosting)

## Backend Deployment (Cloud Run)

### 1. Prepare Model Checkpoint

Ensure you have a model checkpoint:
```bash
ls -lh checkpoints_alphazero/best.pth.tar
```

For faster cold starts, create a stripped version (no optimizer state):
```bash
python scripts/cloud/strip_checkpoint.py \
    checkpoints_alphazero/best.pth.tar \
    checkpoints_alphazero/best_stripped.pth.tar
```

Update `Dockerfile` to use the stripped version if available.

### 2. Build and Test Locally

```bash
# Build Docker image
cd /path/to/Abalone-RL-public
sudo docker build -t abalone-api -f web/backend/Dockerfile .

# Run locally
docker run -p 8080:8080 abalone-api

# Test in another terminal
curl http://localhost:8080/api/health
```

### 3. Deploy to Cloud Run

```bash
# Set your GCP project
export GCLOUD_PROJECT="your-project-id"

# Deploy (builds, pushes, and deploys)
./web/deploy.sh
```

The script will:
- Build Docker image (~1.5GB)
- Push to Google Container Registry
- Deploy to Cloud Run with 2GB memory
- Output the service URL

### 4. Configure CORS (if needed)

If frontend is on a different domain, update `web/backend/main.py`:
```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://yourdomain.com"],  # Update this
    ...
)
```

## Frontend Deployment

### Option 1: Firebase Hosting (Recommended)

```bash
# Install Firebase CLI
npm install -g firebase-tools

# Login
firebase login

# Initialize Firebase in web/frontend/
cd web/frontend
firebase init hosting

# Deploy
firebase deploy --only hosting
```

### Option 2: Cloud Storage Static Website

```bash
# Create bucket
gsutil mb gs://abalone-game

# Configure as website
gsutil web set -m index.html gs://abalone-game

# Upload files
gsutil -m cp -r web/frontend/* gs://abalone-game/

# Make public
gsutil iam ch allUsers:objectViewer gs://abalone-game
```

### Update API URL

Before deploying frontend, update `web/frontend/game.js`:
```javascript
const API_URL = 'https://your-cloud-run-url';
```

## Cost Estimation (GCP Free Tier)

| Service | Free Tier | Monthly Limit |
|---------|-----------|---------------|
| Cloud Run | 2M requests | 360K GB-seconds |
| Cloud Storage | 5GB | Egress 1GB |
| Firebase Hosting | 10GB storage | 360MB/day |

**Estimated cost for light usage (<2M requests/month): $0**

Cold starts: ~10-15 seconds after idle.
Warm response: 2-5 seconds per move (50 MCTS simulations).

## Local Development

### Backend
```bash
cd web/backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run locally
python main.py
```

### Frontend
```bash
cd web/frontend
# Open index.html in browser
# or use a local server:
python -m http.server 3000
```

## Troubleshooting

### Docker build fails
- Check that `checkpoints_alphazero/best.pth.tar` exists
- Ensure Docker has enough memory (>4GB)

### Cloud Run deployment fails
- Verify GCP project ID: `gcloud config get-value project`
- Check quotas: `gcloud compute project-info describe`
- Ensure billing is enabled

### API returns 500 errors
- Check Cloud Run logs: `gcloud run logs read --service abalone-api --region us-central1`
- Common issues:
  - Model checkpoint not found
  - Out of memory (increase to 4Gi)
  - PyTorch/torch-geometric version mismatch

### Frontend can't connect to API
- Check CORS settings in `main.py`
- Verify API URL in `game.js`
- Check browser console for errors

## Monitoring

View Cloud Run metrics:
```bash
gcloud run services describe abalone-api --region us-central1
```

Or in GCP Console: Cloud Run > abalone-api > Metrics

## Scaling

To keep instance warm (avoid cold starts):
```bash
gcloud run services update abalone-api \
    --min-instances 1 \
    --region us-central1
```

**Note:** `min-instances=1` costs ~$15/month but eliminates cold starts.

## Security Considerations

1. **Authentication**: Add Cloud Run authentication if needed
2. **Rate Limiting**: Consider adding rate limiting for production
3. **HTTPS Only**: Cloud Run provides HTTPS by default
4. **Secrets**: Use Secret Manager for sensitive data (not needed for this app)

## Next Steps

- [ ] Deploy to Cloud Run
- [ ] Deploy frontend to Firebase
- [ ] Test gameplay
- [ ] (Optional) Set up custom domain
- [ ] (Optional) Add analytics
- [ ] (Optional) Implement user accounts
