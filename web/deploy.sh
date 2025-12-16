#!/bin/bash
# Deploy Abalone AlphaZero to GCP Cloud Run
# Usage: ./web/deploy.sh

set -e

PROJECT_ID="${GCLOUD_PROJECT:-$(gcloud config get-value project)}"
SERVICE_NAME="abalone-api"
REGION="us-central1"  # Or europe-west1
IMAGE_NAME="gcr.io/${PROJECT_ID}/abalone-alphazero"

echo "=========================================="
echo "Deploying Abalone AlphaZero to Cloud Run"
echo "=========================================="
echo ""
echo "Project: $PROJECT_ID"
echo "Service: $SERVICE_NAME"
echo "Region: $REGION"
echo ""

# Build Docker image
echo "Building Docker image..."
sudo docker build -t $IMAGE_NAME -f web/backend/Dockerfile .

# Push to Google Container Registry
echo "Pushing image to GCR..."
sudo docker push $IMAGE_NAME

# Deploy to Cloud Run
echo "Deploying to Cloud Run..."
gcloud run deploy $SERVICE_NAME \
    --image $IMAGE_NAME \
    --platform managed \
    --region $REGION \
    --memory 2Gi \
    --cpu 1 \
    --timeout 60s \
    --max-instances 2 \
    --min-instances 0 \
    --allow-unauthenticated \
    --set-env-vars "BOARD_SIZE=9,MCTS_SIMS=50"

# Get service URL
SERVICE_URL=$(gcloud run services describe $SERVICE_NAME --region $REGION --format 'value(status.url)')

echo ""
echo "=========================================="
echo "Deployment Complete!"
echo "=========================================="
echo ""
echo "API URL: $SERVICE_URL"
echo ""
echo "Test the API:"
echo "  curl $SERVICE_URL/api/health"
echo ""
echo "Next steps:"
echo "1. Update web/frontend/game.js API_URL to: $SERVICE_URL"
echo "2. Deploy frontend to Firebase Hosting or Cloud Storage"
echo ""
