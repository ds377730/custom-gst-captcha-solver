# Custom GST CAPTCHA Solver

Browser-only custom CAPTCHA solver trained on your labeled GST portal CAPTCHA images.

## Project Structure

```
custom-gst-captcha-solver/
├── public/
│   ├── index.html          # Browser dashboard
│   ├── inference.js        # TensorFlow.js inference code
│   └── model/              # Trained model (generated after training)
├── src/
│   ├── train.js            # Training script (Node.js)
│   └── preprocess.js       # Image preprocessing (red line removal, binarization)
├── training-images/        # Your labeled CAPTCHA images
├── inference-images/       # Test images for inference
├── labels.json             # Training labels (from labeling dashboard)
├── inference-labels.json   # Inference labels
└── package.json
```

## CAPTCHA Characteristics

- All numeric characters
- Centered in image
- Red skew line from left to right (sometimes angled)
- Solved by: removing red line → segmenting digits → classifying each digit → concatenating

## Setup

### 1. Install dependencies
```bash
npm install
```

### 2. Label CAPTCHAs
Run the labeling dashboard (Node.js server on port 8766) and label your CAPTCHA images:
```bash
cd /c/Users/ds377/AppData/Local/hermes/cache/scratch/captcha-system
node server.js
```
Then open `http://127.0.0.1:8766/` and label all training images. Export `labels.json` to this project's root.

### 3. Train the model
```bash
npm run train
```

This trains a small CNN on your labeled digits with data augmentation and saves the model to `public/model/` in TensorFlow.js format.

### 4. Deploy to GitHub Pages
```bash
# Login to GitHub
gh auth login

# Create repo and push
gh repo create custom-gst-captcha-solver --public --source=. --remote=origin

# Enable GitHub Pages
gh api repos/:owner/:repo/pages -f source='{"branch":"gh-pages","path":"/"}'

# Deploy
npm run deploy
```

## Browser-Only Inference

After deployment, the solver runs entirely in the browser at:
`https://<your-username>.github.io/custom-gst-captcha-solver/`

No server needed. Upload a CAPTCHA image, get the solved text instantly.

## Retraining

1. Label new CAPTCHAs in the labeling dashboard
2. Copy new images to `training-images/`
3. Run `npm run train`
4. Redeploy: `npm run deploy`

## Files

| File | Purpose |
|------|---------|
| `public/model/model.json` | Trained model architecture (TensorFlow.js) |
| `public/model/group1-shard1of1.bin` | Model weights |
| `public/inference.js` | Browser inference code |
| `public/index.html` | Solver dashboard |
| `src/train.js` | Training script |
| `src/preprocess.js` | Image preprocessing |
