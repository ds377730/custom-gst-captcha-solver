# Custom GST CAPTCHA Solver

[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/ds377730/custom-gst-captcha-solver/blob/main/LICENSE)
[![Star History](https://api.star-history.com/svg?repos=ds377730/custom-gst-captcha-solver&type=Date)](https://star-history.com/#ds377730/custom-gst-captcha-solver&Date)
[![Deployed on Vercel](https://img.shields.io/badge/Deployed%20on-Vercel-black?style=flat&logo=vercel)](https://vercel.com/ds377730/custom-gst-captcha-solver)

Browser-only custom CAPTCHA solver trained on your labeled GST portal CAPTCHA images. Runs entirely in the browser using TensorFlow.js — no server, no API keys, no external dependencies.

## CAPTCHA Characteristics

- **All numeric characters** (0-9)
- **Centered** in the image
- **Red skew line** from left to right (sometimes angled)
- **Solved by**: remove red line → segment digits → classify each digit → concatenate

## Demo

**Live:** https://vercel.com/ds377730/custom-gst-captcha-solver

Upload a GST CAPTCHA image → get the solved text instantly in your browser.

## Quick Start

### 1. Clone
```bash
git clone https://github.com/ds377730/custom-gst-captcha-solver.git
cd custom-gst-captcha-solver
npm install
```

### 2. Label CAPTCHAs
Run the labeling dashboard and label your CAPTCHA images:
```bash
cd /c/Users/ds377/AppData/Local/hermes/cache/scratch/captcha-system
node server.js
```
Open `http://127.0.0.1:8766/`, label all training images, export `labels.json` to this project root.

### 3. Train the model
```bash
npm run train
```
Trains a small CNN on your labeled digits with data augmentation. Saves to `public/model/`.

### 4. Deploy to Vercel
```bash
npm i -g vercel
vercel login
vercel deploy --prod
```

## Project Structure

```
custom-gst-captcha-solver/
├── public/
│   ├── index.html          # Browser dashboard
│   ├── inference.js        # TensorFlow.js inference code
│   └── model/              # Trained model (after npm run train)
├── src/
│   ├── train.js            # Training script (Node.js)
│   └── preprocess.js       # Image preprocessing (red line removal, binarization)
├── training-images/        # Your labeled CAPTCHA images
├── inference-images/       # Test images for inference
├── labels.json             # Training labels
├── inference-labels.json   # Inference labels
├── LICENSE                 # MIT License
├── package.json
└── README.md
```

## How It Works

1. **Preprocess** — Remove the red skew line, binarize dark digits on white background
2. **Segment** — Find connected components of dark pixels to isolate each digit
3. **Classify** — Each digit runs through a CNN trained on your labeled data
4. **Concatenate** — Join classified digits into the final CAPTCHA text

## Tech Stack

- **Training:** Node.js, @tensorflow/tfjs, Jimp (image processing)
- **Inference:** TensorFlow.js (runs entirely in browser)
- **Deployment:** Vercel (static hosting)
- **Labels:** JSON-based labeling dashboard (Express)

## Contributing

1. Fork the repo
2. Label more CAPTCHAs to improve accuracy
3. Retrain: `npm run train`
4. Deploy: `vercel deploy --prod`
5. Open a pull request

## License

MIT — see [LICENSE](LICENSE) for details.

---

**Built for GST portal automation.** CAPTCHA solving is manual-by-design on the GST portal; this tool trains a custom model on *your* labeled images to automate the OCR step after you've provided ground truth labels.