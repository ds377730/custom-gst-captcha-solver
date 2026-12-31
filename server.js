const express = require('express');
const path = require('path');
const fs = require('fs');
const multer = require('multer');

const app = express();
const PORT = 8767;

const BASE_DIR = path.join(__dirname);
const TRAINING_DIR = path.join(BASE_DIR, 'training-images');
const INFERENCE_DIR = path.join(BASE_DIR, 'inference-images');
const LABELS_FILE = path.join(BASE_DIR, 'labels.json');
const INFERENCE_LABELS_FILE = path.join(BASE_DIR, 'inference-labels.json');

app.use(express.json());

// No-cache so browsers always fetch the latest HTML/JS (no stale cache)
app.use((req, res, next) => {
  res.setHeader('Cache-Control', 'no-cache, no-store, must-revalidate');
  res.setHeader('Pragma', 'no-cache');
  res.setHeader('Expires', '0');
  next();
});

app.use(express.static(path.join(BASE_DIR, 'public')));
app.use('/training-images', express.static(TRAINING_DIR));
app.use('/inference-images', express.static(INFERENCE_DIR));

// Multer for image uploads
const upload = multer({ dest: '/tmp/captcha-uploads/' });

function readJson(file) {
  try {
    if (!fs.existsSync(file)) return {};
    return JSON.parse(fs.readFileSync(file, 'utf8'));
  } catch (e) {
    return {};
  }
}

function writeJson(file, data) {
  fs.writeFileSync(file, JSON.stringify(data, null, 2));
}

// List training images
app.get('/api/training-images', (req, res) => {
  try {
    const files = fs.readdirSync(TRAINING_DIR)
      .filter(f => /\.(png|jpg|jpeg|webp|gif|bmp)$/i.test(f))
      .sort();
    res.json(files);
  } catch (e) {
    res.status(500).json({ error: e.message });
  }
});

// List inference images
app.get('/api/inference-images', (req, res) => {
  try {
    const files = fs.readdirSync(INFERENCE_DIR)
      .filter(f => /\.(png|jpg|jpeg|webp|gif|bmp)$/i.test(f))
      .sort();
    res.json(files);
  } catch (e) {
    res.status(500).json({ error: e.message });
  }
});

// Get labels
app.get('/api/labels', (req, res) => {
  res.json(readJson(LABELS_FILE));
});

// Get inference labels
app.get('/api/inference-labels', (req, res) => {
  res.json(readJson(INFERENCE_LABELS_FILE));
});

// Save a label
app.post('/api/label', (req, res) => {
  const { image, label, type } = req.body;
  if (!image || label === undefined) {
    return res.status(400).json({ error: 'image and label required' });
  }
  const file = type === 'inference' ? INFERENCE_LABELS_FILE : LABELS_FILE;
  const labels = readJson(file);
  labels[image] = label;
  writeJson(file, labels);
  res.json({ success: true, labels });
});

// Delete a single label/image
app.delete('/api/image', (req, res) => {
  const { image, type, confirm } = req.body;
  if (!image || !type || !confirm) {
    return res.status(400).json({ error: 'image, type, and confirm required' });
  }
  const dir = type === 'inference' ? INFERENCE_DIR : TRAINING_DIR;
  const labelFile = type === 'inference' ? INFERENCE_LABELS_FILE : LABELS_FILE;
  const imgPath = path.join(dir, image);
  
  try {
    if (fs.existsSync(imgPath)) {
      fs.unlinkSync(imgPath);
    }
    const labels = readJson(labelFile);
    delete labels[image];
    writeJson(labelFile, labels);
    res.json({ success: true });
  } catch (e) {
    res.status(500).json({ error: e.message });
  }
});

// Reset all labels (requires double confirmation)
app.post('/api/reset', (req, res) => {
  const { type, confirm1, confirm2 } = req.body;
  if (confirm1 !== 'RESET' || confirm2 !== 'DELETE_ALL') {
    return res.status(400).json({ error: 'Double confirmation required: type RESET and DELETE_ALL' });
  }
  const labelFile = type === 'inference' ? INFERENCE_LABELS_FILE : LABELS_FILE;
  writeJson(labelFile, {});
  res.json({ success: true });
});

// Reset everything (requires triple confirmation)
app.post('/api/reset-all', (req, res) => {
  const { confirm1, confirm2, confirm3 } = req.body;
  if (confirm1 !== 'WIPE' || confirm2 !== 'EVERYTHING' || confirm3 !== 'NOW') {
    return res.status(400).json({ error: 'Triple confirmation required: WIPE, EVERYTHING, NOW' });
  }
  writeJson(LABELS_FILE, {});
  writeJson(INFERENCE_LABELS_FILE, {});
  res.json({ success: true });
});

// Export labels
app.get('/api/export/:type', (req, res) => {
  const type = req.params.type;
  const file = type === 'inference' ? INFERENCE_LABELS_FILE : LABELS_FILE;
  res.download(file);
});

// Upload images
app.post('/api/upload', upload.array('images'), (req, res) => {
  const { type } = req.body;
  const dir = type === 'inference' ? INFERENCE_DIR : TRAINING_DIR;
  const uploaded = [];
  for (const file of req.files) {
    const ext = path.extname(file.originalname);
    const dest = path.join(dir, file.originalname);
    fs.renameSync(file.path, dest);
    uploaded.push(file.originalname);
  }
  res.json({ success: true, uploaded });
});

app.listen(PORT, () => {
  console.log(`CAPTCHA labeling server running at http://localhost:${PORT}`);
  console.log(`Dashboard: http://localhost:${PORT}/`);
  console.log(`Training images: ${TRAINING_DIR}`);
  console.log(`Inference images: ${INFERENCE_DIR}`);
});
