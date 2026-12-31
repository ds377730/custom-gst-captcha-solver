// Training script for custom GST CAPTCHA solver
// Uses Jimp (pure JS image processing) + @tensorflow/tfjs-node-gpu (CUDA 11 + cuDNN 8)
// Trains a digit classifier CNN, saves as tfjs model for browser inference

const path = require('path');
const fs = require('fs');
const os = require('os');

// Make TensorFlow's native DLL and CUDA 11/cuDNN 8 runtime discoverable on Windows.
// CUDA libraries come from the pip wheels unpacked to tools\cuda11-py (no system CUDA needed).
const projectRoot = path.join(__dirname, '..');
const cudaBase = process.env.CUDA11_HOME || path.join(os.homedir(), 'tools', 'cuda11-py', 'nvidia');
const cudaDirs = ['cublas', 'cuda_nvcc', 'cuda_nvrtc', 'cuda_runtime', 'cudnn', 'cufft', 'curand', 'cusolver', 'cusparse']
  .map((name) => path.join(cudaBase, name, 'bin'))
  .filter((dir) => fs.existsSync(dir));
const nativeDirs = [
  ...cudaDirs,
  path.join(projectRoot, 'node_modules', '@tensorflow', 'tfjs-node-gpu', 'deps', 'lib'),
].filter((dir) => fs.existsSync(dir));
process.env.PATH = nativeDirs.join(path.delimiter) + path.delimiter + process.env.PATH;

const tf = require('@tensorflow/tfjs');
require('@tensorflow/tfjs-node-gpu');
const Jimp = require('jimp');

const LABELS_FILE = './labels.json';
const TRAINING_DIR = './training-images';
const MODEL_DIR = './public/model';

// Match browser preprocessing in public/inference.js.
// The CAPTCHA has a wavy 1px grid + gray gradient background + red line over pure-black
// digits. Keep only near-black pixels, then 2x2 morphological opening removes the thin
// grid lines while keeping the thicker digit strokes.
function preprocessInk(img) {
  const w = img.bitmap.width;
  const h = img.bitmap.height;
  const d = img.bitmap.data;
  const ink = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const r = d[i], g = d[i + 1], b = d[i + 2];
      ink[y * w + x] = (x >= 3 && x <= w - 4 && y >= 3 && y <= h - 4 && r < 40 && g < 40 && b < 40) ? 1 : 0;
    }
  }
  const er = new Uint8Array(w * h);
  for (let y = 0; y < h - 1; y++) {
    for (let x = 0; x < w - 1; x++) {
      if (ink[y * w + x] && ink[y * w + x + 1] && ink[(y + 1) * w + x] && ink[(y + 1) * w + x + 1]) {
        er[y * w + x] = 1;
      }
    }
  }
  const op = new Uint8Array(w * h);
  for (let y = 0; y < h - 1; y++) {
    for (let x = 0; x < w - 1; x++) {
      if (er[y * w + x]) {
        op[y * w + x] = 1;
        op[y * w + x + 1] = 1;
        op[(y + 1) * w + x] = 1;
        op[(y + 1) * w + x + 1] = 1;
      }
    }
  }
  return { w, h, op };
}

function segmentDigits(img, label) {
  const { w, h, op } = preprocessInk(img);

  // Bounding box of digit ink
  let minx = w, maxx = -1, miny = h, maxy = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (op[y * w + x]) {
        if (x < minx) minx = x;
        if (x > maxx) maxx = x;
        if (y < miny) miny = y;
        if (y > maxy) maxy = y;
      }
    }
  }
  if (maxx < minx) {
    // No ink found: fall back to full width
    minx = 3; maxx = w - 4; miny = 3; maxy = h - 4;
  }

  // Digits touch horizontally, so split the bbox into 6 equal-width slots
  const numDigits = 6;
  const bw = maxx - minx + 1;
  const bh = maxy - miny + 1;
  const digits = [];
  for (let i = 0; i < numDigits; i++) {
    const x0 = minx + Math.floor(i * bw / numDigits);
    const x1 = minx + Math.floor((i + 1) * bw / numDigits);
    const sw = Math.max(1, x1 - x0);

    const slot = new Jimp.Jimp({ width: sw, height: bh, color: 0xFFFFFFFF });
    for (let y = 0; y < bh; y++) {
      for (let x = 0; x < sw; x++) {
        if (op[(miny + y) * w + (x0 + x)]) {
          const idx = (y * sw + x) * 4;
          slot.bitmap.data[idx] = 0;
          slot.bitmap.data[idx + 1] = 0;
          slot.bitmap.data[idx + 2] = 0;
        }
      }
    }

    // Resize to 28x28
    const resized = slot.clone();
    resized.resize({ w: 28, h: 28 });

    // Get label digit for this position
    const labelDigit = parseInt(label[i], 10);
    if (!isNaN(labelDigit)) {
      digits.push({ img: resized, label: labelDigit });
    }
  }

  return digits;
}

// Data augmentation using Jimp
function augmentDigit(img, label, count = 20) {
  const augmented = [];

  for (let i = 0; i < count; i++) {
    const clone = img.clone();

    // Random rotation (-15 to +15 degrees)
    const angle = (Math.random() - 0.5) * 30;
    clone.rotate(angle);

    // Random scale
    const scale = 0.9 + Math.random() * 0.2;
    const newW = Math.round(28 * scale);
    const newH = Math.round(28 * scale);
    clone.resize({ w: newW, h: newH });

    // Random shift by pasting onto a larger canvas then cropping
    const canvas = new Jimp.Jimp({ width: 28, height: 28, color: 0xFFFFFFFF }); // white background
    const dx = Math.floor(Math.random() * 7) - 3;
    const dy = Math.floor(Math.random() * 7) - 3;
    canvas.composite(clone, dx, dy);

    augmented.push({ img: canvas, label });
  }

  return augmented;
}

function imgToTensor(jimpImg) {
  const width = jimpImg.bitmap.width;
  const height = jimpImg.bitmap.height;
  const values = new Float32Array(width * height);

  jimpImg.scan(0, 0, width, height, (x, y, idx) => {
    const gray = (jimpImg.bitmap.data[idx] + jimpImg.bitmap.data[idx + 1] + jimpImg.bitmap.data[idx + 2]) / 3;
    values[y * width + x] = gray < 128 ? 1 : 0;
  });

  return tf.tensor4d(values, [1, width, height, 1]);
}

// Build small CNN for digit classification (0-9)
function buildModel() {
  const model = tf.sequential();

  model.add(tf.layers.conv2d({
    inputShape: [28, 28, 1],
    filters: 32,
    kernelSize: 3,
    activation: 'relu',
    padding: 'same'
  }));
  model.add(tf.layers.maxPooling2d({ poolSize: 2 }));

  model.add(tf.layers.conv2d({
    filters: 64,
    kernelSize: 3,
    activation: 'relu',
    padding: 'same'
  }));
  model.add(tf.layers.maxPooling2d({ poolSize: 2 }));

  model.add(tf.layers.flatten());
  model.add(tf.layers.dense({ units: 128, activation: 'relu' }));
  model.add(tf.layers.dropout({ rate: 0.5 }));
  model.add(tf.layers.dense({ units: 10, activation: 'softmax' }));

  model.compile({
    optimizer: tf.train.adam(0.001),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy']
  });

  return model;
}

async function main() {
  // Load labels
  let labels = {};
  try {
    labels = JSON.parse(fs.readFileSync(LABELS_FILE, 'utf8'));
  } catch (e) {
    console.error('No labels.json found. Run labeling dashboard first.');
    process.exit(1);
  }

  const imageFiles = fs.readdirSync(TRAINING_DIR)
    .filter(f => /\.(png|jpg|jpeg)$/i.test(f))
    .sort();

  console.log(`Found ${imageFiles.length} training images`);
  console.log(`Labels: ${JSON.stringify(labels)}`);

  // Collect all digit samples
  let allDigits = [];

  for (const file of imageFiles) {
    const label = labels[file];
    if (!label) {
      console.log(`Skipping unlabeled: ${file}`);
      continue;
    }

    const img = await Jimp.Jimp.read(path.join(TRAINING_DIR, file));
    const digits = segmentDigits(img, label);
    console.log(`${file}: label="${label}", segmented ${digits.length} digits`);

    for (const d of digits) {
      allDigits.push(d);
      // Augment each digit
      const augmented = augmentDigit(d.img, d.label, 30);
      allDigits = allDigits.concat(augmented);
    }
  }

  console.log(`Total digit samples after augmentation: ${allDigits.length}`);

  if (allDigits.length === 0) {
    console.error('No training data available.');
    process.exit(1);
  }

  // Build tensors
  const xs = tf.stack(allDigits.map(d => imgToTensor(d.img).squeeze())).reshape([-1, 28, 28, 1]);
  const ys = tf.oneHot(tf.tensor1d(allDigits.map(d => d.label), 'int32'), 10);

  // Train/val split (80/20)
  const numSamples = xs.shape[0];
  const indices = Array.from({ length: numSamples }, (_, i) => i);
  // Fisher-Yates shuffle
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [indices[i], indices[j]] = [indices[j], indices[i]];
  }
  const trainSize = Math.floor(numSamples * 0.8);
  const trainIndices = tf.tensor1d(indices.slice(0, trainSize), 'int32');
  const valIndices = tf.tensor1d(indices.slice(trainSize), 'int32');

  const trainX = tf.gather(xs, trainIndices);
  const trainY = tf.gather(ys, trainIndices);
  const valX = tf.gather(xs, valIndices);
  const valY = tf.gather(ys, valIndices);

  // Build and train model
  const model = buildModel();
  console.log(model.summary());

  await model.fit(trainX, trainY, {
    epochs: 50,
    batchSize: 32,
    validationData: [valX, valY],
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        console.log(`Epoch ${epoch + 1}: loss=${logs.loss.toFixed(4)}, acc=${logs.acc.toFixed(4)}, val_loss=${logs.val_loss.toFixed(4)}, val_acc=${logs.val_acc.toFixed(4)}`);
      }
    }
  });

  // Save model for browser (tfjs format)
  fs.mkdirSync(MODEL_DIR, { recursive: true });
  await model.save(`file://${MODEL_DIR}`);

  // Normalize weights filename so browser model.json manifest matches the file
  const modelJsonPath = path.join(MODEL_DIR, 'model.json');
  const modelJson = JSON.parse(fs.readFileSync(modelJsonPath, 'utf8'));
  const targetWeightName = 'gst-captcha-model.weights.bin';
  for (const group of modelJson.weightsManifest || []) {
    const oldNames = group.paths;
    if (oldNames.length === 1 && oldNames[0] !== targetWeightName) {
      fs.renameSync(path.join(MODEL_DIR, oldNames[0]), path.join(MODEL_DIR, targetWeightName));
      group.paths = [targetWeightName];
    }
  }
  fs.writeFileSync(modelJsonPath, JSON.stringify(modelJson, null, 2));
  console.log(`Model saved to ${MODEL_DIR}`);

  // Cleanup
  xs.dispose(); ys.dispose();
  trainX.dispose(); trainY.dispose();
  valX.dispose(); valY.dispose();
  trainIndices.dispose(); valIndices.dispose();

  console.log('Training complete!');
}

main().catch(console.error);
