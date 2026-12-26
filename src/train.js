// Training script for custom GST CAPTCHA solver
// Uses Jimp (pure JS image processing) + @tensorflow/tfjs (pure JS training)
// Trains a digit classifier CNN, saves as tfjs model for browser inference

const tf = require('@tensorflow/tfjs');
const Jimp = require('jimp');
const fs = require('fs');
const path = require('path');

const LABELS_FILE = './labels.json';
const TRAINING_DIR = './training-images';
const MODEL_DIR = './public/model';

function segmentDigits(img, label) {
  const width = img.getWidth();
  const height = img.getHeight();

  // Find columns that have dark pixels
  const colHasDark = new Array(width).fill(false);
  img.scan(0, 0, width, height, (x, y, idx) => {
    if (img.bitmap.data[idx] < 128) colHasDark[x] = true;
  });

  // Group contiguous columns into digit regions
  const regions = [];
  let inRegion = false;
  let start = 0;
  for (let x = 0; x < width; x++) {
    if (colHasDark[x] && !inRegion) {
      inRegion = true;
      start = x;
    } else if (!colHasDark[x] && inRegion) {
      inRegion = false;
      regions.push([start, x - 1]);
    }
  }
  if (inRegion) regions.push([start, width - 1]);

  // Extract each digit region
  const digits = [];
  for (let i = 0; i < regions.length; i++) {
    const [x0, x1] = regions[i];
    const digitW = x1 - x0 + 1;

    const digitImg = img.crop(x0, 0, digitW, height);

    // Resize to 28x28
    const resized = digitImg.clone();
    resized.resize(28, 28);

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
    clone.resize(newW, newH);

    // Random shift by pasting onto a larger canvas then cropping
    const canvas = new Jimp(28, 28, 0xFFFFFFFF); // white background
    const dx = Math.floor(Math.random() * 7) - 3;
    const dy = Math.floor(Math.random() * 7) - 3;
    canvas.composite(clone, dx, dy);

    augmented.push({ img: canvas, label });
  }

  return augmented;
}

function imgToTensor(jimpImg) {
  const width = jimpImg.getWidth();
  const height = jimpImg.getHeight();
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

    const img = await Jimp.read(path.join(TRAINING_DIR, file));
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
  const xs = tf.stack(allDigits.map(d => imgToTensor(d.img).squeeze()));
  const ys = tf.oneHot(tf.tensor1d(allDigits.map(d => d.label), 'int32'), 10);

  // Train/val split (80/20)
  const numSamples = xs.shape[0];
  const indices = tf.util.shuffle(tf.range(numSamples));
  const trainSize = Math.floor(numSamples * 0.8);

  const trainIndices = indices.slice([0], [trainSize]);
  const valIndices = indices.slice([trainSize], [numSamples - trainSize]);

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
  console.log(`Model saved to ${MODEL_DIR}`);

  // Cleanup
  xs.dispose(); ys.dispose();
  trainX.dispose(); trainY.dispose();
  valX.dispose(); valY.dispose();
  trainIndices.dispose(); valIndices.dispose(); indices.dispose();

  console.log('Training complete!');
}

main().catch(console.error);
