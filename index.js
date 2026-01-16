const dataCanvas = document.getElementById("dataCanvas");
const ctx = dataCanvas.getContext("2d");
const lossCanvas = document.getElementById("lossCanvas");
const lctx = lossCanvas.getContext("2d");
const logBox = document.getElementById("logBox");
const predictionText = document.getElementById("predictionText");

const W = dataCanvas.width;
const H = dataCanvas.height;

const N = 500;
let data = [];
const minVal = -10;
const maxVal = 10;

function generateData() {
  data = [];
  for (let i = 0; i < N; i++) {
    let x1 = Math.random() * (maxVal - minVal) + minVal;
    let x2 = Math.random() * (maxVal - minVal) + minVal;
    let y = x1 + x2 > 0 ? 1 : 0;
    data.push({ x1, x2, y });
  }
}

let w1, w2, b;
const lr = 0.01;
let epoch = 0;
let maxEpochs = 10;
let losses = [];
let testPoint = null;

const cx = (x) => ((x - minVal) / (maxVal - minVal)) * W;
const cy = (y) => H - ((y - minVal) / (maxVal - minVal)) * H;

function predict(x1, x2) {
  return w1 * x1 + w2 * x2 + b >= 0 ? 1 : 0;
}

function clamp(v) {
  return Math.max(minVal, Math.min(maxVal, v));
}

function drawGrid() {
  ctx.strokeStyle = "#eee";
  ctx.font = "12px Arial";
  ctx.fillStyle = "#000";
  let step = 2;

  for (let i = minVal; i <= maxVal; i += step) {
    // vertical grid lines
    ctx.beginPath();
    ctx.moveTo(cx(i), 0);
    ctx.lineTo(cx(i), H);
    ctx.stroke();

    // horizontal grid lines
    ctx.beginPath();
    ctx.moveTo(0, cy(i));
    ctx.lineTo(W, cy(i));
    ctx.stroke();

    // numbers
    ctx.fillText(i, cx(i) - 10, cy(0) + 15); // x-axis
    ctx.fillText(i, cx(0) - 25, cy(i) + 4); // y-axis
  }

  // axes
  ctx.strokeStyle = "#000";
  ctx.beginPath();
  ctx.moveTo(cx(0), 0);
  ctx.lineTo(cx(0), H);
  ctx.moveTo(0, cy(0));
  ctx.lineTo(W, cy(0));
  ctx.stroke();
}

function drawData() {
  data.forEach((p) => {
    ctx.beginPath();
    ctx.arc(cx(p.x1), cy(p.x2), 4, 0, Math.PI * 2);
    ctx.fillStyle = p.y ? "red" : "blue";
    ctx.fill();
  });
}

function drawDecisionBoundary() {
  ctx.strokeStyle = "purple";
  ctx.lineWidth = 3;
  ctx.beginPath();

  if (Math.abs(w2) < 1e-3) {
    let x = -b / w1;
    ctx.moveTo(cx(x), 0);
    ctx.lineTo(cx(x), H);
  } else {
    let x1 = minVal;
    let y1 = -(w1 * x1 + b) / w2;
    let x2 = maxVal;
    let y2 = -(w1 * x2 + b) / w2;
    ctx.moveTo(cx(x1), cy(y1));
    ctx.lineTo(cx(x2), cy(y2));
  }

  ctx.stroke();
}

function drawTestPoint() {
  if (!testPoint) return;
  ctx.beginPath();
  ctx.arc(cx(testPoint.x1), cy(testPoint.x2), 9, 0, Math.PI * 2);
  ctx.fillStyle = testPoint.y ? "limegreen" : "black";
  ctx.strokeStyle = "#000";
  ctx.lineWidth = 2;
  ctx.fill();
  ctx.stroke();
}

/* =========================
           Loss Graph
        ========================= */
function drawLoss() {
  const stepX = 25;
  lossCanvas.width = losses.length * stepX + 60;
  lctx.clearRect(0, 0, lossCanvas.width, 500);

  // Y-axis
  lctx.strokeStyle = "#000";
  lctx.beginPath();
  lctx.moveTo(40, 10);
  lctx.lineTo(40, 490);
  lctx.stroke();

  for (let i = 0; i <= 5; i++) {
    let y = 490 - i * 96;
    lctx.fillText((i * 0.2).toFixed(1), 5, y + 4);
  }

  // Loss curve
  lctx.strokeStyle = "red";
  lctx.beginPath();
  losses.forEach((l, i) => {
    let x = 40 + i * stepX;
    let y = 490 - l * 480;
    if (i === 0) lctx.moveTo(x, y);
    else lctx.lineTo(x, y);
  });
  lctx.stroke();
}

/* =========================
           Draw All
        ========================= */
function draw() {
  ctx.clearRect(0, 0, W, H);
  drawGrid();
  drawData();
  drawDecisionBoundary();
  drawTestPoint();
  drawLoss();
}

/* =========================
           Training
        ========================= */
function trainStep() {
  let totalLoss = 0;

  data.forEach((p) => {
    let z = w1 * p.x1 + w2 * p.x2 + b;
    let yHat = z >= 0 ? 1 : 0;
    let error = p.y - yHat;

    totalLoss += Math.abs(error);

    w1 += lr * error * p.x1;
    w2 += lr * error * p.x2;
    b += lr * error;
  });

  let meanLoss = totalLoss / data.length;
  losses.push(meanLoss);

  epoch++;
  document.getElementById("epoch").innerText = epoch;
  document.getElementById("loss").innerText = meanLoss.toFixed(4);
  document.getElementById("w1val").innerText = w1.toFixed(3);
  document.getElementById("w2val").innerText = w2.toFixed(3);
  document.getElementById("bval").innerText = b.toFixed(3);

  logBox.innerHTML +=
    `Epoch ${epoch} : ` +
    `Loss ${meanLoss.toFixed(4)} | ` +
    `W1 ${w1.toFixed(4)} | ` +
    `W2 ${w2.toFixed(4)} | ` +
    `B ${b.toFixed(4)}<br>`;

  logBox.scrollTop = logBox.scrollHeight;
}

/* =========================
           Controls
        ========================= */
let interval = null;

function train() {
  if (interval) return;
  maxEpochs = parseInt(document.getElementById("maxEpochs").value);

  interval = setInterval(() => {
    if (epoch >= maxEpochs) {
      clearInterval(interval);
      interval = null;
      return;
    }
    trainStep();
    draw();
  }, 200);
}

function testSample() {
  let x1 = parseFloat(document.getElementById("tx1").value);
  let x2 = parseFloat(document.getElementById("tx2").value);
  if (isNaN(x1) || isNaN(x2)) return;

  x1 = clamp(x1);
  x2 = clamp(x2);

  let y = predict(x1, x2);
  testPoint = { x1, x2, y };

  predictionText.innerText = `Prediction: Class ${y} (${
    y === 1 ? "Positive" : "Negative"
  })`;
  draw();
}

function reset() {
  clearInterval(interval);
  interval = null;
  w1 = Math.random() * -5;
  w2 = Math.random() * 2;
  b = 0;
  epoch = 0;
  losses = [];
  testPoint = null;
  logBox.innerHTML = "";
  predictionText.innerText = "";
  generateData();
  draw();
  document.getElementById("w1val").innerText = w1.toFixed(3);
  document.getElementById("w2val").innerText = w2.toFixed(3);
  document.getElementById("bval").innerText = b.toFixed(3);
}

/* =========================
           Init
        ========================= */
reset();
