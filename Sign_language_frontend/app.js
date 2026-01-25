const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const predictionEl = document.getElementById('prediction');
const clearBtn = document.getElementById('clear-btn');
const copyBtn = document.getElementById('copy-btn');

const API_BASE = "http://localhost:5000/api";  // ✅ backend base URL

async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
  } catch (err) {
    console.error('Error accessing camera:', err);
    predictionEl.textContent = 'Camera access denied.';
  }
}

async function captureAndSendFrame() {
  const ctx = canvas.getContext('2d');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  // Convert canvas → base64
  const imageData = canvas.toDataURL('image/jpeg', 0.8);

  try {
    const response = await fetch(`${API_BASE}/predict`, {
      method: 'POST',
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ image_data: imageData })
    });

    const data = await response.json();
    if (response.ok) {
      
    } else {
      predictionEl.textContent = `Error: ${data.error}`;
    }
  } catch (err) {
    console.error('Prediction error:', err);
    predictionEl.textContent = "Network error";
  }
}

// Clear button logic
clearBtn.addEventListener('click', () => {
  predictionEl.textContent = '';
});

// Copy button logic
copyBtn.addEventListener('click', () => {
  const text = predictionEl.textContent;
  if (!text) {
    alert('Nothing to copy!');
    return;
  }
  navigator.clipboard.writeText(text)
    .then(() => alert('Prediction copied!'))
    .catch(() => alert('Copy failed!'));
});

function startSending() {
  setInterval(captureAndSendFrame, 2000); // every 2s
}

startCamera();
startSending();
