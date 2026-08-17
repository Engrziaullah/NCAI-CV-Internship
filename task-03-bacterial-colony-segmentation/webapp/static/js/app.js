const fileInput = document.getElementById('file-input');
const dropzone = document.getElementById('dropzone');
const previewImg = document.getElementById('preview-img');
const dishHint = document.getElementById('dish-hint');
const minArea = document.getElementById('min-area');
const minAreaOut = document.getElementById('min-area-out');
const form = document.getElementById('upload-form');
const runBtn = document.getElementById('run-btn');
const statusText = document.getElementById('status-text');
const detectionsFrame = document.getElementById('detections-frame');
const maskFrame = document.getElementById('mask-frame');
const detectionList = document.getElementById('detection-list');
const coverageList = document.getElementById('coverage-list');
const tabs = document.querySelectorAll('.tab');
const panels = document.querySelectorAll('.tab-panel');

function updateMinAreaLabel() {
  minAreaOut.textContent = (parseFloat(minArea.value) * 100).toFixed(1) + '%';
}
minArea.addEventListener('input', updateMinAreaLabel);
updateMinAreaLabel();

function showPreview(file) {
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  previewImg.hidden = false;
  dishHint.hidden = true;
}

fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) showPreview(fileInput.files[0]);
});

['dragover', 'dragleave', 'drop'].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    if (evt === 'dragover') dropzone.classList.add('dragover');
    if (evt === 'dragleave') dropzone.classList.remove('dragover');
    if (evt === 'drop') {
      dropzone.classList.remove('dragover');
      const file = e.dataTransfer.files[0];
      if (file) {
        fileInput.files = e.dataTransfer.files;
        showPreview(file);
      }
    }
  });
});

tabs.forEach((tab) => {
  tab.addEventListener('click', () => {
    tabs.forEach((t) => { t.classList.remove('active'); t.setAttribute('aria-selected', 'false'); });
    panels.forEach((p) => p.classList.remove('active'));
    tab.classList.add('active');
    tab.setAttribute('aria-selected', 'true');
    document.querySelector(`.tab-panel[data-panel="${tab.dataset.tab}"]`).classList.add('active');
  });
});

function renderImageFrame(frame, url, alt) {
  frame.innerHTML = '';
  const img = document.createElement('img');
  img.src = url;
  img.alt = alt;
  frame.appendChild(img);
  frame.classList.remove('scanning');
  void frame.offsetWidth; // restart the CSS animation on repeated runs
  frame.classList.add('scanning');
}

function renderList(container, items, opts) {
  container.innerHTML = '';
  if (!items.length) {
    const li = document.createElement('li');
    li.className = 'empty-state';
    li.textContent = opts.emptyText;
    container.appendChild(li);
    return;
  }
  for (const item of items) {
    const li = document.createElement('li');
    li.className = opts.rowClass;
    li.innerHTML = `
      <span class="swatch" style="background:${item.color}"></span>
      <span class="row-main">
        <span class="row-name">${item.class}</span>
        <span class="row-bar-track"><span class="row-bar-fill" style="width:${opts.getBarWidth(item)}%"></span></span>
      </span>
      <span class="row-value">${opts.getValue(item)}</span>
    `;
    container.appendChild(li);
  }
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  if (!fileInput.files[0]) {
    statusText.textContent = 'Choose a photo first.';
    statusText.classList.add('error');
    return;
  }
  statusText.classList.remove('error');
  statusText.textContent = 'Analyzing...';
  runBtn.disabled = true;

  const fd = new FormData();
  fd.append('image', fileInput.files[0]);
  fd.append('min_area', minArea.value);

  try {
    const res = await fetch('/predict', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Something went wrong.');

    renderImageFrame(detectionsFrame, data.annotated_url, 'Detected colonies');
    renderImageFrame(maskFrame, data.mask_url, 'Segmentation mask');

    renderList(detectionList, data.detections, {
      rowClass: 'detection-row',
      emptyText: 'No colonies met the minimum size threshold.',
      getValue: (d) => d.confidence.toFixed(2),
      getBarWidth: (d) => Math.round(d.confidence * 100),
    });
    renderList(coverageList, data.coverage, {
      rowClass: 'coverage-row',
      emptyText: 'No coverage data.',
      getValue: (d) => d.pct.toFixed(1) + '%',
      getBarWidth: (d) => Math.min(100, d.pct),
    });

    statusText.textContent = `Found ${data.detections.length} colony region(s).`;
  } catch (err) {
    statusText.textContent = err.message;
    statusText.classList.add('error');
  } finally {
    runBtn.disabled = false;
  }
});
