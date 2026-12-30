import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const $ = (id) => document.getElementById(id);

function escapeHtml(val) {
  return String(val ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

async function fetchJson(url, opts) {
  const r = await fetch(url, opts);
  let data = null;
  try { data = await r.json(); } catch (_) {}
  if (!r.ok) {
    throw new Error(data?.error || data?.detail || `HTTP ${r.status}`);
  }
  return data ?? {};
}

function showToast(msg, duration = 3500) {
  const el = $('toast-banner');
  el.textContent = msg;
  el.style.display = 'block';
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => { el.style.display = 'none'; }, duration);
}

const state = {
  inputMode: 'dtu', // 'dtu' | 'upload'
  selectedCustomImages: [],
  scanTotalImages: 49,
  isRunning: false,
  currentJob: null,
  viewerMode: 'mesh',
  unlitTrueColor: true,
  wireframe: false,
  autoRotate: false,
  lastLogsPayload: null,
};

// ===================== BRIGHT STUDIO THREE.JS ENGINE =====================
const gltfLoader = new GLTFLoader();
const viewports = { main: null, a: null, b: null };
let syncingAB = false;

function createStudioViewport(key, containerId, hudId) {
  const c = $(containerId);
  const scene = new THREE.Scene();

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(Math.max(260, c.clientWidth), Math.max(260, c.clientHeight));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.localClippingEnabled = true;
  c.appendChild(renderer.domElement);

  // Real IBL Studio Environment eliminates dark PBR Lambertian dimming on vertex-colored GLBs!
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  pmrem.dispose();

  // Front-facing hero camera so reconstructed object IMMEDIATELY faces the user upright & bright!
  const camera = new THREE.PerspectiveCamera(38, Math.max(1, c.clientWidth) / Math.max(1, c.clientHeight), 0.01, 100);
  camera.position.set(0.0, 0.22, 2.25);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.autoRotate = state.autoRotate;
  controls.autoRotateSpeed = 1.4;

  // Balanced studio 3-point + soft IBL lighting (photo-accurate true colors!)
  const hemi = new THREE.HemisphereLight(0xffffff, 0x64748b, 0.75);
  const keyL = new THREE.DirectionalLight(0xffffff, 1.10); keyL.position.set(0.8, 2.2, 4.2);
  const fillL = new THREE.DirectionalLight(0xe0f2fe, 0.52); fillL.position.set(-3.2, 1.0, 2.4);
  const rimL = new THREE.DirectionalLight(0xfef3c7, 0.42); rimL.position.set(0.0, 2.0, -3.5);
  scene.add(hemi, keyL, fillL, rimL);

  const vp = { key, container: c, hud: $(hudId), scene, camera, renderer, controls, root: null };

  // Synchronized A <-> B orbit camera
  if (key === 'a' || key === 'b') {
    controls.addEventListener('change', () => {
      if (syncingAB) return;
      const other = viewports[key === 'a' ? 'b' : 'a'];
      if (!other) return;
      syncingAB = true;
      other.camera.position.copy(camera.position);
      other.camera.quaternion.copy(camera.quaternion);
      other.controls.target.copy(controls.target);
      other.controls.update();
      syncingAB = false;
    });
  }
  return vp;
}

function ensureMainViewport() {
  if (!viewports.main) {
    viewports.main = createStudioViewport('main', 'vp-main', 'vp-main-hud');
    window.addEventListener('resize', resizeAllViewports);
    const tick = () => {
      requestAnimationFrame(tick);
      for (const k of ['main', 'a', 'b']) {
        const vp = viewports[k];
        if (vp && vp.container.clientWidth > 0 && vp.container.clientHeight > 0) {
          vp.controls.update();
          vp.renderer.render(vp.scene, vp.camera);
        }
      }
    };
    tick();
  }
}

function ensureCompareViewports() {
  $('compare-viewports').style.display = 'grid';
  if (!viewports.a) viewports.a = createStudioViewport('a', 'vp-a', 'vp-a-hud');
  if (!viewports.b) viewports.b = createStudioViewport('b', 'vp-b', 'vp-b-hud');
  resizeAllViewports();
}

function resizeAllViewports() {
  for (const k of ['main', 'a', 'b']) {
    const vp = viewports[k];
    if (!vp) continue;
    const w = vp.container.clientWidth, h = vp.container.clientHeight;
    if (w < 40 || h < 40) continue;
    vp.camera.aspect = w / h;
    vp.camera.updateProjectionMatrix();
    vp.renderer.setSize(w, h);
  }
}

function applyMeshMaterial(vp) {
  if (!vp?.root) return;
  const isErrorMap = (vp.key === 'main' && state.viewerMode === 'error_heatmap');
  vp.root.traverse((obj) => {
    if (obj.isMesh && obj.material) {
      if (!obj.userData._origMat) obj.userData._origMat = obj.material;
      const orig = obj.userData._origMat;
      const hasVCol = Boolean(obj.geometry?.attributes?.color);
      const useUnlit = state.unlitTrueColor && hasVCol && !isErrorMap;
      if (useUnlit) {
        if (!obj.userData._unlitMat) {
          obj.userData._unlitMat = new THREE.MeshBasicMaterial({
            vertexColors: true,
            side: THREE.DoubleSide,
            toneMapped: false,
          });
        }
        obj.userData._unlitMat.wireframe = (vp.key === 'main') ? state.wireframe : false;
        obj.material = obj.userData._unlitMat;
      } else {
        obj.material = orig;
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        mats.forEach((m) => {
          m.wireframe = (vp.key === 'main') ? state.wireframe : false;
          m.side = THREE.DoubleSide;
          if ('roughness' in m) m.roughness = 0.96;
          if ('metalness' in m) m.metalness = 0.0;
          if ('envMapIntensity' in m) m.envMapIntensity = 0.12;
          m.needsUpdate = true;
        });
      }
    }
    if (obj.isPoints && obj.material) {
      obj.material.size = 0.0085;
      obj.material.sizeAttenuation = true;
      obj.material.vertexColors = true;
      obj.material.toneMapped = false;
      obj.material.needsUpdate = true;
    }
  });
}

function disposeObject3D(root) {
  if (!root) return;
  const disposedMats = new Set();
  const disposeMat = (mat) => {
    if (!mat) return;
    const arr = Array.isArray(mat) ? mat : [mat];
    arr.forEach((m) => {
      if (!m || disposedMats.has(m)) return;
      disposedMats.add(m);
      for (const v of Object.values(m)) {
        if (v && v.isTexture) v.dispose();
      }
      m.dispose();
    });
  };
  root.traverse((obj) => {
    if (obj.geometry) obj.geometry.dispose();
    disposeMat(obj.material);
    if (obj.userData?._origMat) disposeMat(obj.userData._origMat);
    if (obj.userData?._unlitMat) disposeMat(obj.userData._unlitMat);
  });
}

function loadGlbIntoViewport(vp, url, hudLabel, resetCam = true) {
  if (!vp || !url) return;
  const seq = (vp._loadSeq = (vp._loadSeq || 0) + 1);
  vp.hud.textContent = `Đang tải 3D: ${hudLabel}...`;
  gltfLoader.load(
    `${url}${url.includes('?') ? '&' : '?'}t=${Date.now()}`,
    (gltf) => {
      if (seq !== vp._loadSeq) {
        disposeObject3D(gltf.scene);
        return;
      }
      if (vp.root) {
        vp.scene.remove(vp.root);
        disposeObject3D(vp.root);
        vp.root = null;
      }
      vp.root = gltf.scene;
      const box = new THREE.Box3().setFromObject(vp.root);
      const sz = box.getSize(new THREE.Vector3());
      const ctr = box.getCenter(new THREE.Vector3());
      const sc = 1.78 / Math.max(sz.x, sz.y, sz.z, 1e-4);
      vp.root.scale.setScalar(sc);
      vp.root.position.sub(ctr.multiplyScalar(sc));
      vp.scene.add(vp.root);
      applyMeshMaterial(vp);
      if (resetCam) {
        vp.camera.position.set(0.0, 0.22, 2.25);
        vp.controls.target.set(0, 0, 0);
        vp.controls.update();
      }
      vp.hud.textContent = hudLabel;
    },
    undefined,
    (err) => {
      console.error(err);
      if (seq === vp._loadSeq) vp.hud.textContent = `Không tải được 3D: ${hudLabel}`;
    },
  );
}

function renderMainJobMode() {
  ensureMainViewport();
  const st = state.currentJob;
  if (!st) return;
  const url = (state.viewerMode === 'error_heatmap' && st.error_heatmap_glb_url)
    ? st.error_heatmap_glb_url
    : (state.viewerMode === 'pcd' && st.pcd_glb_url)
      ? st.pcd_glb_url
      : st.glb_url;
  const tag = state.viewerMode === 'error_heatmap' ? 'ERROR HEATMAP (mm)' : (state.viewerMode === 'pcd' ? 'POINT CLOUD' : '3D MESH');
  loadGlbIntoViewport(viewports.main, url, `${st.title || st.job_id} · ${tag}`, false);
  document.querySelectorAll('[data-vmode]').forEach((b) => b.classList.toggle('active-toggle', b.dataset.vmode === state.viewerMode));
}

// ===================== NAVIGATION & GPU TELEMETRY =====================
function switchTab(tabName) {
  document.querySelectorAll('#main-tabs button').forEach((b) => b.classList.toggle('active', b.dataset.tab === tabName));
  document.querySelectorAll('section.tab-panel').forEach((s) => s.classList.toggle('active', s.id === `tab-${tabName}`));
  if (tabName === 'studio') requestAnimationFrame(resizeAllViewports);
  if (tabName === 'analytics') requestAnimationFrame(() => { resizeAllViewports(); refreshAnalytics(); });
}
document.querySelectorAll('#main-tabs button').forEach((b) => b.addEventListener('click', () => switchTab(b.dataset.tab)));

async function refreshGpuPill() {
  try {
    const sys = await fetch('/api/system/status').then((r) => r.json());
    const g = sys.scheduler?.gpu || {};
    if (g.available) $('gpu-pill-text').textContent = `RTX 3050 · ${g.vram_used_mb}/${g.vram_total_mb} MB · ${g.temp_c}°C`;
    $('gpu-dot').classList.toggle('busy', Boolean(sys.scheduler?.gpu_busy));
  } catch (_) {}
}
setInterval(refreshGpuPill, 6000);

// ===================== INPUT MODE & DTU SCAN PICKER =====================
function setInputMode(mode) {
  state.inputMode = mode;
  $('mode-btn-dtu').classList.toggle('active', mode === 'dtu');
  $('mode-btn-upload').classList.toggle('active', mode === 'upload');
  $('panel-dtu').style.display = mode === 'dtu' ? 'block' : 'none';
  $('dtu-sampling-row').style.display = mode === 'dtu' ? 'block' : 'none';
  $('panel-upload').style.display = mode === 'upload' ? 'block' : 'none';
  $('btn-inspect-imgs').style.display = mode === 'upload' ? 'inline-flex' : 'none';
}
$('mode-btn-dtu').addEventListener('click', () => setInputMode('dtu'));
$('mode-btn-upload').addEventListener('click', () => setInputMode('upload'));

async function initScans() {
  const res = await fetch('/api/scans').then((r) => r.json());
  const list = res.scan_info || [];
  if ($('dtu-total-count') && list.length) $('dtu-total-count').textContent = String(list.length);

  const groups = [
    { key: 'test', label: 'Held-Out Test (22 cảnh chấm chuẩn)' },
    { key: 'val', label: 'Official Validation (18 cảnh Laser GT)' },
    { key: 'train', label: 'Official DTU Training (79 cảnh Laser GT)' },
  ];
  let opts = '';
  for (const g of groups) {
    const sub = list.filter((s) => (s.split || 'test') === g.key);
    if (!sub.length) continue;
    opts += `<optgroup label="${escapeHtml(g.label)}">` + sub.map((s) => {
      const tag = s.split === 'test' ? 'Test' : (s.split === 'val' ? 'Val' : 'Train');
      return `<option value="${escapeHtml(s.name)}">${escapeHtml(s.name)} · ${tag} (${Number(s.total_images) || 0} ảnh)</option>`;
    }).join('') + `</optgroup>`;
  }
  if (!opts) {
    opts = list.map((s) => `<option value="${escapeHtml(s.name)}">${escapeHtml(s.name)} (${Number(s.total_images) || 0} ảnh)</option>`).join('');
  }
  $('img-scan-select').innerHTML = opts;
  $('cmp-scan').innerHTML = opts;
  if ((res.scans || []).includes('scan9')) { $('img-scan-select').value = 'scan9'; $('cmp-scan').value = 'scan9'; }
  await refreshScanThumbs();
}

async function refreshScanThumbs() {
  const scan = $('img-scan-select').value;
  if (!scan) return;
  const views = parseInt($('img-views-slider').value, 10) || 5;
  const mode = $('img-sampling-select').value;
  const res = await fetch(`/api/scans/${scan}/images?views=${views}&mode=${mode === 'custom' ? 'optimal' : mode}`).then((r) => r.json());
  const urlFor = (name) => (res.url_map && res.url_map[name]) ? res.url_map[name] : `/dtu_data/${scan}/images/${name}`;

  state.scanTotalImages = res.total_images || 49;
  $('img-views-slider').max = String(state.scanTotalImages);
  $('img-views-max').textContent = String(state.scanTotalImages);
  $('img-views-val').textContent = String(views);

  if (mode !== 'custom' || state.selectedCustomImages.length === 0) state.selectedCustomImages = [...(res.selected_names || [])];
  const selSet = new Set(state.selectedCustomImages);
  const firstImg = state.selectedCustomImages[0] || res.all_names?.[0];
  if (firstImg) {
    $('scan-hero-preview').src = urlFor(firstImg);
    $('scan-preview-cap').textContent = `Ảnh đầu vào: ${scan} · ${state.selectedCustomImages.length} góc nhìn`;
  }

  // Clear mismatch warning when user switches scan before reconstructing
  if (state.currentJob && state.currentJob.metrics?.scan && state.currentJob.metrics.scan !== scan) {
    $('img-status-box').className = 'status-banner warn';
    $('img-status-text').innerHTML = `Đã chọn <strong>${escapeHtml(scan)}</strong> (khung 3D đang hiển thị ${escapeHtml(state.currentJob.metrics.scan)}) — bấm <strong>Dựng Mô Hình 3D Ngay</strong> để dựng đúng <strong>${escapeHtml(scan)}</strong>.`;
  }

  $('img-scan-thumbs').innerHTML = (res.all_names || [])
    .map((n) => `<div class="thumb-item ${selSet.has(n) ? 'selected' : ''}" data-name="${escapeHtml(n)}"><img loading="lazy" src="${escapeHtml(urlFor(n))}" alt="${escapeHtml(n)}" /><span>#${parseInt(n, 10) || 0}</span></div>`)
    .join('');

  $('img-scan-thumbs').querySelectorAll('.thumb-item').forEach((el) => {
    el.addEventListener('click', () => {
      $('img-sampling-select').value = 'custom';
      const n = el.dataset.name;
      if (state.selectedCustomImages.includes(n)) {
        if (state.selectedCustomImages.length > 2) state.selectedCustomImages = state.selectedCustomImages.filter((x) => x !== n);
      } else state.selectedCustomImages.push(n);
      $('img-views-slider').value = String(state.selectedCustomImages.length);
      $('img-views-val').textContent = String(state.selectedCustomImages.length);
      el.classList.toggle('selected', state.selectedCustomImages.includes(n));
      $('scan-hero-preview').src = urlFor(n);
    });
  });
}

$('img-scan-select').addEventListener('change', () => { state.selectedCustomImages = []; refreshScanThumbs(); });
$('img-sampling-select').addEventListener('change', refreshScanThumbs);
$('img-views-slider').addEventListener('input', () => { $('img-views-val').textContent = $('img-views-slider').value; });
$('img-views-slider').addEventListener('change', refreshScanThumbs);

// ===================== RECONSTRUCTION EXECUTION (LOCKED, AUTO-LOADS 3D!) =====================
function pollJob(jobId, onUpdate, onDone) {
  let errCount = 0;
  const timer = setInterval(async () => {
    try {
      const st = await fetchJson(`/api/jobs/${encodeURIComponent(jobId)}`);
      errCount = 0;
      onUpdate(st);
      if (['done', 'done_fallback', 'error', 'not_found'].includes(st.stage)) {
        clearInterval(timer);
        onDone(st);
      }
    } catch (e) {
      console.error(e);
      errCount += 1;
      if (errCount >= 6) {
        clearInterval(timer);
        onDone({ job_id: jobId, stage: 'error', fallback: true, message: `Lỗi kết nối khi theo dõi job: ${e.message}` });
      }
    }
  }, 900);
}

function setRunningUI(running, label = '') {
  state.isRunning = running;
  $('btn-run-3d').disabled = running;
  $('btn-force-rerun').disabled = running;
  $('btn-run-3d').textContent = running ? 'Đang dựng 3D...' : 'Dựng Mô Hình 3D Ngay';
  $('vp-loading').style.display = running ? 'flex' : 'none';
  if (label) $('vp-loading-text').textContent = label;
}

function applyFinishedJobToMainStage(st) {
  state.currentJob = st;
  state.viewerMode = 'mesh';
  setRunningUI(false);

  const isErr = st.stage === 'error' || st.stage === 'not_found';
  $('img-status-box').className = `status-banner ${isErr ? 'err' : (st.fallback ? 'warn' : 'ok')}`;
  $('img-status-text').textContent = st.message || st.stage;

  const pills = [];
  const hm = st.error_heatmap || st.metrics?.error_heatmap;
  const diag = st.mesh_diagnostics || st.metrics?.mesh_diagnostics;
  if (hm) {
    pills.push(`<span class="badge ok">Acc@2mm: ${escapeHtml(hm['acc_at_2.0mm_pct'] ?? hm.acc_at_2_0mm_pct ?? '-')}%</span>`);
    pills.push(`<span class="badge ok">F-score: ${escapeHtml(hm.f_score_2mm_pct)}%</span>`);
    pills.push(`<span class="badge">Overall: ${escapeHtml(hm.overall_chamfer_mm)} mm</span>`);
  }
  if (diag) pills.push(`<span class="badge">${escapeHtml(diag.faces)} faces</span>`);
  if (st.metrics?.total_sec) pills.push(`<span class="badge">${escapeHtml(st.metrics.total_sec)}s</span>`);
  $('img-metrics-strip').innerHTML = pills.join('');

  // Enable controls & downloads
  $('btn-mode-heatmap').disabled = !st.error_heatmap_glb_url;
  $('btn-mode-pcd').disabled = !st.pcd_glb_url;
  const setDl = (id, url) => { const el = $(id); el.style.display = (!isErr && url) ? 'inline-flex' : 'none'; if (url) el.href = url; };
  setDl('dl-glb', st.glb_url);
  setDl('dl-ply', st.ply_url);
  setDl('dl-obj', st.obj_url);

  // Immediately render THIS EXACT OBJECT in the Hero 3D Viewport when available!
  ensureMainViewport();
  if (!isErr && st.glb_url) {
    loadGlbIntoViewport(viewports.main, st.glb_url, `${st.title || st.job_id} · 3D MESH`, true);
  }
  document.querySelectorAll('[data-vmode]').forEach((b) => b.classList.toggle('active-toggle', b.dataset.vmode === 'mesh'));

  // Compact 4-step diagnostic thumbnails neatly below the 3D viewport
  if (!isErr && st.vis_base) {
    const t = `?t=${Date.now()}`;
    $('vis-step1').src = `${st.vis_base}/step1_ref.jpg${t}`;
    $('vis-step2').src = `${st.vis_base}/step2_depth.jpg${t}`;
    $('vis-step3').src = `${st.vis_base}/step3_prob.jpg${t}`;
    $('vis-step4').src = `${st.vis_base}/step4_completion.jpg${t}`;
    $('vis-strip').style.display = 'grid';
  }
}

async function runReconstruction(forceRerun = false) {
  if (state.isRunning) return;
  ensureMainViewport();

  try {
    if (state.inputMode === 'dtu') {
      const scan = $('img-scan-select').value;
      const model = $('img-model-select').value;
      const views = $('img-views-slider').value;
      const sampling = $('img-sampling-select').value;
      const completion = $('img-completion-select').value;

      const fd = new FormData();
      fd.append('scan', scan);
      fd.append('model', model);
      fd.append('views', views);
      fd.append('sampling', sampling);
      fd.append('completion', completion);
      fd.append('isolate_target', 'false');
      fd.append('force_rerun', forceRerun ? 'true' : 'false');
      if (sampling === 'custom') fd.append('image_names', state.selectedCustomImages.join(','));

      setRunningUI(true, `Đang dựng ${scan} [${model}] (${views} ảnh, ${completion})...`);
      $('img-status-box').className = 'status-banner';
      $('img-status-text').textContent = `Đang chạy ${model} trên ${scan} (${views} ảnh)...`;

      const res = await fetchJson('/api/reconstruct_scan', { method: 'POST', body: fd });
      if (res.error || !res.job_id) { setRunningUI(false); showToast(res.error || 'Không tạo được job'); return; }
      if (res.cached) {
        const st = await fetchJson(`/api/jobs/${encodeURIComponent(res.job_id)}`);
        applyFinishedJobToMainStage(st);
        showToast(`Đã nạp nhanh ${scan} từ cache (<0.2s). Bấm "Chạy lại mới" nếu muốn tính lại GPU.`);
        return;
      }
      pollJob(res.job_id,
        (st) => { $('vp-loading-text').textContent = st.message || `[${st.stage}] Đang xử lý...`; $('img-status-text').textContent = st.message || st.stage; },
        applyFinishedJobToMainStage);
    } else {
      const files = $('img-upload-input').files;
      if (!files || files.length < 2) return showToast('Vui lòng chọn ít nhất 2 ảnh chụp vật thể.');
      const fd = new FormData();
      fd.append('model', $('img-model-select').value);
      fd.append('views', String(Math.min(files.length, 49)));
      fd.append('completion', $('img-completion-select').value);
      fd.append('target_prompt', $('img-target-prompt').value || '');
      fd.append('isolate_target', 'false');
      for (const f of files) fd.append('files', f);

      setRunningUI(true, `Đang tách riêng vật thể & ước lượng camera COLMAP (${files.length} ảnh)...`);
      const res = await fetchJson('/api/reconstruct', { method: 'POST', body: fd });
      if (res.error || !res.job_id) { setRunningUI(false); showToast(res.error || 'Không tạo được job'); return; }
      pollJob(res.job_id,
        (st) => { $('vp-loading-text').textContent = st.message || `[${st.stage}]`; $('img-status-text').textContent = st.message || st.stage; },
        applyFinishedJobToMainStage);
    }
  } catch (err) {
    setRunningUI(false);
    $('img-status-box').className = 'status-banner err';
    $('img-status-text').textContent = `Lỗi yêu cầu dựng 3D: ${err.message}`;
    showToast(err.message);
  }
}

$('btn-run-3d').addEventListener('click', () => runReconstruction(false));
$('btn-force-rerun').addEventListener('click', () => runReconstruction(true));

$('btn-inspect-imgs').addEventListener('click', async () => {
  const files = $('img-upload-input').files;
  if (!files || !files.length) return showToast('Chọn ảnh trước khi kiểm tra.');
  const fd = new FormData();
  for (const f of files) fd.append('files', f);
  try {
    const q = await fetchJson('/api/image/inspect', { method: 'POST', body: fd });
    $('img-quality-box').innerHTML = `<div class="status-banner ${q.readiness === 'good' ? 'ok' : 'warn'}"><span>${Number(q.valid_images) || 0}/${Number(q.total_images) || 0} ảnh hợp lệ · Mờ: ${Number(q.blurry_count) || 0} · Đa dạng góc: <strong>${escapeHtml(q.view_diversity_score)}/100</strong></span></div>`;
  } catch (err) {
    showToast(err.message);
  }
});

// Main 3D viewer controls
document.querySelectorAll('[data-vmode]').forEach((btn) => btn.addEventListener('click', () => {
  if (btn.disabled) return;
  state.viewerMode = btn.dataset.vmode;
  renderMainJobMode();
}));
$('btn-toggle-unlit').addEventListener('click', () => {
  state.unlitTrueColor = !state.unlitTrueColor;
  $('btn-toggle-unlit').classList.toggle('active-toggle', state.unlitTrueColor);
  $('btn-toggle-unlit').classList.toggle('ghost', !state.unlitTrueColor);
  for (const k of ['main', 'a', 'b']) applyMeshMaterial(viewports[k]);
});
$('btn-toggle-wire').addEventListener('click', () => {
  state.wireframe = !state.wireframe;
  $('btn-toggle-wire').classList.toggle('active-toggle', state.wireframe);
  applyMeshMaterial(viewports.main);
});
$('btn-toggle-rot').addEventListener('click', () => {
  state.autoRotate = !state.autoRotate;
  $('btn-toggle-rot').classList.toggle('active-toggle', state.autoRotate);
  if (viewports.main) viewports.main.controls.autoRotate = state.autoRotate;
});
$('btn-reset-cam').addEventListener('click', () => {
  if (!viewports.main) return;
  viewports.main.camera.position.set(0.0, 0.22, 2.25);
  viewports.main.controls.target.set(0, 0, 0);
  viewports.main.controls.update();
});

// ===================== TAB 2: DUAL COMPARE & CHART.JS ANALYTICS =====================
$('btn-run-compare').addEventListener('click', async () => {
  const btn = $('btn-run-compare');
  btn.disabled = true;
  btn.textContent = 'Đang chạy A ↔ B...';
  const fd = new FormData();
  fd.append('scan', $('cmp-scan').value);
  fd.append('model_a', $('cmp-model-a').value);
  fd.append('model_b', $('cmp-model-b').value);
  fd.append('views', $('cmp-views').value);
  fd.append('sampling', 'optimal');
  fd.append('completion', 'clean_smooth');

  try {
    const res = await fetchJson('/api/reconstruct_compare', { method: 'POST', body: fd });
    if (!res.jobs?.a?.job_id || !res.jobs?.b?.job_id) {
      throw new Error(res.error || 'Phản hồi so sánh không hợp lệ');
    }
    ensureCompareViewports();
    const doneMap = {};

    for (const slot of ['a', 'b']) {
      viewports[slot].hud.textContent = `Slot ${slot.toUpperCase()} · Đang dựng ${res.scan} [${res.jobs[slot].model}]...`;
      pollJob(res.jobs[slot].job_id, () => {}, (st) => {
        doneMap[slot] = st;
        if (st.stage !== 'error' && st.stage !== 'not_found' && st.glb_url) {
          loadGlbIntoViewport(viewports[slot], st.glb_url, `${slot.toUpperCase()} · ${res.scan} [${res.jobs[slot].model}] (${st.metrics?.total_sec ?? '-'}s)`, true);
        } else {
          viewports[slot].hud.textContent = `${slot.toUpperCase()} · Lỗi: ${st.message || st.stage}`;
        }
        $('cmp-table-wrap').innerHTML = `
          <table>
            <thead><tr><th>Slot</th><th>Cảnh</th><th>Thuật toán</th><th>Acc@2mm (%)</th><th>F-score@2mm (%)</th><th>Overall (mm)</th><th>Time</th></tr></thead>
            <tbody>
              ${['a', 'b'].map((k) => {
                const s = doneMap[k];
                if (!s) return `<tr><td>${k.toUpperCase()}</td><td>${escapeHtml(res.scan)}</td><td>${escapeHtml(res.jobs[k].model)}</td><td colspan="4">Đang chạy...</td></tr>`;
                const hm = s.error_heatmap || s.metrics?.error_heatmap || {};
                return `<tr><td><strong>${k.toUpperCase()}</strong></td><td>${escapeHtml(res.scan)}</td><td>${escapeHtml(res.jobs[k].model)}</td><td>${escapeHtml(hm['acc_at_2.0mm_pct'] ?? '-')}%</td><td><strong>${escapeHtml(hm.f_score_2mm_pct ?? '-')}%</strong></td><td>${escapeHtml(hm.overall_chamfer_mm ?? '-')}</td><td>${escapeHtml(s.metrics?.total_sec ?? '-')}s</td></tr>`;
              }).join('')}
            </tbody>
          </table>`;
        if (doneMap.a && doneMap.b) {
          btn.disabled = false;
          btn.textContent = 'Chạy So sánh A ↔ B';
        }
      });
    }
  } catch (err) {
    btn.disabled = false;
    btn.textContent = 'Chạy So sánh A ↔ B';
    showToast(`So sánh lỗi: ${err.message}`);
  }
});

const chartInstances = {};
function mkChart(canvasId, cfg) {
  if (typeof Chart === 'undefined') return;
  if (chartInstances[canvasId]) chartInstances[canvasId].destroy();
  const ctx = $(canvasId)?.getContext('2d');
  if (!ctx) return;
  chartInstances[canvasId] = new Chart(ctx, cfg);
}

const CHART_OPTS = {
  responsive: true,
  maintainAspectRatio: false,
  plugins: { legend: { labels: { color: '#cbd5e1', font: { family: 'JetBrains Mono', size: 10.5 } } } },
  scales: {
    x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.12)' } },
    y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.12)' } },
  },
};

function drawConvergenceChart(logs) {
  const sel = $('chart-conv-select').value;
  if (sel === 'casmvsnet_ft' && logs.casmvsnet_ft_training?.length) {
    const r = logs.casmvsnet_ft_training;
    mkChart('cjs-convergence', {
      type: 'line',
      data: {
        labels: r.map((x) => `R${x.round}-E${x.epoch}`),
        datasets: [
          { label: 'Val MAE (mm)', data: r.map((x) => x.val_mae_mm), borderColor: '#38bdf8', tension: 0.25 },
          { label: 'Val <2mm (%)', data: r.map((x) => x.val_acc2mm_pct), borderColor: '#2ad776', tension: 0.25 },
        ],
      },
      options: CHART_OPTS,
    });
  } else if (sel === 'mvsnet' && logs.mvsnet_training?.length) {
    const r = logs.mvsnet_training;
    mkChart('cjs-convergence', {
      type: 'line',
      data: {
        labels: r.map((x) => `E${x.epoch}`),
        datasets: [
          { label: 'Train MAE (mm)', data: r.map((x) => x.train_mae_mm), borderColor: '#94a3b8', borderDash: [4, 4] },
          { label: 'Val MAE (mm)', data: r.map((x) => x.val_mae_mm), borderColor: '#ef4444', tension: 0.25 },
        ],
      },
      options: CHART_OPTS,
    });
  } else if (logs.depth_refiner_training?.length) {
    const r = logs.depth_refiner_training;
    mkChart('cjs-convergence', {
      type: 'line',
      data: {
        labels: r.map((x) => `E${x.epoch}`),
        datasets: [
          { label: 'Raw MAE (mm)', data: r.map((x) => x.val_raw_mae_mm), borderColor: '#f5a623', borderDash: [5, 4] },
          { label: 'Refined MAE (mm)', data: r.map((x) => x.val_ref_mae_mm), borderColor: '#2ad776', tension: 0.25 },
        ],
      },
      options: CHART_OPTS,
    });
  }
}

function drawLossCharts(logs) {
  const selEl = $('chart-loss-select');
  if (!selEl) return;
  const sel = selEl.value;
  const trCap = $('train-loss-caption');
  const vaCap = $('val-loss-caption');

  let rows = [];
  let labels = [];
  let trData = [];
  let vaData = null;
  let trNote = '';
  let vaNote = '';

  if (sel === 'casmvsnet_ft' && logs.casmvsnet_ft_training?.length) {
    rows = logs.casmvsnet_ft_training;
    labels = rows.map((x) => `R${x.round}-E${x.epoch}`);
    trData = rows.map((x) => (Number(x.epoch) === 0 && Number(x.lr) === 0 ? null : Number(x.train_loss)));
    vaData = rows.map((x) => Number(x.val_loss));
    trNote = 'Nguồn: train_log_casmvsnet_ft.csv · Bỏ trống R0-E0 (baseline trước khi train, lr=0). Loss đa tầng (s1+s2+s3+edge) bfloat16 + augment.';
    vaNote = 'Nguồn: train_log_casmvsnet_ft.csv · SmoothL1 đơn tầng FP32 (640×512). Thấp nhất: 0.6630 tại R2-E4 (nên scale khác train_loss).';
  } else if (sel === 'mvsnet' && logs.mvsnet_training?.length) {
    rows = logs.mvsnet_training;
    labels = rows.map((x) => `E${x.epoch}`);
    trData = rows.map((x) => Number(x.train_loss));
    vaData = rows.map((x) => Number(x.val_loss));
    trNote = 'Nguồn: train_log_mvsnet.csv · Thấp nhất: 1.2652 tại E11 (cùng thang đo với Val Loss).';
    vaNote = 'Nguồn: train_log_mvsnet.csv · Thấp nhất: 1.1099 tại E9 (1.3748 → 1.1099).';
  } else if (sel === 'refiner' && logs.depth_refiner_training?.length) {
    rows = logs.depth_refiner_training;
    labels = rows.map((x) => `E${x.epoch}`);
    trData = rows.map((x) => Number(x.train_loss));
    vaData = null;
    trNote = 'Nguồn: train_log_depth_refiner.csv · Giảm đều 1.4652 → 1.3561 qua 18 epoch.';
    vaNote = 'Lưu ý: train_log_depth_refiner.csv không lưu cột val_loss (xem val_raw_mae_mm & val_ref_mae_mm tại Biểu đồ 1).';
  } else if (sel === 'animal' && logs.animal_training?.length) {
    rows = logs.animal_training;
    labels = rows.map((x) => `E${x.epoch}`);
    trData = rows.map((x) => Number(x.train_loss));
    vaData = rows.map((x) => Number(x.val_loss));
    trNote = 'Nguồn: train_log_animal_completion.csv (dữ liệu tổng hợp) · Giảm 0.9900 → 0.0809 qua 24 epoch.';
    vaNote = 'Nguồn: train_log_animal_completion.csv (dữ liệu tổng hợp) · Thấp nhất: 0.0759 tại E23.';
  }

  mkChart('cjs-train-loss', {
    type: 'line',
    data: {
      labels,
      datasets: [{
        label: 'Train Loss',
        data: trData,
        borderColor: '#38bdf8',
        backgroundColor: 'rgba(56,189,248,0.12)',
        fill: true,
        tension: 0.25,
        pointRadius: 3,
      }],
    },
    options: CHART_OPTS,
  });

  if (vaData) {
    mkChart('cjs-val-loss', {
      type: 'line',
      data: {
        labels,
        datasets: [{
          label: 'Val Loss',
          data: vaData,
          borderColor: '#f5a623',
          backgroundColor: 'rgba(245,166,35,0.12)',
          fill: true,
          tension: 0.25,
          pointRadius: 3,
        }],
      },
      options: CHART_OPTS,
    });
  } else {
    if (chartInstances['cjs-val-loss']) {
      chartInstances['cjs-val-loss'].destroy();
      delete chartInstances['cjs-val-loss'];
    }
    const cvs = $('cjs-val-loss');
    if (cvs) {
      const ctx = cvs.getContext('2d');
      ctx?.clearRect(0, 0, cvs.width, cvs.height);
    }
  }

  if (trCap) trCap.textContent = trNote;
  if (vaCap) vaCap.textContent = vaNote;
}

$('chart-conv-select').addEventListener('change', () => { if (state.lastLogsPayload) drawConvergenceChart(state.lastLogsPayload); });
$('chart-loss-select')?.addEventListener('change', () => { if (state.lastLogsPayload) drawLossCharts(state.lastLogsPayload); });

async function refreshAnalytics() {
  const logs = await fetch('/api/training/logs').then((r) => r.json());
  state.lastLogsPayload = logs;
  drawConvergenceChart(logs);
  drawLossCharts(logs);

  const suite = logs.cv_benchmark_suite;
  const palette = ['#2ad776', '#38bdf8', '#6366f1', '#14b8a6', '#f5a623', '#f43f5e'];
  if (!suite?.summary_by_algo) return;
  const algos = suite.algorithms || Object.keys(suite.summary_by_algo);
  const sum = suite.summary_by_algo;

  $('mon-algo-table').innerHTML = algos.map((a) => {
    const s = sum[a];
    return `<tr>
      <td><strong>${escapeHtml(s.label || a)}</strong></td>
      <td>${escapeHtml(s.acc_1mm_pct)}%</td><td>${escapeHtml(s.acc_2mm_pct)}%</td><td>${escapeHtml(s.comp_2mm_pct)}%</td>
      <td><strong style="color:var(--green)">${escapeHtml(s.f_score_2mm_pct)}%</strong></td>
      <td>${escapeHtml(s['3v_overall_mm'] ?? '-')} mm</td>
      <td>${escapeHtml(s.vram_peak_gb)} GB</td><td>${escapeHtml(s.mean_runtime_sec)}s</td>
    </tr>`;
  }).join('');

  mkChart('cjs-algo-bar', {
    type: 'bar',
    data: {
      labels: ['Acc @1mm (%)', 'Acc @2mm (%)', 'Comp @2mm (%)', 'F-score @2mm (%)'],
      datasets: algos.map((a, i) => ({
        label: sum[a].label || a,
        data: [sum[a].acc_1mm_pct, sum[a].acc_2mm_pct, sum[a].comp_2mm_pct, sum[a].f_score_2mm_pct],
        backgroundColor: palette[i % palette.length],
        maxBarThickness: 20,
      })),
    },
    options: {
      ...CHART_OPTS,
      scales: {
        x: { ...CHART_OPTS.scales.x, offset: true },
        y: { ...CHART_OPTS.scales.y, min: 0, max: 108 },
      },
    },
  });

  mkChart('cjs-algo-radar', {
    type: 'radar',
    data: {
      labels: ['Acc @2mm %', 'Comp @2mm %', 'F-score %', 'VRAM Eff %', 'Speed Eff %'],
      datasets: algos.map((a, i) => {
        const s = sum[a];
        return {
          label: s.label || a,
          data: [
            s.acc_2mm_pct, s.comp_2mm_pct, s.f_score_2mm_pct,
            Math.max(10, Math.min(100, +(100 * (1 - s.vram_peak_gb / 2.6)).toFixed(1))),
            Math.max(15, Math.min(100, +(100 * (1 - s.mean_runtime_sec / 45.0)).toFixed(1))),
          ],
          borderColor: palette[i % palette.length],
          backgroundColor: `${palette[i % palette.length]}22`,
        };
      }),
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#cbd5e1', font: { size: 10.5 } } } },
      scales: { r: { min: 0, max: 100, ticks: { color: '#94a3b8', backdropColor: 'transparent' }, grid: { color: 'rgba(148,163,184,0.2)' }, pointLabels: { color: '#e2e8f0', font: { size: 11 } } } },
    },
  });

  if (suite.isolation_proof) {
    const ip = suite.isolation_proof;
    const isReal = ip.real_table_removed_pct !== undefined;
    const labels = isReal
      ? ['Bảo toàn vật thể', 'Bỏ mặt bàn thật', 'Bỏ nhiễu MVS', 'Purity trước', 'Purity sau']
      : ['Bảo toàn vật thể', 'Bỏ bàn (synthetic)', 'Bỏ vật lạ (synth)', 'Độ tinh khiết'];
    const dataVals = isReal
      ? [ip.target_preserved_pct, ip.real_table_removed_pct, ip.mvs_noise_removed_pct, ip.raw_purity_pct, ip.clean_purity_pct]
      : [ip.target_preserved_pct, ip.wooden_table_removed_pct, ip.neighbor_clutter_removed_pct, ip.target_purity_pct];
    const barCols = isReal
      ? ['#2ad776', '#38bdf8', '#f5a623', '#64748b', '#a78bfa']
      : ['#2ad776', '#38bdf8', '#f5a623', '#a78bfa'];
    mkChart('cjs-isolation', {
      type: 'bar',
      data: {
        labels,
        datasets: [{ label: 'Trung bình thật (%)', data: dataVals, backgroundColor: barCols, maxBarThickness: 56 }],
      },
      options: {
        ...CHART_OPTS,
        scales: {
          x: { ...CHART_OPTS.scales.x, offset: true },
          y: { ...CHART_OPTS.scales.y, min: 0, max: 112 },
        },
      },
    });
    const cap = $('iso-real-caption');
    if (cap && isReal && ip.per_scene) {
      const details = Object.entries(ip.per_scene)
        .map(([sc, v]) => `${sc}: bàn -${v.real_table_removed_pct}%, purity ${v.raw_purity_pct}%→${v.clean_purity_pct}%`)
        .join(' · ');
      cap.textContent = `Nguồn: DTU 49v thô vs bàn vật lý & Laser GT (${ip.table_detected_count}/${Object.keys(ip.per_scene).length} cảnh bắt được bàn) — ${details}`;
    }
  }
}

// ===================== BOOTSTRAP =====================
ensureMainViewport();
refreshGpuPill();
initScans().then(() => {
  // Show clean matching scan9 3D model on initial boot so the 3D stage is alive immediately
  loadGlbIntoViewport(viewports.main, '/fallback/casmvsnet_3v.glb', 'scan9 · Mẫu 3D khởi động (Chọn cảnh & bấm Dựng 3D Ngay)', true);
});
