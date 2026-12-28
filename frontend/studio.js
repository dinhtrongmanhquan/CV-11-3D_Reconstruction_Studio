import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const $ = (id) => document.getElementById(id);

function showToast(msg, duration = 3800) {
  const el = $('toast-banner');
  el.textContent = msg;
  el.style.display = 'block';
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => { el.style.display = 'none'; }, duration);
}

const state = {
  activeTab: 'dashboard',
  selectedCustomImages: [],
  scanTotalImages: 49,
  currentImageJob: null,
  videoSessionId: null,
  videoSession: null,
  videoClickXY: null,
  videoSelectedDetId: null,
  videoFrameChecks: new Set(),
  currentVideoJob: null,
  selectedAnimalId: null,
  currentAnimalJob: null,
  lastLogsPayload: null,
  splitMode: false,
  viewerMode: 'mesh',
  wireframe: false,
  autoRotate: false,
  showFrustums: false,
  rulerActive: false,
  rulerPts: [],
  assetA: { title: 'DTU Fallback (CasMVSNet 3v)', glb: '/fallback/casmvsnet_3v.glb' },
  assetB: null,
};

// ===================== NAVIGATION =====================
function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll('#main-tabs button').forEach((b) => b.classList.toggle('active', b.dataset.tab === tabName));
  document.querySelectorAll('section.tab-panel').forEach((s) => s.classList.toggle('active', s.id === `tab-${tabName}`));
  if (tabName === 'dashboard') refreshDashboard();
  if (tabName === 'monitor') refreshMonitor();
  if (tabName === 'animal') loadAnimalSamples();
  if (tabName === 'viewer') {
    ensureViewers();
    resizeViewers();
  }
}
document.querySelectorAll('#main-tabs button').forEach((b) => b.addEventListener('click', () => switchTab(b.dataset.tab)));

function renderProvenanceBar(prov) {
  if (!prov) return '';
  const o = prov.observed_pct ?? 0, i = prov.inferred_pct ?? 0, u = prov.uncertain_pct ?? 0;
  return `
    <div style="margin-top:6px;">
      <div class="legend-row">
        <span><i class="legend-dot" style="background:#2ad776;"></i>Observed (Thực): <strong>${o}%</strong></span>
        <span><i class="legend-dot" style="background:#f5a623;"></i>Inferred (AI): <strong>${i}%</strong></span>
        <span><i class="legend-dot" style="background:#ef4444;"></i>Uncertain: <strong>${u}%</strong></span>
      </div>
      <div class="prov-bar">
        <div class="prov-obs" style="width:${o}%"></div>
        <div class="prov-inf" style="width:${i}%"></div>
        <div class="prov-unc" style="width:${u}%"></div>
      </div>
    </div>`;
}

// ===================== TAB 1: DASHBOARD =====================
async function refreshDashboard() {
  try {
    const [sysRes, dsRes, metRes] = await Promise.all([
      fetch('/api/system/status').then((r) => r.json()),
      fetch('/api/datasets').then((r) => r.json()),
      fetch('/api/metrics').then((r) => r.json()),
    ]);
    const gpu = sysRes.scheduler?.gpu || {};
    const host = sysRes.scheduler?.host || {};
    const st = sysRes.storage || {};

    if (gpu.available) {
      $('dash-vram').textContent = `${gpu.vram_used_mb} / ${gpu.vram_total_mb} MB`;
      $('dash-vram-bar').style.width = `${Math.min(100, gpu.vram_used_pct || 0)}%`;
      $('dash-gpu-sub').textContent = `${gpu.name} · ${gpu.gpu_util_pct}% util · ${gpu.temp_c}°C`;
      $('gpu-pill-text').textContent = `${gpu.vram_used_mb}/${gpu.vram_total_mb} MB · ${gpu.temp_c}°C`;
    }
    $('gpu-dot').classList.toggle('busy', Boolean(sysRes.scheduler?.gpu_busy));
    $('dash-ram').textContent = `${host.ram_used_gb ?? '--'} / ${host.ram_total_gb ?? '--'} GB`;
    $('dash-cpu-sub').textContent = `${host.cpu_cores ?? '--'} threads · Free ${host.ram_avail_gb ?? '--'} GB`;

    if (st.drive_d) {
      $('dash-disk-d').textContent = `${st.drive_d.free_gb} GB (D:)`;
      $('dash-disk-sub').textContent = `C: ${st.drive_c?.free_gb ?? '--'} GB free · Jobs ${st.jobs_count} (${st.jobs_size_mb} MB)`;
    }

    const iso = metRes?.isolation_proof;
    if (iso) {
      $('dash-iso-purity').textContent = `${iso.target_purity_pct}% Purity`;
      $('dash-sched-sub').textContent = `Table -${iso.wooden_table_removed_pct}% · Clutter -${iso.neighbor_clutter_removed_pct}%`;
    } else {
      $('dash-iso-purity').textContent = sysRes.scheduler?.gpu_busy ? 'GPU Busy' : 'Ready';
    }

    $('dash-components').innerHTML = Object.entries(sysRes.components || {})
      .map(([k, ok]) => `<span class="badge ${ok ? 'ok' : 'warn'}">${ok ? '✓' : '○'} ${k}</span>`)
      .join('');

    $('dash-recent-jobs').innerHTML = (sysRes.recent_jobs || [])
      .map((j) => `
        <tr>
          <td><code>${j.job_id}</code></td>
          <td><span class="badge">${j.job_type}</span></td>
          <td>${j.title || '-'}</td>
          <td><span class="badge ${j.stage === 'done' ? 'ok' : j.fallback ? 'warn' : ''}">${j.stage}</span></td>
          <td>
            <button class="btn ghost" style="padding:3px 7px;font-size:11px;" onclick="window.__openJobSlot('${j.job_id}','a')">Xem A</button>
            <button class="btn ghost" style="padding:3px 7px;font-size:11px;" onclick="window.__openJobSlot('${j.job_id}','b')">So sánh B</button>
          </td>
        </tr>`)
      .join('') || '<tr><td colspan="5">Chưa có job nào.</td></tr>';

    $('dash-datasets').innerHTML = Object.entries(dsRes.datasets || {})
      .map(([, d]) => `
        <div style="border-bottom:1px solid var(--border); padding:8px 0;">
          <div><strong>${d.name}</strong> <span class="badge ${d.status === 'local_ready' ? 'ok' : 'warn'}">${d.status}</span></div>
          <div class="mono" style="font-size:11px;margin-top:2px;">${d.ground_truth_status || d.note || ''}</div>
        </div>`)
      .join('');
  } catch (e) { console.error(e); }
}

$('btn-refresh-dash').addEventListener('click', refreshDashboard);
$('btn-cleanup-jobs').addEventListener('click', async () => {
  const res = await fetch('/api/system/cleanup?keep_latest=20', { method: 'POST' }).then((r) => r.json());
  showToast(`Đã dọn ${res.removed} job cũ, giải phóng ${res.freed_mb} MB.`);
  refreshDashboard();
});

// ===================== TAB 2: IMAGE 3D & ISOLATION =====================
async function initDTUScans() {
  const res = await fetch('/api/scans').then((r) => r.json());
  const sel = $('img-scan-select');
  sel.innerHTML = (res.scan_info || []).map((s) => `<option value="${s.name}">${s.name} (${s.total_images} ảnh)</option>`).join('');
  if ((res.scans || []).includes('scan9')) sel.value = 'scan9';
  await refreshScanThumbs();
}

async function refreshScanThumbs() {
  const scan = $('img-scan-select').value;
  if (!scan) return;
  const views = parseInt($('img-views-slider').value, 10) || 3;
  const mode = $('img-sampling-select').value;
  const res = await fetch(`/api/scans/${scan}/images?views=${views}&mode=${mode === 'custom' ? 'optimal' : mode}`).then((r) => r.json());

  state.scanTotalImages = res.total_images || 49;
  $('img-views-slider').max = String(state.scanTotalImages);
  $('img-views-max').textContent = String(state.scanTotalImages);
  $('img-views-val').textContent = String(views);

  if (mode !== 'custom' || state.selectedCustomImages.length === 0) state.selectedCustomImages = [...(res.selected_names || [])];
  const selSet = new Set(state.selectedCustomImages);
  $('img-scan-thumbs').innerHTML = (res.all_names || [])
    .map((n) => `<div class="thumb-item ${selSet.has(n) ? 'selected' : ''}" data-name="${n}"><img loading="lazy" src="/dtu_data/${scan}/images/${n}" alt="${n}" /><span>#${parseInt(n, 10)}</span></div>`)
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
    });
  });
}

$('img-scan-select').addEventListener('change', () => { state.selectedCustomImages = []; refreshScanThumbs(); });
$('img-sampling-select').addEventListener('change', refreshScanThumbs);
$('img-views-slider').addEventListener('input', () => { $('img-views-val').textContent = $('img-views-slider').value; });
$('img-views-slider').addEventListener('change', refreshScanThumbs);

function pollJob(jobId, onUpdate, onDone) {
  const timer = setInterval(async () => {
    try {
      const st = await fetch(`/api/jobs/${jobId}`).then((r) => r.json());
      onUpdate(st);
      if (['done', 'done_fallback', 'error'].includes(st.stage)) {
        clearInterval(timer);
        onDone(st);
      }
    } catch (e) { console.error(e); }
  }, 1500);
}

function renderImageResultDetails(st) {
  if (st.vis_base) {
    const t = `?t=${Date.now()}`;
    $('vis-step1').src = `${st.vis_base}/step1_ref.jpg${t}`;
    $('vis-step2').src = `${st.vis_base}/step2_depth.jpg${t}`;
    $('vis-step3').src = `${st.vis_base}/step3_prob.jpg${t}`;
    $('vis-step4').src = `${st.vis_base}/step4_completion.jpg${t}`;
  }
  if (st.isolation_preview_url) {
    $('img-isolation-preview').src = `${st.isolation_preview_url}?t=${Date.now()}`;
    $('img-isolation-preview-wrap').style.display = 'block';
  } else {
    $('img-isolation-preview-wrap').style.display = 'none';
  }

  const pills = [];
  const hm = st.error_heatmap || st.metrics?.error_heatmap;
  const iso = st.isolation_stats || st.metrics?.isolation_stats;
  const diag = st.mesh_diagnostics || st.metrics?.mesh_diagnostics;
  if (hm) {
    pills.push(`<span class="badge ok">Acc@2mm: ${hm.acc_at_2_0mm_pct ?? hm['acc_at_2.0mm_pct'] ?? '-'}%</span>`);
    pills.push(`<span class="badge ok">F-score@2mm: ${hm.f_score_2mm_pct}%</span>`);
    pills.push(`<span class="badge">Overall: ${hm.overall_chamfer_mm} mm</span>`);
  }
  if (iso) {
    pills.push(`<span class="badge ok">Table/Clutter Removed: ${iso.total_non_target_removed_pct}%</span>`);
  }
  if (diag) {
    pills.push(`<span class="badge">${diag.faces} faces · ${diag.hole_loops} holes</span>`);
  }
  $('img-metrics-strip').innerHTML = pills.length ? `<div class="btn-row">${pills.join('')}</div>` : '';
  $('img-prov-summary').innerHTML = renderProvenanceBar(st.provenance || st.metrics?.provenance);
}

$('btn-run-dtu').addEventListener('click', async () => {
  const fd = new FormData();
  fd.append('scan', $('img-scan-select').value);
  fd.append('model', $('img-model-select').value);
  fd.append('views', $('img-views-slider').value);
  fd.append('sampling', $('img-sampling-select').value);
  fd.append('completion', $('img-completion-select').value);
  fd.append('isolate_target', $('img-isolate-chk').checked ? 'true' : 'false');
  if ($('img-sampling-select').value === 'custom') fd.append('image_names', state.selectedCustomImages.join(','));

  $('img-status-box').className = 'status-banner';
  $('img-status-box').textContent = 'Đang chạy tái tạo 3D sạch trên RTX 3050...';
  $('btn-img-open-viewer').disabled = true;
  $('btn-img-open-heatmap').disabled = true;

  const res = await fetch('/api/reconstruct_scan', { method: 'POST', body: fd }).then((r) => r.json());
  if (res.error) { $('img-status-box').className = 'status-banner err'; $('img-status-box').textContent = res.error; return; }
  pollJob(res.job_id,
    (st) => { $('img-status-box').textContent = `[${st.stage}] ${st.message || ''}`; renderImageResultDetails(st); },
    (st) => {
      state.currentImageJob = st;
      $('img-status-box').className = `status-banner ${st.fallback ? 'warn' : 'ok'}`;
      $('img-status-box').textContent = st.message || st.stage;
      renderImageResultDetails(st);
      $('btn-img-open-viewer').disabled = false;
      $('btn-img-open-heatmap').disabled = !(st.error_heatmap_glb_url || st.exports?.error_heatmap_glb);
    });
});

$('btn-compare-dtu').addEventListener('click', async () => {
  const fd = new FormData();
  fd.append('scan', $('img-scan-select').value);
  fd.append('model_a', $('img-model-select').value);
  fd.append('model_b', $('img-compare-b').value);
  fd.append('views', $('img-views-slider').value);
  fd.append('sampling', $('img-sampling-select').value === 'custom' ? 'optimal' : $('img-sampling-select').value);
  fd.append('completion', $('img-completion-select').value);

  $('img-status-box').className = 'status-banner';
  $('img-status-box').textContent = `Đang so sánh A (${$('img-model-select').value}) ↔ B (${$('img-compare-b').value}) tuần tự trên GPU...`;
  const res = await fetch('/api/reconstruct_compare', { method: 'POST', body: fd }).then((r) => r.json());
  const doneMap = {};
  for (const k of ['a', 'b']) {
    pollJob(res.jobs[k].job_id, () => {}, (st) => {
      doneMap[k] = st;
      $('img-compare-results').innerHTML = `
        <h3>So sánh trực tiếp trên ${res.scan} (${res.views} ảnh)</h3>
        <table>
          <thead><tr><th>Slot</th><th>Thuật toán</th><th>F-score@2mm (%)</th><th>Overall (mm)</th><th>VRAM</th><th>Time</th></tr></thead>
          <tbody>
            ${['a', 'b'].map((slot) => {
              const s = doneMap[slot];
              if (!s) return `<tr><td>${slot.toUpperCase()}</td><td>${res.jobs[slot].model}</td><td colspan="4">Đang chạy...</td></tr>`;
              const hm = s.error_heatmap || s.metrics?.error_heatmap || {};
              const m = s.metrics || {};
              return `<tr><td><strong>${slot.toUpperCase()}</strong></td><td>${res.jobs[slot].model}</td><td><strong>${hm.f_score_2mm_pct ?? '-'}%</strong></td><td>${hm.overall_chamfer_mm ?? m.self_consistency_mm ?? '-'}</td><td>${m.vram_peak_gb ?? '-'} GB</td><td>${m.total_sec ?? '-'}s</td></tr>`;
            }).join('')}
          </tbody>
        </table>
        ${doneMap.a && doneMap.b ? `<div class="btn-row"><button class="btn green" id="btn-open-ab-split">Mở So sánh Xoay Đồng bộ A ↔ B trong 3D Inspector</button></div>` : ''}`;
      if (doneMap.a && doneMap.b) {
        $('img-status-box').className = 'status-banner ok';
        $('img-status-box').textContent = 'Hoàn tất so sánh A ↔ B! Bấm nút bên dưới để xoay đồng bộ 2 mô hình 3D.';
        $('btn-open-ab-split')?.addEventListener('click', () => {
          openSplitJobs(doneMap.a, doneMap.b);
        });
      }
    });
  }
});

$('btn-inspect-imgs').addEventListener('click', async () => {
  const files = $('img-upload-input').files;
  if (!files || !files.length) return showToast('Vui lòng chọn ít nhất 2 ảnh trước.');
  const fd = new FormData();
  for (const f of files) fd.append('files', f);
  const q = await fetch('/api/image/inspect', { method: 'POST', body: fd }).then((r) => r.json());
  $('img-quality-box').innerHTML = `
    <div class="status-banner ${q.readiness === 'good' ? 'ok' : q.readiness === 'warn' ? 'warn' : 'err'}">
      <strong>Quality:</strong> ${q.valid_images}/${q.total_images} hợp lệ · Mờ: ${q.blurry_count} · Trùng: ${(q.duplicate_pairs || []).length} · Diversity: <strong>${q.view_diversity_score}/100</strong>
      ${(q.warnings || []).map((w) => `<div>⚠ ${w}</div>`).join('')}
    </div>`;
});

$('btn-upload-reconstruct').addEventListener('click', async () => {
  const files = $('img-upload-input').files;
  if (!files || files.length < 2) return showToast('Cần chọn tối thiểu 2 ảnh để dựng 3D.');
  const fd = new FormData();
  fd.append('model', $('img-model-select').value);
  fd.append('views', String(Math.min(files.length, 49)));
  fd.append('completion', $('img-completion-select').value);
  fd.append('target_prompt', $('img-target-prompt').value || '');
  fd.append('isolate_target', $('img-isolate-chk').checked ? 'true' : 'false');
  for (const f of files) fd.append('files', f);

  $('img-status-box').className = 'status-banner';
  $('img-status-box').textContent = `Đang tách riêng vật thể "${$('img-target-prompt').value || 'auto'}" & chạy COLMAP + MVS...`;
  const res = await fetch('/api/reconstruct', { method: 'POST', body: fd }).then((r) => r.json());
  pollJob(res.job_id,
    (st) => { $('img-status-box').textContent = `[${st.stage}] ${st.message || ''}`; renderImageResultDetails(st); },
    (st) => {
      state.currentImageJob = st;
      $('img-status-box').className = `status-banner ${st.fallback ? 'warn' : 'ok'}`;
      $('img-status-box').textContent = st.message || st.stage;
      renderImageResultDetails(st);
      $('btn-img-open-viewer').disabled = false;
    });
});

$('btn-load-fallback').addEventListener('click', () => {
  loadSlotAsset('a', { title: 'DTU Fallback (CasMVSNet 3v)', glb: '/fallback/casmvsnet_3v.glb' });
  setSplitMode(false);
  switchTab('viewer');
});
$('btn-img-open-viewer').addEventListener('click', () => { if (state.currentImageJob) openJobInSlot(state.currentImageJob, 'a', 'mesh'); });
$('btn-img-open-heatmap').addEventListener('click', () => { if (state.currentImageJob) openJobInSlot(state.currentImageJob, 'a', 'error_heatmap'); });

// ===================== TAB 3: VIDEO 3D =====================
function renderVideoSession(sess) {
  state.videoSession = sess;
  state.videoSessionId = sess.session_id;
  const nFrames = sess.ingest?.num_frames || 0;
  if (sess.video_url) { $('vid-player').src = sess.video_url; $('vid-player').style.display = 'block'; }
  $('btn-vid-trim').disabled = false;
  $('btn-vid-detect').disabled = nFrames === 0;
  $('vid-frame-slider').disabled = nFrames === 0;
  $('vid-frame-slider').max = String(Math.max(0, nFrames - 1));

  const fidx = parseInt($('vid-frame-slider').value, 10) || 0;
  const showUrl = sess.detect_overlay_url || (sess.frame_urls ? sess.frame_urls[fidx] : null);
  if (showUrl) {
    $('vid-detect-img').src = `${showUrl}?t=${Date.now()}`;
    $('vid-detect-img').style.display = 'block';
    $('vid-canvas-placeholder').style.display = 'none';
  }

  const dets = sess.latest_detect?.detections || [];
  $('vid-det-badges').innerHTML = dets.map((d) =>
    `<button class="btn ghost ${state.videoSelectedDetId === d.det_id ? 'active-toggle' : ''}" data-detid="${d.det_id}" style="padding:4px 8px;font-size:11px;">#${d.det_id} ${d.class_name} (${Math.round(d.confidence * 100)}%)</button>`
  ).join('');
  $('vid-det-badges').querySelectorAll('button').forEach((b) => b.addEventListener('click', () => {
    state.videoSelectedDetId = parseInt(b.dataset.detid, 10);
    state.videoClickXY = null;
    $('vid-click-marker').style.display = 'none';
    $('btn-vid-track').disabled = false;
    renderVideoSession(state.videoSession);
  }));
  if (dets.length > 0 || state.videoClickXY) $('btn-vid-track').disabled = false;

  if (sess.tracking_preview_url || sess.segmentation_preview_url) {
    $('vid-previews-grid').style.display = 'grid';
    if (sess.tracking_preview_url) $('vid-track-preview').src = `${sess.tracking_preview_url}?t=${Date.now()}`;
    if (sess.segmentation_preview_url) $('vid-seg-preview').src = `${sess.segmentation_preview_url}?t=${Date.now()}`;
  }
  if (sess.camera_motion) {
    const cm = sess.camera_motion, tr = sess.tracking || {};
    $('vid-motion-box').innerHTML = `
      <div class="status-banner ${(cm.warnings || []).length ? 'warn' : 'ok'}">
        <strong>Motion:</strong> <code>${cm.motion_type}</code> · Góc quét: <strong>${cm.estimated_sweep_deg}°</strong> · Tracking ổn định: <strong>${tr.tracking_stability_pct ?? '-'}%</strong>
        ${(cm.warnings || []).map((w) => `<div>⚠ ${w}</div>`).join('')}
      </div>`;
  }
  if (sess.selected_frames) {
    const sf = sess.selected_frames;
    state.videoFrameChecks = new Set(sf.selected_frame_indices || []);
    $('vid-frames-summary').textContent = `Đã chọn ${sf.selected_count}/${sf.frames.length} frame (loại ${sf.blurry_rejected_count} mờ, ${sf.duplicate_rejected_count} trùng). Click từng frame để thêm/bỏ:`;
    $('btn-vid-reselect').disabled = false;
    $('btn-vid-save-frames').disabled = false;
    $('btn-vid-reconstruct').disabled = sf.selected_count < 2;
    $('vid-frame-grid').innerHTML = (sf.frames || []).map((f) => {
      const sel = state.videoFrameChecks.has(f.frame_idx);
      return `<div class="frame-card ${sel ? 'selected' : ''} ${!f.object_mask_path ? 'rejected' : ''}" data-fidx="${f.frame_idx}">
        <img loading="lazy" src="/jobs/${sess.session_id}/working_frames/${f.filename}" alt="F${f.frame_idx}" />
        <div class="meta"><strong>F#${f.frame_idx}</strong> ${sel ? '✓' : ''}<br/>Sharp:${f.sharpness}</div>
      </div>`;
    }).join('');
    $('vid-frame-grid').querySelectorAll('.frame-card').forEach((card) => card.addEventListener('click', () => {
      if (card.classList.contains('rejected')) return;
      const fi = parseInt(card.dataset.fidx, 10);
      if (state.videoFrameChecks.has(fi)) { if (state.videoFrameChecks.size > 2) state.videoFrameChecks.delete(fi); }
      else state.videoFrameChecks.add(fi);
      card.classList.toggle('selected', state.videoFrameChecks.has(fi));
    }));
  }
}

$('btn-vid-upload').addEventListener('click', async () => {
  const f = $('vid-upload-input').files?.[0];
  if (!f) return showToast('Chọn tệp video (.mp4/.mov/.avi) trước.');
  const fd = new FormData();
  fd.append('file', f); fd.append('start_sec', $('vid-start').value || '0');
  fd.append('end_sec', $('vid-end').value || '0'); fd.append('sample_fps', $('vid-fps').value || '3');
  $('vid-status-box').textContent = 'Đang trích xuất working frames...';
  const res = await fetch('/api/video/upload', { method: 'POST', body: fd }).then((r) => r.json());
  if (res.error) { $('vid-status-box').className = 'status-banner err'; $('vid-status-box').textContent = res.error; return; }
  $('vid-status-box').className = 'status-banner ok';
  $('vid-status-box').textContent = `Đã trích ${res.ingest.num_frames} frames. Nhấn "Phát hiện đa vật thể" hoặc click trực tiếp lên ảnh!`;
  renderVideoSession(res);
});
$('btn-vid-trim').addEventListener('click', async () => {
  if (!state.videoSessionId) return;
  const fd = new FormData();
  fd.append('start_sec', $('vid-start').value || '0'); fd.append('end_sec', $('vid-end').value || '0'); fd.append('sample_fps', $('vid-fps').value || '3');
  const res = await fetch(`/api/video/${state.videoSessionId}/trim`, { method: 'POST', body: fd }).then((r) => r.json());
  if (!res.error) renderVideoSession(res);
});
$('vid-frame-slider').addEventListener('input', () => {
  const idx = parseInt($('vid-frame-slider').value, 10) || 0;
  $('vid-frame-label').textContent = String(idx);
  if (state.videoSession?.frame_urls?.[idx]) $('vid-detect-img').src = state.videoSession.frame_urls[idx];
});
$('vid-target-k').addEventListener('input', () => { $('vid-target-k-val').textContent = $('vid-target-k').value; });
$('btn-vid-detect').addEventListener('click', async () => {
  if (!state.videoSessionId) return;
  const fd = new FormData(); fd.append('frame_idx', $('vid-frame-slider').value || '0');
  $('vid-status-box').textContent = 'Đang chạy YOLOv8n-seg phát hiện đa vật thể...';
  const res = await fetch(`/api/video/${state.videoSessionId}/detect`, { method: 'POST', body: fd }).then((r) => r.json());
  if (res.error) { $('vid-status-box').className = 'status-banner err'; $('vid-status-box').textContent = res.error; return; }
  $('vid-status-box').className = 'status-banner ok';
  $('vid-status-box').textContent = `Phát hiện ${res.latest_detect.num_detections} đối tượng. Click trực tiếp lên vật thể cần dựng 3D.`;
  renderVideoSession(res);
});
$('vid-detect-img').addEventListener('click', (ev) => {
  const rect = ev.target.getBoundingClientRect();
  state.videoClickXY = [Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width)), Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height))];
  state.videoSelectedDetId = null;
  const wr = $('vid-canvas-wrap').getBoundingClientRect();
  $('vid-click-marker').style.left = `${ev.clientX - wr.left}px`;
  $('vid-click-marker').style.top = `${ev.clientY - wr.top}px`;
  $('vid-click-marker').style.display = 'block';
  $('btn-vid-track').disabled = false;
  $('vid-status-box').className = 'status-banner ok';
  $('vid-status-box').textContent = `Đã chọn tọa độ (${(state.videoClickXY[0]*100).toFixed(1)}%, ${(state.videoClickXY[1]*100).toFixed(1)}%). Nhấn "Track, Tách Nền & Chọn Frame".`;
});
$('btn-vid-track').addEventListener('click', async () => {
  if (!state.videoSessionId) return;
  const fd = new FormData();
  fd.append('frame_idx', $('vid-frame-slider').value || '0');
  fd.append('target_frames', $('vid-target-k').value || '12');
  if (state.videoSelectedDetId !== null) fd.append('det_id', String(state.videoSelectedDetId));
  if (state.videoClickXY) { fd.append('click_x', String(state.videoClickXY[0])); fd.append('click_y', String(state.videoClickXY[1])); }
  if ($('vid-text-query').value.trim()) fd.append('text_query', $('vid-text-query').value.trim());
  $('vid-status-box').textContent = 'Đang chạy Tracking + Segmentation + Motion Analysis + Smart Frames...';
  const res = await fetch(`/api/video/${state.videoSessionId}/track`, { method: 'POST', body: fd }).then((r) => r.json());
  if (res.error) { $('vid-status-box').className = 'status-banner err'; $('vid-status-box').textContent = res.error; return; }
  $('vid-status-box').className = 'status-banner ok';
  $('vid-status-box').textContent = `Đã tách riêng "${res.selection.class_name}" → chọn ${res.selected_frames.selected_count} frames tối ưu.`;
  renderVideoSession(res);
});
$('btn-vid-reselect').addEventListener('click', async () => {
  const fd = new FormData(); fd.append('mode', 'reselect'); fd.append('target_frames', $('vid-target-k').value || '12');
  const res = await fetch(`/api/video/${state.videoSessionId}/frames`, { method: 'POST', body: fd }).then((r) => r.json());
  if (!res.error) renderVideoSession(res);
});
$('btn-vid-save-frames').addEventListener('click', async () => {
  const fd = new FormData(); fd.append('mode', 'manual'); fd.append('selected_indices', Array.from(state.videoFrameChecks).join(','));
  const res = await fetch(`/api/video/${state.videoSessionId}/frames`, { method: 'POST', body: fd }).then((r) => r.json());
  if (res.error) showToast(res.error); else { showToast(`Đã lưu ${res.selected_frames.selected_count} frames thủ công.`); renderVideoSession(res); }
});
$('btn-vid-reconstruct').addEventListener('click', async () => {
  const fd = new FormData(); fd.append('model', $('vid-model').value); fd.append('completion', $('vid-completion').value);
  $('vid-status-box').textContent = 'Đang dựng 3D sạch riêng vật thể đã chọn...';
  const res = await fetch(`/api/video/${state.videoSessionId}/reconstruct`, { method: 'POST', body: fd }).then((r) => r.json());
  if (res.error) { $('vid-status-box').className = 'status-banner err'; $('vid-status-box').textContent = res.error; return; }
  pollJob(res.job_id,
    (st) => { $('vid-status-box').textContent = `[${st.stage}] ${st.message || ''}`; },
    (st) => { state.currentVideoJob = st; $('vid-status-box').className = `status-banner ${st.fallback ? 'warn' : 'ok'}`; $('vid-status-box').textContent = st.message; $('btn-vid-open-viewer').disabled = false; });
});
$('btn-vid-open-viewer').addEventListener('click', () => { if (state.currentVideoJob) openJobInSlot(state.currentVideoJob, 'a', 'mesh'); });

// ===================== TAB 4: ANIMAL AI =====================
async function loadAnimalSamples() {
  const res = await fetch('/api/animal/samples').then((r) => r.json());
  if (!res.ready) return;
  $('animal-dataset-info').innerHTML = `<strong>${res.dataset_name}</strong> · Train ${res.split_counts.train} / Val ${res.split_counts.val} / Held-Out Test ${res.split_counts.test} · <span class="badge ok">AnimalResUNet3D Ready</span>`;
  const grid = $('animal-sample-grid');
  grid.innerHTML = (res.test_samples || []).map((s) => `
    <div class="animal-card ${state.selectedAnimalId === s.individual_id ? 'active' : ''}" data-iid="${s.individual_id}">
      <img src="${s.partial_preview_url}" alt="${s.individual_id}" />
      <div class="info"><strong>${s.individual_id}</strong> <span class="badge ok">${s.species}</span><div class="subtext">Thiếu ${s.partials?.[0]?.missing_surface_pct ?? '?'}%</div></div>
    </div>`).join('');
  if (!state.selectedAnimalId && res.test_samples?.length) {
    state.selectedAnimalId = res.test_samples[0].individual_id;
    grid.querySelector('.animal-card')?.classList.add('active');
  }
  grid.querySelectorAll('.animal-card').forEach((c) => c.addEventListener('click', () => {
    state.selectedAnimalId = c.dataset.iid;
    grid.querySelectorAll('.animal-card').forEach((x) => x.classList.toggle('active', x.dataset.iid === state.selectedAnimalId));
  }));
  const ch = [];
  if (res.visual_grid_url) ch.push(`<div class="vis-card"><img src="${res.visual_grid_url}" style="aspect-ratio:auto;object-fit:contain;" /><div class="cap">Before → AI Completed → 3-Zone Provenance vs GT</div></div>`);
  if (res.benchmark_chart_url) ch.push(`<div class="vis-card"><img src="${res.benchmark_chart_url}" style="aspect-ratio:auto;object-fit:contain;" /><div class="cap">6-Metric Held-Out Test Benchmark</div></div>`);
  $('animal-charts-box').innerHTML = ch.join('');
}

function onAnimalDone(st) {
  state.currentAnimalJob = st;
  $('animal-status-box').className = `status-banner ${st.stage === 'done' ? 'ok' : 'err'}`;
  $('animal-status-box').textContent = st.message || st.stage;
  $('animal-prov-box').innerHTML = renderProvenanceBar(st.provenance);
  const m6 = st.metrics?.animal_6_metrics;
  $('animal-6metrics-box').innerHTML = m6 ? `
    <table><thead><tr><th>Chamfer</th><th>F-score</th><th>3D IoU</th><th>P2S</th><th>Missing Acc</th><th>Obs Pres</th></tr></thead>
    <tbody><tr><td>${m6.chamfer_dist}</td><td>${(m6.f_score*100).toFixed(1)}%</td><td><strong>${(m6.iou_3d*100).toFixed(1)}%</strong></td><td>${m6.point_to_surface_dist}</td><td><strong style="color:var(--amber)">${(m6.missing_region_acc*100).toFixed(1)}%</strong></td><td><strong style="color:var(--green)">${(m6.observed_preservation*100).toFixed(1)}%</strong></td></tr></tbody></table>` : '';
  $('btn-animal-compare-split').disabled = !(st.before_glb_url && st.glb_url);
  $('btn-animal-view-prov').disabled = !st.provenance_glb_url;
}

$('btn-animal-run-sample').addEventListener('click', async () => {
  if (!state.selectedAnimalId) return showToast('Chọn một cá thể động vật trước.');
  const fd = new FormData(); fd.append('individual_id', state.selectedAnimalId); fd.append('partial_idx', $('animal-partial-idx').value);
  $('animal-status-box').textContent = `Đang chạy AnimalResUNet3D trên ${state.selectedAnimalId}...`;
  const res = await fetch('/api/animal/complete_sample', { method: 'POST', body: fd }).then((r) => r.json());
  if (res.error) return showToast(res.error);
  pollJob(res.job_id, (s) => { $('animal-status-box').textContent = `[${s.stage}] ${s.message}`; }, onAnimalDone);
});
$('btn-animal-upload').addEventListener('click', async () => {
  const f = $('animal-upload-file').files?.[0];
  if (!f) return showToast('Chọn tệp .ply / .obj động vật trước.');
  const fd = new FormData(); fd.append('species', $('animal-upload-species').value); fd.append('file', f);
  const res = await fetch('/api/animal/complete_upload', { method: 'POST', body: fd }).then((r) => r.json());
  if (res.error) return showToast(res.error);
  pollJob(res.job_id, (s) => { $('animal-status-box').textContent = `[${s.stage}] ${s.message}`; }, onAnimalDone);
});
$('btn-animal-compare-split').addEventListener('click', () => {
  const st = state.currentAnimalJob;
  if (!st) return;
  loadSlotAsset('a', { title: `BEFORE (Partial Input) · ${st.title}`, glb: st.before_glb_url, provenance: st.provenance });
  loadSlotAsset('b', { title: `AFTER (AnimalResUNet3D) · ${st.title}`, glb: st.glb_url, provenance_glb: st.provenance_glb_url, obj: st.obj_url, ply: st.ply_url, provenance: st.provenance });
  setSplitMode(true);
  switchTab('viewer');
});
$('btn-animal-view-prov').addEventListener('click', () => { if (state.currentAnimalJob) openJobInSlot(state.currentAnimalJob, 'a', 'provenance'); });

// ===================== TAB 5: THREE.JS DUAL SYNCED INSPECTOR + RULER + SLICER + FRUSTUMS =====================
const gltfLoader = new GLTFLoader();
const viewers = { a: null, b: null };
const clipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 1.2);
let syncing = false;

function createViewport(slot, containerId, hudId) {
  const c = $(containerId);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color($('vw-bg-select').value || '#0b0e14');
  const camera = new THREE.PerspectiveCamera(42, Math.max(1, c.clientWidth) / Math.max(1, c.clientHeight), 0.01, 100);
  camera.position.set(2.1, 1.35, 2.35);

  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(c.clientWidth, c.clientHeight);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.localClippingEnabled = true;
  c.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true; controls.dampingFactor = 0.08;
  controls.autoRotate = state.autoRotate; controls.autoRotateSpeed = 1.2;

  const hemi = new THREE.HemisphereLight(0xffffff, 0x334155, 1.35);
  const d1 = new THREE.DirectionalLight(0xffffff, 1.35); d1.position.set(3, 5, 4);
  const d2 = new THREE.DirectionalLight(0x93c5fd, 0.7); d2.position.set(-4, -2, -3);
  scene.add(hemi, d1, d2);

  const grid = new THREE.GridHelper(3.0, 12, 0x334155, 0x1a2335);
  grid.position.y = -1.05;
  scene.add(grid);

  const frustumGroup = new THREE.Group(); frustumGroup.visible = false; scene.add(frustumGroup);
  const rulerGroup = new THREE.Group(); scene.add(rulerGroup);

  const vp = { slot, container: c, hud: $(hudId), scene, camera, renderer, controls, hemi, d1, root: null, frustumGroup, rulerGroup, scaleUnitToMm: 100.0 };

  // Synchronize Camera A <-> B in real time!
  controls.addEventListener('change', () => {
    if (!state.splitMode || syncing) return;
    const other = viewers[slot === 'a' ? 'b' : 'a'];
    if (!other) return;
    syncing = true;
    other.camera.position.copy(camera.position);
    other.camera.quaternion.copy(camera.quaternion);
    other.controls.target.copy(controls.target);
    other.controls.update();
    syncing = false;
  });

  // 3D Ruler click raycasting on Viewport A
  if (slot === 'a') {
    const raycaster = new THREE.Raycaster();
    const mouse = new THREE.Vector2();
    renderer.domElement.addEventListener('click', (ev) => {
      if (!state.rulerActive || !vp.root) return;
      const r = renderer.domElement.getBoundingClientRect();
      mouse.x = ((ev.clientX - r.left) / r.width) * 2 - 1;
      mouse.y = -((ev.clientY - r.top) / r.height) * 2 + 1;
      raycaster.setFromCamera(mouse, camera);
      const hits = raycaster.intersectObject(vp.root, true);
      if (!hits.length) return;
      const pt = hits[0].point.clone();
      if (state.rulerPts.length >= 2) {
        state.rulerPts = [];
        while (vp.rulerGroup.children.length) vp.rulerGroup.remove(vp.rulerGroup.children[0]);
      }
      state.rulerPts.push(pt);
      const pin = new THREE.Mesh(new THREE.SphereGeometry(0.028, 12, 12), new THREE.MeshBasicMaterial({ color: 0x38bdf8 }));
      pin.position.copy(pt);
      vp.rulerGroup.add(pin);
      if (state.rulerPts.length === 2) {
        const lineGeo = new THREE.BufferGeometry().setFromPoints(state.rulerPts);
        const line = new THREE.Line(lineGeo, new THREE.LineBasicMaterial({ color: 0x2ad776 }));
        vp.rulerGroup.add(line);
        const distNorm = state.rulerPts[0].distanceTo(state.rulerPts[1]);
        const distMm = distNorm * (vp.scaleUnitToMm || 100.0);
        $('viewer-ruler-readout').style.display = 'block';
        $('viewer-ruler-readout').innerHTML = `<strong>3D Ruler Measurement:</strong> <code>${distMm.toFixed(1)} mm</code> (${(distMm / 10).toFixed(2)} cm) · Normalized units: <code>${distNorm.toFixed(4)}</code> (Click tiếp trên mesh để đo cặp điểm mới)`;
      } else {
        $('viewer-ruler-readout').style.display = 'block';
        $('viewer-ruler-readout').textContent = '3D Ruler: Đã ghim điểm #1 — click điểm #2 trên mô hình để đo khoảng cách.';
      }
    });
  }
  return vp;
}

function ensureViewers() {
  if (!viewers.a) {
    viewers.a = createViewport('a', 'vp-a', 'vp-a-hud');
    viewers.b = createViewport('b', 'vp-b', 'vp-b-hud');
    window.addEventListener('resize', resizeViewers);
    const loop = () => {
      requestAnimationFrame(loop);
      if (viewers.a) { viewers.a.controls.update(); viewers.a.renderer.render(viewers.a.scene, viewers.a.camera); }
      if (state.splitMode && viewers.b) { viewers.b.controls.update(); viewers.b.renderer.render(viewers.b.scene, viewers.b.camera); }
    };
    loop();
    renderSlot('a');
  }
}

function resizeViewers() {
  for (const k of ['a', 'b']) {
    const vp = viewers[k];
    if (!vp) continue;
    const w = Math.max(260, vp.container.clientWidth);
    const h = Math.max(260, vp.container.clientHeight);
    vp.camera.aspect = w / h;
    vp.camera.updateProjectionMatrix();
    vp.renderer.setSize(w, h);
  }
}

function applyMaterialSettings(vp) {
  if (!vp?.root) return;
  const clipVal = parseFloat($('vw-clip-slider').value);
  const clipOn = clipVal < 1.18;
  clipPlane.constant = clipVal;
  vp.root.traverse((obj) => {
    if (obj.isMesh && obj.material) {
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      mats.forEach((m) => {
        m.wireframe = state.wireframe;
        m.side = THREE.DoubleSide;
        m.clippingPlanes = clipOn ? [clipPlane] : [];
        m.needsUpdate = true;
      });
    }
    if (obj.isPoints && obj.material) {
      obj.material.size = 0.018; obj.material.sizeAttenuation = true; obj.material.vertexColors = true;
      obj.material.clippingPlanes = clipOn ? [clipPlane] : [];
      obj.material.needsUpdate = true;
    }
  });
}

async function loadFrustumsIntoViewport(vp, camUrl) {
  while (vp.frustumGroup.children.length) vp.frustumGroup.remove(vp.frustumGroup.children[0]);
  if (!camUrl) return;
  try {
    const data = await fetch(`${camUrl}?t=${Date.now()}`).then((r) => r.json());
    const mat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.78 });
    for (const c of (data.cameras || [])) {
      const p = new THREE.Vector3(...c.pos);
      const cs = c.corners.map((v) => new THREE.Vector3(...v));
      const pts = [p, cs[0], p, cs[1], p, cs[2], p, cs[3], cs[0], cs[1], cs[1], cs[2], cs[2], cs[3], cs[3], cs[0]];
      vp.frustumGroup.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), mat));
    }
    vp.frustumGroup.visible = state.showFrustums;
  } catch (e) { console.error(e); }
}

function pickModeUrl(asset, mode) {
  if (!asset) return null;
  if (mode === 'error_heatmap' && asset.error_heatmap_glb) return asset.error_heatmap_glb;
  if (mode === 'provenance' && asset.provenance_glb) return asset.provenance_glb;
  if (mode === 'before' && asset.before_glb) return asset.before_glb;
  if (mode === 'pcd' && asset.pcd_glb) return asset.pcd_glb;
  return asset.glb;
}

function renderSlot(slot) {
  ensureViewers();
  const vp = viewers[slot];
  const asset = slot === 'a' ? state.assetA : state.assetB;
  if (!vp || !asset) return;
  const url = pickModeUrl(asset, state.viewerMode);
  if (!url) return;

  vp.scaleUnitToMm = asset.mesh_diagnostics?.scale_unit_to_mm || 100.0;
  vp.hud.textContent = `${slot.toUpperCase()} · Đang tải ${asset.title}...`;
  if (vp.root) { vp.scene.remove(vp.root); vp.root = null; }

  gltfLoader.load(`${url}${url.includes('?') ? '&' : '?'}t=${Date.now()}`, (gltf) => {
    vp.root = gltf.scene;
    const box = new THREE.Box3().setFromObject(vp.root);
    const sz = box.getSize(new THREE.Vector3()), ctr = box.getCenter(new THREE.Vector3());
    const sc = 1.9 / Math.max(sz.x, sz.y, sz.z, 1e-4);
    vp.root.scale.setScalar(sc);
    vp.root.position.sub(ctr.multiplyScalar(sc));
    vp.scene.add(vp.root);
    applyMaterialSettings(vp);
    vp.hud.textContent = `${slot.toUpperCase()} · ${asset.title} [${state.viewerMode.toUpperCase()}]`;
  });

  loadFrustumsIntoViewport(vp, asset.cameras_json);

  if (slot === 'a') {
    document.querySelectorAll('[data-vmode]').forEach((b) => b.classList.toggle('active-toggle', b.dataset.vmode === state.viewerMode));
    $('btn-mode-heatmap').disabled = !asset.error_heatmap_glb;
    $('btn-mode-prov').disabled = !asset.provenance_glb;
    $('btn-mode-before').disabled = !asset.before_glb;
    $('btn-mode-pcd').disabled = !asset.pcd_glb;

    const setDl = (id, href) => { const el = $(id); el.style.display = href ? 'inline-flex' : 'none'; if (href) el.href = href; };
    setDl('dl-glb', asset.glb); setDl('dl-obj', asset.obj); setDl('dl-ply', asset.ply);
    setDl('dl-heatmap', asset.error_heatmap_glb); setDl('dl-prov', asset.provenance_glb); setDl('dl-pcd', asset.pcd_glb);

    const d = asset.mesh_diagnostics;
    const hm = asset.error_heatmap;
    const pills = [];
    if (d) {
      pills.push(`<span class="badge">Vertices: ${d.vertices}</span>`);
      pills.push(`<span class="badge">Faces: ${d.faces}</span>`);
      pills.push(`<span class="badge ${d.hole_loops === 0 ? 'ok' : ''}">Hole Loops: ${d.hole_loops}</span>`);
      if (d.extents_mm) pills.push(`<span class="badge">BBox: ${d.extents_mm.join(' × ')} mm</span>`);
      if (d.surface_area_mm2) pills.push(`<span class="badge">Area: ${(d.surface_area_mm2/100).toFixed(1)} cm²</span>`);
    }
    if (hm) pills.push(`<span class="badge ok">F-score@2mm: ${hm.f_score_2mm_pct}% · Overall: ${hm.overall_chamfer_mm} mm</span>`);
    $('viewer-diagnostics-bar').innerHTML = pills.join('');
    $('viewer-prov-legend').innerHTML = state.viewerMode === 'error_heatmap'
      ? '<div class="legend-row"><span><i class="legend-dot" style="background:#14b8a6"></i>0 mm</span><span><i class="legend-dot" style="background:#2ad776"></i>1.25 mm</span><span><i class="legend-dot" style="background:#f5a623"></i>2.75 mm</span><span><i class="legend-dot" style="background:#ef4444"></i>≥ 5.0 mm Error</span></div>'
      : renderProvenanceBar(asset.provenance);
  }
}

function loadSlotAsset(slot, asset) {
  if (slot === 'a') state.assetA = asset; else state.assetB = asset;
  renderSlot(slot);
}

function jobToAsset(st) {
  const ex = st.exports || {};
  return {
    title: st.title || `Job ${st.job_id}`,
    glb: st.glb_url || ex.glb,
    provenance_glb: st.provenance_glb_url || ex.provenance_glb,
    error_heatmap_glb: st.error_heatmap_glb_url || ex.error_heatmap_glb,
    before_glb: st.before_glb_url || ex.before_glb,
    pcd_glb: st.pcd_glb_url || ex.pcd_glb,
    cameras_json: st.cameras_url || ex.cameras_json,
    obj: st.obj_url || ex.obj,
    ply: st.ply_url || ex.ply,
    provenance: st.provenance || st.metrics?.provenance || null,
    mesh_diagnostics: st.mesh_diagnostics || st.metrics?.mesh_diagnostics || null,
    error_heatmap: st.error_heatmap || st.metrics?.error_heatmap || null,
  };
}

function openJobInSlot(st, slot = 'a', mode = 'mesh') {
  state.viewerMode = mode;
  loadSlotAsset(slot, jobToAsset(st));
  if (slot === 'b') setSplitMode(true);
  switchTab('viewer');
}

function openSplitJobs(stA, stB) {
  state.viewerMode = 'mesh';
  loadSlotAsset('a', jobToAsset(stA));
  loadSlotAsset('b', jobToAsset(stB));
  setSplitMode(true);
  switchTab('viewer');
}

window.__openJobSlot = async (jobId, slot) => {
  const st = await fetch(`/api/jobs/${jobId}`).then((r) => r.json());
  openJobInSlot(st, slot, 'mesh');
};

function setSplitMode(on) {
  state.splitMode = on;
  $('viewer-grid').classList.toggle('split', on);
  $('vp-b').style.display = on ? 'block' : 'none';
  $('btn-layout-single').classList.toggle('active-toggle', !on);
  $('btn-layout-split').classList.toggle('active-toggle', on);
  setTimeout(resizeViewers, 40);
}

$('btn-layout-single').addEventListener('click', () => setSplitMode(false));
$('btn-layout-split').addEventListener('click', () => setSplitMode(true));
$('btn-vw-fb-cas3').addEventListener('click', () => { state.viewerMode = 'mesh'; loadSlotAsset('a', { title: 'DTU Fallback 3v', glb: '/fallback/casmvsnet_3v.glb' }); });

document.querySelectorAll('[data-vmode]').forEach((b) => b.addEventListener('click', () => {
  state.viewerMode = b.dataset.vmode;
  renderSlot('a');
  if (state.splitMode && state.assetB) renderSlot('b');
}));
$('btn-toggle-wire').addEventListener('click', () => {
  state.wireframe = !state.wireframe;
  $('btn-toggle-wire').textContent = `Wireframe: ${state.wireframe ? 'ON' : 'OFF'}`;
  $('btn-toggle-wire').classList.toggle('active-toggle', state.wireframe);
  applyMaterialSettings(viewers.a); applyMaterialSettings(viewers.b);
});
$('btn-toggle-frustums').addEventListener('click', () => {
  state.showFrustums = !state.showFrustums;
  $('btn-toggle-frustums').textContent = `Camera Frustums: ${state.showFrustums ? 'ON' : 'OFF'}`;
  $('btn-toggle-frustums').classList.toggle('active-toggle', state.showFrustums);
  if (viewers.a) viewers.a.frustumGroup.visible = state.showFrustums;
  if (viewers.b) viewers.b.frustumGroup.visible = state.showFrustums;
});
$('btn-toggle-ruler').addEventListener('click', () => {
  state.rulerActive = !state.rulerActive;
  $('btn-toggle-ruler').textContent = `3D Ruler: ${state.rulerActive ? 'ON' : 'OFF'}`;
  $('btn-toggle-ruler').classList.toggle('active-toggle', state.rulerActive);
  $('viewer-ruler-readout').style.display = state.rulerActive ? 'block' : 'none';
  if (state.rulerActive) $('viewer-ruler-readout').textContent = '3D Ruler đang bật: Click 2 điểm bất kỳ trên mô hình Viewport A để đo khoảng cách thực (mm).';
});
$('btn-toggle-rot').addEventListener('click', () => {
  state.autoRotate = !state.autoRotate;
  $('btn-toggle-rot').textContent = `Auto-Rotate: ${state.autoRotate ? 'ON' : 'OFF'}`;
  if (viewers.a) viewers.a.controls.autoRotate = state.autoRotate;
  if (viewers.b) viewers.b.controls.autoRotate = state.autoRotate;
});
$('btn-reset-cam').addEventListener('click', () => {
  for (const vp of [viewers.a, viewers.b]) {
    if (!vp) continue;
    vp.camera.position.set(2.1, 1.35, 2.35);
    vp.controls.target.set(0, 0, 0);
    vp.controls.update();
  }
});
$('vw-bg-select').addEventListener('change', (e) => {
  for (const vp of [viewers.a, viewers.b]) if (vp) vp.scene.background = new THREE.Color(e.target.value);
});
$('vw-light-slider').addEventListener('input', (e) => {
  const v = parseFloat(e.target.value);
  $('light-val').textContent = v.toFixed(2);
  for (const vp of [viewers.a, viewers.b]) if (vp) { vp.hemi.intensity = v; vp.d1.intensity = v; }
});
$('vw-clip-slider').addEventListener('input', (e) => {
  const v = parseFloat(e.target.value);
  $('clip-val').textContent = v >= 1.18 ? 'OFF' : `${v.toFixed(2)}`;
  applyMaterialSettings(viewers.a); applyMaterialSettings(viewers.b);
});

// ===================== TAB 6: LIVE CHART.JS ML ANALYTICS & REPORTS =====================
const chartInstances = {};
function mkChart(canvasId, cfg) {
  if (typeof Chart === 'undefined') return;
  if (chartInstances[canvasId]) chartInstances[canvasId].destroy();
  const ctx = $(canvasId)?.getContext('2d');
  if (!ctx) return;
  chartInstances[canvasId] = new Chart(ctx, cfg);
}

const CHART_BASE_OPTS = {
  responsive: true,
  maintainAspectRatio: false,
  plugins: { legend: { labels: { color: '#cbd5e1', font: { family: 'JetBrains Mono', size: 11 } } } },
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
      options: CHART_BASE_OPTS,
    });
  } else if (sel === 'mvsnet' && logs.mvsnet_training?.length) {
    const r = logs.mvsnet_training;
    mkChart('cjs-convergence', {
      type: 'line',
      data: {
        labels: r.map((x) => `E${x.epoch}`),
        datasets: [
          { label: 'Train MAE (mm)', data: r.map((x) => x.train_mae_mm), borderColor: '#94a3b8', borderDash: [4, 4], tension: 0.2 },
          { label: 'Val MAE (mm)', data: r.map((x) => x.val_mae_mm), borderColor: '#ef4444', tension: 0.25 },
        ],
      },
      options: CHART_BASE_OPTS,
    });
  } else if (sel === 'refiner' && logs.depth_refiner_training?.length) {
    const r = logs.depth_refiner_training;
    mkChart('cjs-convergence', {
      type: 'line',
      data: {
        labels: r.map((x) => `E${x.epoch}`),
        datasets: [
          { label: 'Raw MVS MAE (mm)', data: r.map((x) => x.val_raw_mae_mm), borderColor: '#f5a623', borderDash: [5, 4] },
          { label: 'Refined MAE (mm)', data: r.map((x) => x.val_ref_mae_mm), borderColor: '#2ad776', tension: 0.25 },
        ],
      },
      options: CHART_BASE_OPTS,
    });
  } else if (logs.animal_training?.length) {
    const r = logs.animal_training;
    mkChart('cjs-convergence', {
      type: 'line',
      data: {
        labels: r.map((x) => `E${x.epoch}`),
        datasets: [
          { label: 'Val 3D IoU (%)', data: r.map((x) => +(x.val_iou * 100).toFixed(1)), borderColor: '#2ad776', tension: 0.25 },
          { label: 'Missing Recall (%)', data: r.map((x) => +(x.val_missing_recall * 100).toFixed(1)), borderColor: '#38bdf8', tension: 0.25 },
        ],
      },
      options: CHART_BASE_OPTS,
    });
  }
}

$('chart-conv-select').addEventListener('change', () => { if (state.lastLogsPayload) drawConvergenceChart(state.lastLogsPayload); });

async function refreshMonitor() {
  const [logs, exps, rep] = await Promise.all([
    fetch('/api/training/logs').then((r) => r.json()),
    fetch('/api/experiments').then((r) => r.json()),
    fetch('/api/report/export').then((r) => r.json()),
  ]);
  state.lastLogsPayload = logs;
  drawConvergenceChart(logs);

  const suite = logs.cv_benchmark_suite;
  const palette = ['#2ad776', '#38bdf8', '#6366f1', '#f5a623', '#f43f5e'];

  if (suite?.summary_by_algo) {
    const algos = suite.algorithms || Object.keys(suite.summary_by_algo);
    const sum = suite.summary_by_algo;

    // Chart 2: Percentage Bar Comparison
    mkChart('cjs-algo-bar', {
      type: 'bar',
      data: {
        labels: ['Acc @1mm (%)', 'Acc @2mm (%)', 'Comp @2mm (%)', 'F-score @2mm (%)'],
        datasets: algos.map((a, idx) => ({
          label: sum[a].label || a,
          data: [sum[a].acc_1mm_pct, sum[a].acc_2mm_pct, sum[a].comp_2mm_pct, sum[a].f_score_2mm_pct],
          backgroundColor: palette[idx % palette.length],
        })),
      },
      options: { ...CHART_BASE_OPTS, scales: { ...CHART_BASE_OPTS.scales, y: { ...CHART_BASE_OPTS.scales.y, max: 105 } } },
    });

    // Chart 3: Multi-Axis Radar (%)
    mkChart('cjs-algo-radar', {
      type: 'radar',
      data: {
        labels: ['Acc @2mm %', 'Comp @2mm %', 'F-score %', 'VRAM Eff %', 'Speed Eff %'],
        datasets: algos.map((a, idx) => {
          const s = sum[a];
          const vramEff = Math.max(10, Math.min(100, +(100 * (1 - s.vram_peak_gb / 2.6)).toFixed(1)));
          const spdEff = Math.max(15, Math.min(100, +(100 * (1 - s.mean_runtime_sec / 45.0)).toFixed(1)));
          return {
            label: s.label || a,
            data: [s.acc_2mm_pct, s.comp_2mm_pct, s.f_score_2mm_pct, vramEff, spdEff],
            borderColor: palette[idx % palette.length],
            backgroundColor: `${palette[idx % palette.length]}22`,
          };
        }),
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { labels: { color: '#cbd5e1', font: { size: 10.5 } } } },
        scales: { r: { min: 0, max: 100, ticks: { color: '#94a3b8', backdropColor: 'transparent' }, grid: { color: 'rgba(148,163,184,0.2)' }, pointLabels: { color: '#e2e8f0', font: { size: 11 } } } },
      },
    });

    // Chart 4: 3D Error CDF (%)
    if (suite.cdf_by_algo) {
      mkChart('cjs-cdf', {
        type: 'line',
        data: {
          labels: (suite.cdf_thresholds_mm || []).map((t) => `${t}mm`),
          datasets: algos.filter((a) => suite.cdf_by_algo[a]).map((a, idx) => ({
            label: sum[a].label || a,
            data: suite.cdf_by_algo[a],
            borderColor: palette[idx % palette.length],
            tension: 0.25,
          })),
        },
        options: { ...CHART_BASE_OPTS, scales: { ...CHART_BASE_OPTS.scales, y: { ...CHART_BASE_OPTS.scales.y, max: 105 } } },
      });
    }

    // Chart 5: Confidence Precision-Recall Curve (%)
    if (suite.pr_curves?.length) {
      mkChart('cjs-pr', {
        type: 'line',
        data: {
          labels: suite.pr_curves[0].thresholds.map((t) => `τ=${t}`),
          datasets: suite.pr_curves.map((pr, idx) => ({
            label: `${sum[pr.algo]?.label || pr.algo} (AUC ${pr.pr_auc_pct}%)`,
            data: pr.precision_pct,
            borderColor: palette[idx % palette.length],
            tension: 0.25,
          })),
        },
        options: { ...CHART_BASE_OPTS, scales: { ...CHART_BASE_OPTS.scales, y: { ...CHART_BASE_OPTS.scales.y, max: 105 } } },
      });
    }

    // Chart 6: Wooden-Table & Clutter Isolation Scorecard (%)
    if (suite.isolation_proof) {
      const p = suite.isolation_proof;
      mkChart('cjs-isolation', {
        type: 'bar',
        data: {
          labels: ['Target Preserved %', 'Wooden Table Removed %', 'Clutter Removed %', 'Output Purity %'],
          datasets: [{
            label: 'Target-Only 3D Isolator Score (%)',
            data: [p.target_preserved_pct, p.wooden_table_removed_pct, p.neighbor_clutter_removed_pct, p.target_purity_pct],
            backgroundColor: ['#2ad776', '#38bdf8', '#f5a623', '#a78bfa'],
          }],
        },
        options: { ...CHART_BASE_OPTS, scales: { ...CHART_BASE_OPTS.scales, y: { ...CHART_BASE_OPTS.scales.y, max: 108 } } },
      });
    }

    $('mon-summary-algos').innerHTML = algos.map((a) => {
      const s = sum[a];
      return `<tr><td><strong>${s.label}</strong></td><td>${s.acc_1mm_pct}%</td><td>${s.acc_2mm_pct}%</td><td>${s.comp_2mm_pct}%</td><td><strong style="color:var(--green)">${s.f_score_2mm_pct}%</strong></td><td>${s['3v_overall_mm']}</td><td>${s.vram_peak_gb} GB</td><td>${s.mean_runtime_sec}s</td></tr>`;
    }).join('');
  }

  $('mon-report-md').value = rep.markdown || 'Chưa có báo cáo.';
  $('mon-report-tex').value = rep.latex || 'Chưa có bảng LaTeX.';
  $('mon-charts-grid').innerHTML = (logs.charts || [])
    .map((c) => `<div class="vis-card"><img src="${c.url}?t=${Date.now()}" style="aspect-ratio:auto;object-fit:contain;" /><div class="cap">${c.name}</div></div>`)
    .join('');

  $('mon-exp-registry').innerHTML = (exps.experiments || []).slice(0, 20).map((e) => `
    <tr>
      <td>${e.timestamp}</td><td><span class="badge">${e.branch}</span></td><td><strong>${e.model}</strong></td>
      <td><code>${e.code_commit}</code></td><td>${e.split}</td><td>${e.vram_peak_gb ?? '-'} GB</td>
      <td><code>${JSON.stringify(e.metrics)}</code></td>
    </tr>`).join('');
}

$('btn-refresh-monitor').addEventListener('click', refreshMonitor);
$('btn-launch-ml-train').addEventListener('click', async () => {
  const fd = new FormData(); fd.append('track', $('ml-train-track').value);
  const box = $('ml-train-live-status');
  box.style.display = 'block'; box.className = 'status-banner';
  box.textContent = `Đang xếp hàng chạy đợt học lặp mới (${$('ml-train-track').value}) trên RTX 3050...`;
  const res = await fetch('/api/ml/train_iterative', { method: 'POST', body: fd }).then((r) => r.json());
  pollJob(res.job_id,
    (st) => { box.textContent = `[${st.stage}] ${st.message}`; },
    (st) => { box.className = `status-banner ${st.stage === 'done' ? 'ok' : 'err'}`; box.textContent = st.message; refreshMonitor(); });
});

// ===================== INIT =====================
refreshDashboard();
initDTUScans();
setInterval(() => { if (state.activeTab === 'dashboard') refreshDashboard(); }, 9000);
