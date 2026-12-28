import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const $ = (id) => document.getElementById(id);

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
  viewerAsset: {
    title: 'DTU Fallback (CasMVSNet 3v)',
    glb: '/fallback/casmvsnet_3v.glb',
    provenance_glb: null,
    before_glb: null,
    pcd_glb: null,
    obj: null,
    ply: null,
    provenance: null,
  },
  viewerMode: 'mesh',
  wireframe: false,
  autoRotate: true,
};

// ===================== NAVIGATION =====================
function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll('#main-tabs button').forEach((b) => {
    b.classList.toggle('active', b.dataset.tab === tabName);
  });
  document.querySelectorAll('section.tab-panel').forEach((sec) => {
    sec.classList.toggle('active', sec.id === `tab-${tabName}`);
  });
  if (tabName === 'dashboard') refreshDashboard();
  if (tabName === 'monitor') refreshMonitor();
  if (tabName === 'animal') loadAnimalSamples();
  if (tabName === 'viewer') {
    ensureViewerInit();
    resizeViewer();
  }
}

document.querySelectorAll('#main-tabs button').forEach((btn) => {
  btn.addEventListener('click', () => switchTab(btn.dataset.tab));
});

// ===================== PROVENANCE RENDER HELPER =====================
function renderProvenanceBar(prov) {
  if (!prov) return '';
  const o = prov.observed_pct ?? 0;
  const i = prov.inferred_pct ?? 0;
  const u = prov.uncertain_pct ?? 0;
  return `
    <div style="margin-top:8px;">
      <div class="legend-row">
        <span><i class="legend-dot" style="background:#2ad776;"></i><strong>Observed (Thực):</strong> ${o}%</span>
        <span><i class="legend-dot" style="background:#f5a623;"></i><strong>Inferred (AI Dự đoán):</strong> ${i}%</span>
        <span><i class="legend-dot" style="background:#ef4444;"></i><strong>Uncertain (Tin cậy thấp):</strong> ${u}%</span>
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
    const [sysRes, dsRes] = await Promise.all([
      fetch('/api/system/status').then((r) => r.json()),
      fetch('/api/datasets').then((r) => r.json()),
    ]);
    const gpu = sysRes.scheduler?.gpu || {};
    const host = sysRes.scheduler?.host || {};
    const st = sysRes.storage || {};

    if (gpu.available) {
      $('dash-vram').textContent = `${gpu.vram_used_mb} / ${gpu.vram_total_mb} MB`;
      $('dash-vram-bar').style.width = `${Math.min(100, gpu.vram_used_pct || 0)}%`;
      $('dash-gpu-sub').textContent = `${gpu.name} · Util ${gpu.gpu_util_pct}% · ${gpu.temp_c}°C · Safe limit ${gpu.safe_ceiling_gb} GB`;
      $('gpu-pill-text').textContent = `${gpu.vram_used_mb}/${gpu.vram_total_mb} MB (${gpu.temp_c}°C)`;
    } else {
      $('dash-vram').textContent = 'CPU Mode';
      $('gpu-pill-text').textContent = 'GPU telemetry N/A';
    }
    $('gpu-dot').classList.toggle('busy', Boolean(sysRes.scheduler?.gpu_busy));

    $('dash-ram').textContent = `${host.ram_used_gb ?? '--'} / ${host.ram_total_gb ?? '--'} GB`;
    $('dash-cpu-sub').textContent = `${host.cpu_cores ?? '--'} CPU threads · Avail ${host.ram_avail_gb ?? '--'} GB`;

    if (st.drive_d) {
      $('dash-disk-d').textContent = `${st.drive_d.free_gb} GB trống (D:)`;
      $('dash-disk-sub').textContent = `C: còn ${st.drive_c?.free_gb ?? '--'} GB · Jobs: ${st.jobs_count} (${st.jobs_size_mb} MB) · Cache: ${st.cache_size_mb} MB`;
    }

    const active = sysRes.scheduler?.active_job;
    $('dash-sched').textContent = active ? `Busy: ${active.job_id}` : 'Sẵn sàng (Idle)';
    $('dash-sched-sub').textContent = active ? active.task_name : `Queue: ${sysRes.scheduler?.queue_length || 0} · Single-GPU Lock`;

    const comp = sysRes.components || {};
    $('dash-components').innerHTML = Object.entries(comp)
      .map(([k, ok]) => `<span class="badge ${ok ? 'ok' : 'warn'}">${ok ? '✓' : '○'} ${k}</span>`)
      .join('');

    const jobs = sysRes.recent_jobs || [];
    $('dash-recent-jobs').innerHTML = jobs
      .map((j) => `
        <tr>
          <td><code>${j.job_id}</code></td>
          <td><span class="badge">${j.job_type}</span></td>
          <td>${j.title || '-'}</td>
          <td><span class="badge ${j.stage === 'done' ? 'ok' : j.fallback ? 'warn' : ''}">${j.stage}</span></td>
          <td><button class="btn ghost" style="padding:4px 8px;font-size:11px;" onclick="window.__openJobInViewer('${j.job_id}')">Xem 3D</button></td>
        </tr>`)
      .join('') || '<tr><td colspan="5">Chưa có job nào.</td></tr>';

    const datasets = dsRes.datasets || {};
    $('dash-datasets').innerHTML = Object.entries(datasets)
      .map(([k, d]) => `
        <div style="border-bottom:1px solid var(--border); padding:8px 0;">
          <div><strong>${d.name}</strong> <span class="badge ${d.status === 'local_ready' ? 'ok' : 'warn'}">${d.status}</span></div>
          <div style="margin-top:3px;">License: <em>${d.license || 'See audit'}</em></div>
          <div style="margin-top:2px;color:#cbd5e1;">${d.ground_truth_status || d.note || ''}</div>
        </div>`)
      .join('');
  } catch (e) {
    console.error('Dashboard error:', e);
  }
}

$('btn-refresh-dash').addEventListener('click', refreshDashboard);
$('btn-cleanup-jobs').addEventListener('click', async () => {
  const res = await fetch('/api/system/cleanup?keep_latest=20', { method: 'POST' }).then((r) => r.json());
  alert(`Đã dọn ${res.removed} job cũ, giải phóng ${res.freed_mb} MB.`);
  refreshDashboard();
});

// ===================== TAB 2: IMAGE RECONSTRUCTION =====================
async function initDTUScans() {
  const res = await fetch('/api/scans').then((r) => r.json());
  const sel = $('img-scan-select');
  sel.innerHTML = (res.scan_info || [])
    .map((s) => `<option value="${s.name}">${s.name} (${s.total_images} ảnh)</option>`)
    .join('');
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

  if (mode !== 'custom' || state.selectedCustomImages.length === 0) {
    state.selectedCustomImages = [...(res.selected_names || [])];
  }
  const selSet = new Set(state.selectedCustomImages);
  $('img-scan-thumbs').innerHTML = (res.all_names || [])
    .map((name) => `
      <div class="thumb-item ${selSet.has(name) ? 'selected' : ''}" data-name="${name}">
        <img loading="lazy" src="/dtu_data/${scan}/images/${name}" alt="${name}" />
        <span>#${parseInt(name, 10)}</span>
      </div>`)
    .join('');

  $('img-scan-thumbs').querySelectorAll('.thumb-item').forEach((el) => {
    el.addEventListener('click', () => {
      $('img-sampling-select').value = 'custom';
      const n = el.dataset.name;
      if (state.selectedCustomImages.includes(n)) {
        if (state.selectedCustomImages.length > 2) {
          state.selectedCustomImages = state.selectedCustomImages.filter((x) => x !== n);
        }
      } else {
        state.selectedCustomImages.push(n);
      }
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
      if (st.stage === 'done' || st.stage === 'done_fallback' || st.stage === 'error') {
        clearInterval(timer);
        onDone(st);
      }
    } catch (e) {
      console.error(e);
    }
  }, 1600);
}

function updateImageVisuals(st) {
  if (st.vis_base) {
    const bust = `?t=${Date.now()}`;
    $('vis-step1').src = `${st.vis_base}/step1_ref.jpg${bust}`;
    $('vis-step2').src = `${st.vis_base}/step2_depth.jpg${bust}`;
    $('vis-step3').src = `${st.vis_base}/step3_prob.jpg${bust}`;
    $('vis-step4').src = `${st.vis_base}/step4_completion.jpg${bust}`;
  }
  if (st.provenance) {
    $('img-prov-summary').innerHTML = renderProvenanceBar(st.provenance);
  }
}

$('btn-run-dtu').addEventListener('click', async () => {
  const fd = new FormData();
  fd.append('scan', $('img-scan-select').value);
  fd.append('model', $('img-model-select').value);
  fd.append('views', $('img-views-slider').value);
  fd.append('sampling', $('img-sampling-select').value);
  fd.append('completion', $('img-completion-select').value);
  if ($('img-sampling-select').value === 'custom') {
    fd.append('image_names', state.selectedCustomImages.join(','));
  }
  $('img-status-box').className = 'status-banner';
  $('img-status-box').textContent = 'Đang gửi yêu cầu dựng 3D lên GPU...';
  $('btn-img-open-viewer').disabled = true;

  const res = await fetch('/api/reconstruct_scan', { method: 'POST', body: fd }).then((r) => r.json());
  if (res.error) {
    $('img-status-box').className = 'status-banner err';
    $('img-status-box').textContent = res.error;
    return;
  }
  pollJob(
    res.job_id,
    (st) => {
      $('img-status-box').textContent = `[${st.stage}] ${st.message || ''}`;
      updateImageVisuals(st);
    },
    (st) => {
      state.currentImageJob = st;
      $('img-status-box').className = `status-banner ${st.fallback ? 'warn' : 'ok'}`;
      $('img-status-box').textContent = st.message || st.stage;
      updateImageVisuals(st);
      $('btn-img-open-viewer').disabled = false;
    }
  );
});

$('btn-compare-dtu').addEventListener('click', async () => {
  const fd = new FormData();
  fd.append('scan', $('img-scan-select').value);
  fd.append('model_a', 'casmvsnet');
  fd.append('model_b', 'patchmatch');
  fd.append('views', $('img-views-slider').value);
  fd.append('sampling', $('img-sampling-select').value === 'custom' ? 'optimal' : $('img-sampling-select').value);
  fd.append('completion', $('img-completion-select').value);

  $('img-status-box').className = 'status-banner';
  $('img-status-box').textContent = 'Đang chạy so sánh A/B (CasMVSNet vs PatchmatchMVS) tuần tự qua GPU Lock...';
  const res = await fetch('/api/reconstruct_compare', { method: 'POST', body: fd }).then((r) => r.json());
  const box = $('img-compare-results');
  const doneMap = {};
  for (const key of ['a', 'b']) {
    const info = res.jobs[key];
    pollJob(info.job_id, () => {}, (st) => {
      doneMap[key] = st;
      box.innerHTML = `
        <h3>Kết quả So sánh Trực tiếp trên ${res.scan} (${res.views} ảnh)</h3>
        <table>
          <thead><tr><th>Thuật toán</th><th>Trạng thái</th><th>Self-Error (mm)</th><th>Fused Points</th><th>VRAM (GB)</th><th>Time (s)</th><th>Xem 3D</th></tr></thead>
          <tbody>
            ${['a', 'b'].map((k) => {
              const s = doneMap[k];
              if (!s) return `<tr><td>${res.jobs[k].model}</td><td colspan="6">Đang chạy...</td></tr>`;
              const m = s.metrics || {};
              return `<tr>
                <td><strong>${res.jobs[k].model}</strong></td>
                <td><span class="badge ${s.fallback ? 'warn' : 'ok'}">${s.stage}</span></td>
                <td>${m.self_consistency_mm ?? '-'}</td>
                <td>${m.fused_points ?? '-'}</td>
                <td>${m.vram_peak_gb ?? '-'}</td>
                <td>${m.total_sec ?? '-'}</td>
                <td><button class="btn ghost" style="padding:3px 7px;font-size:11px;" onclick="window.__openJobInViewer('${s.job_id}')">Mở 3D</button></td>
              </tr>`;
            }).join('')}
          </tbody>
        </table>`;
      if (doneMap.a && doneMap.b) {
        $('img-status-box').className = 'status-banner ok';
        $('img-status-box').textContent = `Hoàn tất so sánh CasMVSNet vs PatchmatchMVS trên ${res.scan}!`;
      }
    });
  }
});

$('btn-inspect-imgs').addEventListener('click', async () => {
  const files = $('img-upload-input').files;
  if (!files || files.length === 0) return alert('Chọn ít nhất 2 ảnh trước.');
  const fd = new FormData();
  for (const f of files) fd.append('files', f);
  $('img-quality-box').innerHTML = '<div class="subtext">Đang kiểm tra độ nét, ảnh trùng và đa dạng góc nhìn...</div>';
  const q = await fetch('/api/image/inspect', { method: 'POST', body: fd }).then((r) => r.json());
  const cls = q.readiness === 'good' ? 'ok' : q.readiness === 'warn' ? 'warn' : 'err';
  $('img-quality-box').innerHTML = `
    <div class="status-banner ${cls}">
      <strong>Quality Report:</strong> ${q.valid_images}/${q.total_images} ảnh hợp lệ ·
      Mờ: ${q.blurry_count} · Cặp trùng: ${(q.duplicate_pairs || []).length} ·
      View Diversity: <strong>${q.view_diversity_score}/100</strong>
      ${(q.warnings || []).map((w) => `<div style="margin-top:4px;">⚠ ${w}</div>`).join('')}
    </div>`;
});

$('btn-upload-reconstruct').addEventListener('click', async () => {
  const files = $('img-upload-input').files;
  if (!files || files.length < 2) return alert('Vui lòng chọn ít nhất 2 ảnh để tái tạo 3D.');
  const fd = new FormData();
  fd.append('model', $('img-model-select').value);
  fd.append('views', String(Math.min(files.length, 49)));
  fd.append('completion', $('img-completion-select').value);
  for (const f of files) fd.append('files', f);

  $('img-status-box').className = 'status-banner';
  $('img-status-box').textContent = `Đang tải lên ${files.length} ảnh & chạy COLMAP Pose + MVS...`;
  const res = await fetch('/api/reconstruct', { method: 'POST', body: fd }).then((r) => r.json());
  pollJob(
    res.job_id,
    (st) => {
      $('img-status-box').textContent = `[${st.stage}] ${st.message || ''}`;
      updateImageVisuals(st);
    },
    (st) => {
      state.currentImageJob = st;
      $('img-status-box').className = `status-banner ${st.fallback ? 'warn' : 'ok'}`;
      $('img-status-box').textContent = st.message || st.stage;
      updateImageVisuals(st);
      $('btn-img-open-viewer').disabled = false;
    }
  );
});

$('btn-load-fallback').addEventListener('click', () => {
  loadAssetInViewer({
    title: 'DTU Fallback (CasMVSNet 3v)',
    glb: '/fallback/casmvsnet_3v.glb',
  });
  switchTab('viewer');
});

$('btn-img-open-viewer').addEventListener('click', () => {
  if (state.currentImageJob) openJobObjectInViewer(state.currentImageJob);
});

// ===================== TAB 3: VIDEO RECONSTRUCTION =====================
function renderVideoSession(sess) {
  state.videoSession = sess;
  state.videoSessionId = sess.session_id;
  const nFrames = sess.ingest?.num_frames || 0;

  if (sess.video_url) {
    const vp = $('vid-player');
    vp.src = sess.video_url;
    vp.style.display = 'block';
  }
  $('btn-vid-trim').disabled = false;
  $('btn-vid-detect').disabled = nFrames === 0;
  $('vid-frame-slider').disabled = nFrames === 0;
  $('vid-frame-slider').max = String(Math.max(0, nFrames - 1));

  const fidx = parseInt($('vid-frame-slider').value, 10) || 0;
  const showUrl = sess.detect_overlay_url || (sess.frame_urls ? sess.frame_urls[fidx] : null);
  if (showUrl) {
    const im = $('vid-detect-img');
    im.src = `${showUrl}?t=${Date.now()}`;
    im.style.display = 'block';
    $('vid-canvas-placeholder').style.display = 'none';
  }

  // Detected object badges
  const dets = sess.latest_detect?.detections || [];
  $('vid-det-badges').innerHTML = dets
    .map((d) => `
      <button class="btn ghost ${state.videoSelectedDetId === d.det_id ? 'active-toggle' : ''}" data-detid="${d.det_id}" style="padding:5px 9px;font-size:11.5px;">
        #${d.det_id} ${d.class_name} (${Math.round(d.confidence * 100)}%)
      </button>`)
    .join('');
  $('vid-det-badges').querySelectorAll('button').forEach((b) => {
    b.addEventListener('click', () => {
      state.videoSelectedDetId = parseInt(b.dataset.detid, 10);
      state.videoClickXY = null;
      $('vid-click-marker').style.display = 'none';
      $('btn-vid-track').disabled = false;
      $('vid-status-box').textContent = `Đã chọn vật thể #${state.videoSelectedDetId}. Nhấn "Track, Phân đoạn & Chọn Frame".`;
      renderVideoSession(state.videoSession);
    });
  });

  if (dets.length > 0 || state.videoClickXY) {
    $('btn-vid-track').disabled = false;
  }

  // Tracking & Segmentation previews + Camera Motion Analysis
  if (sess.tracking_preview_url || sess.segmentation_preview_url) {
    $('vid-previews-grid').style.display = 'grid';
    if (sess.tracking_preview_url) $('vid-track-preview').src = `${sess.tracking_preview_url}?t=${Date.now()}`;
    if (sess.segmentation_preview_url) $('vid-seg-preview').src = `${sess.segmentation_preview_url}?t=${Date.now()}`;
  }

  if (sess.camera_motion) {
    const cm = sess.camera_motion;
    const tr = sess.tracking || {};
    const warnHtml = (cm.warnings || []).map((w) => `<div style="margin-top:4px;color:#fcd34d;">⚠ ${w}</div>`).join('');
    $('vid-motion-box').innerHTML = `
      <div class="status-banner ${(cm.warnings || []).length ? 'warn' : 'ok'}">
        <strong>Motion & Tracking Analysis:</strong>
        Loại chuyển động: <code>${cm.motion_type}</code> ·
        Ước lượng góc quét: <strong>${cm.estimated_sweep_deg}°</strong> ·
        Tracking ổn định: <strong>${tr.tracking_stability_pct ?? '-'}%</strong>
        (${tr.tracked_frames ?? 0} tracked / ${tr.occluded_frames ?? 0} occluded / ${tr.lost_frames ?? 0} lost)
        ${tr.needs_reselect ? '<div style="color:#fca5a5;margin-top:4px;">⚠ Mất dấu nhiều frame — bạn có thể trượt thanh Frame tham chiếu và click chọn lại vật thể!</div>' : ''}
        ${warnHtml}
      </div>`;
  }

  // Smart Frame Selection gallery
  if (sess.selected_frames) {
    const sf = sess.selected_frames;
    state.videoFrameChecks = new Set(sf.selected_frame_indices || []);
    $('vid-frames-summary').textContent =
      `Đã tự động chọn ${sf.selected_count} / ${sf.frames.length} frame (loại ${sf.blurry_rejected_count} mờ, ${sf.duplicate_rejected_count} trùng lặp · nét TB ${sf.mean_selected_sharpness}). Click từng frame để thêm/bỏ thủ công:`;
    $('btn-vid-reselect').disabled = false;
    $('btn-vid-save-frames').disabled = false;
    $('btn-vid-reconstruct').disabled = sf.selected_count < 2;

    $('vid-frame-grid').innerHTML = (sf.frames || [])
      .map((f) => {
        const isSel = state.videoFrameChecks.has(f.frame_idx);
        const rej = f.reject_reason ? `<span class="badge warn">${f.reject_reason}</span>` : '';
        return `
          <div class="frame-card ${isSel ? 'selected' : ''} ${!f.object_mask_path ? 'rejected' : ''}" data-fidx="${f.frame_idx}">
            <img loading="lazy" src="/jobs/${sess.session_id}/working_frames/${f.filename}" alt="F${f.frame_idx}" />
            <div class="meta">
              <div><strong>F#${f.frame_idx}</strong> (${f.timestamp_sec}s) ${isSel ? '✅' : ''}</div>
              <div style="color:var(--muted);">Sharp: ${f.sharpness} · Q: ${f.quality_score}</div>
              ${rej}
            </div>
          </div>`;
      })
      .join('');

    $('vid-frame-grid').querySelectorAll('.frame-card').forEach((card) => {
      card.addEventListener('click', () => {
        if (card.classList.contains('rejected')) return;
        const fi = parseInt(card.dataset.fidx, 10);
        if (state.videoFrameChecks.has(fi)) {
          if (state.videoFrameChecks.size > 2) state.videoFrameChecks.delete(fi);
        } else {
          state.videoFrameChecks.add(fi);
        }
        card.classList.toggle('selected', state.videoFrameChecks.has(fi));
      });
    });
  }
}

$('btn-vid-upload').addEventListener('click', async () => {
  const file = $('vid-upload-input').files?.[0];
  if (!file) return alert('Chọn tệp video (.mp4/.mov/.avi) trước.');
  const fd = new FormData();
  fd.append('file', file);
  fd.append('start_sec', $('vid-start').value || '0');
  fd.append('end_sec', $('vid-end').value || '0');
  fd.append('sample_fps', $('vid-fps').value || '3');
  $('vid-status-box').className = 'status-banner';
  $('vid-status-box').textContent = 'Đang tải video lên và trích xuất working frames bằng FFmpeg...';
  const res = await fetch('/api/video/upload', { method: 'POST', body: fd }).then((r) => r.json());
  if (res.error) {
    $('vid-status-box').className = 'status-banner err';
    $('vid-status-box').textContent = res.error;
    return;
  }
  $('vid-status-box').className = 'status-banner ok';
  $('vid-status-box').textContent = `Đã trích ${res.ingest.num_frames} working frames (${res.ingest.video.width}×${res.ingest.video.height}, ${res.ingest.video.duration_sec}s). Nhấn "Phát hiện vật thể" hoặc click trực tiếp lên khung hình!`;
  renderVideoSession(res);
});

$('btn-vid-trim').addEventListener('click', async () => {
  if (!state.videoSessionId) return;
  const fd = new FormData();
  fd.append('start_sec', $('vid-start').value || '0');
  fd.append('end_sec', $('vid-end').value || '0');
  fd.append('sample_fps', $('vid-fps').value || '3');
  const res = await fetch(`/api/video/${state.videoSessionId}/trim`, { method: 'POST', body: fd }).then((r) => r.json());
  if (!res.error) renderVideoSession(res);
});

$('vid-frame-slider').addEventListener('input', () => {
  const idx = parseInt($('vid-frame-slider').value, 10) || 0;
  $('vid-frame-label').textContent = String(idx);
  if (state.videoSession?.frame_urls?.[idx]) {
    $('vid-detect-img').src = state.videoSession.frame_urls[idx];
  }
});

$('vid-target-k').addEventListener('input', () => { $('vid-target-k-val').textContent = $('vid-target-k').value; });

$('btn-vid-detect').addEventListener('click', async () => {
  if (!state.videoSessionId) return;
  const fd = new FormData();
  fd.append('frame_idx', $('vid-frame-slider').value || '0');
  $('vid-status-box').className = 'status-banner';
  $('vid-status-box').textContent = 'Đang chạy YOLOv8n-seg phát hiện đa vật thể trên GPU...';
  const res = await fetch(`/api/video/${state.videoSessionId}/detect`, { method: 'POST', body: fd }).then((r) => r.json());
  if (res.error) {
    $('vid-status-box').className = 'status-banner err';
    $('vid-status-box').textContent = res.error;
    return;
  }
  $('vid-status-box').className = 'status-banner ok';
  $('vid-status-box').textContent = `Phát hiện ${res.latest_detect.num_detections} vật thể. Click trực tiếp lên vật thể trong khung hình hoặc bấm badge bên trái!`;
  renderVideoSession(res);
});

// Direct click-to-select on video frame canvas
$('vid-detect-img').addEventListener('click', (ev) => {
  const rect = ev.target.getBoundingClientRect();
  const nx = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
  const ny = Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
  state.videoClickXY = [nx, ny];
  state.videoSelectedDetId = null;

  const wrapRect = $('vid-canvas-wrap').getBoundingClientRect();
  const mk = $('vid-click-marker');
  mk.style.left = `${ev.clientX - wrapRect.left}px`;
  mk.style.top = `${ev.clientY - wrapRect.top}px`;
  mk.style.display = 'block';

  $('btn-vid-track').disabled = false;
  $('vid-status-box').className = 'status-banner ok';
  $('vid-status-box').textContent = `Đã chấm tọa độ vật thể (${(nx * 100).toFixed(1)}%, ${(ny * 100).toFixed(1)}%). Nhấn "Track, Phân đoạn & Chọn Frame"!`;
});

$('btn-vid-track').addEventListener('click', async () => {
  if (!state.videoSessionId) return;
  const fd = new FormData();
  fd.append('frame_idx', $('vid-frame-slider').value || '0');
  fd.append('target_frames', $('vid-target-k').value || '12');
  if (state.videoSelectedDetId !== null) fd.append('det_id', String(state.videoSelectedDetId));
  if (state.videoClickXY) {
    fd.append('click_x', String(state.videoClickXY[0]));
    fd.append('click_y', String(state.videoClickXY[1]));
  }
  if ($('vid-text-query').value.trim()) fd.append('text_query', $('vid-text-query').value.trim());

  $('vid-status-box').className = 'status-banner';
  $('vid-status-box').textContent = 'Đang chạy Tracking (Persistent ID) → Segmentation → Camera Motion Analysis → Smart Keyframe Selection...';
  const res = await fetch(`/api/video/${state.videoSessionId}/track`, { method: 'POST', body: fd }).then((r) => r.json());
  if (res.error) {
    $('vid-status-box').className = 'status-banner err';
    $('vid-status-box').textContent = res.error;
    return;
  }
  $('vid-status-box').className = 'status-banner ok';
  $('vid-status-box').textContent = `Đã track & phân đoạn vật thể "${res.selection.class_name}" → chọn ${res.selected_frames.selected_count} frame tối ưu. Sẵn sàng tái tạo 3D!`;
  renderVideoSession(res);
});

$('btn-vid-reselect').addEventListener('click', async () => {
  if (!state.videoSessionId) return;
  const fd = new FormData();
  fd.append('mode', 'reselect');
  fd.append('target_frames', $('vid-target-k').value || '12');
  const res = await fetch(`/api/video/${state.videoSessionId}/frames`, { method: 'POST', body: fd }).then((r) => r.json());
  if (!res.error) renderVideoSession(res);
});

$('btn-vid-save-frames').addEventListener('click', async () => {
  if (!state.videoSessionId) return;
  const fd = new FormData();
  fd.append('mode', 'manual');
  fd.append('selected_indices', Array.from(state.videoFrameChecks).join(','));
  const res = await fetch(`/api/video/${state.videoSessionId}/frames`, { method: 'POST', body: fd }).then((r) => r.json());
  if (res.error) alert(res.error);
  else {
    $('vid-status-box').className = 'status-banner ok';
    $('vid-status-box').textContent = `Đã cập nhật danh sách thủ công: ${res.selected_frames.selected_count} frame.`;
    renderVideoSession(res);
  }
});

$('btn-vid-reconstruct').addEventListener('click', async () => {
  if (!state.videoSessionId) return;
  const fd = new FormData();
  fd.append('model', $('vid-model').value);
  fd.append('completion', $('vid-completion').value);
  $('vid-status-box').className = 'status-banner';
  $('vid-status-box').textContent = 'Đang chuyển các frame đã tách nền sang COLMAP + MVS Pipeline để dựng riêng vật thể 3D...';
  $('btn-vid-open-viewer').disabled = true;

  const res = await fetch(`/api/video/${state.videoSessionId}/reconstruct`, { method: 'POST', body: fd }).then((r) => r.json());
  if (res.error) {
    $('vid-status-box').className = 'status-banner err';
    $('vid-status-box').textContent = res.error;
    return;
  }
  pollJob(
    res.job_id,
    (st) => { $('vid-status-box').textContent = `[${st.stage}] ${st.message || ''}`; },
    (st) => {
      state.currentVideoJob = st;
      $('vid-status-box').className = `status-banner ${st.fallback ? 'warn' : 'ok'}`;
      $('vid-status-box').textContent = st.message || st.stage;
      $('btn-vid-open-viewer').disabled = false;
    }
  );
});

$('btn-vid-open-viewer').addEventListener('click', () => {
  if (state.currentVideoJob) openJobObjectInViewer(state.currentVideoJob);
});

// ===================== TAB 4: ANIMAL SHAPE COMPLETION =====================
async function loadAnimalSamples() {
  const res = await fetch('/api/animal/samples').then((r) => r.json());
  if (!res.ready) {
    $('animal-dataset-info').textContent = 'Dataset CV11-Animal3D-Synth-v1 đang được khởi tạo...';
    return;
  }
  $('animal-dataset-info').innerHTML = `
    <strong>${res.dataset_name}</strong> (${res.license}) ·
    Split tách cá thể: <code>Train ${res.split_counts.train}</code> / <code>Val ${res.split_counts.val}</code> / <code>Test ${res.split_counts.test}</code> ·
    Model: <span class="badge ${res.model_ready ? 'ok' : 'warn'}">${res.model_ready ? 'AnimalResUNet3D Ready' : 'Not Trained'}</span>`;

  const grid = $('animal-sample-grid');
  grid.innerHTML = (res.test_samples || [])
    .map((s) => `
      <div class="animal-card ${state.selectedAnimalId === s.individual_id ? 'active' : ''}" data-iid="${s.individual_id}">
        <img src="${s.partial_preview_url}" alt="${s.individual_id}" />
        <div class="info">
          <strong>${s.individual_id}</strong> <span class="badge ok">${s.species}</span>
          <div class="subtext">Thiếu ${s.partials?.[0]?.missing_surface_pct ?? '?'}% bề mặt</div>
        </div>
      </div>`)
    .join('');

  if (!state.selectedAnimalId && res.test_samples?.length) {
    state.selectedAnimalId = res.test_samples[0].individual_id;
    grid.querySelector('.animal-card')?.classList.add('active');
  }
  grid.querySelectorAll('.animal-card').forEach((card) => {
    card.addEventListener('click', () => {
      state.selectedAnimalId = card.dataset.iid;
      grid.querySelectorAll('.animal-card').forEach((c) => c.classList.toggle('active', c.dataset.iid === state.selectedAnimalId));
    });
  });

  const charts = [];
  if (res.visual_grid_url) charts.push(`<div class="vis-card"><img src="${res.visual_grid_url}" style="aspect-ratio:auto;object-fit:contain;" /><div class="cap">Before -> AI Completed -> 3-Zone Provenance vs Exact 3D GT</div></div>`);
  if (res.benchmark_chart_url) charts.push(`<div class="vis-card"><img src="${res.benchmark_chart_url}" style="aspect-ratio:auto;object-fit:contain;" /><div class="cap">Held-Out Test Benchmark (6 Required Metrics)</div></div>`);
  $('animal-charts-box').innerHTML = charts.join('');
}

function handleAnimalJobDone(st) {
  state.currentAnimalJob = st;
  $('animal-status-box').className = `status-banner ${st.stage === 'done' ? 'ok' : 'err'}`;
  $('animal-status-box').textContent = st.message || st.stage;
  $('animal-prov-box').innerHTML = renderProvenanceBar(st.provenance);

  const m6 = st.metrics?.animal_6_metrics;
  if (m6) {
    $('animal-6metrics-box').innerHTML = `
      <h3>Đánh giá định lượng trực tiếp trên mẫu Held-Out Test (6 chỉ số chuẩn)</h3>
      <table>
        <thead><tr><th>Chamfer Dist</th><th>F-score</th><th>3D IoU</th><th>Point-to-Surface</th><th>Missing-Region Acc</th><th>Observed Preservation</th></tr></thead>
        <tbody><tr>
          <td><strong>${m6.chamfer_dist}</strong></td>
          <td><strong>${m6.f_score}</strong></td>
          <td><strong>${m6.iou_3d}</strong></td>
          <td><strong>${m6.point_to_surface_dist}</strong></td>
          <td><strong style="color:#f5a623;">${(m6.missing_region_acc * 100).toFixed(1)}%</strong></td>
          <td><strong style="color:#2ad776;">${(m6.observed_preservation * 100).toFixed(1)}%</strong></td>
        </tr></tbody>
      </table>`;
  } else {
    $('animal-6metrics-box').innerHTML = '';
  }

  $('btn-animal-view-before').disabled = !st.before_glb_url;
  $('btn-animal-view-after').disabled = !st.glb_url;
  $('btn-animal-view-prov').disabled = !st.provenance_glb_url;
}

$('btn-animal-run-sample').addEventListener('click', async () => {
  if (!state.selectedAnimalId) return alert('Chọn một mẫu Test Animal trước.');
  const fd = new FormData();
  fd.append('individual_id', state.selectedAnimalId);
  fd.append('partial_idx', $('animal-partial-idx').value);
  $('animal-status-box').className = 'status-banner';
  $('animal-status-box').textContent = `Đang chạy AnimalResUNet3D trên ${state.selectedAnimalId}...`;
  const res = await fetch('/api/animal/complete_sample', { method: 'POST', body: fd }).then((r) => r.json());
  if (res.error) {
    $('animal-status-box').className = 'status-banner err';
    $('animal-status-box').textContent = res.error;
    return;
  }
  pollJob(res.job_id, (st) => { $('animal-status-box').textContent = `[${st.stage}] ${st.message}`; }, handleAnimalJobDone);
});

$('btn-animal-upload').addEventListener('click', async () => {
  const file = $('animal-upload-file').files?.[0];
  if (!file) return alert('Chọn tệp .ply / .obj động vật chưa hoàn chỉnh.');
  const fd = new FormData();
  fd.append('species', $('animal-upload-species').value);
  fd.append('file', file);
  $('animal-status-box').className = 'status-banner';
  $('animal-status-box').textContent = 'Đang voxel hóa & chạy AnimalResUNet3D...';
  const res = await fetch('/api/animal/complete_upload', { method: 'POST', body: fd }).then((r) => r.json());
  if (res.error) {
    $('animal-status-box').className = 'status-banner err';
    $('animal-status-box').textContent = res.error;
    return;
  }
  pollJob(res.job_id, (st) => { $('animal-status-box').textContent = `[${st.stage}] ${st.message}`; }, handleAnimalJobDone);
});

$('btn-animal-view-before').addEventListener('click', () => {
  if (state.currentAnimalJob) openJobObjectInViewer(state.currentAnimalJob, 'before');
});
$('btn-animal-view-after').addEventListener('click', () => {
  if (state.currentAnimalJob) openJobObjectInViewer(state.currentAnimalJob, 'mesh');
});
$('btn-animal-view-prov').addEventListener('click', () => {
  if (state.currentAnimalJob) openJobObjectInViewer(state.currentAnimalJob, 'provenance');
});

// ===================== TAB 5: THREE.JS WEBGL 3D MODEL VIEWER =====================
let renderer, scene, camera, controls, currentRoot, hemiLight, dirLight1, dirLight2;
const gltfLoader = new GLTFLoader();

function ensureViewerInit() {
  if (renderer) return;
  const container = $('viewer-canvas-container');
  scene = new THREE.Scene();
  scene.background = new THREE.Color($('vw-bg-select')?.value || '#0b1120');

  camera = new THREE.PerspectiveCamera(42, Math.max(1, container.clientWidth) / Math.max(1, container.clientHeight), 0.01, 100);
  camera.position.set(2.1, 1.35, 2.35);

  renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(container.clientWidth, container.clientHeight);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  container.appendChild(renderer.domElement);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.autoRotate = state.autoRotate;
  controls.autoRotateSpeed = 1.4;

  hemiLight = new THREE.HemisphereLight(0xffffff, 0x334155, 1.35);
  scene.add(hemiLight);
  dirLight1 = new THREE.DirectionalLight(0xffffff, 1.35);
  dirLight1.position.set(3, 5, 4);
  scene.add(dirLight1);
  dirLight2 = new THREE.DirectionalLight(0x93c5fd, 0.75);
  dirLight2.position.set(-4, -2, -3);
  scene.add(dirLight2);

  const grid = new THREE.GridHelper(3.0, 12, 0x334155, 0x1e293b);
  grid.position.y = -1.05;
  scene.add(grid);

  window.addEventListener('resize', resizeViewer);
  const animate = () => {
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
  };
  animate();

  // Load initial fallback preview
  loadCurrentViewerMode();
}

function resizeViewer() {
  if (!renderer) return;
  const c = $('viewer-canvas-container');
  const w = Math.max(300, c.clientWidth);
  const h = Math.max(300, c.clientHeight);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
}

function applyMaterialFlags() {
  if (!currentRoot) return;
  currentRoot.traverse((obj) => {
    if (obj.isMesh && obj.material) {
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      mats.forEach((m) => {
        m.wireframe = state.wireframe;
        m.side = THREE.DoubleSide;
        m.needsUpdate = true;
      });
    }
    if (obj.isPoints && obj.material) {
      obj.material.size = 0.018;
      obj.material.sizeAttenuation = true;
      obj.material.vertexColors = true;
      obj.material.needsUpdate = true;
    }
  });
}

function loadUrlIntoScene(url, label) {
  ensureViewerInit();
  $('viewer-hud').textContent = `Đang tải: ${label}...`;
  if (currentRoot) {
    scene.remove(currentRoot);
    currentRoot = null;
  }
  gltfLoader.load(
    `${url}${url.includes('?') ? '&' : '?'}t=${Date.now()}`,
    (gltf) => {
      currentRoot = gltf.scene;
      // Auto-center & normalize bounding box
      const box = new THREE.Box3().setFromObject(currentRoot);
      const size = box.getSize(new THREE.Vector3());
      const center = box.getCenter(new THREE.Vector3());
      const maxDim = Math.max(size.x, size.y, size.z, 1e-4);
      const scale = 1.9 / maxDim;
      currentRoot.scale.setScalar(scale);
      currentRoot.position.sub(center.multiplyScalar(scale));
      scene.add(currentRoot);
      applyMaterialFlags();
      $('viewer-hud').textContent = `${label} · Mode: ${state.viewerMode.toUpperCase()}${state.wireframe ? ' + WIREFRAME' : ''}`;
    },
    undefined,
    (err) => {
      $('viewer-hud').textContent = `Lỗi tải 3D (${url}): ${err?.message || err}`;
    }
  );
}

function loadCurrentViewerMode() {
  const a = state.viewerAsset;
  let url = a.glb;
  if (state.viewerMode === 'provenance' && a.provenance_glb) url = a.provenance_glb;
  else if (state.viewerMode === 'before' && a.before_glb) url = a.before_glb;
  else if (state.viewerMode === 'pcd' && a.pcd_glb) url = a.pcd_glb;

  document.querySelectorAll('[data-vmode]').forEach((b) => {
    b.classList.toggle('active-toggle', b.dataset.vmode === state.viewerMode);
  });
  $('btn-mode-prov').disabled = !a.provenance_glb;
  $('btn-mode-before').disabled = !a.before_glb;
  $('btn-mode-pcd').disabled = !a.pcd_glb;

  const setDl = (id, href) => {
    const el = $(id);
    if (href) { el.href = href; el.style.display = 'inline-flex'; }
    else { el.style.display = 'none'; }
  };
  setDl('dl-glb', a.glb);
  setDl('dl-obj', a.obj);
  setDl('dl-ply', a.ply);
  setDl('dl-prov', a.provenance_glb);
  setDl('dl-pcd', a.pcd_glb);

  $('viewer-prov-legend').innerHTML = renderProvenanceBar(a.provenance);
  if (url) loadUrlIntoScene(url, a.title);
}

function loadAssetInViewer(asset, mode = 'mesh') {
  state.viewerAsset = {
    title: asset.title || '3D Model',
    glb: asset.glb || null,
    provenance_glb: asset.provenance_glb || null,
    before_glb: asset.before_glb || null,
    pcd_glb: asset.pcd_glb || null,
    obj: asset.obj || null,
    ply: asset.ply || null,
    provenance: asset.provenance || null,
  };
  state.viewerMode = mode;
  loadCurrentViewerMode();
}

function openJobObjectInViewer(st, mode = 'mesh') {
  const ex = st.exports || {};
  loadAssetInViewer(
    {
      title: st.title || `Job ${st.job_id}`,
      glb: st.glb_url || ex.glb,
      provenance_glb: st.provenance_glb_url || ex.provenance_glb,
      before_glb: st.before_glb_url || ex.before_glb,
      pcd_glb: st.pcd_glb_url || ex.pcd_glb,
      obj: st.obj_url || ex.obj,
      ply: st.ply_url || ex.ply,
      provenance: st.provenance || st.metrics?.provenance || null,
    },
    mode
  );
  switchTab('viewer');
}

window.__openJobInViewer = async (jobId) => {
  const st = await fetch(`/api/jobs/${jobId}`).then((r) => r.json());
  openJobObjectInViewer(st, 'mesh');
};

document.querySelectorAll('[data-vmode]').forEach((btn) => {
  btn.addEventListener('click', () => {
    state.viewerMode = btn.dataset.vmode;
    loadCurrentViewerMode();
  });
});

$('btn-toggle-wire').addEventListener('click', () => {
  state.wireframe = !state.wireframe;
  $('btn-toggle-wire').textContent = `Wireframe: ${state.wireframe ? 'ON' : 'OFF'}`;
  $('btn-toggle-wire').classList.toggle('active-toggle', state.wireframe);
  applyMaterialFlags();
});

$('btn-toggle-rot').addEventListener('click', () => {
  state.autoRotate = !state.autoRotate;
  $('btn-toggle-rot').textContent = `Auto-Rotate: ${state.autoRotate ? 'ON' : 'OFF'}`;
  if (controls) controls.autoRotate = state.autoRotate;
});

$('btn-reset-cam').addEventListener('click', () => {
  if (camera && controls) {
    camera.position.set(2.1, 1.35, 2.35);
    controls.target.set(0, 0, 0);
    controls.update();
  }
});

$('vw-bg-select').addEventListener('change', (e) => {
  if (scene) scene.background = new THREE.Color(e.target.value);
});

$('vw-light-slider').addEventListener('input', (e) => {
  const v = parseFloat(e.target.value);
  if (hemiLight) hemiLight.intensity = v;
  if (dirLight1) dirLight1.intensity = v;
});

$('btn-vw-fb-cas3').addEventListener('click', () => loadAssetInViewer({ title: 'DTU Fallback CasMVSNet 3v', glb: '/fallback/casmvsnet_3v.glb' }));
$('btn-vw-fb-cas5').addEventListener('click', () => loadAssetInViewer({ title: 'DTU Fallback CasMVSNet 5v', glb: '/fallback/casmvsnet_5v.glb' }));
$('btn-vw-fb-mvs3').addEventListener('click', () => loadAssetInViewer({ title: 'DTU Fallback MVSNet 3v', glb: '/fallback/mvsnet_3v.glb' }));

// ===================== TAB 6: TRAINING MONITOR & BENCHMARKS =====================
async function refreshMonitor() {
  const [logs, exps] = await Promise.all([
    fetch('/api/training/logs').then((r) => r.json()),
    fetch('/api/experiments').then((r) => r.json()),
  ]);

  $('mon-charts-grid').innerHTML = (logs.charts || [])
    .map((c) => `<div class="vis-card"><img src="${c.url}?t=${Date.now()}" style="aspect-ratio:auto;object-fit:contain;" /><div class="cap">${c.name}</div></div>`)
    .join('') || '<div class="subtext">Chưa có biểu đồ benchmark.</div>';

  $('mon-animal-train').innerHTML = (logs.animal_training || [])
    .map((r) => `<tr><td>${r.epoch}</td><td>${r.train_loss}</td><td>${r.train_iou}</td><td>${r.val_loss}</td><td><strong>${r.val_iou}</strong></td><td>${r.val_missing_recall}</td><td>${r.vram_peak_gb} GB</td></tr>`)
    .join('') || '<tr><td colspan="7">Chưa có log train AnimalResUNet3D.</td></tr>';

  $('mon-mvsnet-train').innerHTML = (logs.mvsnet_training || [])
    .map((r) => `<tr><td>${r.epoch}</td><td>${r.train_loss}</td><td>${r.train_mae_mm}</td><td>${r.val_loss}</td><td><strong>${r.val_mae_mm}</strong></td><td>${r.vram_peak_gb} GB</td><td>${r.epoch_sec}s</td></tr>`)
    .join('') || '<tr><td colspan="7">Chưa có log train MVSNetClassic.</td></tr>';

  $('mon-dtu-bench').innerHTML = (logs.dtu_benchmark || [])
    .map((r) => `<tr><td>${r.scene}</td><td><strong>${r.model}</strong></td><td>${r.views}</td><td>${r.sampling}</td><td>${r.accuracy_mm}</td><td>${r.completeness_mm}</td><td><strong>${r.overall_chamfer_mm}</strong></td><td>${r.vram_peak_gb}</td></tr>`)
    .join('') || '<tr><td colspan="8">Đang chờ benchmark DTU...</td></tr>';

  $('mon-animal-bench').innerHTML = (logs.animal_benchmark || [])
    .map((r) => `<tr><td>${r.individual_id}</td><td><strong>${r.method}</strong></td><td>${r.chamfer_dist}</td><td>${r.f_score}</td><td><strong>${r.iou_3d}</strong></td><td>${r.point_to_surface_dist}</td><td>${r.missing_region_acc}</td><td>${r.observed_preservation}</td></tr>`)
    .join('') || '<tr><td colspan="8">Đang chờ benchmark Animal...</td></tr>';

  $('mon-exp-registry').innerHTML = (exps.experiments || [])
    .map((e) => `<tr>
      <td>${e.timestamp}</td>
      <td><span class="badge">${e.branch}</span></td>
      <td><strong>${e.model}</strong></td>
      <td><code>${e.code_commit}</code></td>
      <td>${e.dataset}<br/><small style="color:var(--muted);">${e.split}</small></td>
      <td>${e.vram_peak_gb ?? '-'} GB</td>
      <td><code>${JSON.stringify(e.metrics)}</code></td>
    </tr>`)
    .join('') || '<tr><td colspan="7">Chưa có bản ghi Experiment Registry.</td></tr>';
}

$('btn-refresh-monitor').addEventListener('click', refreshMonitor);

// ===================== BOOTSTRAP =====================
refreshDashboard();
initDTUScans();
setInterval(() => {
  if (state.activeTab === 'dashboard') refreshDashboard();
}, 8000);
