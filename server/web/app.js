(() => {
  "use strict";

  const TOF_LABELS = ["Низ", "Перед", "Лево", "Право", "Зад"];
  const ESC = {
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  };

  const $ = (id) => document.getElementById(id);
  let lastState = null;
  let lastStateTime = 0;
  let busy = false;
  let lastVideoId = null;
  let lastVideoAt = 0;
  let flashTimer = null;

  function esc(value) {
    return String(value ?? "").replace(/[&<>"']/g, (ch) => ESC[ch]);
  }

  function statusClass(status) {
    switch (status) {
      case "SERVER_GUIDED":
        return "green";
      case "AUTONOMOUS":
      case "LAND":
        return "amber";
      case "ARMING":
        return "cyan";
      case "ESTOP":
      case "ERROR":
        return "red";
      default:
        return "gray";
    }
  }

  function setConn(ok) {
    const el = $("conn");
    el.textContent = ok ? "связь" : "нет связи";
    el.className = ok ? "pill pill-ok" : "pill pill-bad";
  }

  function flash(message, bad) {
    const el = $("flash");
    el.textContent = message;
    el.className = "flash " + (bad ? "err" : "ok");
    clearTimeout(flashTimer);
    flashTimer = setTimeout(() => {
      el.textContent = "";
      el.className = "flash";
    }, 3000);
  }

  function videoDrone(state) {
    const drones = state.drones || [];
    if (state.selected_drone_id != null) {
      const selected = drones.find((d) => d.drone_id === state.selected_drone_id);
      if (selected) return selected;
    }
    if (state.active_tracker_id != null) {
      const tracker = drones.find((d) => d.drone_id === state.active_tracker_id);
      if (tracker) return tracker;
    }
    return drones.length ? drones[0] : null;
  }

  function renderFleet(state) {
    const fleet = $("fleet");
    const drones = state.drones || [];
    $("fleet-count").textContent = `${drones.length} шт.`;
    if (!drones.length) {
      fleet.innerHTML = '<div class="muted">Нет бортов — ожидание телеметрии…</div>';
      return;
    }
    fleet.innerHTML = drones.map((d) => {
      const cls = statusClass(d.status);
      const battery = d.battery_mv > 0 ? `${(d.battery_mv / 1000).toFixed(2)} В` : "—";
      const altitude = d.altitude_m != null ? `${d.altitude_m.toFixed(2)} м` : "—";
      const link = d.link_age_ms != null ? `${Math.round(d.link_age_ms)} мс` : "—";
      const flags = [];
      if (d.target_found) flags.push("⚠ ВООРУЖЁННАЯ ЦЕЛЬ");
      if (d.assessment_non_threat) flags.push(`ASSESS: ${d.assessment_state}`);
      else if (d.assessment_state && d.assessment_state !== "unknown") flags.push(`ASSESS: ${d.assessment_state}`);
      if (d.tracking) flags.push("трекер");
      if (d.lost) flags.push("LOST");
      if (d.force_autonomous) flags.push("автоном");
      return `<div class="drone-card ${d.selected ? "selected" : ""}">
        <div class="drone-top">
          <span class="drone-id">#${d.drone_id}</span>
          <span class="badge badge-${cls}">${esc(d.status)}</span>
          <span class="muted">${esc(d.ip || "")}</span>
        </div>
        <div class="drone-metrics">
          <span>🔋 ${battery}</span>
          <span>↕ ${altitude}</span>
          <span>⟳ ${Math.round(d.yaw_deg)}°</span>
          <span>${Number(d.video_fps).toFixed(1)} fps</span>
          <span>🔗 ${link}</span>
        </div>
        <div class="drone-meta muted">${esc(d.role)} · ${esc(d.phase)}${flags.length ? " · " + flags.map(esc).join(" · ") : ""}</div>
        <div class="drone-actions">
          <button class="btn" data-action="select" data-drone="${d.drone_id}">Выбрать</button>
          <button class="btn" data-action="arm_drone" data-drone="${d.drone_id}">ARM</button>
          <button class="btn" data-action="disarm_drone" data-drone="${d.drone_id}">DISARM</button>
          <button class="btn" data-action="land_drone" data-drone="${d.drone_id}">LAND</button>
        </div>
      </div>`;
    }).join("");
  }

  function renderVideo(state) {
    const drone = videoDrone(state);
    const img = $("video");
    const empty = $("video-empty");
    const stale = $("video-stale");
    $("video-title").textContent = drone ? `— борт #${drone.drone_id}` : "—";
    const localDelay = Number(drone ? drone.video_latency_ms : NaN);
    const delayText = Number.isFinite(localDelay)
      ? ` · задержка ${(localDelay / 1000).toFixed(2)} с` : "";
    $("video-fps").textContent = drone
      ? `${Number(drone.video_fps).toFixed(1)} fps${delayText}` : "";
    if (!drone) {
      img.classList.remove("live");
      stale.classList.add("hidden");
      empty.classList.remove("hidden");
      empty.textContent = "нет бортов";
      lastVideoId = null;
      return;
    }
    if (!drone.has_frame && !drone.has_stale_frame) {
      img.classList.remove("live");
      stale.classList.add("hidden");
      empty.classList.remove("hidden");
      empty.textContent = "нет кадров";
      lastVideoId = null;
      return;
    }
    empty.classList.add("hidden");
    img.classList.add("live");
    if (!drone.has_frame) {
      // Keep the last received picture on screen instead of flashing black.
      stale.classList.remove("hidden");
      return;
    }
    stale.classList.add("hidden");
    const now = performance.now();
    if (lastVideoId !== drone.drone_id || now - lastVideoAt > 250) {
      lastVideoId = drone.drone_id;
      lastVideoAt = now;
      img.src = `/api/frame/${drone.drone_id}.jpg?t=${Date.now()}`;
    }
  }

  function renderTof(state) {
    const drone = videoDrone(state);
    const el = $("tof");
    if (!drone) {
      el.innerHTML = "";
      $("detect").textContent = "";
      return;
    }
    const values = drone.tof_mm || [];
    el.innerHTML = TOF_LABELS.map((label, index) => {
      const mm = values[index];
      const ok = mm != null && mm >= 0 && mm !== 65535;
      const text = ok ? (mm >= 1000 ? `${(mm / 1000).toFixed(2)} м` : `${mm} мм`) : "—";
      const pct = ok ? Math.min(100, (mm / 4000) * 100) : 0;
      return `<div class="tof-item">
        <div class="tof-label">${label}</div>
        <div class="tof-val">${text}</div>
        <div class="tof-bar"><i style="width:${pct.toFixed(0)}%"></i></div>
      </div>`;
    }).join("");
    const labels = { weapon: "ОРУЖИЕ", drone_charge: "ДРОН С ЗАРЯДОМ", armed: "ВООРУЖЁН" };
    const detLabel = labels[drone.detection_label] || drone.detection_label || "ЦЕЛЬ";
    $("detect").textContent = drone.target_found
      ? `Цель (${detLabel}): уверенность ${(Number(drone.detection_confidence) * 100).toFixed(0)}%, дистанция ${drone.detection_distance_mm || "—"} мм`
      : (drone.assessment_non_threat ? `ASSESS: ${drone.assessment_state}` : "Цель не обнаружена");
  }

  function renderThreat(state) {
    const threats = state.threats || [];
    const level = state.threat_level || "none";
    const pill = $("threat-pill");
    const banner = $("threat-banner");
    const text = $("threat-text");
    const videoBox = $("video-box");
    const videoAlert = $("video-alert");
    if (threats.length) {
      const top = threats.slice().sort((a, b) =>
        Number(b.confidence || 0) - Number(a.confidence || 0))[0];
      const conf = Math.round(Number(top.confidence || 0) * 100);
      const dist = top.distance_mm ? ` · ${top.distance_mm} мм` : "";
      const rawLabel = String(top.label || "").toLowerCase();
      const label = rawLabel.includes("weapon") || rawLabel === "shape"
        ? "ВООРУЖЁННАЯ ЦЕЛЬ" : "ЦЕЛЬ";
      pill.textContent = `⚠ УГРОЗА: ${label}`;
      pill.className = "pill pill-bad threat-pulse";
      banner.classList.remove("hidden");
      text.textContent = `ОПАСНОСТЬ: ${label} — борт #${top.drone_id} · уверенность ${conf}%${dist}`;
      videoBox.classList.add("threat");
      videoAlert.classList.remove("hidden");
      videoAlert.textContent = `⚠ ${label} · ${conf}%`;
    } else if (level === "medium") {
      pill.textContent = "ОБЩАЯ ЦЕЛЬ РОЯ";
      pill.className = "pill pill-warn threat-pulse";
      banner.classList.remove("hidden");
      const src = state.shared_contact && state.shared_contact.source;
      text.textContent = `ЦЕЛЬ ВИДИТ СОСЕДНИЙ БОРТ${src ? ` #${src}` : ""}`;
      videoBox.classList.remove("threat");
      videoAlert.classList.add("hidden");
    } else {
      pill.textContent = "УГРОЗ НЕТ";
      pill.className = "pill pill-ok";
      banner.classList.add("hidden");
      videoBox.classList.remove("threat");
      videoAlert.classList.add("hidden");
    }
  }

  function drawMap(state) {
    const canvas = $("map-canvas");
    const box = canvas.getBoundingClientRect();
    const width = Math.max(240, Math.floor(box.width || 400));
    const height = Math.max(220, Math.floor(box.height || 320));
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(width * dpr) ||
        canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const map = state.map || {};
    const summary = map.summary || {};
    $("map-info").textContent = map.enabled
      ? `${summary.known_cells ?? 0} клеток · ${Number(summary.known_area_m2 ?? 0).toFixed(1)} м²`
      : "выключена";
    if (!map.enabled) {
      ctx.fillStyle = "#6f8094";
      ctx.font = "13px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Карта отключена", width / 2, height / 2);
      return;
    }
    const cellM = Number(map.cell_m) || 0.5;
    const cells = (map.cells || []).map((c) => ({
      x: Math.floor(c.x / cellM),
      y: Math.floor(c.y / cellM),
      kind: c.kind,
    }));
    const poses = [];
    for (const [id, pos] of Object.entries(map.poses || {})) {
      poses.push({ id: Number(id), x: pos[0] / cellM, y: pos[1] / cellM });
    }
    const opps = (state.opponents || []).map((o) => ({
      id: o.id,
      flags: Number(o.flags || 0),
      x: o.x / cellM,
      y: o.y / cellM,
    }));
    const points = (map.points || []).map((p) => ({
      x: p.x / cellM,
      y: p.y / cellM,
      range_m: Number(p.range_m || 0),
      confidence: Number(p.confidence || 0),
      label: p.label || "цель",
      age_s: Number(p.age_s || 0),
      drone_id: p.drone_id,
    }));
    if (!cells.length && !poses.length && !opps.length && !points.length) {
      ctx.fillStyle = "#6f8094";
      ctx.font = "13px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Ожидание данных карты…", width / 2, height / 2);
      return;
    }

    const xs = cells.map((c) => c.x).concat(poses.map((p) => p.x), opps.map((o) => o.x), points.map((p) => p.x));
    const ys = cells.map((c) => c.y).concat(poses.map((p) => p.y), opps.map((o) => o.y), points.map((p) => p.y));
    const minX = Math.min(...xs) - 1;
    const maxX = Math.max(...xs) + 1;
    const minY = Math.min(...ys) - 1;
    const maxY = Math.max(...ys) + 1;
    const pad = 12;
    const plotW = width - pad * 2;
    const plotH = height - pad * 2;
    const spanX = Math.max(1, maxX - minX + 1);
    const spanY = Math.max(1, maxY - minY + 1);
    const scale = Math.min(plotW / spanX, plotH / spanY);
    const ox = pad + (plotW - spanX * scale) / 2;
    const oy = pad + (plotH - spanY * scale) / 2;
    const px = (gx) => ox + (gx - minX + 0.5) * scale;
    const py = (gy) => oy + spanY * scale - (gy - minY + 0.5) * scale;

    const half = Math.max(1.5, scale * 0.42);
    for (const cell of cells) {
      const cx = px(cell.x);
      const cy = py(cell.y);
      ctx.fillStyle = cell.kind === "wall" ? "#ff9f43" : "#34573a";
      ctx.fillRect(cx - half, cy - half, half * 2, half * 2);
    }

    for (const pose of poses) {
      const drone = (state.drones || []).find((d) => d.drone_id === pose.id);
      const color = drone && drone.selected ? "#ffd54f" : "#39d98a";
      const cx = px(pose.x);
      const cy = py(pose.y);
      ctx.beginPath();
      ctx.arc(cx, cy, 5, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      if (drone) {
        const psi = (Number(drone.yaw_deg) || 0) * Math.PI / 180;
        const reach = Math.max(10, scale * 0.8);
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx + Math.cos(psi) * reach, cy + Math.sin(psi) * reach);
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.fillStyle = color;
        ctx.font = "10px monospace";
        ctx.textAlign = "left";
        ctx.fillText(`d${pose.id}`, cx + 7, cy - 6);
      }
    }

    for (const opp of opps) {
      const cx = px(opp.x);
      const cy = py(opp.y);
      ctx.fillStyle = (opp.flags & 1) ? "#ef5350"
        : (opp.flags & 2) ? "#ffb74d" : "#9e9e9e";
      ctx.beginPath();
      ctx.moveTo(cx, cy - 7);
      ctx.lineTo(cx + 6, cy + 5);
      ctx.lineTo(cx - 6, cy + 5);
      ctx.closePath();
      ctx.fill();
      ctx.font = "10px monospace";
      ctx.textAlign = "left";
      ctx.fillText(`E${opp.id}`, cx + 8, cy + 4);
    }

    for (const point of points) {
      const cx = px(point.x);
      const cy = py(point.y);
      const alpha = Math.max(0.35, 1 - point.age_s / 8);
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = "#ef5350";
      ctx.fillStyle = "#ef5350";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(cx, cy, 6, 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(cx - 9, cy); ctx.lineTo(cx + 9, cy);
      ctx.moveTo(cx, cy - 9); ctx.lineTo(cx, cy + 9);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(cx, cy, 2, 0, Math.PI * 2);
      ctx.fill();
      ctx.font = "10px monospace";
      ctx.textAlign = "left";
      ctx.fillText(`${esc(point.label)} ${point.range_m.toFixed(1)}м`, cx + 9, cy - 7);
      ctx.globalAlpha = 1;
    }
  }

  function renderCsi(state) {
    const csi = state.csi || {};
    const summary = csi.summary || {};
    const badge = $("csi-state");
    if (!summary.enabled) {
      badge.textContent = "ВЫКЛ";
      badge.className = "pill pill-idle";
    } else if (summary.motion) {
      badge.textContent = "ДВИЖЕНИЕ";
      badge.className = "pill pill-bad";
    } else if (summary.presence) {
      badge.textContent = "ПРИСУТСТВИЕ";
      badge.className = "pill pill-warn";
    } else {
      badge.textContent = "ТИШИНА";
      badge.className = "pill pill-ok";
    }
    const stats = [
      `линков: <b>${summary.links ?? 0}</b>`,
      `активных: <b>${summary.active_links ?? 0}</b>`,
      `пакетов: <b>${summary.packets ?? 0}</b>`,
      `score: <b>${Number(summary.max_score ?? 0).toFixed(3)}</b> / ${Number(summary.threshold ?? 0).toFixed(2)}`,
    ];
    $("csi-stats").innerHTML = stats
      .map((text) => `<span class="csi-stat">${text}</span>`).join("");
    const body = $("csi-body");
    const links = csi.links || [];
    if (!links.length) {
      body.innerHTML = '<tr><td colspan="7" class="muted">нет линков CSI — ждём борта с CSI</td></tr>';
      return;
    }
    body.innerHTML = links.map((link) => {
      const mac = link.tx_mac || "";
      const short = mac.length > 8 ? `${mac.slice(0, 4)}…${mac.slice(-4)}` : mac;
      const age = link.last_seen_age_s != null
        ? `${Number(link.last_seen_age_s).toFixed(2)} с` : "—";
      return `<tr class="${link.motion ? "motion" : ""}">
        <td>${link.rx_id}</td>
        <td title="${esc(mac)}">${esc(short)}</td>
        <td>${Number(link.score).toFixed(3)}</td>
        <td>${Number(link.peak_hz).toFixed(1)}</td>
        <td>${Number(link.sample_hz).toFixed(0)} Гц</td>
        <td>${link.rssi_dbm} dBm</td>
        <td>${age}</td>
      </tr>`;
    }).join("");
  }

  function renderEvents(state) {
    const el = $("events");
    const events = (state.events || []).slice().reverse();
    if (!events.length) {
      el.innerHTML = '<div class="muted">событий пока нет</div>';
      return;
    }
    el.innerHTML = events.map((event) => {
      const time = new Date((event.t || 0) * 1000).toLocaleTimeString("ru-RU");
      return `<div class="event-row">
        <span class="event-t">${time}</span>
        <span class="event-kind ${esc(event.kind || "")}">${esc(event.kind || "")}</span>
        <span>${esc(event.text || "")}</span>
      </div>`;
    }).join("");
  }

  function render(state) {
    renderFleet(state);
    renderVideo(state);
    renderThreat(state);
    renderTof(state);
    drawMap(state);
    renderCsi(state);
    renderEvents(state);
    if (state.wall_time) {
      $("clock").textContent = new Date(state.wall_time * 1000).toLocaleTimeString("ru-RU");
    }
  }

  async function sendControl(action, droneId) {
    const payload = { action };
    if (droneId !== undefined && droneId !== null && droneId !== "") {
      payload.drone_id = Number(droneId);
    }
    try {
      const res = await fetch("/api/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => ({ error: "bad response" }));
      if (!res.ok || !data.ok) {
        throw new Error(data.error || `HTTP ${res.status}`);
      }
      const suffix = data.drone_id != null ? ` (борт ${data.drone_id})` : "";
      flash(`Команда выполнена: ${action}${suffix}`, false);
      refresh();
    } catch (err) {
      flash(`Ошибка: ${err.message}`, true);
    }
  }

  async function sendReinforce(label) {
    const drone = lastState ? videoDrone(lastState) : null;
    const payload = { label };
    if (drone) payload.drone_id = drone.drone_id;
    try {
      const res = await fetch("/api/reinforce", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => ({ error: "bad response" }));
      if (!res.ok || !data.ok) {
        throw new Error(data.error || `HTTP ${res.status}`);
      }
      const text = data.label === "weapon" ? "зафиксировано: ОРУЖИЕ" : "зафиксировано: НЕТ ОРУЖИЯ";
      flash(`Подкрепление — ${text} (борт ${data.drone_id}, кадр сохранён)`, false);
      refresh();
    } catch (err) {
      flash(`Ошибка подкрепления: ${err.message}`, true);
    }
  }

  document.addEventListener("click", (event) => {
    const reinforceBtn = event.target.closest("[data-reinforce]");
    if (reinforceBtn && !reinforceBtn.disabled) {
      sendReinforce(reinforceBtn.dataset.reinforce);
      return;
    }
    const button = event.target.closest("[data-action]");
    if (!button || button.disabled) return;
    sendControl(button.dataset.action, button.dataset.drone);
  });

  async function refresh() {
    if (busy) return;
    busy = true;
    try {
      const res = await fetch("/api/state", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const state = await res.json();
      lastState = state;
      lastStateTime = performance.now();
      setConn(true);
      render(state);
    } catch (err) {
      setConn(false);
    } finally {
      busy = false;
    }
  }

  window.addEventListener("resize", () => {
    if (lastState) drawMap(lastState);
  });

  setInterval(() => {
    if (!lastState || performance.now() - lastStateTime > 1500) {
      $("clock").textContent = new Date().toLocaleTimeString("ru-RU");
    }
  }, 1000);

  refresh();
  setInterval(refresh, 250);
})();
