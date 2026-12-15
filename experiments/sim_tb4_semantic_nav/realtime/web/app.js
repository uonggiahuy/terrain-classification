// Controls, robot camera, map and metrics. The 3D scene is in scene.js.
export const COLORS = ["#5fbf4a", "#f2c14e", "#4a90e2", "#c8643c"];  // grass, gravel, hard_surface, mulch
const CLASS_NAMES = { grass: "Cỏ", gravel: "Sỏi", hard_surface: "Mặt cứng", mulch: "Lớp phủ gỗ" };
const SCENARIOS = {
  road: ["Đường cứng", "Chỉ được đi trên đường bê tông, xung quanh là bãi cỏ."],
  trail: ["Lối sỏi", "Chỉ được đi trên lối sỏi trong rừng. Lớp phủ gỗ rất giống sỏi."],
  dusk: ["Trời tối", "Ánh sáng yếu. Đường thẳng tới đích bị chắn, robot phải đi vòng."],
};
const MODELS = {
  adaptive_ensemble: ["Adaptive Ensemble", "Dùng CNN, chỉ hỏi thêm các mô hình khác khi CNN không chắc."],
  cnn: ["CNN", "Mạng tích chập, xử lý trên GPU."],
  random_forest: ["Random Forest", "Dùng đặc trưng HSV, LBP và HOG."],
  svm: ["SVM", "Dùng đặc trưng HSV, LBP và HOG. Chậm hơn CNN."],
  knn: ["KNN", "Chậm nhất, bản đồ lớn dần theo từng nhịp dài."],
};
const $ = (id) => document.getElementById(id);
const num = (v, d = 1) => v == null ? "–" : v.toLocaleString("vi-VN", { minimumFractionDigits: d, maximumFractionDigits: d });

let scene = null, world = null, state = { busy: false, phase: "idle" };
let chosen = "road", goal = null, seen = -1, sending = false;

// ---------------------------------------------------------------- controls
function radios(box, entries, pick) {
  box.replaceChildren(...entries.map(([key, text]) => {
    const b = document.createElement("button");
    Object.assign(b, { type: "button", textContent: text, onclick: () => pick(key) });
    b.dataset.key = key; b.setAttribute("role", "radio");
    return b;
  }));
}
const mark = (box, key) => box.querySelectorAll("button").forEach((b) =>
  b.setAttribute("aria-checked", (b.dataset.key ?? b.dataset.cam) === key));

function classAt(x, y) {
  let k = world.base;
  for (const { rect: [x0, y0, x1, y1], index } of world.regions) if (x >= x0 && x < x1 && y >= y0 && y < y1) k = index;
  return k;
}

async function pickScenario(key) {
  chosen = key; mark($("scenarios"), key);
  $("scenario-note").textContent = SCENARIOS[key][1];
  world = await (await fetch(`api/scene?scenario=${key}`)).json();
  if (chosen !== key) return;
  $("legend").replaceChildren(...world.classes.map((name, i) => {
    const row = document.createElement("span"), dot = document.createElement("i");
    dot.style.background = COLORS[i]; row.append(dot, CLASS_NAMES[name] ?? name);
    if (i === world.free) row.className = "free";
    return row;
  }));
  setGoal(null);
  scene?.load(world);
}

function setGoal(point) {
  goal = point;
  const [x, y] = goal ?? [world.goal.x, world.goal.y], k = classAt(x, y), bad = k !== world.free;
  $("goal-text").textContent = `${goal ? "Tự chọn" : "Điểm B"} (${num(x)}; ${num(y)}) m`;
  $("goal-reset").hidden = !goal;
  $("goal-note").className = bad ? "note warn" : "note";
  $("goal-note").textContent = bad ? `Đích nằm trên ${CLASS_NAMES[world.classes[k]].toLowerCase()}, là vùng cấm. Robot có thể không tới được.`
    : "Bấm lên bản đồ nhỏ để chọn đích khác.";
  scene?.setGoal(x, y); drawMap();
}

async function post(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "X-Demo": "1" }, body: JSON.stringify(body ?? {}) });
  if (!r.ok) throw new Error((await r.json()).error);
}
$("go").onclick = async () => {
  if (sending) return;
  sending = true; $("go").disabled = true;
  try {
    if (state.busy) { await post("api/stop"); showStatus("starting", "Đang dừng robot..."); }
    else {
      seen = -1; scene?.reset();
      await post("api/start", { scenario: chosen, model: $("model").value, max_speed: +$("speed").value, goal });
    }
  } catch (e) { showStatus("error", e.message); }
  sending = false;
};
$("model").onchange = () => { $("model-note").textContent = MODELS[$("model").value][1]; };
$("speed").oninput = () => { $("speed-out").textContent = `${num(+$("speed").value, 2)} m/s`; };
$("goal-reset").onclick = () => setGoal(null);
$("overlay").onchange = () => scene?.showOverlay($("overlay").checked);
document.querySelectorAll("#cameras button").forEach((b) => {
  b.setAttribute("role", "radio");
  b.onclick = () => { scene?.setCamera(b.dataset.cam); mark($("cameras"), b.dataset.cam); };
});
$("map").onclick = (e) => {
  if (state.busy || !world) return;
  const r = $("map").getBoundingClientRect(), clamp = (v) => Math.min(9.5, Math.max(0.5, v));
  setGoal([clamp((e.clientX - r.left) / r.width * world.size), clamp((1 - (e.clientY - r.top) / r.height) * world.size)]);
};

// ---------------------------------------------------------------- robot camera
const cam = $("camera").getContext("2d");
function drawCamera(view) {
  const img = new Image();
  img.onload = () => {
    cam.drawImage(img, 0, 0);
    if (!view.labels) return;
    // Each 64 px patch is drawn as the 32 px wide centre that it alone stands for.
    const [far, near] = world.top_rows, cols = view.labels.length / 2;
    view.labels.forEach((k, i) => {
      const u = (i % cols) * world.stride + 16, top = i < cols ? Math.min(far, near) + 8 : Math.max(far, near) + 24;
      cam.fillStyle = COLORS[k] + "73"; cam.fillRect(u, top, 32, 32);
      cam.strokeStyle = "#ffffff8c"; cam.strokeRect(u + .5, top + .5, 31, 31);
    });
  };
  img.src = `data:image/jpeg;base64,${view.jpeg}`;
}

// ---------------------------------------------------------------- map
const map = $("map").getContext("2d");
function drawMap() {
  if (!world) return;
  const S = $("map").width, k = S / world.size, X = (x) => x * k, Y = (y) => S - y * k;
  map.clearRect(0, 0, S, S);
  map.globalAlpha = .22;
  map.fillStyle = COLORS[world.base]; map.fillRect(0, 0, S, S);
  for (const { rect: [x0, y0, x1, y1], index } of world.regions) {
    map.clearRect(X(x0), Y(y1), X(x1 - x0), X(y1 - y0));
    map.fillStyle = COLORS[index]; map.fillRect(X(x0), Y(y1), X(x1 - x0), X(y1 - y0));
  }
  map.globalAlpha = 1;
  const L = state.labels;
  if (L) {
    const n = Math.sqrt(L.length), c = S / n;
    L.forEach((v, i) => { if (v >= 0) { map.fillStyle = COLORS[v]; map.fillRect((i % n) * c, S - (Math.floor(i / n) + 1) * c, c + .5, c + .5); } });
  }
  const line = (pts, color, width, dash = []) => {
    if (!pts || pts.length < 2) return;
    map.beginPath(); pts.forEach(([x, y], i) => map[i ? "lineTo" : "moveTo"](X(x), Y(y)));
    map.setLineDash(dash); map.lineJoin = "round"; map.strokeStyle = color; map.lineWidth = width; map.stroke(); map.setLineDash([]);
  };
  line(state.track, "#ffffff", 9); line(state.track, "#12212d", 5);
  if (state.busy) line(state.plan, "#12212d", 4, [12, 9]);
  const dot = (x, y, text, color) => {
    map.beginPath(); map.arc(X(x), Y(y), 19, 0, 7); map.fillStyle = color; map.fill();
    map.lineWidth = 4; map.strokeStyle = "#fff"; map.stroke();
    map.fillStyle = "#fff"; map.font = "700 22px sans-serif"; map.textAlign = "center"; map.textBaseline = "middle"; map.fillText(text, X(x), Y(y) + 1);
  };
  dot(world.start.x, world.start.y, "A", "#2c8a4b");
  const [gx, gy] = goal ?? [world.goal.x, world.goal.y];
  dot(gx, gy, goal ? "" : "B", "#c0392b");
  if (state.pose && running === chosen) {
    const [x, y, yaw] = state.pose;
    map.save(); map.translate(X(x), Y(y)); map.rotate(-yaw);
    map.beginPath(); map.moveTo(24, 0); map.lineTo(-15, 15); map.lineTo(-8, 0); map.lineTo(-15, -15); map.closePath();
    map.fillStyle = "#12212d"; map.fill(); map.lineWidth = 4; map.strokeStyle = "#fff"; map.stroke(); map.restore();
  }
}

// ---------------------------------------------------------------- state
let running = null;  // scenario that the state on screen belongs to
function showStatus(phase, text) { $("status").dataset.phase = phase; $("status").lastElementChild.textContent = text; }

function showResult(r) {
  $("result").hidden = !r;
  if (!r) return;
  const rows = [["Cách đích khi dừng", `${num(r.final_distance_m, 2)} m`], ["Quãng đường", `${num(r.path_length_m, 1)} m`],
    ["Đi trong vùng cấm", `${num(r.forbidden_m, 2)} m`], ["Thời gian mô phỏng", `${num(r.time_s, 0)} s`], ["Số lần đặt đích", r.attempts]];
  if (r.map) rows.push(["Phần bản đồ đã quan sát", `${num(r.map.coverage * 100, 0)} %`], ["Ô nhận đúng trong phần đó", `${num(r.map.map_accuracy * 100, 0)} %`]);
  const dl = document.createElement("dl");
  for (const [a, b] of rows) { const dt = document.createElement("dt"), dd = document.createElement("dd"); dt.textContent = a; dd.textContent = b; dl.append(dt, dd); }
  $("result").replaceChildren(dl);
}

function apply(s) {
  state = s;
  $("options").disabled = s.busy; $("map").classList.toggle("locked", s.busy);
  $("go").textContent = s.busy ? "Dừng" : "Bắt đầu"; $("go").classList.toggle("stop", s.busy);
  if (!sending) $("go").disabled = false;
  showStatus(s.phase === "done" ? (s.result?.reached ? "good" : "bad") : s.phase, s.message);
  showResult(s.result);
  $("m-ms").textContent = s.latency_ms == null ? "–" : `${num(s.latency_ms, s.latency_ms < 20 ? 1 : 0)} ms`;
  $("m-fps").textContent = num(s.fps); $("m-dist").textContent = s.distance == null ? "–" : `${num(s.distance)} m`;
  $("m-path").textContent = `${num(s.path_length)} m`; $("m-time").textContent = `${num(s.elapsed, 0)} s`;
  $("m-forbid").textContent = `${num(s.forbidden_m, 2)} m`; $("c-forbid").classList.toggle("bad", s.forbidden_m > 0.05);
  if (s.view) { seen = s.view.id; drawCamera(s.view); }
  drawMap();
  if (running === chosen) scene?.update(s);
}

async function poll() {
  let wait = 600;
  try {
    const s = await (await fetch(`api/state?seen=${seen}`)).json();
    if (s.scenario && s.scenario !== running) running = s.scenario;
    if (s.busy && s.scenario && s.scenario !== chosen) await pickScenario(s.scenario);
    if (s.busy && s.model) {  // a run started from another tab: show its options, not this page's
      if ($("model").value !== s.model) { $("model").value = s.model; $("model").onchange(); }
      if (+$("speed").value !== s.max_speed) { $("speed").value = s.max_speed; $("speed").oninput(); }
      if (String(goal) !== String(s.goal)) setGoal(s.goal);
    }
    if (s.scenario !== chosen) Object.assign(s, { labels: null, track: [], plan: null, view: null });  // a finished run on another map
    apply(s);
    if (s.busy) wait = 100;
  } catch (e) { console.error(e); showStatus("error", "Mất kết nối với chương trình demo. Hãy chạy lại run_demo.sh."); $("go").disabled = true; wait = 2000; }
  setTimeout(poll, wait);
}

radios($("scenarios"), Object.entries(SCENARIOS).map(([k, v]) => [k, v[0]]), pickScenario);
$("model").append(...Object.entries(MODELS).map(([k, v]) => new Option(v[0], k)));
$("model").value = "cnn"; $("model").onchange(); $("speed").oninput();
try {
  const { TerrainScene } = await import("./scene.js");
  scene = new TerrainScene($("view3d"), COLORS);
  window.demoScene = scene;
} catch (e) { console.error(e); $("no3d").hidden = false; $("cameras").hidden = true; }
mark($("cameras"), "chase");
await pickScenario("road");
poll();
