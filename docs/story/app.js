"use strict";

const byId = id => document.getElementById(id);
const videos = Array.from(document.querySelectorAll(".theater video"));
const films = Array.from(document.querySelectorAll(".films a"));
const menu = byId("links");

function element(tag, content, className) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  if (className) node.className = className;
  return node;
}

function graphic(tag, attributes, content) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (content !== undefined) node.textContent = content;
  return node;
}

document.addEventListener("click", event => {
  if (!menu.contains(event.target) || event.target.closest("a")) menu.open = false;
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && menu.open) {
    menu.open = false;
    menu.querySelector("summary").focus();
  }
});

const jumps = Array.from(document.querySelectorAll(".jump a"));
let activeAct;
function highlightAct() {
  const current = jumps.findLast(link => document.querySelector(link.hash).getBoundingClientRect().top < 145);
  if (current === activeAct) return;
  activeAct?.removeAttribute("aria-current");
  activeAct = current;
  if (current) {
    current.setAttribute("aria-current", "location");
    const strip = current.parentElement;
    strip.scrollLeft = current.offsetLeft - strip.offsetLeft - (strip.clientWidth - current.offsetWidth) / 2;
  }
}
window.addEventListener("scroll", highlightAct, { passive: true });
highlightAct();

document.addEventListener("DOMContentLoaded", () => {
  if (!window.renderMathInElement || !document.querySelector('link[href*="katex.min.css"]').sheet) return;
  for (const formula of document.querySelectorAll(".math")) {
    const rendered = element("span", "\\[" + formula.dataset.math + "\\]");
    window.renderMathInElement(rendered);
    if (rendered.querySelector(".katex")) formula.replaceChildren(rendered);
  }
});

function timestamp(seconds) {
  return Math.floor(seconds / 60) + ":" + String(Math.floor(seconds % 60)).padStart(2, "0");
}

const pendingSeeks = new WeakMap();

async function playVideo(video, start) {
  const request = new AbortController();
  pendingSeeks.get(video)?.abort();
  pendingSeeks.set(video, request);
  const { signal } = request;
  try {
    if (start !== undefined) {
      if (start > 0 && video.seekable.length && !video.seekable.end(0) && !video.src.startsWith("blob:")) {
        const response = await fetch(video.src, { signal });
        if (!response.ok) throw new Error("Unable to load video");
        const data = await response.blob();
        if (signal.aborted) return;
        video.src = URL.createObjectURL(data);
      }
      video.currentTime = start;
    }
    await video.play();
  } catch {
    if (!signal.aborted) video.focus({ preventScroll: true });
  }
}

function addCueList(video, container, cues, signal) {
  const buttons = cues.map(cue => {
    const button = element("button");
    const words = (cue.title || cue.text).replace(/-\n/g, "-").replace(/\n/g, " ");
    button.append(element("time", timestamp(cue.start)), element("span", words));
    button.addEventListener("click", () => playVideo(video, cue.start));
    container.append(button);
    return button;
  });
  let previous;
  function sync() {
    const index = cues.findLastIndex(cue => cue.start <= video.currentTime);
    const button = buttons[index];
    if (!button || previous === button) return;
    previous?.removeAttribute("aria-current");
    previous = button;
    button.setAttribute("aria-current", "true");
    if (container.scrollWidth > container.clientWidth) {
      container.scrollLeft = button.offsetLeft;
    } else if (container.clientHeight && container.scrollHeight > container.clientHeight) {
      container.scrollTop = button.offsetTop - container.clientHeight / 3;
    }
  }
  video.addEventListener("timeupdate", sync, { signal });
  video.addEventListener("seeked", sync, { signal });
  container.parentElement.addEventListener("toggle", () => {
    previous = null;
    sync();
  }, { signal });
  sync();
}

const globalEditions = document.querySelectorAll(".times [data-edition]");

function updateHero() {
  const total = videos.reduce((sum, video) => sum + filmEditions[video.id][video.dataset.edition].seconds, 0);
  byId("total").textContent = timestamp(total);
  for (const button of globalEditions) {
    const selected = videos.every(video => video.dataset.edition === "preview" || video.dataset.edition === button.dataset.edition);
    button.setAttribute("aria-pressed", selected);
  }
}

function setupFilm(video, index) {
  const card = films[index];
  const theater = video.parentElement;
  const editions = filmEditions[video.id];
  const controls = element("div", undefined, "editions");
  if (editions.full) {
    controls.setAttribute("role", "group");
    controls.setAttribute("aria-label", "Episode " + (index + 1) + " edition");
    for (const [edition, film] of Object.entries(editions)) {
      const label = edition === "full" ? "Full Deep Dive" : "Quick Cut";
      const button = element("button", label + " · " + timestamp(film.seconds));
      button.dataset.edition = edition;
      button.addEventListener("click", () => selectEdition(edition));
      controls.append(button);
    }
    theater.querySelector(".film-bar").append(controls);
  }
  card.addEventListener("click", () => {
    video.focus({ preventScroll: true });
    playVideo(video);
  });
  const chapters = element("div", undefined, "chapters");
  chapters.setAttribute("role", "group");
  chapters.setAttribute("aria-label", "Chapters");
  const drawer = element("details", undefined, "transcript");
  const lines = element("div", undefined, "lines");
  drawer.append(element("summary", "Synced transcript"), lines);
  theater.append(chapters, drawer);
  let request;

  async function selectEdition(edition) {
    const film = editions[edition];
    if (!film || (request && video.dataset.edition === edition)) return;
    const base = "media/" + film.file;
    const videoBase = (window.LEGACYFLOW_VIDEO_BASE || "media/") + film.file;
    const track = video.querySelector("track");
    if (request) {
      request.abort();
      pendingSeeks.get(video)?.abort();
      video.pause();
      video.currentTime = 0;
      if (video.src.startsWith("blob:")) URL.revokeObjectURL(video.src);
      video.poster = card.querySelector("img").src = base + "_poster.jpg";
      video.src = videoBase + ".mp4";
      track.src = base + ".vtt";
      video.load();
    } else if (window.LEGACYFLOW_VIDEO_BASE) {
      video.src = videoBase + ".mp4";
    }
    track.track.mode = "showing";
    video.dataset.edition = edition;
    for (const button of controls.children) {
      button.setAttribute("aria-pressed", button.dataset.edition === edition);
    }
    card.querySelector("time").textContent = timestamp(film.seconds);
    const count = card.querySelector("small span");
    if (count) count.textContent = film.chapters + " chapters";
    updateHero();

    request = new AbortController();
    const { signal } = request;
    chapters.replaceChildren();
    lines.replaceChildren();
    drawer.hidden = true;
    try {
      const response = await fetch(base + ".meta.json", { signal, cache: "no-cache" });
      if (!response.ok) throw new Error("Missing episode index");
      const meta = await response.json();
      if (signal.aborted) return;
      drawer.hidden = false;
      addCueList(video, chapters, meta.chapters, signal);
      addCueList(video, lines, meta.captions, signal);
    } catch {
      if (signal.aborted) return;
      const link = element("a", "Read English subtitles");
      link.href = track.src;
      chapters.replaceChildren(link);
    }
  }
  return selectEdition;
}

document.querySelector(".times a").addEventListener("click", () => {
  videos[0].focus({ preventScroll: true });
  playVideo(videos[0]);
});

const players = document.querySelectorAll("video");
for (const player of players) {
  player.addEventListener("play", () => {
    player.classList.remove("poster");
    for (const other of players) if (other !== player) other.pause();
  });
}
if (window.LEGACYFLOW_VIDEO_BASE) byId("hacking_short").src = window.LEGACYFLOW_VIDEO_BASE + "hacking_short.mp4";
const selectEditions = videos.map(setupFilm);
videos.forEach((video, index) => {
  video.dataset.edition = filmEditions[video.id].full ? "full" : "preview";
});
selectEditions.forEach((select, index) => select(videos[index].dataset.edition));
for (const button of globalEditions) {
  button.addEventListener("click", () => {
    for (const select of selectEditions) select(button.dataset.edition);
  });
}

function choices(id, labels, selected, onSelect) {
  const container = byId(id);
  const buttons = labels.map((label, index) => {
    const button = element("button", label);
    button.setAttribute("aria-pressed", index === selected);
    button.addEventListener("click", () => {
      for (const item of buttons) item.setAttribute("aria-pressed", item === button);
      onSelect(index);
    });
    container.append(button);
    return button;
  });
  return buttons;
}

function model(workload, stage) {
  const { side, cpuMs, torchMs, attentionMs, stencilMs, packingMs } = workload;
  const wire = side * side / (13.1 * 1e6);
  const cpu = stage === 0;
  const torch = stage === 1;
  const tiled = stage >= 2;
  const overlap = stage >= 4;
  const codec = stage === 5;
  const pack = tiled ? packingMs[Number(codec)] : 0;
  const upload = cpu ? 0 : wire * (torch ? 8 : codec ? 3 : 4);
  const download = cpu ? 0 : wire * (torch ? 8 : 4);
  const budget = (cpu ? cpuMs : torchMs) - upload - download;
  const attention = tiled ? attentionMs : budget * attentionMs / (attentionMs + stencilMs * 5);
  const grid = tiled ? stencilMs * (stage === 2 ? 5 : 1) : budget - attention;
  const attentionStart = overlap ? pack : pack + upload;
  const gridStart = Math.max(pack + upload, attentionStart + attention);
  const total = gridStart + grid + download;
  const phases = [
    [0, pack], [pack, upload], [attentionStart, attention], [gridStart, grid], [gridStart + grid, download]
  ];
  const utilization = [
    tiled ? attention * 0.85 : 0,
    torch ? attention * 0.65 + grid * 0.25 : attention * 0.12,
    grid * (stage < 3 ? 0.9 : 0.45) + attention * 0.2,
    upload + download
  ].map(busy => cpu ? 0 : Math.round(100 * busy / total));
  return { total, phases, utilization };
}

function barChart(id, labels, colors) {
  const chart = byId(id);
  const bars = labels.map((label, index) => {
    const top = (index + 0.5) * 145 / labels.length;
    const bar = graphic("rect", { y: top - 6, height: 12, rx: 2, fill: colors[index] });
    const value = graphic("text", { x: 317, y: top + 4, "text-anchor": "end" });
    chart.append(
      graphic("text", { x: 0, y: top + 4 }, label),
      graphic("rect", { x: 78, y: top - 6, width: 171, height: 12, rx: 2, fill: "#ECEBE6", opacity: .13 }),
      bar, value
    );
    return { bar, value };
  });
  return (data, range, format) => {
    data.forEach(([start, duration], index) => {
      const { bar, value } = bars[index];
      bar.setAttribute("x", 78 + start * 171 / range);
      bar.setAttribute("width", duration * 171 / range);
      value.textContent = format(duration);
    });
  };
}

function setupSimulator() {
  let workload = workloads[1];
  let stage = 4;
  const colors = ["#F0AC5F", "#F7D560", "#58C4DD", "#83C167", "#FC6255"];
  const phases = barChart("bars", ["Pack", "Upload", "Attention", "Grid", "Download"], colors);
  const pipes = barChart("pipes", ["FP16 TC", "FP64", "HBM2", "PCIe"], colors);
  function render() {
    const result = model(workload, stage);
    const reference = model(workload, 4);
    const packed = model(workload, 5);
    const gain = reference.total - packed.total;
    const scale = stage >= 4 ? Math.max(reference.total, packed.total) : result.total;
    const digits = stage === 0 ? 0 : 2;
    byId("runtime").textContent = "≈ " + result.total.toFixed(digits) + " ms";
    phases(result.phases, scale, value => value.toFixed(digits));
    pipes(result.utilization.map(percent => [0, percent]), 100, value => value + "%");
    const explanation = [
      "The CPU handles all three phases. The V100 is idle throughout.",
      "PyTorch moves the work to the GPU. Separate grid operations still stream through HBM2.",
      "Tile the scores and split the inputs. The stencil still makes repeated trips to memory.",
      "Load a halo once and compute several steps. The upload still runs before attention.",
      "Upload and attention start together. The grid waits for the longer bar.",
      "Packing shrinks the upload by a quarter, but both lanes start later."
    ];
    const delta = gain > 0
      ? "The codec saves " + gain.toFixed(2) + " ms because the upload extends past attention."
      : "The codec adds " + (-gain).toFixed(2) + " ms because attention already hides the upload.";
    const insight = byId("shadow");
    insight.replaceChildren(element("b", workload.name + " · "), explanation[stage]);
    if (stage >= 4) insight.append(" " + delta);
  }
  choices("regimes", workloads.map(item => item.name), 1, index => {
    workload = workloads[index];
    render();
  });
  choices("stages", stages, stage, index => {
    stage = index;
    render();
  });
  render();
}

async function setupCohort() {
  const response = await fetch("facts.json");
  const { passing_sorted: entries } = await response.json();
  const select = byId("person");
  const chart = byId("scatter");
  const tierOf = row => tiers.findIndex(tier => row.median_ms < tier.maxMs);
  let visible = entries;
  let selected = entries.find(row => row.handle === "wylited");
  const buttons = choices("tiers", ["All " + entries.length, ...tiers.map(tier => tier.label)], 0, filter => {
    visible = entries.filter(row => !filter || tierOf(row) === filter - 1);
    if (!visible.includes(selected)) selected = visible[0];
    draw();
  });
  tiers.forEach((tier, index) => buttons[index + 1].style.setProperty("--tier", tier.color));

  function inspect(row) {
    selected = row;
    select.value = row.handle;
    for (const dot of chart.querySelectorAll("circle")) {
      dot.setAttribute("aria-pressed", dot.dataset.handle === row.handle);
    }
    const stats = [
      ["Rank", "#" + row.rank], ["Median", row.median_ms.toFixed(2) + " ms"],
      ["SSH calls", row.ssh], [".bash_history lines", row.bash_history_lines],
      ["Slurm jobs", row.jobs], ["Lines of code", row.code_lines], ["Stack", row.stack]
    ];
    byId("stats").replaceChildren(...stats.flatMap(([name, value]) => [
      element("dt", name), element("dd", value.toLocaleString("en-US"))
    ]));
  }
  select.addEventListener("change", () => inspect(visible.find(row => row.handle === select.value)));
  chart.addEventListener("click", event => {
    if (event.target.matches("circle")) return;
    const pointer = new DOMPoint(event.clientX, event.clientY).matrixTransform(chart.getScreenCTM().inverse());
    let nearest;
    let distance = 21;
    for (const dot of chart.querySelectorAll("circle")) {
      const offset = Math.hypot(dot.cx.baseVal.value - pointer.x, dot.cy.baseVal.value - pointer.y);
      if (offset < distance) {
        nearest = dot;
        distance = offset;
      }
    }
    if (nearest) inspect(visible.find(row => row.handle === nearest.dataset.handle));
  });

  function draw() {
    const width = Math.max(268, chart.clientWidth);
    const height = 314;
    chart.setAttribute("viewBox", "0 0 " + width + " " + height);
    chart.replaceChildren();
    select.replaceChildren();
    const horizontal = lines => 56 + (width - 81) * Math.log1p(lines) / Math.log1p(1000);
    const vertical = ms => 270 - (Math.log10(ms) - 1) * 62;
    for (const ms of [10, 100, 1000, 10000, 100000]) {
      const top = vertical(ms);
      chart.append(
        graphic("line", { x1: 56, x2: width - 25, y1: top, y2: top }),
        graphic("text", { x: 39, y: top + 4, "text-anchor": "end" }, ms >= 1000 ? ms / 1000 + "k" : ms)
      );
    }
    for (const lines of [0, 3, 10, 50, 200, 1000]) {
      const left = horizontal(lines);
      chart.append(
        graphic("line", { x1: left, x2: left, y1: 22, y2: 270 }),
        graphic("text", { x: left, y: 302, "text-anchor": "middle" }, lines)
      );
    }
    for (const row of visible) {
      select.append(new Option(row.handle, row.handle));
      const dot = graphic("circle", {
        cx: horizontal(row.bash_history_lines), cy: vertical(row.median_ms),
        r: 4 + Math.sqrt(row.ssh) * 0.12, fill: tiers[tierOf(row)].color,
        role: "button", tabindex: 0, "data-handle": row.handle,
        "aria-label": row.handle + ", " + row.median_ms + " ms"
      });
      for (const event of ["click", "pointerenter", "focus"]) {
        dot.addEventListener(event, () => inspect(row));
      }
      dot.addEventListener("keydown", event => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          inspect(row);
        }
      });
      chart.append(dot);
    }
    inspect(selected);
  }
  let previousWidth;
  new ResizeObserver(() => {
    if (previousWidth !== chart.clientWidth) {
      previousWidth = chart.clientWidth;
      draw();
    }
  }).observe(chart);
}

function showRegion(index) {
  const region = regions[index];
  const marker = byId("marker");
  marker.style.transform = "translate(" + region.point.join("px, ") + "px)";
  marker.style.color = region.color;
  byId("space").querySelectorAll("rect").forEach((box, position) => {
    box.style.stroke = position === index ? region.color : "";
    box.style.fill = position === index ? region.color : "";
  });
  const title = element("h4", region.title);
  title.style.color = region.color;
  byId("case").replaceChildren(element("div", region.dims, "dims"), title, element("p", region.explanation));
}


function setupProbe({ p0, p1, p2, p3, p4, pole, guard }) {
  const plot = byId("curves");
  const slider = byId("probe-u");
  const max = Number(slider.max);
  const horizontal = value => 45 + value * 338 / max;
  const vertical = value => 13 - 288 * value;

  function reaction(value) {
    const square = value * value;
    const polynomial = (((p4 * square + p3) * square + p2) * square + p1) * square + p0;
    return [
      -0.1 * Math.tanh(value) + 0.05 * Math.sin(value),
      value * polynomial / (square + pole),
      value * (-0.05 + square * (0.025 - 31 / 2400 * square))
    ];
  }

  for (const tick of [0, -0.25, -0.5]) {
    const top = vertical(tick);
    plot.append(
      graphic("line", { x1: 45, x2: 383, y1: top, y2: top }),
      graphic("text", { x: 40, y: top + 4, "text-anchor": "end" }, tick)
    );
  }
  for (const tick of [0, 0.5, 1, Math.PI / 2, max]) {
    const left = horizontal(tick);
    const radius = tick === Math.PI / 2;
    plot.append(graphic("text", { x: left, y: 184, "text-anchor": "middle" }, radius ? "π/2" : tick));
    if (radius) plot.append(graphic("line", { x1: left, x2: left, y1: 4, y2: 166, "stroke-dasharray": "4 3", class: "radius" }));
  }
  const samples = Array.from({ length: 221 }, (_, index) => index / 100);
  const markers = ["#ECEBE6", "#83C167", "#FC6255"].map((color, index) => {
    const points = samples.map(value => [horizontal(value), vertical(reaction(value)[index])]);
    plot.append(graphic("polyline", {
      points: points.join(" "), stroke: color, fill: "none",
      "stroke-width": index === 0 ? 4 : 2,
      "stroke-dasharray": index === 2 ? "6 4" : "none"
    }));
    return graphic("circle", { r: index === 0 ? 6 : 4, fill: color });
  });
  const guide = graphic("line", { y1: 2, y2: 166, class: "guide" });
  plot.append(guide, ...markers);

  function update() {
    const value = slider.valueAsNumber;
    const values = reaction(value);
    const [truth, rational, taylor] = values;
    const left = horizontal(value);
    guide.setAttribute("x1", left);
    guide.setAttribute("x2", left);
    markers.forEach((marker, index) => {
      marker.setAttribute("cx", left);
      marker.setAttribute("cy", vertical(values[index]));
    });
    byId("probe-value").textContent = value.toFixed(2);
    byId("exact").textContent = truth.toFixed(8);
    byId("rational-error").textContent = Math.abs(rational - truth).toExponential(2);
    byId("taylor-error").textContent = Math.abs(taylor - truth).toExponential(2);
    byId("probe-note").textContent = value > guard
      ? "Past u = " + guard + ", v155 switches to the full functions. The green curve shows what the polynomial ratio alone would predict."
      : "The green curve traces u · P₄(u²) / (u² + π²/4). It sits on the white reference curve at this scale. Both errors are absolute.";
  }
  slider.addEventListener("input", update);
  update();
}

function setupMilestones(milestones) {
  const labels = milestones.map(({ ms }) => {
    if (ms >= 1000) return (ms / 1000).toFixed(1) + " s";
    const precision = ms >= 100 ? 0 : ms >= 18 ? 1 : 2;
    return ms.toLocaleString("en-US", { maximumFractionDigits: precision }) + " ms";
  });
  function display(index) {
    const { label, note } = milestones[index];
    byId("breakthrough").replaceChildren(element("b", label), " · ", note);
  }
  choices("milestones", labels, 0, display);
  display(0);
}

function setupPulse({ hourly_jobs: hourly, cluster_aggregates: totals, archetypes, counts }) {
  const chart = byId("hours");
  const outcomes = byId("outcomes");
  const format = count => count.toLocaleString("en-US");
  outcomes.append(element("b", format(counts.total_jobs) + " jobs"));
  for (const status of ["completed", "failed", "timeouts", "cancelled"]) {
    outcomes.append(element("span", format(totals["total_" + status]) + " " + status));
  }
  const bins = new Map(hourly);
  const span = 173;
  const end = Date.parse(hourly.at(-1)[0] + ":00Z");
  const hours = Array.from({ length: span }, (_, index) => {
    const instant = end - (span - index - 1) * 3600000;
    const utcHour = new Date(instant).toISOString().slice(0, 13);
    const local = new Date(instant + 8 * 3600000).toISOString();
    return { day: local.slice(8, 10), hour: local.slice(11, 13), count: bins.get(utcHour) || 0 };
  });
  const peak = Math.max(...bins.values());
  const reported = hours.reduce((sum, item) => sum + item.count, 0);
  const recent = hours.slice(-24).reduce((sum, item) => sum + item.count, 0);
  byId("hour-summary").textContent = "Dec 19–26 HKT · " + format(reported) + " jobs with hourly data · " + recent + " in the final 24 hours";

  function draw() {
    const width = Math.max(300, chart.clientWidth);
    const step = (width - 30) / span;
    chart.setAttribute("viewBox", "0 0 " + width + " 150");
    chart.replaceChildren();
    for (const value of [0, peak]) {
      const top = 120 - 108 * value / peak;
      chart.append(
        graphic("text", { x: 23, y: top + 4, "text-anchor": "end" }, value),
        graphic("line", { x1: 30, x2: width, y1: top, y2: top })
      );
    }
    hours.forEach(({ day, hour, count }, index) => {
      const left = 30 + index * step;
      const height = count * 108 / peak;
      const bar = graphic("rect", {
        x: left, y: 120 - height, width: step * .82, height,
        fill: index >= span - 24 ? "#F7D560" : "#58C4DD"
      });
      bar.append(graphic("title", {}, "Dec " + day + ", " + hour + ":00 HKT · " + count + " jobs"));
      chart.append(bar);
      if (hour === "00") chart.append(graphic("text", { x: left, y: 142, "text-anchor": "middle" }, day));
    });
  }
  new ResizeObserver(draw).observe(chart);

  function display(index) {
    const group = archetypes[index];
    byId("pattern").replaceChildren(
      element("b", group.count + " solvers · " + group.rangeMs),
      element("div", group.loop),
      element("p", group.members.join(" · "), "handles"),
      element("p", group.lesson)
    );
  }
  choices("archetypes", archetypes.map(group => group.short), 0, display);
  display(0);
}


function drawRadar(chart, axes, selection, focus, inspect) {
  const old = axes.length === 5;
  const limit = old ? 5 : 10;
  const position = (index, radius) => {
    const angle = (index + (old ? 0 : .5)) * 2 * Math.PI / axes.length - Math.PI / 2;
    return [210 + Math.cos(angle) * radius, 190 + Math.sin(angle) * radius];
  };
  const caption = (left, label) => graphic("text", { x: left, y: 19, class: "hemisphere", "text-anchor": "middle" }, label);
  chart.replaceChildren();
  if (old) {
    chart.append(caption(210, "OLD 5  /  OUT OF 5"));
  } else {
    chart.append(caption(105, "AGENTIC"), caption(315, "TECHNICAL"));
    chart.append(graphic("line", { x1: 210, x2: 210, y1: 35, y2: 343, "stroke-dasharray": "3 5" }));
  }
  for (let ring = 1; ring <= 5; ring++) {
    const points = axes.map((_, index) => position(index, ring * 24));
    chart.append(graphic("polygon", { points: points.join(" "), class: "ring" }));
  }
  axes.forEach((_, index) => {
    const [left, top] = position(index, 120);
    chart.append(graphic("line", { x1: 210, y1: 190, x2: left, y2: top }));
  });
  for (const [player, color] of selection) {
    const scores = old ? player.old_radar?.scores : player.scores_v2;
    if (!scores) continue;
    const points = axes.map(({ key }, index) => position(index, 120 * scores[key] / limit));
    const active = player === focus;
    const polygon = graphic("polygon", {
      points: points.join(" "), fill: color, stroke: color,
      "fill-opacity": active ? .12 : .035, "stroke-width": active ? 3 : 2,
      "stroke-linejoin": "round", "data-player": player.github_login
    });
    polygon.append(graphic("title", {}, player.github_login));
    chart.append(polygon);
    for (const [left, top] of points) {
      chart.append(graphic("circle", { cx: left, cy: top, r: active ? 3.6 : 2.7, fill: color }));
    }
  }
  axes.forEach((axis, index) => {
    const [left, top] = position(index, 120);
    const side = Math.abs(left - 210) > 100;
    const anchor = side ? (left < 210 ? "end" : "start") : "middle";
    const labelLeft = left + Math.sign(left - 210) * (side ? 9 : 13);
    const labelTop = top + (side ? 0 : Math.sign(top - 190) * 24);
    const label = graphic("g", {
      role: "button", tabindex: 0, "data-axis": axis.key, "aria-label": "Explain " + axis.en,
      transform: "translate(" + labelLeft + " " + labelTop + ")"
    });
    label.append(
      graphic("rect", { x: side ? (left < 210 ? -88 : 0) : -53, y: -19, width: side ? 88 : 106, height: 38, fill: "transparent" }),
      graphic("text", { y: 5, "text-anchor": anchor }, axisLabels[axis.key] || axis.en)
    );
    label.addEventListener("click", () => inspect(axis));
    label.addEventListener("keydown", event => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        inspect(axis);
      }
    });
    chart.append(label);
  });
  chart.append(graphic("text", { x: 210, y: 370, "text-anchor": "middle" }, old ? "Select a label for old scores" : "Select an axis  ·  0–10"));
}

function setupRadar({ axes, old_axes: oldAxes, participants, summary_stats: stats, presets }) {
  byId("radar-intro").replaceChildren(
    stats.old_saturated_gpu5 + " entries scored 5 on GPU and " + stats.old_saturated_555 + " tied at 5/5/5 on GPU, algorithm and system. A ",
    element("code", "\\brequests\\b"),
    " match in comments capped " + stats.old_false_positive_caps + " engineering scores, while " + stats.old_silent_zero_bugs + " LLM reviews silently returned all zeros."
  );
  const players = participants.map(entry => entry.public_fields);
  const selection = new Map();
  const display = byId("radar-display");
  const search = byId("search");
  const scoreButtons = new Map();
  const oldChart = byId("old-chart");
  const result = player => player.median_ms == null ? player.status_badge : player.median_ms.toFixed(2) + " ms";
  let focus;
  let axis = axes.find(item => item.key === "harness");
  let compare = false;
  let filter = 0;

  function inspectAxis(next) {
    axis = next;
    for (const label of display.querySelectorAll("[data-axis]")) {
      label.setAttribute("aria-pressed", label.dataset.axis === axis.key);
    }
    for (const [item, button] of scoreButtons) button.setAttribute("aria-pressed", item === axis);
    byId("axis-description").replaceChildren(element("b", axis.en + " · "), axis.description);
    byId("evidence-note").textContent = focus?.evidence_v2[axis.key] || "";
  }

  function inspectOldAxis(item) {
    const scores = Array.from(selection.keys(), player => {
      const value = player.old_radar?.scores[item.key];
      return player.github_login + " " + (value == null ? "—" : value.toFixed(1));
    });
    byId("old-note").replaceChildren(element("b", item.en + " / 5 · "), scores.join(" · "));
  }

  for (const item of axes) {
    const button = element("button");
    button.append(element("span", axisLabels[item.key]), element("b"));
    button.addEventListener("click", () => inspectAxis(item));
    byId("scores").append(button);
    scoreButtons.set(item, button);
  }

  function renderCharts() {
    display.classList.toggle("compare", compare);
    oldChart.hidden = !compare;
    if (compare) {
      drawRadar(oldChart.querySelector("svg"), oldAxes, selection, focus, inspectOldAxis);
      const flags = focus?.old_radar?.diagnostic_flags || [];
      if (flags.includes("false_positive_requests_cap")) {
        byId("old-note").replaceChildren(element("b", "5/5/5 · Engineering 2.0/5. "), "The grader mistook “requests” in a C++ comment for a network import.");
      } else if (flags.includes("silent_all_zero_llm_bug")) {
        byId("old-note").textContent = "An empty review left five zero scores for a passing solver.";
      } else {
        byId("old-note").textContent = focus?.old_radar ? "Select an old axis to compare scores out of five." : "No old review for this selection.";
      }
    }
    drawRadar(byId("new-chart").querySelector("svg"), axes, selection, focus, inspectAxis);
    byId("evidence").hidden = !focus;
    if (focus) {
      byId("evidence").style.setProperty("--player", selection.get(focus));
      byId("focus-handle").textContent = focus.github_login;
      const rank = focus.rank ? "#" + focus.rank + " · " : "";
      byId("focus-result").textContent = rank + result(focus) + " · " + focus.archetype;
      for (const [item, button] of scoreButtons) {
        button.lastChild.textContent = focus.scores_v2[item.key].toFixed(1);
      }
    }
    inspectAxis(axis);
  }

  function renderChips() {
    const chips = byId("chips");
    chips.replaceChildren();
    if (!selection.size) chips.textContent = "Choose a participant from the public roster.";
    for (const [player, color] of selection) {
      const chip = element("div");
      chip.style.setProperty("--player", color);
      const name = element("button", player.github_login);
      const remove = element("button", "×");
      name.setAttribute("aria-pressed", player === focus);
      name.addEventListener("click", () => {
        focus = player;
        for (const button of chips.querySelectorAll("button:first-child")) button.setAttribute("aria-pressed", button === name);
        renderCharts();
      });
      remove.setAttribute("aria-label", "Remove " + player.github_login);
      remove.addEventListener("click", () => {
        toggle(player);
        (chips.querySelector("button") || search).focus({ preventScroll: true });
      });
      chip.append(name, remove);
      chips.append(chip);
    }
  }

  function toggle(player) {
    if (selection.has(player)) {
      selection.delete(player);
      if (focus === player) focus = selection.keys().next().value;
    } else {
      if (selection.size === radarColors.length) selection.delete(selection.keys().next().value);
      const used = Array.from(selection.values());
      selection.set(player, radarColors.find(color => !used.includes(color)));
      focus = player;
    }
    for (const button of presetButtons) button.setAttribute("aria-pressed", "false");
    renderChips();
    renderCharts();
    updateRoster();
  }

  const rows = players.map(player => {
    const row = element("button");
    row.append(
      element("span", player.rank ? "#" + player.rank : "—"),
      element("b", player.github_login),
      element("span", player.archetype),
      element("span", result(player)),
      element("span")
    );
    row.addEventListener("click", () => toggle(player));
    byId("participants").append(row);
    return row;
  });
  const empty = element("p", "No matches. Try another handle or filter.");
  byId("participants").append(empty);

  function updateRoster() {
    const query = search.value.trim().toLowerCase();
    let visible = 0;
    players.forEach((player, index) => {
      const row = rows[index];
      const passed = player.status === "passed";
      const filters = [true, passed, passed && player.median_ms < 100, !passed];
      row.hidden = !filters[filter] || !player.github_login.toLowerCase().includes(query);
      if (!row.hidden) visible++;
      row.setAttribute("aria-pressed", selection.has(player));
      row.style.setProperty("--player", selection.get(player) || "currentColor");
      row.lastChild.textContent = selection.has(player) ? "✓" : "+";
    });
    empty.hidden = !!visible;
    byId("roster-count").textContent = visible + " / " + players.length;
  }
  choices("filters", ["All " + players.length, "Passed " + stats.passing_latest, "Sub-100ms", "Failed / No PR"], 0, index => {
    filter = index;
    updateRoster();
  });
  search.addEventListener("input", updateRoster);

  const modeButtons = choices("radar-mode", ["New 8-Axis", "Old 5 vs New 8"], 0, index => {
    compare = index === 1;
    renderCharts();
  });

  function applyPreset(index) {
    const preset = presets[index];
    selection.clear();
    preset.handles.forEach((handle, slot) => {
      selection.set(players.find(player => player.github_login === handle), radarColors[slot]);
    });
    focus = selection.keys().next().value;
    compare = preset.mode === "compare";
    modeButtons.forEach((button, position) => button.setAttribute("aria-pressed", position === Number(compare)));
    renderChips();
    renderCharts();
    updateRoster();
  }
  const presetButtons = choices("presets", presets.map(item => item.label.split(" (")[0]), 0, applyPreset);
  applyPreset(0);
}


function setupHacking(samples, kit) {
  function inspect(index) {
    const sample = samples[index];
    byId("snippet").textContent = sample.code;
    byId("finding").textContent = sample.summary.split(/(?<=\.) (?=[A-Z])/).slice(0, 2).join(" ");
  }
  choices("samples", samples.map(item => item.tab), 0, inspect);
  inspect(0);
  byId("verify").textContent = kit.verify_cmd;

  const promptButton = document.querySelector('[data-copy="prompt"]');
  function display(index) {
    byId("prompt").textContent = kit.prompts[index].text;
    promptButton.textContent = "Copy prompt";
  }
  choices("prompts", kit.prompts.map(item => item.label), 0, display);
  display(0);

  for (const button of document.querySelectorAll("[data-copy]")) {
    const label = button.textContent;
    const target = byId(button.dataset.copy);
    let timer;
    button.addEventListener("click", async () => {
      const content = target.textContent;
      clearTimeout(timer);
      try {
        await navigator.clipboard.writeText(content);
        if (target.textContent === content) button.textContent = "Copied ✓";
      } catch {
        const range = document.createRange();
        range.selectNodeContents(target);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        button.textContent = "Selected · copy manually";
      }
      timer = setTimeout(() => button.textContent = label, 2200);
    });
  }
  for (const question of kit.debrief_questions) {
    const card = element("div");
    card.append(element("h4", question.title), element("p", question.body));
    byId("debrief").append(card);
  }
}

async function setupStory() {
  const response = await fetch("bundle.json");
  if (!response.ok) throw new Error("Could not load the public data");
  const bundle = await response.json();
  setupProbe(bundle.rational_solver);
  setupMilestones(bundle.milestones);
  setupPulse(bundle);
  setupRadar(bundle.radar);
  setupHacking(bundle.microscope, bundle.hacking_kit);
}

setupSimulator();
setupCohort().catch(() => {
  const link = element("a", "Open the cohort data");
  link.href = "facts.json";
  byId("cohort").querySelector(".plot-panel").replaceChildren(link);
});
choices("modes", regions.map(region => region.label), 0, showRegion);
showRegion(0);
setupStory().catch(() => {
  for (const id of ["probe", "evolution", "pulse", "explorer", "microscope", "prompt-kit", "debrief"]) {
    byId(id).replaceChildren(element("p", "Public data unavailable. Reload the page to try again."));
  }
  document.querySelector(".command").hidden = true;
});
