"use strict";

const byId = id => document.getElementById(id);
const videos = Array.from(document.querySelectorAll("video"));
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
  video.addEventListener("play", () => {
    for (const other of videos) if (other !== video) other.pause();
  });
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
      buttons[selected].setAttribute("aria-pressed", "false");
      selected = index;
      button.setAttribute("aria-pressed", "true");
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
      graphic("rect", { x: 78, y: top - 6, width: 171, height: 12, rx: 2, fill: "#282c34" }),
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
  const colors = ["#C792EA", "#F4D35E", "#58C4DD", "#83C167", "#FC8679"];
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

setupSimulator();
setupCohort().catch(() => {
  const link = element("a", "Open the cohort data");
  link.href = "facts.json";
  byId("cohort").querySelector(".plot-panel").replaceChildren(link);
});
choices("modes", regions.map(region => region.label), 0, showRegion);
showRegion(0);
