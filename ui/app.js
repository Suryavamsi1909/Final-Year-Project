const HEART = __HEART__;
const QUESTIONS = __QUESTIONS__;

const pages = new WeakMap();
const still = matchMedia("(prefers-reduced-motion: reduce)");

// Streamlit calls this on load and again whenever Python sends new data
export default function (component) {
  const root = component.parentElement;
  if (!pages.has(root)) pages.set(root, createPage(root));
  const page = pages.get(root);
  page.send = (state) => component.setStateValue("answers", state);
  page.show(component.data);
  return () => { page.stop(); pages.delete(root); };
}

const make = (tag, className, text) => {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = text;
  return el;
};

function createPage(root) {
  const $ = (id) => root.querySelector("#" + id);
  const app = root.querySelector(".app");
  let answers = {};
  let view = null;
  let timer = 0;
  const page = { send: () => {} };
  const heart = createHeart($("heart"), app);

  const answer = (id, value, wait = 0) => {
    if (value === null) delete answers[id];
    else answers[id] = value;
    clearTimeout(timer);
    timer = setTimeout(sync, wait);
    describe();
  };

  // One request at a time: answers given while Python is busy go together in
  // the next request, so fast answering never builds up a queue.
  let version = 0;
  let busySince = 0;
  let waiting = false;
  const sync = () => {
    if (busySince && performance.now() - busySince < 5000) {
      waiting = true;
      return;
    }
    waiting = false;
    busySince = performance.now();
    page.send({ values: { ...answers }, version: ++version });
  };

  // ---------- Theme ----------
  const setTheme = (theme) => {
    app.dataset.theme = theme;
    $("theme").textContent = theme === "dark" ? "Light theme" : "Dark theme";
    document.querySelector(".stApp").style.background = getComputedStyle(app).getPropertyValue("--ground");
    try { localStorage.setItem("cardiocare-theme", theme); } catch { /* storage is off */ }
    heart.recolor();
  };
  let saved = "dark";
  try { saved = localStorage.getItem("cardiocare-theme") || saved; } catch { /* storage is off */ }
  setTheme(saved);
  $("theme").onclick = () => setTheme(app.dataset.theme === "dark" ? "light" : "dark");

  // ---------- Questions ----------
  const build = () => {
    const form = $("questions");
    form.replaceChildren();
    const groups = {};
    for (const q of QUESTIONS) {
      if (!groups[q.group]) {
        groups[q.group] = form.appendChild(make("div", "group"));
        groups[q.group].append(make("h2", "", q.group));
      }
      let parent = groups[q.group];
      if (q.type === "number") {
        parent = parent.querySelector(".pair") || parent.appendChild(make("div", "question pair"));
      }
      parent.append({ choice, number, slider }[q.type](q));
    }
  };

  const choice = (q) => {
    const box = make("fieldset", "question");
    box.append(make("legend", "", q.label));
    if (q.hint) box.append(make("p", "hint", q.hint));
    const row = box.appendChild(make("div", "choices"));
    for (const option of q.options) {
      const label = row.appendChild(make("label", "choice"));
      const input = label.appendChild(make("input"));
      Object.assign(input, { type: "radio", name: q.id, value: option.value });
      input.onchange = () => answer(q.id, option.value);
      label.append(make("span", "", option.label));
    }
    return box;
  };

  const number = (q) => {
    const box = make("div", "question");
    const label = box.appendChild(make("label", "label", q.label));
    const field = box.appendChild(make("div", "field"));
    const input = field.appendChild(make("input"));
    Object.assign(input, { type: "number", id: q.id, min: q.min, max: q.max, step: "any", inputMode: "decimal" });
    label.htmlFor = q.id;
    field.append(make("span", "", q.unit));
    const problem = box.appendChild(make("p", "problem"));
    problem.id = q.id + "-problem";
    problem.hidden = true;
    input.setAttribute("aria-describedby", problem.id);
    const valid = () => input.value !== "" && +input.value >= q.min && +input.value <= q.max;
    input.oninput = () => {
      if (valid()) problem.hidden = true;
      answer(q.id, valid() ? +input.value : null, 350);
    };
    input.onblur = () => {
      problem.hidden = input.value === "" || valid();
      problem.textContent = `Enter ${q.min} to ${q.max} ${q.unit}.`;
    };
    return box;
  };

  const slider = (q) => {
    const box = make("div", "question unset");
    const label = box.appendChild(make("label", "label", q.label));
    const row = box.appendChild(make("div", "slide"));
    const input = row.appendChild(make("input"));
    Object.assign(input, { type: "range", id: q.id, min: q.min, max: q.max, step: 1 });
    input.value = q.start;
    label.htmlFor = q.id;
    const output = row.appendChild(make("output", "", "Slide to set"));
    input.setAttribute("aria-valuetext", "Not answered");
    const set = () => {
      box.classList.remove("unset");
      input.style.setProperty("--fill", ((input.value - q.min) / (q.max - q.min)) * 100 + "%");
      output.replaceChildren(make("b", "", input.value), " " + q.unit);
      input.setAttribute("aria-valuetext", `${input.value} ${q.unit}`);
      answer(q.id, +input.value, 90);
    };
    input.oninput = set;
    input.onclick = set; // choosing the starting position counts as an answer
    return box;
  };

  // ---------- The sentence beside the heart ----------
  const left = () => QUESTIONS.filter((q) => answers[q.id] === undefined).length;
  let spokenTimer = 0;
  const describe = () => {
    if (!view) return;
    const remaining = left();
    const started = remaining < QUESTIONS.length;
    const done = started && remaining === 0 && view.details;
    $("who").textContent = !started ? "adults have heart disease."
      : done ? "adults with your answers have heart disease."
      : "adults with your answers so far have heart disease.";
    let next;
    if (view.error) next = view.error;
    else if (!started) next = "Each dot is one person. Answer 16 questions and the heart will change to show people like you.";
    else if (!done) next = remaining === 0 ? "Working out your result."
      : remaining === 1 ? "1 question left." : `${remaining} questions left.`;
    else next = view.details.high
      ? `This is above the high-risk cut-off of ${view.cutoff}, shown by the outline. Please talk to a doctor.`
      : `This is below the high-risk cut-off of ${view.cutoff}, shown by the outline. If you have symptoms, see a doctor anyway.`;
    $("next").textContent = next;
    $("more").hidden = !done;
    $("results").hidden = !done;
    heart.outline(done ? view.cutoff : 0);
    clearTimeout(spokenTimer);
    spokenTimer = setTimeout(() => {
      $("spoken").textContent = `${view.number} in 1,000 ${$("who").textContent} ${next}`;
    }, 900);
  };

  let shown = 86;
  let counting = 0;
  const count = (to) => {
    cancelAnimationFrame(counting);
    const from = shown;
    const begin = performance.now();
    const tick = (now) => {
      const t = still.matches ? 1 : Math.min(1, (now - begin) / 600);
      shown = Math.round(from + (to - from) * (1 - (1 - t) ** 3));
      $("number").textContent = shown;
      if (t < 1) counting = requestAnimationFrame(tick);
    };
    tick(begin);
  };

  // ---------- Results ----------
  const signed = (n) => (n > 0 ? "+" + n : n < 0 ? "\u2212" + -n : "0");

  const results = ({ effects, ages, models, note, recall, precision }) => {
    const down = Math.max(0, ...effects.map((e) => -e.change));
    const span = down + Math.max(0, ...effects.map((e) => e.change)) || 1;
    $("effects").replaceChildren(...effects.map((e) => {
      const row = make("li");
      const what = row.appendChild(make("p", "what"));
      what.append(make("b", "", e.label), make("span", "", e.answer));
      const bar = row.appendChild(make("div", "track")).appendChild(make("i", e.change > 0 ? "adds" : ""));
      bar.style.left = ((down + Math.min(0, e.change)) / span) * 100 + "%";
      bar.style.width = `max(2px, ${(Math.abs(e.change) / span) * 100}%)`;
      row.append(make("p", "change", signed(e.change)));
      return row;
    }));

    const top = Math.max(...ages.map((a) => a.number));
    $("ages").replaceChildren(...ages.map((a) => {
      const column = make("div", "age" + (a.you ? " you" : ""));
      const bar = make("i");
      bar.style.height = `calc((100% - 62px) * ${a.number / top})`;
      column.append(make("b", "", a.number), bar, make("span", "", a.band.replace(" or older", "+")));
      return column;
    }));
    $("ages").setAttribute("aria-label", "People per 1,000 with heart disease by age. "
      + ages.map((a) => `${a.band}: ${a.number}`).join(", "));
    const oldest = ages[ages.length - 1];
    $("ages-text").textContent = `People per 1,000 with heart disease if only your age were different, from ${ages[0].number} at 18 to 24 up to ${oldest.number} at 80 or older.`;

    const most = Math.max(...models.map((m) => m.number), view.number) * 1.25 || 1;
    $("models").replaceChildren(...models.map((m) => {
      const row = make("li");
      const rail = make("div", "rail");
      const mean = rail.appendChild(make("u"));
      mean.style.left = (view.number / most) * 100 + "%";
      rail.appendChild(make("i")).style.left = (m.number / most) * 100 + "%";
      row.append(make("p", "", m.name.replace("Feedforward Neural Network", "Neural network")), rail, make("p", "count", m.number));
      return row;
    }));

    $("note").textContent = note;
    $("note").hidden = !note;
    $("trust").textContent = `When we tested it on people it had never seen, this tool caught ${recall}% of those with heart disease. `
      + `Of everyone it called high risk, ${precision}% had it, so most high-risk results are false alarms.`;
  };

  // ---------- Buttons ----------
  $("more").onclick = () => {
    $("results").scrollIntoView({ behavior: still.matches ? "auto" : "smooth" });
    $("results").focus({ preventScroll: true });
  };
  $("pause").onclick = () => {
    $("pause").textContent = heart.toggle() ? "Pause heartbeat" : "Start heartbeat";
  };
  $("download").onclick = () => {
    const bytes = Uint8Array.from(atob(view.details.report), (c) => c.charCodeAt(0));
    const link = make("a");
    link.href = URL.createObjectURL(new Blob([bytes], { type: "application/pdf" }));
    link.download = "heart_risk_report.pdf";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  $("restart").onclick = () => {
    answers = {};
    build();
    clearTimeout(timer);
    sync();
    root.querySelector(".app").scrollIntoView();
    root.querySelector("#age").focus({ preventScroll: true });
  };

  build();
  page.show = (data) => {
    if (!view && data.version) { // the page was rebuilt, so its questions are blank again
      version = data.version;
      view = data;
      sync();
      return;
    }
    if (data.version !== version) return; // an older reply, or a repeat of it
    view = data;
    busySince = 0;
    if (waiting) sync();
    if (data.details) results(data.details);
    heart.light(data.number);
    count(data.number);
    describe();
  };
  page.stop = () => heart.stop();
  return page;
}

// ---------- 1,000 people in the shape of a heart ----------
function createHeart(canvas, app) {
  const ctx = canvas.getContext("2d");
  const people = HEART.people.map(([x, y, level], i) => ({ x, y, level, i, red: 0 }));
  let target = 0;
  let changedAt = 0;
  let from = 0;
  let edge = 0;
  let edgeShown = 0;
  let beating = !still.matches;
  let frame = 0;
  let color = {};
  let size = { w: 0, h: 0, scale: 1 };

  const recolor = () => {
    const css = getComputedStyle(app);
    color = Object.fromEntries(["person", "red", "cutoff"].map((n) => [n, css.getPropertyValue("--" + n).trim()]));
    wake();
  };

  const resize = () => {
    const box = canvas.parentElement.getBoundingClientRect();
    if (!box.width) return;
    const dpr = Math.min(devicePixelRatio || 1, 2);
    canvas.width = box.width * dpr;
    canvas.height = box.height * dpr;
    size = { w: box.width, h: box.height, dpr, scale: Math.min(box.width / 2.2, box.height / 2.02) };
    wake();
  };

  // Two quick swells, then rest: lub-dub, 58 times a minute
  const swell = (t, at) => Math.exp(-(((t - at) / 0.055) ** 2));
  const pulse = (seconds) => {
    const t = ((seconds % 1.034) + 1.034) % 1.034;
    return swell(t, 0.14) + 0.55 * swell(t, 0.42);
  };

  const draw = (now) => {
    frame = 0;
    const { w, h, dpr, scale } = size;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.translate(w / 2, h / 2);
    const seconds = now / 1000;
    const radius = scale * 0.0187;
    let moving = beating;

    for (const layer of [0, 1]) {
      ctx.fillStyle = layer ? color.red : color.person;
      for (const p of people) {
        if (layer === 0) {
          // Color spreads outward from the center, one ring of people at a time
          const goal = p.i < target ? 1 : 0;
          const delay = (Math.abs(p.i - from) / 1000) * 900;
          if (still.matches) p.red = goal;
          else if (now - changedAt > delay) p.red += (goal - p.red) * 0.16;
          if (Math.abs(goal - p.red) > 0.01) moving = true;
          else p.red = goal;
        }
        const amount = layer ? p.red : 1 - p.red;
        if (amount <= 0) continue;
        const push = 1 + (beating ? 0.03 * pulse(seconds - p.level * 0.05) : 0);
        ctx.globalAlpha = amount;
        ctx.beginPath();
        ctx.arc(p.x * scale * push, -p.y * scale * push, radius * (layer ? 1.14 : 1), 0, 6.2832);
        ctx.fill();
      }
    }

    edgeShown += ((edge ? 1 : 0) - edgeShown) * (still.matches ? 1 : 0.1);
    if (Math.abs((edge ? 1 : 0) - edgeShown) > 0.01) moving = true;
    if (edge && edgeShown > 0.02) {
      const level = (people[edge - 1].level + people[edge].level) / 2;
      const push = 1 + (beating ? 0.03 * pulse(seconds - level * 0.05) : 0);
      ctx.globalAlpha = edgeShown;
      ctx.strokeStyle = color.cutoff;
      ctx.lineWidth = Math.max(1.5, scale * 0.009);
      ctx.beginPath();
      for (const [x, y] of HEART.outline) ctx.lineTo(x * level * scale * push, -y * level * scale * push);
      ctx.closePath();
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    if (moving && !document.hidden) wake();
  };
  const wake = () => { if (!frame) frame = requestAnimationFrame(draw); };

  const observer = new ResizeObserver(resize);
  observer.observe(canvas.parentElement);
  document.addEventListener("visibilitychange", wake);

  return {
    recolor,
    light(n) {
      if (n === target) return;
      from = target;
      target = n;
      changedAt = performance.now();
      wake();
    },
    outline(n) { edge = n; wake(); },
    toggle() { beating = !beating; wake(); return beating; },
    stop() { cancelAnimationFrame(frame); observer.disconnect(); document.removeEventListener("visibilitychange", wake); },
  };
}
