const cases = {
  micro: {
    name: "Micro",
    weather: "Light rain at dusk",
    observation:
      "As the short-wheelbase car enters the left turn, the baseline overshoots toward the left curb. With PACR, the gentler plan stays within vehicle dynamics for a smooth lane entry.",
    alt: "Synchronized closed-loop clip comparing baseline micro car overshooting the left turn into the curb against PACR entering the lane smoothly"
  },
  passenger: {
    name: "Passenger",
    weather: "Clear morning",
    observation:
      "Passing oncoming traffic, the baseline sedan drifts across the centerline and sideswipes the next car. With PACR, smoother plans keep the executed path safely inside its lane.",
    alt: "Synchronized closed-loop clip comparing baseline passenger sedan drifting across the centerline into oncoming traffic against PACR staying in its lane"
  },
  performance: {
    name: "Performance",
    weather: "Light rain at dusk",
    observation:
      "Through the wet intersection turn, the baseline overshoots left and oscillates into an oncoming car. With PACR, tight plan-to-execution alignment carries the coupe cleanly into the lane.",
    alt: "Synchronized closed-loop clip comparing baseline performance coupe overshooting the wet turn and colliding against PACR tracking the lane entry cleanly"
  },
  van: {
    name: "Van",
    weather: "Heavy rain at night",
    observation:
      "During a lane change on rain-slicked asphalt, the heavy baseline van loses traction and skids into the left barrier. With PACR, a gentler trajectory stays within tire grip limits.",
    alt: "Synchronized closed-loop clip comparing baseline van skidding into the left barrier in heavy rain against PACR completing a controlled lane change"
  }
};

const LEGEND_OVERLAY = "Dashed · planned<br>Cyan · executed";
const LEGEND_CLEAN = "Clean camera view<br>Enable Trajectory to compare plans";

function initCaseViewer(doc, ImageCtor) {
  const choices = doc.querySelector("#choices");
  const overlayWrap = doc.getElementById("overlay-wrap");
  const overlayToggle = doc.getElementById("overlay-toggle");
  const condition = doc.querySelector("#condition");
  const observation = doc.querySelector("#observation");
  const sequence = doc.querySelector("#sequence");
  const legend = doc.getElementById("legend");
  const stage = doc.querySelector(".compare-stage");
  const img = doc.getElementById("case-anim");

  if (!choices || !img) return;

  let currentKey = "micro";
  let showOverlay = overlayToggle ? !!overlayToggle.checked : true;
  let requestId = 0;

  function applySelection(preload) {
    const item = cases[currentKey];
    if (!item) return;

    const mode = showOverlay ? "overlay" : "clean";
    const nextSrc = "assets/" + currentKey + "-" + mode + ".webp";
    const nextAlt = item.alt + (showOverlay ? " with trajectory overlays" : " without trajectory overlays");

    if (condition) condition.textContent = item.name + " · " + item.weather;
    if (observation) observation.textContent = item.observation;
    if (sequence) sequence.href = "assets/" + currentKey + "-sequence.png";
    if (legend) {
      legend.classList.toggle("is-clean", !showOverlay);
      legend.innerHTML = showOverlay ? LEGEND_OVERLAY : LEGEND_CLEAN;
    }

    const req = ++requestId;
    const currentSrc = typeof img.getAttribute === "function" ? img.getAttribute("src") : img.src;
    if (!preload || currentSrc === nextSrc) {
      img.alt = nextAlt;
      if (stage) stage.classList.remove("is-loading");
      return;
    }

    if (stage) stage.classList.add("is-loading");

    const loader = new ImageCtor();
    const finish = () => {
      if (req !== requestId) return;
      img.src = nextSrc;
      img.alt = nextAlt;
      if (stage) stage.classList.remove("is-loading");
    };
    const onFail = () => {
      if (req !== requestId) return;
      if (loader.complete && loader.naturalWidth > 0) {
        finish();
      } else if (stage) {
        stage.classList.remove("is-loading");
      }
    };

    if (typeof loader.decode === "function") {
      loader.src = nextSrc;
      loader.decode().then(finish, onFail);
    } else {
      loader.onload = finish;
      loader.onerror = onFail;
      loader.src = nextSrc;
    }
  }

  for (const [key, item] of Object.entries(cases)) {
    const label = doc.createElement("label");
    const radio = doc.createElement("input");
    radio.type = "radio";
    radio.name = "platform";
    radio.value = key;
    radio.checked = key === currentKey;
    label.append(radio, item.name);
    choices.append(label);
    radio.addEventListener("change", () => {
      if (!radio.checked) return;
      currentKey = key;
      applySelection(true);
    });
  }

  if (overlayToggle) {
    overlayToggle.addEventListener("change", () => {
      showOverlay = !!overlayToggle.checked;
      applySelection(true);
    });
  }

  choices.hidden = false;
  if (overlayWrap) overlayWrap.hidden = false;
  applySelection(false);
}

if (typeof document !== "undefined") {
  initCaseViewer(document, Image);
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { cases, initCaseViewer };
}
