const cases = {
  micro: ["Micro", "Light rain at dusk", "At 2 s, the baseline has overshot the left turn. With PACR, the short-wheelbase car follows a gentler curve into the lane.", "overshooting the turn", "entering the lane", 2],
  passenger: ["Passenger", "Clear morning", "At 2 s, the baseline sedan has drifted across the centerline. With PACR, the executed trajectory stays in the intended lane.", "crossing the centerline", "remaining in its lane", 2],
  performance: ["Performance", "Light rain at dusk", "At 4 s, the baseline has steered back toward the curb after overshooting the turn. With PACR, the car tracks the planned lane entry.", "veering toward the curb", "tracking its lane entry", 4],
  van: ["Van", "Heavy rain at night", "At 4 s, the baseline van has skidded into the left barrier. With PACR, a more gradual lane change keeps the van on course.", "skidding into the barrier", "completing a gradual lane change", 4]
};

const choices = document.querySelector("#choices");
for (const [key, [name, weather, observation, before, after, seconds]] of Object.entries(cases)) {
  const label = document.createElement("label");
  const radio = document.createElement("input");
  radio.type = "radio";
  radio.name = "platform";
  radio.value = key;
  radio.checked = key === "micro";
  label.append(radio, name);
  choices.append(label);
  radio.addEventListener("change", () => {
    document.querySelector("#condition").textContent = name + " · " + weather;
    document.querySelector("#observation").textContent = observation;
    document.querySelector("#sequence").href = "assets/" + key + "-sequence.png";
    for (const [variant, description] of [["baseline", before], ["pacr", after]]) {
      const img = document.getElementById(variant);
      img.src = "assets/" + key + "-" + variant + ".webp";
      img.alt = name + " " + description + " at " + seconds + " seconds";
    }
  });
}
choices.hidden = false;
