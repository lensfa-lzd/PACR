function fallbackCopy(doc, text) {
  if (!doc || !doc.body || typeof doc.execCommand !== "function") return false;
  const ta = doc.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  ta.style.pointerEvents = "none";
  doc.body.append(ta);
  ta.select();
  if (typeof ta.setSelectionRange === "function") {
    ta.setSelectionRange(0, text.length);
  }
  let ok = false;
  try {
    ok = !!doc.execCommand("copy");
  } catch (_) {
    ok = false;
  }
  if (typeof ta.remove === "function") {
    ta.remove();
  } else if (ta.parentNode && typeof ta.parentNode.removeChild === "function") {
    ta.parentNode.removeChild(ta);
  }
  return ok;
}

function copyText(win, doc, text) {
  const clip = win && win.navigator && win.navigator.clipboard;
  if (clip && typeof clip.writeText === "function") {
    return clip.writeText(text).then(
      () => true,
      () => fallbackCopy(doc, text)
    );
  }
  return Promise.resolve(fallbackCopy(doc, text));
}

function initPageMotion(win, doc) {
  if (!win || !doc) return;

  const prefersReduced =
    typeof win.matchMedia === "function" &&
    !!win.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const hasIO = typeof win.IntersectionObserver === "function";

  // 1. Progressive scroll-reveal
  if (!prefersReduced && hasIO && doc.documentElement) {
    doc.documentElement.classList.add("js-motion");
    const targets = Array.from(doc.querySelectorAll("#teaser, #method, #benchmark, #results, #citation"));
    const revealObs = new win.IntersectionObserver(
      (entries, observer) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            observer.unobserve(entry.target);
          }
        }
      },
      { threshold: 0.08, rootMargin: "0px 0px -32px 0px" }
    );
    const fold = (win.innerHeight || 900) * 0.95;
    for (const el of targets) {
      el.classList.add("reveal");
      const rect = typeof el.getBoundingClientRect === "function" ? el.getBoundingClientRect() : null;
      if (rect && rect.top < fold) {
        el.classList.add("is-visible");
      } else {
        revealObs.observe(el);
      }
    }
  }

  // 2. Active nav section highlight
  if (hasIO) {
    const links = Array.from(doc.querySelectorAll('header nav a[href^="#"]'));
    const linkById = new Map();
    for (const link of links) {
      const href = link.getAttribute("href") || "";
      const id = href.slice(1);
      const section = id ? doc.getElementById(id) : null;
      if (section) linkById.set(section, link);
    }
    if (linkById.size > 0) {
      const navObs = new win.IntersectionObserver(
        (entries) => {
          for (const entry of entries) {
            if (!entry.isIntersecting) continue;
            const active = linkById.get(entry.target);
            if (!active) continue;
            for (const link of links) {
              if (link === active) link.setAttribute("aria-current", "location");
              else link.removeAttribute("aria-current");
            }
          }
        },
        { rootMargin: "-22% 0px -60% 0px", threshold: 0 }
      );
      for (const section of linkById.keys()) {
        navObs.observe(section);
      }
    }
  }

  // 3. One-click copy buttons on code & BibTeX blocks
  const pres = Array.from(doc.querySelectorAll("#pacr-code pre, #citation pre"));
  for (const pre of pres) {
    if (!pre.parentNode) continue;
    const wrap = doc.createElement("div");
    wrap.classList.add("code-wrap");
    pre.parentNode.insertBefore(wrap, pre);
    wrap.append(pre);

    const btn = doc.createElement("button");
    btn.type = "button";
    btn.classList.add("copy-btn");
    btn.setAttribute("aria-label", "Copy code to clipboard");
    btn.textContent = "Copy";

    const status = doc.createElement("span");
    status.classList.add("sr");
    status.setAttribute("aria-live", "polite");

    wrap.append(btn, status);

    let resetTimer = null;
    btn.addEventListener("click", () => {
      const codeEl = typeof pre.querySelector === "function" ? pre.querySelector("code") : null;
      const text = codeEl ? codeEl.textContent : pre.textContent;
      copyText(win, doc, text).then((ok) => {
        if (resetTimer && typeof win.clearTimeout === "function") {
          win.clearTimeout(resetTimer);
        }
        if (ok) {
          btn.dataset.state = "copied";
          btn.textContent = "Copied ✓";
          status.textContent = "Copied to clipboard";
        } else {
          btn.dataset.state = "error";
          btn.textContent = "Failed";
          status.textContent = "Copy failed";
        }
        resetTimer = win.setTimeout(() => {
          delete btn.dataset.state;
          btn.textContent = "Copy";
          status.textContent = "";
        }, 1800);
      });
    });
  }
}

if (typeof window !== "undefined" && typeof document !== "undefined") {
  initPageMotion(window, document);
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { initPageMotion };
}
