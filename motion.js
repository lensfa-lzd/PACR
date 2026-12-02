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

  // 2. Active nav section highlight (handles bottom #citation & clears above #method)
  const links = Array.from(doc.querySelectorAll('header nav a[href^="#"]'));
  const navEntries = [];
  for (const link of links) {
    const href = link.getAttribute("href") || "";
    const id = href.slice(1);
    const section = id ? doc.getElementById(id) : null;
    if (section) navEntries.push({ section, link });
  }
  if (navEntries.length > 0) {
    const setActiveLink = (activeLink) => {
      for (const { link } of navEntries) {
        if (link === activeLink) link.setAttribute("aria-current", "location");
        else link.removeAttribute("aria-current");
      }
    };
    const updateActiveNav = () => {
      const vh = win.innerHeight || 900;
      const docEl = doc.documentElement;
      const scrollHeight = docEl && typeof docEl.scrollHeight === "number" ? docEl.scrollHeight : 0;
      const scrollY = typeof win.scrollY === "number" ? win.scrollY : 0;

      if (scrollHeight > 0 && scrollY > 0 && scrollY + vh >= scrollHeight - 4) {
        setActiveLink(navEntries[navEntries.length - 1].link);
        return;
      }

      const cutoff = vh * 0.38;
      let active = null;
      for (const entry of navEntries) {
        if (typeof entry.section.getBoundingClientRect !== "function") continue;
        if (entry.section.getBoundingClientRect().top <= cutoff) {
          active = entry.link;
        }
      }
      setActiveLink(active);
    };

    let rafPending = false;
    const scheduleUpdate = () => {
      if (typeof win.requestAnimationFrame === "function") {
        if (rafPending) return;
        rafPending = true;
        win.requestAnimationFrame(() => {
          rafPending = false;
          updateActiveNav();
        });
      } else {
        updateActiveNav();
      }
    };

    if (typeof win.addEventListener === "function") {
      win.addEventListener("scroll", scheduleUpdate, { passive: true });
      win.addEventListener("resize", scheduleUpdate, { passive: true });
      win.addEventListener("hashchange", updateActiveNav);
    }
    if (hasIO) {
      const navObs = new win.IntersectionObserver(updateActiveNav, { threshold: [0, 0.2] });
      for (const { section } of navEntries) {
        navObs.observe(section);
      }
    }
    updateActiveNav();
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
