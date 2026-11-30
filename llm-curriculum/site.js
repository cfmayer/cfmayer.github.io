(function () {
  var key = "llm-curriculum-theme";
  var root = document.documentElement;
  var saved = null;
  try { saved = localStorage.getItem(key); } catch (err) { saved = null; }
  if (saved === "light" || saved === "dark") root.setAttribute("data-theme", saved);

  var button = document.getElementById("theme");
  if (!button) return;

  function darkNow() {
    var choice = root.getAttribute("data-theme");
    if (choice === "dark") return true;
    if (choice === "light") return false;
    return window.matchMedia("(prefers-color-scheme: dark)").matches;
  }

  function paint() {
    var dark = darkNow();
    button.textContent = dark ? "Light mode" : "Dark mode";
    button.setAttribute("aria-pressed", dark ? "true" : "false");
  }

  paint();
  button.addEventListener("click", function () {
    var next = darkNow() ? "light" : "dark";
    root.setAttribute("data-theme", next);
    try { localStorage.setItem(key, next); } catch (err) {}
    paint();
  });
})();
