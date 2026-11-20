/* GlycoLens AI – landing page behaviour (vanilla JS, no dependencies) */
(function () {
    "use strict";

    var navbar = document.getElementById("navbar");
    var menuBtn = document.getElementById("menuBtn");
    var closeBtn = document.getElementById("closeBtn");
    var offcanvas = document.getElementById("offcanvas");
    var overlay = document.getElementById("overlay");
    var toTop = document.getElementById("toTop");
    var brandText = document.getElementById("brandText");

    /* ---- Offcanvas menu ---- */
    function openMenu() {
        offcanvas.classList.add("open");
        overlay.classList.add("show");
        offcanvas.setAttribute("aria-hidden", "false");
        menuBtn.setAttribute("aria-expanded", "true");
        document.body.style.overflow = "hidden";
    }
    function closeMenu() {
        offcanvas.classList.remove("open");
        overlay.classList.remove("show");
        offcanvas.setAttribute("aria-hidden", "true");
        menuBtn.setAttribute("aria-expanded", "false");
        document.body.style.overflow = "";
    }
    menuBtn.addEventListener("click", openMenu);
    closeBtn.addEventListener("click", closeMenu);
    overlay.addEventListener("click", closeMenu);
    document.addEventListener("keydown", function (e) { if (e.key === "Escape") closeMenu(); });
    offcanvas.querySelectorAll("a").forEach(function (a) { a.addEventListener("click", closeMenu); });
    window.addEventListener("resize", function () { if (window.innerWidth >= 992) closeMenu(); });

    /* ---- Navbar solid on scroll + back-to-top ---- */
    function onScroll() {
        var y = window.scrollY || document.documentElement.scrollTop;
        navbar.classList.toggle("scrolled", y > 40);
        toTop.classList.toggle("show", y > 500);
    }
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
    toTop.addEventListener("click", function () { window.scrollTo({ top: 0, behavior: "smooth" }); });

    /* ---- Brand click pulse (as in the reference design) ---- */
    if (brandText) {
        brandText.addEventListener("click", function () {
            brandText.classList.add("pulse");
            setTimeout(function () { brandText.classList.remove("pulse"); }, 700);
        });
    }

    /* ---- Scroll-reveal ---- */
    var reveals = document.querySelectorAll(".reveal");
    if ("IntersectionObserver" in window) {
        var io = new IntersectionObserver(function (entries) {
            entries.forEach(function (entry) {
                if (entry.isIntersecting) {
                    entry.target.classList.add("visible");
                    io.unobserve(entry.target);
                }
            });
        }, { threshold: 0.12 });
        reveals.forEach(function (el, i) {
            el.style.transitionDelay = (i % 4) * 80 + "ms";
            io.observe(el);
        });
    } else {
        reveals.forEach(function (el) { el.classList.add("visible"); });
    }

    /* ---- Scroll-spy: highlight active nav link ---- */
    var links = document.querySelectorAll(".nav-links .nav-link");
    var sections = [];
    links.forEach(function (l) {
        var s = document.querySelector(l.getAttribute("href"));
        if (s) sections.push({ link: l, el: s });
    });
    if ("IntersectionObserver" in window) {
        var spy = new IntersectionObserver(function (entries) {
            entries.forEach(function (entry) {
                if (entry.isIntersecting) {
                    links.forEach(function (l) { l.classList.remove("active"); });
                    sections.forEach(function (s) {
                        if (s.el === entry.target) s.link.classList.add("active");
                    });
                }
            });
        }, { rootMargin: "-45% 0px -50% 0px" });
        sections.forEach(function (s) { spy.observe(s.el); });
    }

    /* ---- Team photos: hide image if file is missing so the placeholder shows ---- */
    document.querySelectorAll("img[data-team-photo]").forEach(function (img) {
        img.addEventListener("error", function () { img.style.display = "none"; });
    });

    /* ---- Footer year ---- */
    var yr = document.getElementById("year");
    if (yr) yr.textContent = new Date().getFullYear();
})();