/* The article's "listen" player, used by _includes/listen.html.
   It is a separate file because the production build joins an inline script into one line, where a // comment
   swallows the rest. */
(() => {
  const box = document.querySelector('[data-listen]');
  const audio = box.querySelector('audio');
  const [play, speed, time, label, track, words] = ['.listen-play', '.listen-speed', '.listen-time',
    '.listen-section', '.listen-track', '.listen-words'].map((s) => box.querySelector(s));
  const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
  const speeds = [1, 1.25, 1.5, 2, 0.75];
  let data = null;
  let parts = [];
  let shown = '';

  // Each sentence gets the share of its line's time that matches its length, and each word likewise.
  // Line times are exact; word times inside a line are an estimate.
  const sentences = [];
  const build = (json) => {
    data = json;
    for (const line of data.lines) {
      let at = line.start;
      const per = (line.end - line.start) / line.text.length;
      for (const text of line.text.match(/[^.?!]+[.?!"]*\s*/g) || [line.text]) {
        const list = text.trim().split(/\s+/).map((w) => {
          const word = { w, start: at };
          at += (w.length + 1) * per;
          return word;
        });
        sentences.push(list);
      }
    }
    data.sections.forEach((section, i) => {
      section.end = i + 1 < data.sections.length ? data.sections[i + 1].start : data.duration;
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'listen-part';
      button.title = section.title;
      button.setAttribute('aria-label', `Play from: ${section.title}`);
      button.style.flexGrow = section.end - section.start;
      button.innerHTML = '<i><b></b></i>';
      button.addEventListener('click', (event) => {
        const r = button.getBoundingClientRect();
        const share = event.detail ? (event.clientX - r.left) / r.width : 0;
        audio.currentTime = section.start + share * (section.end - section.start);
        audio.play().catch(() => {});
      });
      track.appendChild(button);
    });
    parts = [...track.querySelectorAll('b')];
    draw();
  };

  const draw = () => {
    const t = audio.currentTime;
    const total = audio.duration || (data && data.duration);
    if (total) time.textContent = t ? `${clock(t)} / ${clock(total)}` : clock(total);
    if (!data) return;
    data.sections.forEach((s, i) => {
      parts[i].style.width = `${Math.min(1, Math.max(0, (t - s.start) / (s.end - s.start))) * 100}%`;
    });
    if (!t) return;
    const n = data.sections.filter((s) => s.start <= t).length - 1;
    label.textContent = `${n + 1}/${data.sections.length} · ${data.sections[n].title}`;
    let k = 0;
    while (k + 1 < sentences.length && sentences[k + 1][0].start <= t) k += 1;
    if (shown !== k) {
      shown = k;
      words.hidden = false;
      words.replaceChildren(...sentences[k].flatMap(({ w }) => {
        const span = document.createElement('span');
        span.textContent = w;
        return [span, ' '];
      }));
    }
    const spans = words.querySelectorAll('span');
    const current = sentences[k].filter((x) => x.start <= t).length - 1;
    spans.forEach((s, i) => { s.className = i === current ? 'on' : i < current ? 'said' : ''; });
  };

  // Once started, the player stays centred under the text while you scroll away from it
  const slot = box.parentElement;
  const follow = box.querySelector('.listen-follow');
  const place = () => {
    const r = slot.getBoundingClientRect();
    const float = r.bottom < 0;
    if (float && !box.classList.contains('floating')) slot.style.minHeight = `${slot.offsetHeight}px`;
    box.classList.toggle('floating', float);
    box.style.left = float ? `${r.left}px` : '';
    box.style.width = float ? `${r.width}px` : '';
    if (!float) slot.style.minHeight = '';
  };
  addEventListener('scroll', place, { passive: true });
  addEventListener('resize', place);
  place();
  audio.addEventListener('play', () => {
    setFollow(true);   // pressing play starts following again, whatever was scrolled before
    // load every figure now: one arriving late would push the page under the reader
    document.querySelectorAll('article .content img[loading="lazy"]').forEach((i) => { i.loading = 'eager'; });
    place();
  });

  // Follow: bring what is being talked about to the middle of the screen, until you scroll yourself
  const setFollow = (on) => follow.setAttribute('aria-pressed', String(on));
  let target = '';
  let marked = [];
  const mark = (el) => {
    marked.forEach((m) => m.classList.remove('listen-mark'));
    marked = el ? [el] : [];
    // a heading takes the text directly under it along, when there is some
    const next = el && /^H/.test(el.tagName) && el.nextElementSibling;
    if (next && ['P', 'BLOCKQUOTE', 'UL', 'OL'].includes(next.tagName)) marked.push(next);
    marked.forEach((m) => m.classList.add('listen-mark'));
  };
  audio.addEventListener('ended', () => { mark(null); target = ''; });
  const show = (force) => {
    if (!data) return;
    const line = data.lines.filter((l) => l.show && l.start <= audio.currentTime + 0.05).pop();
    if (!line || (!force && line.show === target)) return;
    target = line.show;
    // "#id" is looked up by id (an id may start with a digit); otherwise take the copy visible in this theme
    const el = target[0] === '#' ? document.getElementById(target.slice(1))
      : [...document.querySelectorAll(`article .content ${target}`)].find((e) => e.getClientRects().length);
    if (!el) return;
    mark(el);
    if (follow.getAttribute('aria-pressed') !== 'true') return;
    const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
    // centre it in the space above the player; headings and tall figures go just under the top bar
    const free = innerHeight - (box.classList.contains('floating') ? box.offsetHeight + 16 : 0);
    const r = el.getBoundingClientRect();
    const gap = /^H/.test(el.tagName) ? 70 : Math.max(70, (free - r.height) / 2);
    scrollTo({ top: scrollY + r.top - gap, behavior: calm ? 'auto' : 'smooth' });
  };
  follow.addEventListener('click', () => {
    setFollow(follow.getAttribute('aria-pressed') !== 'true');
    show(true);
  });
  for (const e of ['wheel', 'touchmove']) {
    addEventListener(e, (event) => { if (!audio.paused && !box.contains(event.target)) setFollow(false); }, { passive: true });
  }
  addEventListener('keydown', (e) => {
    if (['ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'Home', 'End'].includes(e.key) && !audio.paused) setFollow(false);
  });
  audio.addEventListener('timeupdate', () => { if (!audio.paused) show(false); });
  audio.addEventListener('seeked', () => show(true));

  fetch(box.dataset.timing).then((r) => r.json()).then(build);
  audio.addEventListener('loadedmetadata', draw);
  audio.addEventListener('timeupdate', draw);
  let frame;
  const loop = () => { draw(); if (!audio.paused) frame = requestAnimationFrame(loop); };
  for (const e of ['play', 'pause', 'ended']) {
    audio.addEventListener(e, () => {
      box.classList.toggle('playing', !audio.paused);
      play.setAttribute('aria-label', audio.paused ? 'Play the short version' : 'Pause');
      cancelAnimationFrame(frame);
      loop();
    });
  }
  play.addEventListener('click', () => (audio.paused ? audio.play().catch(() => {}) : audio.pause()));
  play.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowRight') audio.currentTime += 10;
    if (e.key === 'ArrowLeft') audio.currentTime -= 10;
  });
  speed.addEventListener('click', () => {
    const next = speeds[(speeds.indexOf(audio.playbackRate) + 1) % speeds.length];
    audio.playbackRate = next;
    speed.textContent = `${next}×`;
  });
})();
