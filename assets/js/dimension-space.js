/* Units explorer: search the quantities of dimension-data.js, see each on a 3D view or a seven-axis chart,
   with its formulas and the quantities that share its units.
   Used by the physics-informed feature engineering post. */
(async () => {
  const box = document.getElementById('dim-space');
  if (!box || !window.DIMENSION_DATA) return;

  // base units in the order of the wheel figure
  const U = ['s', 'm', 'kg', 'A', 'K', 'mol', 'cd'];
  const NAMES = { s: 'time', m: 'length', kg: 'mass', A: 'current', K: 'temperature', mol: 'amount', cd: 'light' };
  const Q = {};                                       // name -> exponents on the base units
  const INFO = {};
  for (const [name, symbol, dims, unit, forms] of window.DIMENSION_DATA) {
    Q[name] = Object.fromEntries(dims.split(' ').filter(Boolean).map((part) => {
      const [, u, e] = part.match(/^([A-Za-z]+)(-?\d+)?$/);
      return [u, Number(e || 1)];
    }));
    INFO[name] = { symbol, unit, forms };
  }
  const product = (name) => used(name).map((u) => power(u, Q[name][u])).join(' · ') || 'no unit';
  const twins = (name) => Object.keys(Q).filter((other) => other !== name && U.every((u) => (Q[other][u] || 0) === (Q[name][u] || 0)));
  const used = (q) => ['kg', 'm', 's', 'A', 'K', 'mol', 'cd'].filter((u) => Q[q][u]);   // the usual writing order
  const sup = (n) => String(n).split('').map((ch) => ({ '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴' }[ch])).join('');
  const power = (u, n) => (n === 1 ? u : u + sup(n));

  const isDark = () => {
    const probe = getComputedStyle(document.body).backgroundColor.match(/\d+/g) || [255, 255, 255];
    return Number(probe[0]) + Number(probe[1]) + Number(probe[2]) < 380;
  };
  const colours = () => {
    const dark = isDark();
    return dark
      ? { ink: '#e8e8ec', grid: '#565b66', path: '#ffd43b', s: '#4dabf7', m: '#51cf66', kg: '#ff6b6b', A: '#ffa94d', K: '#b197fc', mol: '#9aa0ab', cd: '#3bc9db' }
      : { ink: '#1f1f24', grid: '#b6bcc6', path: '#e67700', s: '#1864ab', m: '#2b8a3e', kg: '#c92a2a', A: '#d9480f', K: '#6741d9', mol: '#6b7280', cd: '#0b7285' };
  };

  let chosen = 'energy';
  let axes = ['m', 'kg', 's'];                       // x, y, z of the 3D view

  // keep the axes that are still needed, bring in the missing units
  const fit = () => {
    const need = used(chosen).sort((a, b) => Math.abs(Q[chosen][b]) - Math.abs(Q[chosen][a])).slice(0, 3);
    const missing = need.filter((u) => !axes.includes(u));
    axes = axes.map((u) => (need.includes(u) || !missing.length ? u : missing.shift()));
  };

  // small drawings of the units: length is a segment, a square or a cube; the others repeat
  const icon = (u, n) => `/assets/img/graphics/post_13/${isDark() ? 'dark' : 'light'}/unit-${u === 'm' && n > 1 ? `m${n}` : u}.webp`;
  const pictures = (u, n) => `<img src="${icon(u, n)}" alt="${power(u, n)}" title="${power(u, n)}" data-icon>`.repeat(u === 'm' ? 1 : n);
  const madeOf = (name) => {
    const side_ = (sign) => used(name).filter((u) => Math.sign(Q[name][u]) === sign).map((u) => `<span>${pictures(u, Math.abs(Q[name][u]))}</span>`).join('');
    const top = side_(1);
    const bottom = side_(-1);
    if (!top && !bottom) return '';
    return `<div class="dim-made"><div>${top || '<span>1</span>'}</div>${bottom ? `<div class="under">${bottom}</div>` : ''}</div>`;
  };
  const tileIcons = (name) => {
    const part = (sign) => used(name).filter((u) => Math.sign(Q[name][u]) === sign).map((u) => `<img src="${icon(u, Math.abs(Q[name][u]))}" alt="" data-icon>`).join('');
    return part(1) + (part(-1) ? `<i>/</i>${part(-1)}` : '');
  };

  // ---- controls -----------------------------------------------------------------------------
  const el = (tag, attrs = {}, parent = null) => {
    const node = document.createElement(tag);
    Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
    if (parent) parent.appendChild(node);
    return node;
  };
  box.textContent = '';
  const style = el('style', {}, box);
  style.textContent = `
    #dim-space { --pad:1.25rem; --zone:color-mix(in srgb, currentColor 5%, var(--main-bg)); border:1px solid var(--main-border-color); border-radius:1rem; padding:var(--pad); margin:1.5rem 0 1.75rem; background:var(--main-bg); container-type:inline-size; line-height:1.5 }
    #dim-space .dim-bar { display:flex; flex-wrap:wrap; gap:.5rem; align-items:center }
    #dim-space .dim-head { margin-bottom:1rem }
    #dim-space .dim-head input { flex:1 1 12rem; width:auto; padding:.45rem .8rem }
    #dim-space .dim-body { display:grid; grid-template-columns:minmax(0,3fr) minmax(0,2fr); grid-template-areas:'library library' 'view panel'; gap:1.25rem; align-items:start }
    #dim-space .dim-library { grid-area:library; display:flex; flex-direction:column; gap:.6rem; min-width:0; min-height:0 }
    #dim-space .dim-library .dim-bar { gap:.35rem }
    #dim-space .dim-library small { width:100%; opacity:.7 }
    #dim-space .dim-tiles { display:grid; grid-template-columns:repeat(auto-fill,minmax(5.8rem,1fr)); grid-auto-rows:5.4rem; gap:.45rem; max-height:calc(2 * 5.4rem + .45rem + .7rem); overflow-y:auto; padding:.35rem; border-radius:.7rem; background:var(--zone); scrollbar-width:thin; scroll-snap-type:y mandatory; scroll-padding-top:.35rem }
    #dim-space .dim-tile { display:flex; flex-direction:column; align-items:center; justify-content:center; gap:.15rem; padding:.25rem; border:1px solid var(--main-border-color); border-radius:.55rem; background:var(--main-bg); color:inherit; cursor:pointer; scroll-snap-align:start }
    #dim-space .dim-tile:hover { border-color:var(--link-color) }
    #dim-space .dim-tile b { font-family:Cambria,'STIX Two Text',serif; font-size:1.4rem; line-height:1.15 }
    #dim-space .dim-tile span { font-size:.68rem; line-height:1.1; text-align:center }
    #dim-space .dim-tile em { display:flex; align-items:center; justify-content:center; gap:1px; height:.95rem; font-style:normal }
    #dim-space .dim-tile em img { width:.85rem; height:.85rem; margin:0 }
    #dim-space .dim-tile em i { font-style:normal; opacity:.6; font-size:.75rem }
    #dim-space .dim-made { display:inline-flex; flex-direction:column; align-items:center; margin-top:.7rem; min-width:6rem }
    #dim-space .dim-made > div { display:flex; gap:.7rem; justify-content:center; align-items:center; padding:.3rem .5rem }
    #dim-space .dim-made .under { border-top:2px solid currentColor; align-self:stretch }
    #dim-space .dim-made span { display:flex; gap:.15rem }
    #dim-space .dim-made img { width:2rem; height:2rem; margin:0 }
    #dim-space .dim-tile.active { border-color:var(--link-color); box-shadow:0 0 0 2px var(--link-color) inset }
    #dim-space .dim-view { grid-area:view; min-width:0; display:flex; flex-direction:column; gap:.75rem; padding:.75rem; border-radius:.7rem; background:var(--zone) }
    #dim-space .dim-axes { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.6rem }
    #dim-space .dim-axes label { display:flex; align-items:center; gap:.35rem; margin:0 }
    #dim-space .dim-axes select { flex:1; min-width:0 }
    #dim-space .dim-note { text-align:center; margin:0; font-size:.85rem; opacity:.8 }
    #dim-space .dim-note:empty { display:none }
    #dim-space aside { grid-area:panel; min-width:0; padding:1rem 1.1rem; border-radius:.7rem; background:var(--zone) }
    #dim-space aside h4 { margin:0 0 .35rem; font-size:1.1rem }
    #dim-space aside .big { font-family:Cambria,'STIX Two Text',serif; font-size:3rem; line-height:1.1 }
    #dim-space aside small { display:block; opacity:.75; margin:1.1rem 0 .4rem; line-height:1.45 }
    #dim-space aside .dim-formula { font-size:1.15rem; min-height:2.2rem; overflow-x:auto; overflow-y:hidden }
    #dim-space aside .chip { border:1px solid var(--main-border-color); border-radius:1rem; background:var(--main-bg); color:inherit; font-size:.8rem; padding:.2rem .7rem; margin:0 .3rem .4rem 0; cursor:pointer }
    #dim-space aside .chip.active { border-color:var(--link-color); box-shadow:0 0 0 1px var(--link-color) inset }
    @container (max-width:34rem) {
      #dim-space .dim-body { grid-template-columns:minmax(0,1fr); grid-template-areas:'library' 'view' 'panel' }
      #dim-space .dim-axes { grid-template-columns:minmax(0,1fr) }
    }
    /* full screen: a list, a large view and the details side by side */
    #dim-space.is-full { position:fixed; inset:0; z-index:2000; margin:0; border:0; border-radius:0; display:flex; flex-direction:column; overflow:auto }
    @media (min-width:900px) {
      #dim-space.is-full .dim-body { flex:1; min-height:0; grid-template-columns:minmax(17rem,24rem) minmax(0,1fr) minmax(17rem,23rem); grid-template-rows:minmax(0,1fr); grid-template-areas:'library view panel'; align-items:stretch }
      #dim-space.is-full .dim-tiles { flex:1; min-height:0; max-height:none; align-content:start }
      #dim-space.is-full .dim-view, #dim-space.is-full aside { overflow:auto }
      #dim-space.is-full .dim-view { justify-content:center }
      #dim-space.is-full svg { max-height:calc(100vh - 16rem) }
    }`;
  const bar = el('div', { class: 'dim-bar dim-head' }, box);
  const search = el('input', { type: 'search', class: 'form-control form-control-sm', placeholder: 'Search a quantity, a unit or a formula', 'aria-label': 'Search quantities' }, bar);
  const surprise = el('button', { type: 'button', class: 'btn btn-sm btn-outline-secondary', 'data-surprise': '' }, bar);
  surprise.textContent = 'Surprise me';
  const full = el('button', { type: 'button', class: 'btn btn-sm btn-outline-secondary', 'data-full': '', 'aria-pressed': 'false' }, bar);
  full.textContent = 'Full screen';
  const body = el('div', { class: 'dim-body' }, box);
  const library = el('div', { class: 'dim-library' }, body);
  const filters = el('div', { class: 'dim-bar' }, library);
  const count = el('small', {}, filters);
  let size_ = 'all';
  const filterButtons = ['all', 0, 1, 2, 3, 4, 5].map((n) => {
    const b = el('button', { type: 'button', class: 'btn btn-sm btn-outline-secondary', 'data-units': n }, filters);
    b.textContent = n === 'all' ? 'all' : `${n} ${n === 1 ? 'unit' : 'units'}`;
    b.addEventListener('click', () => { size_ = String(n); list(); });
    return b;
  });
  const tiles = el('div', { class: 'dim-tiles' }, library);
  const tile = Object.fromEntries(Object.keys(Q).map((name) => {
    const b = el('button', { type: 'button', class: 'dim-tile', 'data-q': name, title: product(name) }, tiles);
    b.innerHTML = `<b>${INFO[name].symbol}</b><span>${name}</span><em></em>`;
    b.addEventListener('click', () => pick(name));
    return [name, b];
  }));
  const matches = (name) => {
    const word = search.value.trim().toLowerCase();
    const text = [name, INFO[name].symbol.replace(/<[^>]+>/g, ''), INFO[name].unit, ...INFO[name].forms.map((f) => f[0])].join(' | ').toLowerCase();
    return (size_ === 'all' || used(name).length === Number(size_)) && (!word || text.includes(word));
  };
  const list = () => {
    let shown = 0;
    Object.entries(tile).forEach(([name, b]) => { const ok = matches(name); b.style.display = ok ? '' : 'none'; shown += ok; });
    filterButtons.forEach((b) => b.classList.toggle('active', b.dataset.units === size_));
    count.textContent = `${shown} of ${Object.keys(Q).length}`;
  };
  const pick = (name) => { chosen = name; form = 0; fit(); refresh(); };
  search.addEventListener('input', list);
  search.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter') return;
    e.preventDefault();
    const word = search.value.trim().toLowerCase();
    const found = Object.keys(Q).filter(matches);
    if (found.length) pick(found.find((n) => n === word) || found.find((n) => n.startsWith(word)) || found[0]);
  });
  surprise.addEventListener('click', () => {
    const others = Object.keys(Q).filter((n) => n !== chosen && twins(n).length);   // always one with a twin
    search.value = ''; size_ = 'all'; list();
    pick(others[Math.floor(Math.random() * others.length)]);
    tiles.scrollTop += tile[chosen].getBoundingClientRect().top - tiles.getBoundingClientRect().top - 8;
  });

  const viewer = el('div', { class: 'dim-view' }, body);
  const aside = el('aside', {}, body);
  let form = 0;
  const typeset = (node) => {
    if (window.MathJax && window.MathJax.typesetPromise) window.MathJax.typesetPromise([node]);
    else setTimeout(() => typeset(node), 300);
  };
  const side = () => {
    const c = colours();
    const info = INFO[chosen];
    if (window.MathJax && window.MathJax.typesetClear) window.MathJax.typesetClear([aside]);
    const units = used(chosen).map((u) => `<span style="color:${c[u]};font-weight:700">${power(u, Q[chosen][u])}</span>`).join(' · ') || 'no unit';
    const same = twins(chosen);
    aside.innerHTML = `<div class="big">${info.symbol}</div><h4>${chosen}</h4>`
      + `<div>${units}${info.unit ? ` = ${info.unit}` : ''}</div>`
      + madeOf(chosen)
      + `<small>${form ? info.forms[form][0] : `Simplest: ${info.forms[0][0]}`}</small>`
      + `<div class="dim-formula">\\(\\displaystyle ${info.forms[form][1]}\\)</div>`
      + (info.forms.length > 1 ? `<small>Other formulas</small><div>${info.forms.map((f, i) => `<button type="button" class="chip${i === form ? ' active' : ''}" data-form="${i}">${f[0]}</button>`).join('')}</div>` : '')
      + (same.length ? `<small>Surprise: same units, different meaning. A unit check cannot tell these apart from ${chosen}:</small><div>${same.map((n) => `<button type="button" class="chip" data-twin="${n}">${n}</button>`).join('')}</div>` : '');
    aside.querySelectorAll('[data-form]').forEach((b) => b.addEventListener('click', () => { form = Number(b.dataset.form); side(); }));
    aside.querySelectorAll('[data-twin]').forEach((b) => b.addEventListener('click', () => pick(b.dataset.twin)));
    typeset(aside);
  };

  // the switch: 3D only when it can show every unit of the quantity
  let wanted = '3d';
  const tabs = el('div', { class: 'btn-group btn-group-sm', role: 'group', style: 'display:flex; justify-content:center; margin:.25rem 0' }, viewer);
  const tab = Object.fromEntries([['3d', '3D'], ['7', '7 axes']].map(([key, text]) => {
    const b = el('button', { type: 'button', class: 'btn btn-outline-secondary', 'data-view': key, style: 'flex:0 0 7rem' }, tabs);
    b.textContent = text;
    b.addEventListener('click', () => { wanted = key; refresh(); });
    return [key, b];
  }));
  const stage = el('div', { class: 'dim-stage', style: 'width:100%; touch-action:pan-y; cursor:grab' }, viewer);
  const picks = el('div', { class: 'dim-axes' }, viewer);
  const selects = ['x', 'y', 'z'].map((letter, i) => {
    const label = el('label', {}, picks);
    label.append(`${letter} `);
    const select = el('select', { class: 'form-select form-select-sm', style: 'display:inline-block; width:auto', 'data-axis': letter }, label);
    U.forEach((u) => { el('option', { value: u }, select).textContent = `${u} (${NAMES[u]})`; });
    select.addEventListener('change', () => {
      const other = axes.indexOf(select.value);      // never the same unit on two axes: swap them
      if (other >= 0) axes[other] = axes[i];
      axes[i] = select.value;
      refresh();
    });
    return select;
  });
  const note = el('p', { class: 'dim-note' }, viewer);
  const radar = el('div', { style: 'width:100%; max-width:40rem; margin:0 auto' }, viewer);

  // ---- full screen: the browser's when it has one, a fixed layer otherwise (iPhone) --------
  const setFull = (on) => {
    box.classList.toggle('is-full', on);
    document.documentElement.style.overflow = on ? 'hidden' : '';
    full.textContent = on ? 'Exit full screen' : 'Full screen';
    full.setAttribute('aria-pressed', String(on));
    if (!on) box.scrollIntoView({ block: 'start' });
    window.dispatchEvent(new Event('resize'));
  };
  full.addEventListener('click', () => {
    const on = !box.classList.contains('is-full');
    setFull(on);
    if (on && box.requestFullscreen) box.requestFullscreen().catch(() => {});
    else if (!on && document.fullscreenElement) document.exitFullscreen();
  });
  document.addEventListener('fullscreenchange', () => { if (!document.fullscreenElement && box.classList.contains('is-full')) setFull(false); });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && box.classList.contains('is-full')) setFull(false); });

  // ---- seven axes ---------------------------------------------------------------------------
  const drawRadar = () => {
    const c = colours();
    const cx = 260;
    const cy = 232;
    const R = 170;
    const radius = (e) => ((e + 5) / 9) * R;         // -4 near the centre, +4 at the rim
    const at = (i, r) => [cx + r * Math.sin((i * 2 * Math.PI) / 7), cy - r * Math.cos((i * 2 * Math.PI) / 7)];
    const ring = (e, extra) => `<polygon points="${U.map((_, i) => at(i, radius(e)).join(',')).join(' ')}" fill="none" ${extra}/>`;
    let svg = `<svg viewBox="0 0 520 450" width="100%" role="img" aria-label="Exponents of ${chosen} on the seven base units">`;
    for (let e = -4; e <= 4; e += 1) {
      svg += ring(e, e === 0 ? `stroke="${c.ink}" stroke-width="2" stroke-dasharray="6 5"` : `stroke="${c.grid}" stroke-width="1" opacity=".6"`);
    }
    const points = U.map((u, i) => at(i, radius(Q[chosen][u] || 0)));
    U.forEach((u, i) => {
      const [x, y] = at(i, R);
      svg += `<line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="${c[u]}" stroke-width="${Q[chosen][u] ? 3 : 1}"/>`;
    });
    svg += `<polygon points="${points.join(' ')}" fill="${c.path}" fill-opacity=".25" stroke="${c.path}" stroke-width="3"/>`;
    U.forEach((u, i) => {
      const e = Q[chosen][u] || 0;
      svg += `<circle cx="${points[i][0]}" cy="${points[i][1]}" r="${e ? 7 : 4}" fill="${c[u]}"/>`;
      const [x, y] = at(i, R + 30);
      svg += `<image href="${icon(u, Math.min(3, Math.abs(e) || 1))}" x="${x + (i > 3 ? -52 : 24)}" y="${y - 20}" width="26" height="26" opacity="${e ? 1 : 0.45}"/>`;
      svg += `<text x="${x}" y="${y}" fill="${c[u]}" text-anchor="middle" font-size="${e ? 22 : 16}" font-weight="${e ? 700 : 400}">${e ? power(u, e) : u}</text>`;
    });
    svg += `<text x="12" y="20" fill="${c.ink}" font-size="17" font-weight="700">${chosen}: ${used(chosen).length} of 7 units</text>`;
    radar.innerHTML = `${svg}</svg>`;
  };

  const refresh = () => {
    Object.entries(tile).forEach(([name, b]) => {
      const c = colours();
      b.classList.toggle('active', name === chosen);
      b.setAttribute('aria-pressed', String(name === chosen));
      b.querySelector('em').innerHTML = tileIcons(name);
    });
    list();
    side();
    selects.forEach((select, i) => { select.value = axes[i]; });
    const hidden = used(chosen).filter((u) => !axes.includes(u)).map((u) => power(u, Q[chosen][u]));
    const view = hidden.length ? '7' : wanted;
    const tooMany = used(chosen).length > 3;
    note.textContent = tooMany ? `${used(chosen).length} units: more than 3D can show`
      : hidden.length ? `3D needs ${hidden.join(', ')} on an axis` : '';
    Object.entries(tab).forEach(([key, b]) => { b.classList.toggle('active', key === view); b.setAttribute('aria-pressed', String(key === view)); });
    tab['3d'].disabled = hidden.length > 0;
    stage.style.display = view === '3d' ? '' : 'none';
    picks.style.display = wanted === '3d' && !tooMany ? 'grid' : 'none';   // stays when the axes are the problem
    radar.style.display = view === '7' ? '' : 'none';
    drawRadar();
    if (build && view === '3d') build();
  };

  // ---- three of the axes in 3D ---------------------------------------------------------------
  let build = null;
  fit();
  refresh();
  const themed = () => refresh();
  new MutationObserver(themed).observe(document.documentElement, { attributes: true });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', themed);

  let THREE;
  try {
    THREE = await import('https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js');
  } catch (error) {
    stage.textContent = 'The 3D view needs the three.js library, which did not load.';
    return;
  }
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 100);
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  stage.appendChild(renderer.domElement);
  const world = new THREE.Group();
  scene.add(world);
  const v = (x, y, z) => new THREE.Vector3(x, y, z);

  const label = (text, colour, size) => {
    const canvas = document.createElement('canvas');
    const g = canvas.getContext('2d');
    const font = '600 48px system-ui, sans-serif';
    g.font = font;
    canvas.width = Math.ceil(g.measureText(text).width) + 16;
    canvas.height = 64;
    g.font = font;
    g.fillStyle = colour;
    g.textBaseline = 'middle';
    g.fillText(text, 8, 32);
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, depthTest: false, transparent: true }));
    const grow = stage.clientWidth < 500 ? 1.4 : Math.min(1, 460 / (stage.clientHeight || 460));   // same pixels at any size
    sprite.scale.set((grow * size * canvas.width) / canvas.height, grow * size, 1);
    return sprite;
  };
  const line = (points, colour, opacity = 1) => new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(points),
    new THREE.LineBasicMaterial({ color: colour, transparent: true, opacity }),
  );

  let yaw = -0.75;
  let pitch = 0.36;
  const draw = () => {
    const r = stage.clientWidth < 500 || camera.aspect < 1.3 ? 14 : 12.5;
    camera.position.set(r * Math.sin(yaw) * Math.cos(pitch), r * Math.sin(pitch), r * Math.cos(yaw) * Math.cos(pitch));
    camera.lookAt(0, 0, 0);
    renderer.render(scene, camera);
  };

  build = () => {
    const c = colours();
    world.clear();
    for (let i = -4; i <= 4; i += 1) {               // the floor: x and z
      world.add(line([v(i, 0, -4), v(i, 0, 4)], c.grid, 0.4));
      world.add(line([v(-4, 0, i), v(4, 0, i)], c.grid, 0.4));
    }
    const dirs = [v(1, 0, 0), v(0, 1, 0), v(0, 0, 1)];
    dirs.forEach((dir, k) => {
      const u = axes[k];
      world.add(line([dir.clone().multiplyScalar(-4.2), dir.clone().multiplyScalar(4.2)], c[u]));
      for (let t = -4; t <= 4; t += 2) {
        if (!t) continue;
        const tick = label(String(t), c[u], 0.32);
        tick.position.copy(dir).multiplyScalar(t).add(k === 1 ? v(-0.3, 0, 0) : v(0, -0.3, 0));
        world.add(tick);
      }
      const title = label(`${'xyz'[k]}: ${NAMES[u]} (${u})`, c[u], 0.48);
      title.position.copy(dir).multiplyScalar(k === 1 ? 4.5 : k === 0 ? 5.1 : 4.3).add(k === 1 ? v(0, 0, 0) : v(0, 0.4, 0));
      world.add(title);
    });
    // the walk: one straight step per axis, from the origin to the quantity
    let here = v(0, 0, 0);
    dirs.forEach((dir, k) => {
      const e = Q[chosen][axes[k]] || 0;
      if (!e) return;
      const step = dir.clone().multiplyScalar(e);
      world.add(new THREE.ArrowHelper(step.clone().normalize(), here, step.length(), c[axes[k]], 0.3, 0.18));
      const tag = label(power(axes[k], e), c[axes[k]], 0.44);
      tag.position.copy(here).addScaledVector(step, 0.5).add(v(0.35, 0.3, 0));
      world.add(tag);
      here = here.clone().add(step);
    });
    const dot = new THREE.Mesh(new THREE.SphereGeometry(0.2, 24, 16), new THREE.MeshBasicMaterial({ color: c.path }));
    dot.position.copy(here);
    world.add(dot);
    if (here.y) world.add(line([here, v(here.x, 0, here.z)], c.path, 0.5));
    const name = label(chosen, c.path, 0.6);
    name.position.copy(here).add(v(0, 0.6, 0));
    world.add(name);
    draw();
  };

  const size = () => {
    const w = stage.clientWidth;
    if (!w) return;                                  // hidden: the chart is showing
    const wide = box.classList.contains('is-full') && window.innerWidth >= 900;
    const h = Math.round(wide ? Math.max(340, window.innerHeight - 250) : Math.min(520, Math.max(320, w * 0.85)));
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.fov = w < 500 ? 48 : 40;
    camera.updateProjectionMatrix();
    build();
  };
  let last = null;
  stage.addEventListener('pointerdown', (e) => { last = [e.clientX, e.clientY]; stage.setPointerCapture(e.pointerId); });
  stage.addEventListener('pointerup', () => { last = null; });
  stage.addEventListener('pointercancel', () => { last = null; });
  stage.addEventListener('pointermove', (e) => {
    if (!last) return;
    yaw -= (e.clientX - last[0]) * 0.008;
    pitch = Math.max(-1.2, Math.min(1.2, pitch + (e.clientY - last[1]) * 0.006));
    last = [e.clientX, e.clientY];
    draw();
  });
  new ResizeObserver(size).observe(stage);
  window.addEventListener('resize', size);
  size();
})();
