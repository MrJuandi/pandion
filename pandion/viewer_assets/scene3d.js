/* Pandion 3D scene: interactive Three.js terrain, fire state and aircraft rendering.
 * Every layer is drawn from the replay at the selected time. Display-only choices
 * (vertical exaggeration, aircraft symbol size and altitude, interpolated positions,
 * illustrative smoke) are labelled in the interface and never fed back to a controller.
 */
(() => {
  'use strict';
  const T = window.THREE;
  const finite = (n) => typeof n === 'number' && Number.isFinite(n);
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  function elevationBounds(grid) {
    let min = Infinity, max = -Infinity;
    for (const row of grid) for (const v of row) if (finite(v)) {
      min = Math.min(min, v); max = Math.max(max, v);
    }
    return finite(min) ? [min, max] : [null, null];
  }

  // ---------------------------------------------------------------------------
  // Fire state (pure function of the replay and the selected time)
  // ---------------------------------------------------------------------------
  function isBurnable(r, row, col) {
    if (r.water_mask?.[row]?.[col] === true) return false;
    const fuel = r.fuel_grid?.[row]?.[col];
    if (fuel === null || fuel === undefined || fuel === 'NONE' || fuel === 'none') return false;
    const n = Number(fuel);
    return !(n === 0 || (n >= 91 && n <= 99));
  }

  function fireState(r, now) {
    const rows = r.grid.rows, cols = r.grid.cols, size = r.grid.cell_size_m;
    const burned = new Uint8Array(rows * cols);
    let count = 0, bx = 0, by = 0;
    for (let row = 0; row < rows; row++) for (let col = 0; col < cols; col++) {
      const a = r.arrival_time_s[row][col];
      if (finite(a) && a <= now) { burned[row * cols + col] = 1; count++; bx += col; by += row; }
    }
    // Cells still burning by their recorded burnout, which is cut at the horizon: a cell that ends there had not gone out.
    // Replays without burnout times get an estimate: reached cells beside unreached fuel.
    const front = [];
    let fx = 0, fy = 0;
    for (let row = 0; row < rows; row++) for (let col = 0; col < cols; col++) {
      if (!burned[row * cols + col]) continue;
      const end = r.burnout_time_s?.[row]?.[col];
      let open = finite(end) && (end > now || (now >= r.horizon_s && end >= r.horizon_s));
      if (!r.burnout_time_s) for (const [dr, dc] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const nr = row + dr, nc = col + dc;
        if (nr < 0 || nc < 0 || nr >= rows || nc >= cols) continue;
        if (!burned[nr * cols + nc] && isBurnable(r, nr, nc)) { open = true; break; }
      }
      if (open) { front.push({row, col, age: now - r.arrival_time_s[row][col]}); fx += col; fy += row; }
    }
    const centre = (sx, sy, n) => n ? [(sx / n + 0.5) * size, (sy / n + 0.5) * size] : null;
    return {burned, count, front, cellHa: size * size / 1e4,
      frontCentroid: centre(fx, fy, front.length), burnedCentroid: centre(bx, by, count)};
  }

  // ---------------------------------------------------------------------------
  // Palettes
  // ---------------------------------------------------------------------------
  function fuelRGB(code) {
    if (code === null || code === undefined || code === 'NONE' || code === 'none') return [44, 49, 50];
    const n = Number(code);
    if (!Number.isFinite(n)) return [104, 114, 80];
    if (n === 0) return [86, 86, 80];                       // non-burnable / unmapped
    if (n >= 91 && n <= 99) return [92, 90, 84];            // NB
    if (n >= 101 && n <= 109) return [158, 152, 98];        // GR grass
    if (n >= 121 && n <= 124) return [132, 134, 84];        // GS grass-shrub
    if (n >= 141 && n <= 149) return [104, 116, 72];        // SH shrub
    if (n >= 161 && n <= 165) return [78, 102, 66];         // TU timber-understorey
    if (n >= 181 && n <= 189) return [60, 88, 62];          // TL timber litter
    if (n >= 201 && n <= 204) return [124, 108, 82];        // SB slash
    if (n >= 1 && n <= 3) return [158, 152, 98];            // Anderson grass
    if (n >= 4 && n <= 7) return [104, 116, 72];            // Anderson shrub
    if (n >= 8 && n <= 10) return [60, 88, 62];             // Anderson timber
    if (n >= 11 && n <= 13) return [124, 108, 82];          // Anderson slash
    return [110, 118, 82];
  }
  const ramp = (stops, t) => {
    const v = clamp(t, 0, 1) * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(v)), f = v - i;
    return stops[i].map((c, k) => c + (stops[i + 1][k] - c) * f);
  };
  const ELEVATION_STOPS = [[47, 90, 82], [109, 138, 92], [185, 168, 116], [239, 227, 194]];
  const SLOPE_STOPS = [[45, 58, 53], [111, 122, 85], [179, 154, 98], [232, 214, 168]];
  const rgb = (c, a = 1) => `rgba(${Math.round(c[0])},${Math.round(c[1])},${Math.round(c[2])},${a})`;

  // ---------------------------------------------------------------------------
  // Texture painter: one colour map and one emissive map per replay
  // ---------------------------------------------------------------------------
  let noisePattern = null;
  function noiseCanvas() {
    if (noisePattern) return noisePattern;
    const c = document.createElement('canvas'); c.width = c.height = 128;
    const ctx = c.getContext('2d'), img = ctx.createImageData(128, 128);
    let seed = 1234567;
    const rand = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
    for (let i = 0; i < img.data.length; i += 4) { const v = 96 + rand() * 64; img.data[i] = img.data[i + 1] = img.data[i + 2] = v; img.data[i + 3] = 255; }
    ctx.putImageData(img, 0, 0); noisePattern = c; return c;
  }

  // Display-only Sentinel-2 base images, embedded once per grid by the bundler (IMAGERY global).
  const imageryCache = new Map();
  function imageryFor(r) {
    const all = typeof IMAGERY === 'object' && IMAGERY ? IMAGERY : {}, id = r?.display_imagery_id;
    return id && all[id] ? {id, ...all[id]} : null;
  }
  function imageryImage(info) {
    if (!info) return null;
    let entry = imageryCache.get(info.id);
    if (!entry) {
      entry = {img: new Image(), ready: false}; imageryCache.set(info.id, entry);
      entry.img.onload = () => { entry.ready = true; window.dispatchEvent(new CustomEvent('pandion-imagery-ready', {detail: info.id})); };
      entry.img.onerror = () => { entry.failed = true; };
      entry.img.src = info.png_data_uri;
    }
    return entry.ready ? entry.img : null;
  }

  class TexturePainter {
    constructor(r) {
      this.r = r;
      const {rows, cols, cell_size_m: size} = r.grid;
      Object.assign(this, {rows, cols, size});
      this.px = clamp(Math.floor(2048 / Math.max(rows, cols)), 4, 48);
      this.color = document.createElement('canvas'); this.glow = document.createElement('canvas');
      for (const c of [this.color, this.glow]) { c.width = cols * this.px; c.height = rows * this.px; }
      this.cell = document.createElement('canvas');          // 4 px per cell work layer
      this.cell.width = cols * 4; this.cell.height = rows * 4;
      const [min, max] = elevationBounds(r.elevation_m);
      this.minElev = min ?? 0; this.maxElev = max ?? 0;
      this.bases = new Map(); this.key = '';
    }
    elevation(row, col) { const v = this.r.elevation_m?.[row]?.[col]; return finite(v) ? v : null; }
    shade(row, col) {
      const e = (rr, cc) => this.elevation(clamp(rr, 0, this.rows - 1), clamp(cc, 0, this.cols - 1)) ?? this.elevation(row, col) ?? 0;
      const dzdx = (e(row, col + 1) - e(row, col - 1)) / (2 * this.size), dzdy = (e(row + 1, col) - e(row - 1, col)) / (2 * this.size);
      const slope = Math.atan(Math.hypot(dzdx, dzdy)), aspect = Math.atan2(dzdy, -dzdx);
      const zenith = Math.PI / 4, az = 315 * Math.PI / 180;   // NW sun, 45° altitude
      return Math.cos(zenith) * Math.cos(slope) + Math.sin(zenith) * Math.sin(slope) * Math.cos(az - Math.PI / 2 - aspect);
    }
    slopeDeg(row, col) {
      const e = (rr, cc) => this.elevation(clamp(rr, 0, this.rows - 1), clamp(cc, 0, this.cols - 1)) ?? 0;
      const gx = (e(row, col + 1) - e(row, col - 1)) / (2 * this.size), gy = (e(row + 1, col) - e(row - 1, col)) / (2 * this.size);
      return Math.atan(Math.hypot(gx, gy)) * 180 / Math.PI;
    }
    imageryBase() {
      const img = imageryImage(imageryFor(this.r));
      if (!img) return null;   // still decoding: callers fall back to the fuel base until it is ready
      const {rows, cols, r} = this;
      const out = document.createElement('canvas'); out.width = this.color.width; out.height = this.color.height;
      const ctx = out.getContext('2d'); ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(img, 0, 0, out.width, out.height);
      // Gentle hillshade so relief still reads under flat-lit imagery.
      const shade = document.createElement('canvas'); shade.width = cols; shade.height = rows;
      const sctx = shade.getContext('2d'), data = sctx.createImageData(cols, rows);
      for (let row = 0; row < rows; row++) for (let col = 0; col < cols; col++) {
        const v = clamp(this.shade(row, col), 0, 1) * 255, i = ((rows - 1 - row) * cols + col) * 4;
        data.data[i] = data.data[i + 1] = data.data[i + 2] = v; data.data[i + 3] = 255;
      }
      sctx.putImageData(data, 0, 0);
      ctx.globalCompositeOperation = 'soft-light'; ctx.globalAlpha = 0.45; ctx.drawImage(shade, 0, 0, out.width, out.height);
      ctx.globalCompositeOperation = 'source-over'; ctx.globalAlpha = 0.4;
      this.cellLayer((c, row, col) => r.water_mask?.[row]?.[col] === true ? '#1b5f84' : null);
      ctx.drawImage(this.cell, 0, 0, out.width, out.height); ctx.globalAlpha = 1;
      return out;
    }
    base(style) {
      if (this.bases.has(style)) return this.bases.get(style);
      if (style === 'imagery') {
        const out = this.imageryBase();
        if (!out) return this.base('fuel');
        this.bases.set(style, out); return out;
      }
      const {rows, cols, px, r} = this, range = Math.max(1, this.maxElev - this.minElev);
      // Smooth 1 px/cell layer scaled up: soft cartographic transitions between cells.
      const small = document.createElement('canvas'); small.width = cols; small.height = rows;
      const sctx = small.getContext('2d'), img = sctx.createImageData(cols, rows);
      for (let row = 0; row < rows; row++) for (let col = 0; col < cols; col++) {
        const e = this.elevation(row, col), t = e === null ? 0 : (e - this.minElev) / range;
        let c = style === 'elevation' ? ramp(ELEVATION_STOPS, t) : style === 'slope' ? ramp(SLOPE_STOPS, this.slopeDeg(row, col) / 45) : fuelRGB(r.fuel_grid?.[row]?.[col]);
        if (style === 'fuel') c = c.map((v, k) => v * (0.86 + 0.24 * t) + [10, 12, 8][k] * t);
        const s = 0.78 + 0.36 * clamp(this.shade(row, col), 0, 1);
        if (e === null && r.elevation_m.some(line => line.some(finite))) c = [30, 34, 36];
        const i = ((rows - 1 - row) * cols + col) * 4;
        img.data[i] = clamp(c[0] * s, 0, 255); img.data[i + 1] = clamp(c[1] * s, 0, 255); img.data[i + 2] = clamp(c[2] * s, 0, 255); img.data[i + 3] = 255;
      }
      sctx.putImageData(img, 0, 0);
      const out = document.createElement('canvas'); out.width = this.color.width; out.height = this.color.height;
      const ctx = out.getContext('2d');
      ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(small, 0, 0, out.width, out.height);
      ctx.globalCompositeOperation = 'soft-light'; ctx.globalAlpha = 0.35;
      ctx.fillStyle = ctx.createPattern(noiseCanvas(), 'repeat'); ctx.fillRect(0, 0, out.width, out.height);
      ctx.globalCompositeOperation = 'source-over'; ctx.globalAlpha = 1;
      // Water stays crisp: it is categorical and used by the aircraft model.
      this.cellLayer((c, row, col) => r.water_mask?.[row]?.[col] === true ? '#1b5f84' : null);
      ctx.drawImage(this.cell, 0, 0, out.width, out.height);
      this.bases.set(style, out); return out;
    }
    cellLayer(colorAt) {
      const ctx = this.cell.getContext('2d'); ctx.clearRect(0, 0, this.cell.width, this.cell.height);
      for (let row = 0; row < this.rows; row++) for (let col = 0; col < this.cols; col++) {
        const c = colorAt(ctx, row, col); if (!c) continue;
        ctx.fillStyle = c; ctx.fillRect(col * 4, (this.rows - 1 - row) * 4, 4, 4);
      }
      return this.cell;
    }
    /** Soft halo of the fire line. The whole line is drawn on a spare canvas and blurred once: a blur for
     * each edge takes seconds on a long front. */
    addHalo(g, draw) {
      const {width, height} = this.glow;
      if (!this.spare) { this.spare = document.createElement('canvas'); this.spare.width = width; this.spare.height = height; }
      const s = this.spare.getContext('2d');
      s.clearRect(0, 0, width, height);
      s.save(); s.globalCompositeOperation = 'lighter'; s.lineCap = 'round'; draw(s); s.restore();
      // Only the shadow lands on the map: the spare picture itself is drawn just left of it.
      g.save(); g.shadowColor = 'rgba(255,96,16,.9)'; g.shadowBlur = this.px * 0.9; g.shadowOffsetX = width;
      g.drawImage(this.spare, -width, 0); g.restore();
    }
    /** Give the spare canvas back at once; a painter that paints again makes a new one. */
    release() { if (this.spare) { this.spare.width = this.spare.height = 0; this.spare = null; } }
    cellRect(row, col) { return [col * this.px, (this.rows - 1 - row) * this.px, this.px, this.px]; }
    paint(state, fire) {
      const {now, mode, style, layers} = state, r = this.r;
      const reportsKey = (state.reports || []).length + ':' + (state.reportsTime ?? '');
      const key = [style, mode, fire.count, fire.front.length, Math.floor(now / 30), reportsKey, (state.drops || []).length,
        layers.burn, layers.front, layers.reports, layers.drops, layers.grid].join('|');
      if (key === this.key) return false;
      this.key = key;
      const ctx = this.color.getContext('2d'), g = this.glow.getContext('2d'), {px, rows, cols} = this;
      ctx.drawImage(this.base(style), 0, 0);
      g.fillStyle = '#000'; g.fillRect(0, 0, this.glow.width, this.glow.height);
      const terrainOnly = style === 'elevation' || style === 'slope';
      if (mode === 'observation') {
        const set = new Set((state.reports || []).map(c => `${c[0]},${c[1]}`));
        this.cellLayer((c, row, col) => set.has(`${row},${col}`) ? 'rgba(239,120,48,.62)' : null);
        ctx.drawImage(this.cell, 0, 0, this.color.width, this.color.height);
      } else if (!terrainOnly) {
        const historical = mode === 'historical';
        if (layers.burn) {
          // Burn scar as a tint, not a cover: desaturate, then darken, so hillshade and contours stay readable.
          // Recently reached cells keep a warm char tone; older ones turn to ash.
          this.cellLayer((c, row, col) => {
            if (!fire.burned[row * cols + col]) return null;
            if (historical) return '#a0583a';
            // The initial footprint (arrival at t <= 0) is cumulative, not recent burning: always ash.
            const arrival = r.arrival_time_s[row][col], age = arrival <= 0 ? Infinity : now - arrival;
            return age < 600 ? '#8a5a42' : age < 1800 ? '#7f7064' : '#7b7875';
          });
          ctx.save();
          ctx.globalCompositeOperation = 'saturation'; ctx.globalAlpha = 0.85; ctx.drawImage(this.cell, 0, 0, this.color.width, this.color.height);
          ctx.globalCompositeOperation = 'multiply'; ctx.globalAlpha = 1; ctx.drawImage(this.cell, 0, 0, this.color.width, this.color.height);
          ctx.restore();
        }
        if (layers.front && fire.front.length) {
          // Fire line along the burned/unburned boundary instead of filled squares.
          const edges = [];
          for (const f of fire.front) {
            const heat = historical ? 0.45 : clamp(1 - f.age / 1800, 0.38, 1);
            const x = f.col * px, y = (rows - 1 - f.row) * px;
            for (const [dr, dc, x0, y0, x1, y1] of [[1, 0, x, y, x + px, y], [-1, 0, x, y + px, x + px, y + px], [0, -1, x, y, x, y + px], [0, 1, x + px, y, x + px, y + px]]) {
              const nr = f.row + dr, nc = f.col + dc;
              if (nr < 0 || nc < 0 || nr >= rows || nc >= cols || fire.burned[nr * cols + nc] || !isBurnable(r, nr, nc)) continue;
              edges.push({x0, y0, x1, y1, heat});
            }
          }
          const stroke = (c2d, width, style) => { for (const e of edges) { c2d.strokeStyle = style(e.heat); c2d.lineWidth = width; c2d.beginPath(); c2d.moveTo(e.x0, e.y0); c2d.lineTo(e.x1, e.y1); c2d.stroke(); } };
          ctx.save(); ctx.lineCap = 'round';
          stroke(ctx, px * 0.32, (h) => `rgba(214,72,18,${0.55 + 0.35 * h})`);
          stroke(ctx, px * 0.08, (h) => `rgba(255,190,105,${0.35 + 0.55 * h})`);
          ctx.restore();
          g.save(); g.globalCompositeOperation = 'lighter'; g.lineCap = 'round';
          const wide = (c2d) => stroke(c2d, px * 0.45, (h) => `rgba(255,104,20,${0.45 * h})`);
          if (edges.length) this.addHalo(g, wide);
          wide(g);
          stroke(g, px * 0.1, (h) => `rgba(255,200,120,${0.6 * h})`);
          g.restore();
        }
      }
      if (layers.drops && !terrainOnly) {
        const treated = new Set();
        for (const d of state.drops || []) for (const c of d.cells || []) treated.add(`${c[0]},${c[1]}`);
        if (treated.size) {
          this.cellLayer((c, row, col) => treated.has(`${row},${col}`) ? 'rgba(64,190,245,.58)' : null);
          ctx.drawImage(this.cell, 0, 0, this.color.width, this.color.height);
        }
      }
      if (layers.reports && mode !== 'simulator' && !terrainOnly && (state.reports || []).length) {
        const set = new Set(state.reports.map(c => `${c[0]},${c[1]}`));
        ctx.save(); ctx.strokeStyle = 'rgba(255,226,138,.75)'; ctx.lineWidth = Math.max(1, px * 0.05); ctx.setLineDash([px * 0.34, px * 0.22]); ctx.beginPath();
        for (const [row, col] of state.reports) {
          if (row < 0 || col < 0 || row >= rows || col >= cols) continue;
          const [x, y] = this.cellRect(row, col);
          if (!set.has(`${row + 1},${col}`)) { ctx.moveTo(x, y); ctx.lineTo(x + px, y); }
          if (!set.has(`${row - 1},${col}`)) { ctx.moveTo(x, y + px); ctx.lineTo(x + px, y + px); }
          if (!set.has(`${row},${col - 1}`)) { ctx.moveTo(x, y); ctx.lineTo(x, y + px); }
          if (!set.has(`${row},${col + 1}`)) { ctx.moveTo(x + px, y); ctx.lineTo(x + px, y + px); }
        }
        ctx.stroke(); ctx.restore();
      }
      if (layers.grid) {
        ctx.save(); ctx.strokeStyle = 'rgba(230,240,230,.13)'; ctx.lineWidth = 1; ctx.beginPath();
        for (let col = 0; col <= cols; col++) { ctx.moveTo(col * px, 0); ctx.lineTo(col * px, rows * px); }
        for (let row = 0; row <= rows; row++) { ctx.moveTo(0, row * px); ctx.lineTo(cols * px, row * px); }
        ctx.stroke(); ctx.restore();
      }
      return true;
    }
  }

  // ---------------------------------------------------------------------------
  // Models and sprites
  // ---------------------------------------------------------------------------
  function std(color, extra = {}) { return new T.MeshStandardMaterial({color, roughness: 0.5, metalness: 0.12, ...extra}); }
  function part(geometry, material, x = 0, y = 0, z = 0) {
    const m = new T.Mesh(geometry, material); m.position.set(x, y, z); m.castShadow = true; return m;
  }
  /** Stylised amphibious tanker (CL-415 reference), nose along +X, unit length. */
  function buildAmphibian() {
    const paint = (hex, extra) => { const m = std(hex, {roughness: 0.42, metalness: 0.05, ...extra}); m.color.convertSRGBToLinear(); return m; };
    const group = new T.Group(), yellow = paint(0xf4b81c), red = paint(0xc9281f), dark = paint(0x18222d, {roughness: 0.2, metalness: 0.4}), grey = paint(0x69737d);
    // Lofted body: [x, half width, top, bottom]; the lower half narrows to a keel like a flying boat.
    const loft = (sections, material, sides = 20) => {
      const positions = [], index = [];
      for (const [x, w, top, bottom] of sections) for (let i = 0; i < sides; i++) {
        const a = i / sides * Math.PI * 2, c = Math.cos(a), s = Math.sin(a), keel = s < 0 ? 1 - 0.45 * s * s : 1;
        positions.push(x, (top + bottom) / 2 + s * (top - bottom) / 2, Math.sign(c) * Math.pow(Math.abs(c), 0.8) * w * keel);
      }
      for (let k = 0; k < sections.length - 1; k++) for (let i = 0; i < sides; i++) {
        const a = k * sides + i, b = k * sides + (i + 1) % sides; index.push(a, b, a + sides, b, b + sides, a + sides);
      }
      const g = new T.BufferGeometry(); g.setAttribute('position', new T.Float32BufferAttribute(positions, 3)); g.setIndex(index); g.computeVertexNormals();
      const m = part(g, material); material.side = T.DoubleSide; return m;
    };
    /** Tapered wing or tail surface; root and tip are [leading x, trailing x], spanning +/- span along z (or up when vertical). */
    const surface = (root, tip, span, thickness, material, vertical = false) => {
      const shape = new T.Shape();
      if (vertical) { shape.moveTo(root[0], 0); shape.lineTo(tip[0], span); shape.lineTo(tip[1], span); shape.lineTo(root[1], 0); }
      else { shape.moveTo(root[0], 0); shape.lineTo(tip[0], span); shape.lineTo(tip[1], span); shape.lineTo(root[1], 0); shape.lineTo(tip[1], -span); shape.lineTo(tip[0], -span); }
      const g = new T.ExtrudeGeometry(shape, {depth: thickness, bevelEnabled: true, bevelThickness: thickness * 0.3, bevelSize: thickness * 0.4, bevelSegments: 2});
      g.translate(0, 0, -thickness / 2); if (!vertical) g.rotateX(Math.PI / 2);
      return part(g, material);
    };
    group.add(loft([[0.5, 0.004, 0.006, -0.006], [0.475, 0.026, 0.024, -0.03], [0.42, 0.045, 0.044, -0.055], [0.33, 0.056, 0.066, -0.068], [0.12, 0.058, 0.07, -0.074],
      [0, 0.057, 0.07, -0.072], [-0.03, 0.055, 0.07, -0.05], [-0.2, 0.044, 0.066, -0.026], [-0.36, 0.027, 0.062, 0.006], [-0.49, 0.009, 0.056, 0.03], [-0.5, 0.002, 0.048, 0.04]], yellow));
    group.add(loft([[0.405, 0.012, 0.052, 0.03], [0.375, 0.036, 0.076, 0.035], [0.31, 0.04, 0.086, 0.04], [0.27, 0.03, 0.078, 0.04]], dark));                      // cockpit glazing
    group.add(loft([[0.33, 0.0575, -0.012, -0.03], [0.12, 0.0595, -0.012, -0.03], [-0.2, 0.0465, 0.008, -0.006], [-0.36, 0.029, 0.034, 0.024]], red));   // cheat line
    group.add(loft([[0.2, 0.02, 0.09, 0.05], [0.12, 0.034, 0.104, 0.05], [0, 0.034, 0.1, 0.05], [-0.08, 0.012, 0.08, 0.05]], yellow));
    const wing = surface([0.15, -0.02], [0.13, -0.015], 0.66, 0.018, yellow); wing.position.y = 0.106; group.add(wing);
    for (const s of [-1, 1]) {
      const tip = part(new T.BoxGeometry(0.155, 0.026, 0.075), red, 0.057, 0.106, s * 0.635); group.add(tip);
      const nacelle = loft([[0.245, 0.018, 0.02, -0.022], [0.2, 0.032, 0.03, -0.036], [0.08, 0.03, 0.03, -0.034], [-0.05, 0.008, 0.012, -0.008]], yellow, 14); nacelle.position.set(0, 0.112, s * 0.2); group.add(nacelle);
      const exhaust = part(new T.CylinderGeometry(0.008, 0.008, 0.06, 8), grey, 0.12, 0.128, s * 0.232); exhaust.rotation.z = Math.PI / 2; group.add(exhaust);
      const strut = part(new T.BoxGeometry(0.05, 0.085, 0.008), grey, 0.05, 0.06, s * 0.52); group.add(strut);
      const float = loft([[0.12, 0.002, 0.004, -0.004], [0.08, 0.015, 0.012, -0.016], [0, 0.015, 0.012, -0.014], [-0.05, 0.003, 0.008, 0]], yellow, 10); float.position.set(0.02, 0.012, s * 0.52); group.add(float);
    }
    const fin = surface([-0.33, -0.485], [-0.43, -0.52], 0.19, 0.012, yellow, true); fin.position.y = 0.05; group.add(fin);
    const rudder = part(new T.BoxGeometry(0.035, 0.13, 0.015), red, -0.497, 0.155, 0); rudder.rotation.z = 0.16; group.add(rudder);
    const tail = surface([-0.39, -0.5], [-0.42, -0.5], 0.2, 0.01, yellow); tail.position.y = 0.15; group.add(tail);
    const rotors = [];
    for (const s of [-1, 1]) {
      const rotor = new T.Group(); rotor.position.set(0.25, 0.111, s * 0.2);
      const spinner = part(new T.ConeGeometry(0.014, 0.04, 14), dark, 0.018, 0, 0); spinner.rotation.z = -Math.PI / 2; rotor.add(spinner);
      for (let b = 0; b < 4; b++) {
        const arm = new T.Group(); arm.rotation.x = b * Math.PI / 2;
        arm.add(part(new T.BoxGeometry(0.004, 0.09, 0.011), dark, 0, 0.05, 0)); rotor.add(arm);
      }
      const disc = new T.Mesh(new T.CircleGeometry(0.098, 32), new T.MeshBasicMaterial({color: 0xe8eef5, transparent: true, opacity: 0.13, side: T.DoubleSide, depthWrite: false}));
      disc.rotation.y = Math.PI / 2; rotor.add(disc);
      group.add(rotor); rotors.push(rotor);
    }
    group.userData.rotors = rotors;
    return group;
  }

  function makeLabel() {
    const canvas = document.createElement('canvas'); canvas.width = 560; canvas.height = 150;
    const texture = new T.CanvasTexture(canvas); texture.encoding = T.sRGBEncoding; texture.minFilter = T.LinearFilter;
    const material = new T.SpriteMaterial({map: texture, depthTest: false, depthWrite: false, transparent: true, sizeAttenuation: false});
    const sprite = new T.Sprite(material); sprite.renderOrder = 30; sprite.center.set(0.5, 0);
    let last = '';
    function set(lines, accent = '#7dd3fc') {
      const key = lines.join('|') + accent; if (key === last) return; last = key;
      const ctx = canvas.getContext('2d'); ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.font = '600 38px Inter, ui-sans-serif, system-ui, sans-serif';
      const width = Math.min(canvas.width - 8, Math.max(...lines.map((l, i) => { ctx.font = `${i ? 500 : 700} ${i ? 30 : 38}px Inter, ui-sans-serif, system-ui, sans-serif`; return ctx.measureText(l).width; })) + 46);
      const x0 = (canvas.width - width) / 2, h = 34 + lines.length * 42;
      ctx.fillStyle = 'rgba(7,12,20,.86)'; ctx.strokeStyle = accent; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.roundRect ? ctx.roundRect(x0, 4, width, h, 10) : ctx.rect(x0, 4, width, h); ctx.fill(); ctx.stroke();
      ctx.fillStyle = accent; ctx.fillRect(x0 + 2, 6, 8, h - 4);
      lines.forEach((line, i) => {
        ctx.font = `${i ? 500 : 700} ${i ? 30 : 38}px Inter, ui-sans-serif, system-ui, sans-serif`;
        ctx.fillStyle = i ? '#cbd5e1' : '#f8fafc'; ctx.fillText(line, x0 + 24, 48 + i * 42);
      });
      texture.needsUpdate = true;
      sprite.userData.aspect = canvas.width / canvas.height;
      // Drawn box as a fraction of the sprite, used to fade labels that collide on screen.
      sprite.userData.box = {w: width / canvas.width, h: (h + 8) / canvas.height};
    }
    return {sprite, set};
  }

  function makeParticles(count, color, opacity) {
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.Float32BufferAttribute(new Float32Array(count * 3), 3));
    geometry.setAttribute('aAlpha', new T.Float32BufferAttribute(new Float32Array(count), 1));
    geometry.setAttribute('aSize', new T.Float32BufferAttribute(new Float32Array(count), 1));
    const material = new T.ShaderMaterial({
      uniforms: {uColor: {value: new T.Color(color)}, uScale: {value: 1}, uOrtho: {value: 0}, uOpacity: {value: opacity}},
      vertexShader: 'attribute float aAlpha;attribute float aSize;varying float vAlpha;uniform float uScale;uniform float uOrtho;' +
        'void main(){vAlpha=aAlpha;vec4 mv=modelViewMatrix*vec4(position,1.0);gl_PointSize=aSize*uScale/(uOrtho>0.5?1.0:max(1.0,-mv.z));gl_Position=projectionMatrix*mv;}',
      fragmentShader: 'uniform vec3 uColor;uniform float uOpacity;varying float vAlpha;' +
        'void main(){float d=length(gl_PointCoord-0.5);if(d>0.5)discard;gl_FragColor=vec4(uColor,smoothstep(0.5,0.05,d)*vAlpha*uOpacity);}',
      transparent: true, depthWrite: false
    });
    const points = new T.Points(geometry, material); points.frustumCulled = false; points.renderOrder = 10;
    return points;
  }
  const hash = (i) => { const x = Math.sin(i * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); };

  function skyTexture() {
    const c = document.createElement('canvas'); c.width = 4; c.height = 256;
    const ctx = c.getContext('2d'), g = ctx.createLinearGradient(0, 0, 0, 256);
    g.addColorStop(0, '#03060a'); g.addColorStop(0.6, '#08101a'); g.addColorStop(1, '#101a26');
    ctx.fillStyle = g; ctx.fillRect(0, 0, 4, 256);
    const t = new T.CanvasTexture(c); t.encoding = T.sRGBEncoding; return t;
  }
  /** Ground plane around the model: dark table with a reference grid that fades out radially (no hard horizon). */
  function floorTexture(span, step) {
    const n = 2048, c = document.createElement('canvas'); c.width = c.height = n;
    const ctx = c.getContext('2d'), lines = Math.round(span / step), d = n / lines;
    ctx.fillStyle = '#0b121b'; ctx.fillRect(0, 0, n, n);
    ctx.strokeStyle = 'rgba(120,150,180,.11)'; ctx.lineWidth = 1.5; ctx.beginPath();
    for (let i = 0; i <= lines; i++) { const p = Math.round(i * d) + 0.5; ctx.moveTo(p, 0); ctx.lineTo(p, n); ctx.moveTo(0, p); ctx.lineTo(n, p); }
    ctx.stroke();
    ctx.globalCompositeOperation = 'destination-in';
    const fade = ctx.createRadialGradient(n / 2, n / 2, n * 0.04, n / 2, n / 2, n / 2);
    fade.addColorStop(0, 'rgba(0,0,0,1)'); fade.addColorStop(0.25, 'rgba(0,0,0,.8)'); fade.addColorStop(0.7, 'rgba(0,0,0,0)');
    ctx.fillStyle = fade; ctx.fillRect(0, 0, n, n);
    const t = new T.CanvasTexture(c); t.encoding = T.sRGBEncoding; t.anisotropy = 8; return t;
  }

  function disposeObject(root) {
    root.traverse(o => {
      if (o.geometry && !o.isSprite) o.geometry.dispose();
      if (o.material) for (const m of Array.isArray(o.material) ? o.material : [o.material]) { m.map?.dispose?.(); m.emissiveMap?.dispose?.(); m.dispose?.(); }
    });
  }
  function heightIn(t, x, y) {
    if (!t) return null;
    const u = x / t.size * t.s, v = y / t.size * t.s;
    if (!(u >= 0 && v >= 0 && u <= t.NC && v <= t.NR)) return null;
    const j = Math.min(t.NC - 1, Math.floor(u)), i = Math.min(t.NR - 1, Math.floor(v)), fu = u - j, fv = v - i, w = t.NC + 1;
    const h = (a, b) => t.heights[a * w + b];
    return (h(i, j) * (1 - fu) + h(i, j + 1) * fu) * (1 - fv) + (h(i + 1, j) * (1 - fu) + h(i + 1, j + 1) * fu) * fv;
  }

  // ---------------------------------------------------------------------------
  // Interactive scene
  // ---------------------------------------------------------------------------
  class PandionScene3D {
    constructor(host) {
      this.host = host;
      const renderer = new T.WebGLRenderer({antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance'});
      if (!renderer.getContext()) throw new Error('WebGL unavailable');
      this.renderer = renderer;
      renderer.outputEncoding = T.sRGBEncoding; renderer.toneMapping = T.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.05;
      renderer.shadowMap.enabled = true; renderer.shadowMap.type = T.PCFSoftShadowMap;
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      this.canvas = renderer.domElement; this.canvas.tabIndex = 0; this.canvas.dataset.renderer = 'webgl';
      host.append(this.canvas);
      this.lost = false;
      this.canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); this.lost = true; });

      const scene = this.scene = new T.Scene();
      this.studioSky = scene.background = skyTexture(); this.studioFog = scene.fog = new T.Fog(0x0a111a, 1e4, 4e4);
      this.openAirFog = new T.Fog(0xb3b9bb, 4e3, 4e4);
      this.persp = new T.PerspectiveCamera(40, 1, 1, 1e6);
      this.ortho = new T.OrthographicCamera(-1, 1, 1, -1, 1, 1e6);
      this.camera = this.persp;
      this.skyLight = new T.HemisphereLight(0xc4d4ec, 0x1c1a15, 0.55); scene.add(this.skyLight);
      scene.add(new T.AmbientLight(0xffffff, 0.05));
      this.sun = new T.DirectionalLight(0xffe9cf, 1.85);
      this.sun.castShadow = true; this.sun.shadow.mapSize.set(2048, 2048); this.sun.shadow.bias = -0.0004; this.sun.shadow.normalBias = 1.5;
      scene.add(this.sun, this.sun.target);
      this.fireLight = new T.PointLight(0xff7a2a, 0, 1, 2); scene.add(this.fireLight);

      this.terrainGroup = new T.Group(); scene.add(this.terrainGroup);
      this.overlay = new T.Group(); scene.add(this.overlay);
      this.aircraft = buildAmphibian(); this.aircraft.visible = false; scene.add(this.aircraft);
      this.label = makeLabel(); this.label.sprite.visible = false; scene.add(this.label.sprite);
      this.leader = new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(), new T.Vector3(0, 1, 0)]),
        new T.LineDashedMaterial({color: 0x7dd3fc, dashSize: 10, gapSize: 7, transparent: true, opacity: 0.75}));
      this.leader.visible = false; scene.add(this.leader);
      this.nadir = new T.Mesh(new T.RingGeometry(0.75, 1, 40), new T.MeshBasicMaterial({color: 0x7dd3fc, transparent: true, opacity: 0.7, side: T.DoubleSide, depthWrite: false}));
      this.nadir.rotation.x = -Math.PI / 2; this.nadir.visible = false; scene.add(this.nadir);
      this.trailMax = 4096;
      const trailGeometry = new T.BufferGeometry(); trailGeometry.setAttribute('position', new T.Float32BufferAttribute(new Float32Array(this.trailMax * 3), 3));
      trailGeometry.setAttribute('color', new T.Float32BufferAttribute(new Float32Array(this.trailMax * 3), 3));
      // Vertex colours act as a brightness ramp (the material colour carries the unit accent): older track fades out.
      this.trail = new T.Line(trailGeometry, new T.LineBasicMaterial({color: 0x7dd3fc, vertexColors: true, transparent: true, opacity: 0.95}));
      this.trail.frustumCulled = false; scene.add(this.trail);
      this.groundTrack = new T.Line(trailGeometry.clone(), new T.LineDashedMaterial({color: 0xbfe9ff, dashSize: 30, gapSize: 24, transparent: true, opacity: 0.35, depthWrite: false}));
      this.groundTrack.frustumCulled = false; scene.add(this.groundTrack);
      this.aircraftVisuals = new Map([[0, {aircraft: this.aircraft, label: this.label, leader: this.leader,
        nadir: this.nadir, trail: this.trail, groundTrack: this.groundTrack}]]);
      this.dropGroup = new T.Group(); scene.add(this.dropGroup);
      this.dropGeometry = new T.RingGeometry(0.22, 0.3, 36);
      this.dropMaterial = new T.MeshBasicMaterial({color: 0x38bdf8, transparent: true, opacity: 0.85, side: T.DoubleSide, depthWrite: false});
      this.markerGroup = new T.Group(); scene.add(this.markerGroup);
      this.water = makeParticles(420, 0xd8f3ff, 0.9); scene.add(this.water);
      this.smoke = makeParticles(640, 0xb3aba1, 0.11); scene.add(this.smoke);
      this.smokeSources = []; this.activeDrops = [];

      this.motionQuery = window.matchMedia?.('(prefers-reduced-motion: reduce)') || null;
      this.controls = new T.OrbitControls(this.persp, this.canvas);
      Object.assign(this.controls, {enableDamping: !this.reducedMotion, dampingFactor: 0.09, screenSpacePanning: true, maxPolarAngle: Math.PI / 2 - 0.05, minPolarAngle: 0.02, panSpeed: 1, zoomSpeed: 1.1, rotateSpeed: 0.8});
      this.controls.addEventListener('change', () => { if (!this.syncing && this.onCameraChange) this.onCameraChange(this); });
      this.controls.addEventListener('start', () => { this.transition = null; if (this.mode === 'chase' || this.mode === 'front') { this.mode = '3d'; this.onModeChange?.(this.mode); } });
      this._onMotionChange = () => {
        this.controls.enableDamping = !this.reducedMotion;
        if (this.reducedMotion && this.transition) {
          this.camera.position.copy(this.transition.position); this.controls.target.copy(this.transition.target);
          this.transition = null; this.controls.update(); this.onCameraChange?.(this);
        }
      };
      this.motionQuery?.addEventListener('change', this._onMotionChange);
      this.raycaster = new T.Raycaster();
      this.mode = '3d'; this.transition = null; this.state = null; this.r = null; this.terrainCache = new Map(); this.replayGen = 0;
      this.resizeObserver = new ResizeObserver(() => this.resize()); this.resizeObserver.observe(host);
      this.resize();
    }
    get reducedMotion() { return this.state?.animate === false || Boolean(this.motionQuery?.matches); }
    get chaseOutside() {
      return this.mode === 'chase' && !!this.aircraft?.visible && !!this.terrain
        && this.heightAt(this.aircraft.position.x + this.W / 2, this.H / 2 - this.aircraft.position.z) === null;
    }

    resize() {
      const w = Math.max(1, this.host.clientWidth), h = Math.max(1, this.host.clientHeight);
      if (this.size && this.size[0] === w && this.size[1] === h) return;
      this.size = [w, h]; this.renderer.setSize(w, h, false);
      this.canvas.style.width = '100%'; this.canvas.style.height = '100%';
      this.persp.aspect = w / h; this.persp.updateProjectionMatrix(); this.updateOrthoFrustum();
    }
    updateOrthoFrustum() {
      if (!this.extent || !this.size) return;
      const aspect = this.size[0] / this.size[1], half = this.extent * 0.64;
      Object.assign(this.ortho, aspect >= 1 ? {left: -half * aspect, right: half * aspect, top: half, bottom: -half} : {left: -half, right: half, top: half / aspect, bottom: -half / aspect});
      this.ortho.updateProjectionMatrix();
    }

    // ---- terrain -------------------------------------------------------------
    setReplay(r, exaggeration) {
      if (this.r === r && this.exaggeration === exaggeration) return;
      const land = this.landscapeOf(r);
      if (land) { this.setLandscapeReplay(r, exaggeration, land); return; }
      const previousKey = this.terrainKey, previousEx = this.lastExaggeration, previousTerrain = this.terrain;
      if (this.r !== r) { this.painter?.release(); this.painter = new TexturePainter(r); }
      this.r = r; this.exaggeration = exaggeration; this.replayGen++;
      const key = terrainKey(r) + '|' + exaggeration;
      let terrain = this.terrainCache.get(key);
      if (!terrain) {
        if (this.terrainCache.size >= 12) for (const [k, v] of this.terrainCache) if (v !== previousTerrain) { disposeObject(v.group); this.terrainCache.delete(k); break; }
        terrain = this.buildTerrain(r, exaggeration); this.terrainCache.set(key, terrain);
      }
      if (this.terrain !== terrain) { if (this.terrain) this.terrainGroup.remove(this.terrain.group); this.terrainGroup.add(terrain.group); this.terrain = terrain; }
      this.setOpenAir(false);
      this.colorTexture?.dispose(); this.glowTexture?.dispose();
      this.colorTexture = new T.CanvasTexture(this.painter.color); this.glowTexture = new T.CanvasTexture(this.painter.glow);
      for (const t of [this.colorTexture, this.glowTexture]) { t.encoding = T.sRGBEncoding; t.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy()); }
      terrain.mesh.material.map = this.colorTexture; terrain.mesh.material.emissiveMap = this.glowTexture; terrain.mesh.material.needsUpdate = true;
      this.painter.key = '';
      const {W, H, extent, relief} = terrain;
      Object.assign(this, {W, H, extent, relief, baseY: terrain.baseY});
      this.symbol = clamp(extent * 0.032, 20, 600);
      this.aircraft.scale.setScalar(this.symbol);
      this.nadir.scale.setScalar(this.symbol * 0.32);
      this.leader.material.dashSize = this.symbol * 0.09; this.leader.material.gapSize = this.symbol * 0.06;
      this.groundTrack.material.dashSize = this.symbol * 0.25; this.groundTrack.material.gapSize = this.symbol * 0.2;
      // Low north-west sun (same azimuth as the baked hillshade): raking light makes the relief legible.
      this.sun.position.set(-extent * 0.95, extent * 0.62 + relief, -extent * 0.6);
      Object.assign(this.sun.shadow.camera, {left: -extent * 0.85, right: extent * 0.85, top: extent * 0.85, bottom: -extent * 0.85, near: 1, far: extent * 4});
      this.sun.shadow.camera.updateProjectionMatrix();
      this.scene.fog.near = extent * 2.6; this.scene.fog.far = extent * 9;
      for (const cam of [this.persp, this.ortho]) { cam.near = extent / 4000; cam.far = extent * 40; cam.updateProjectionMatrix(); }
      this.controls.minDistance = extent * 0.02; this.controls.maxDistance = extent * 5;
      this.updateOrthoFrustum();
      this.terrainKey = terrainKey(r);
      if (previousKey !== this.terrainKey) this.resetCamera(true);
      else if (previousEx !== exaggeration && previousTerrain && this.camera !== this.ortho) {
        const tx = this.controls.target.x + this.W / 2, ty = this.H / 2 - this.controls.target.z;
        const oldH = heightIn(previousTerrain, tx, ty), newH = this.heightAt(tx, ty);
        const dh = oldH !== null && newH !== null ? newH - oldH : (this.relief - previousTerrain.relief) * 0.28;
        this.camera.position.y += dh; this.controls.target.y += dh;
        if (this.transition) { this.transition.position.y += dh; this.transition.target.y += dh; }
        this.controls.update();
      }
      this.lastExaggeration = exaggeration;
      this.renderer.shadowMap.needsUpdate = true;
      this.state = null;
    }

    // ---- real surroundings ---------------------------------------------------
    /** Landscape for this grid, built once per scene; null when the page embeds none. */
    landscapeOf(r) {
      const info = window.PandionLandscape?.info(r); if (!info) return null;
      this.landscapes ??= new Map();
      if (!this.landscapes.has(info.id)) this.landscapes.set(info.id, new window.PandionLandscape.Landscape(r, info, this.renderer));
      return this.landscapes.get(info.id);
    }
    setLandscapeReplay(r, exaggeration, land) {
      const key = `landscape:${land.info.id}`, sameGround = this.terrainKey === key, before = land.exaggeration;
      this.r = r; this.exaggeration = exaggeration; this.replayGen++;
      if (this.painter?.r !== r) { this.painter?.release(); this.painter = new TexturePainter(r); }
      this.painter.key = '';
      this.colorTexture?.dispose(); this.glowTexture?.dispose();
      this.colorTexture = new T.CanvasTexture(this.painter.color); this.glowTexture = new T.CanvasTexture(this.painter.glow);
      if (this.terrain !== land) { if (this.terrain) this.terrainGroup.remove(this.terrain.group); this.terrainGroup.add(land.group); this.terrain = land; }
      land.setExaggeration(exaggeration); this.setOpenAir(true);
      const {W, H, extent, relief} = land;
      Object.assign(this, {W, H, extent, relief, baseY: 0, symbol: clamp(extent * 0.017, 20, 200)});
      const sun = window.PandionLandscape.SUN;
      this.sun.position.copy(sun).multiplyScalar(extent * 2.5);
      Object.assign(this.sun.shadow.camera, {left: -extent * 0.85, right: extent * 0.85, top: extent * 0.85, bottom: -extent * 0.85, near: 1, far: extent * 5});
      this.sun.shadow.camera.updateProjectionMatrix();
      for (const cam of [this.persp, this.ortho]) { cam.near = 4; cam.far = extent * 40; cam.updateProjectionMatrix(); }
      this.controls.minDistance = 80; this.controls.maxDistance = extent * 1.9;
      this.updateOrthoFrustum();
      this.terrainKey = key;
      if (!sameGround) this.resetCamera(true);
      else if (before !== exaggeration && this.camera !== this.ortho) {
        const lift = this.controls.target.y * (exaggeration / before - 1);
        this.camera.position.y += lift; this.controls.target.y += lift;
        if (this.transition) { this.transition.position.y += lift; this.transition.target.y += lift; }
        this.controls.update();
      }
      this.lastExaggeration = exaggeration; this.renderer.shadowMap.needsUpdate = true; this.state = null;
    }
    /** Daylight for a landscape, or the dark table used for a cut-out terrain model. */
    setOpenAir(on) {
      if (this.openAir === on) return;
      this.openAir = on;
      this.scene.background = on ? this.openAirFog.color : this.studioSky; this.scene.fog = on ? this.openAirFog : this.studioFog;
      this.sun.color.set(on ? 0xffe2ba : 0xffe9cf); this.sun.intensity = on ? 2.35 : 1.85;
      this.sun.shadow.normalBias = on ? 6 : 1.5;
      this.skyLight.color.set(on ? 0xb9cce6 : 0xc4d4ec); this.skyLight.groundColor.set(on ? 0x6b6354 : 0x1c1a15); this.skyLight.intensity = on ? 0.6 : 0.55;
      this.smoke.material.uniforms.uOpacity.value = 0.11;
      // The ground is static: its shadow is drawn once instead of every frame.
      this.renderer.shadowMap.autoUpdate = !on; this.renderer.shadowMap.needsUpdate = true;
    }

    buildTerrain(r, exaggeration) {
      const {rows, cols, cell_size_m: size} = r.grid, W = cols * size, H = rows * size, extent = Math.max(W, H);
      const [min, max] = elevationBounds(r.elevation_m), hasDEM = min !== null;
      const minElev = min ?? 0, maxElev = max ?? 0;
      const sample = (row, col) => r.elevation_m[row]?.[col];
      const corner = new Float32Array((rows + 1) * (cols + 1));
      for (let i = 0; i <= rows; i++) for (let j = 0; j <= cols; j++) {
        let sum = 0, n = 0;
        for (const rr of [i - 1, i]) for (const cc of [j - 1, j]) { const v = sample(rr, cc); if (finite(v)) { sum += v; n++; } }
        corner[i * (cols + 1) + j] = n ? sum / n : minElev;
      }
      const C = (i, j) => corner[clamp(i, 0, rows) * (cols + 1) + clamp(j, 0, cols)];
      const cr = (p0, p1, p2, p3, t) => 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t);
      // Display surface: Catmull-Rom interpolation of cell-corner heights (no added physical resolution).
      const s = clamp(Math.floor(240 / Math.max(rows, cols)), 1, 6), NR = rows * s, NC = cols * s;
      const heights = new Float32Array((NR + 1) * (NC + 1));
      for (let vi = 0; vi <= NR; vi++) {
        const v = vi / s, i1 = Math.floor(v), tv = v - i1;
        for (let vj = 0; vj <= NC; vj++) {
          const u = vj / s, j1 = Math.floor(u), tu = u - j1;
          const row = (i) => cr(C(i, j1 - 1), C(i, j1), C(i, j1 + 1), C(i, j1 + 2), tu);
          const h = cr(row(i1 - 1), row(i1), row(i1 + 1), row(i1 + 2), tv);
          heights[vi * (NC + 1) + vj] = (clamp(h, minElev, maxElev) - minElev) * exaggeration;
        }
      }
      const positions = new Float32Array((NR + 1) * (NC + 1) * 3), uvs = new Float32Array((NR + 1) * (NC + 1) * 2), indices = [];
      for (let vi = 0; vi <= NR; vi++) for (let vj = 0; vj <= NC; vj++) {
        const k = vi * (NC + 1) + vj;
        positions.set([vj / s * size - W / 2, heights[k], H / 2 - vi / s * size], k * 3);
        uvs.set([vj / NC, vi / NR], k * 2);
      }
      for (let vi = 0; vi < NR; vi++) for (let vj = 0; vj < NC; vj++) {
        if (hasDEM && !finite(sample(Math.floor(vi / s), Math.floor(vj / s)))) continue;
        const a = vi * (NC + 1) + vj, b = a + 1, c = a + NC + 1, d = c + 1;
        indices.push(a, b, c, b, d, c);
      }
      const geometry = new T.BufferGeometry();
      geometry.setAttribute('position', new T.BufferAttribute(positions, 3)); geometry.setAttribute('uv', new T.BufferAttribute(uvs, 2));
      geometry.setIndex(indices); geometry.computeVertexNormals();
      const material = new T.MeshStandardMaterial({roughness: 0.94, metalness: 0, emissive: 0xffffff, emissiveIntensity: 1, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1});
      const mesh = new T.Mesh(geometry, material); mesh.receiveShadow = true; mesh.castShadow = true;
      const group = new T.Group(); group.add(mesh);
      const relief = (maxElev - minElev) * exaggeration;
      const baseY = -Math.max(size * 1.5, relief * 0.16, extent * 0.028);
      // Base walls: show the sampled extent; not a geological section.
      const wall = [], wallColors = [], top = new T.Color(0x3b342c), bottom = new T.Color(0x0b0a09);
      const edge = (k1, k2) => {
        const p = (k) => [positions[k * 3], positions[k * 3 + 1], positions[k * 3 + 2]];
        const a = p(k1), b = p(k2);
        wall.push(...a, a[0], baseY, a[2], ...b, ...b, a[0], baseY, a[2], b[0], baseY, b[2]);
        for (const c of [top, bottom, top, top, bottom, bottom]) wallColors.push(c.r, c.g, c.b);
      };
      for (let vj = 0; vj < NC; vj++) { edge(vj + 1, vj); edge(NR * (NC + 1) + vj, NR * (NC + 1) + vj + 1); }
      for (let vi = 0; vi < NR; vi++) { edge(vi * (NC + 1), (vi + 1) * (NC + 1)); edge((vi + 1) * (NC + 1) + NC, vi * (NC + 1) + NC); }
      const wallGeometry = new T.BufferGeometry();
      wallGeometry.setAttribute('position', new T.Float32BufferAttribute(wall, 3)); wallGeometry.setAttribute('color', new T.Float32BufferAttribute(wallColors, 3));
      wallGeometry.computeVertexNormals();
      const walls = new T.Mesh(wallGeometry, new T.MeshStandardMaterial({vertexColors: true, roughness: 1, side: T.DoubleSide}));
      walls.receiveShadow = true; group.add(walls);
      // Cut line along the top edge of the model: marks where the modelled grid ends.
      const rim = [];
      const rimAt = (vi, vj) => { const k = vi * (NC + 1) + vj; rim.push(positions[k * 3], positions[k * 3 + 1] + size * 0.02, positions[k * 3 + 2]); };
      for (let vj = 0; vj <= NC; vj++) rimAt(0, vj);
      for (let vi = 1; vi <= NR; vi++) rimAt(vi, NC);
      for (let vj = NC - 1; vj >= 0; vj--) rimAt(NR, vj);
      for (let vi = NR - 1; vi >= 0; vi--) rimAt(vi, 0);
      const rimGeometry = new T.BufferGeometry(); rimGeometry.setAttribute('position', new T.Float32BufferAttribute(rim, 3));
      group.add(new T.Line(rimGeometry, new T.LineBasicMaterial({color: 0xe8eef5, transparent: true, opacity: 0.28, depthWrite: false})));
      // Regional floor with a reference grid (1 km / 500 m / 100 m) that fades with distance, for scale beyond the modelled extent.
      const step = extent > 6000 ? 1000 : extent > 1500 ? 500 : 100;
      const span = Math.ceil(extent * 8 / step) * step;
      const floor = new T.Mesh(new T.PlaneGeometry(span, span), new T.MeshStandardMaterial({map: floorTexture(span, step), transparent: true, roughness: 1, depthWrite: false}));
      floor.rotation.x = -Math.PI / 2; floor.position.y = baseY - 1; floor.renderOrder = -1; group.add(floor);
      // Contours: true equal-elevation intersections of the displayed surface.
      const rawStep = Math.max(1, (maxElev - minElev) / 12), power = 10 ** Math.floor(Math.log10(rawStep));
      const contourStep = (rawStep / power >= 5 ? 5 : rawStep / power >= 2 ? 2 : 1) * power;
      const minor = [], major = [];
      for (let t = 0; t < indices.length; t += 3) {
        const tri = [indices[t], indices[t + 1], indices[t + 2]].map(k => [positions[k * 3], positions[k * 3 + 1], positions[k * 3 + 2]]);
        const lo = Math.min(tri[0][1], tri[1][1], tri[2][1]) / exaggeration + minElev, hi = Math.max(tri[0][1], tri[1][1], tri[2][1]) / exaggeration + minElev;
        for (let level = Math.ceil(lo / contourStep) * contourStep; level < hi; level += contourStep) {
          const z = (level - minElev) * exaggeration, hits = [];
          for (let e = 0; e < 3; e++) {
            const a = tri[e], b = tri[(e + 1) % 3];
            if ((a[1] <= z && z < b[1]) || (b[1] <= z && z < a[1])) { const f = (z - a[1]) / (b[1] - a[1]); hits.push(a[0] + (b[0] - a[0]) * f, z, a[2] + (b[2] - a[2]) * f); }
          }
          if (hits.length === 6) (Math.round(level / contourStep) % 5 === 0 ? major : minor).push(...hits);
        }
      }
      const lines = (data, opacity) => {
        const g = new T.BufferGeometry(); g.setAttribute('position', new T.Float32BufferAttribute(data, 3));
        return new T.LineSegments(g, new T.LineBasicMaterial({color: 0xf1f5e8, transparent: true, opacity, depthWrite: false}));
      };
      const contours = new T.Group(); contours.add(lines(minor, 0.16), lines(major, 0.36)); group.add(contours);
      return {group, mesh, contours, contourStep, heights, NR, NC, s, W, H, size, extent, relief, baseY, minElev, maxElev, rows, cols};
    }

    /** Display-surface height (world y) at local metres; null outside the modelled grid. */
    heightAt(x, y) { return this.terrain?.isLandscape ? this.terrain.heightAt(x, y) : heightIn(this.terrain, x, y); }
    world(x, y, lift = 0) {
      const g = this.heightAt(x, y);
      return new T.Vector3(x - this.W / 2, (g ?? this.baseY) + lift, this.H / 2 - y);
    }

    // ---- dynamic state ---------------------------------------------------------
    setState(state, fire) {
      if (!this.r) return;
      this.state = state; this.fire = fire;
      const land = this.terrain.isLandscape ? this.terrain : null;
      if (!(land && state.style === 'imagery') && this.painter.paint(state, fire)) { this.colorTexture.needsUpdate = true; this.glowTexture.needsUpdate = true; }
      land?.setState(this.r, state, fire, this.colorTexture);
      const L = state.layers;
      this.terrain.contours.visible = L.contours;
      const frontOn = L.front && (state.style === 'fuel' || state.style === 'imagery') && state.mode !== 'observation' && fire.front.length > 0;
      if (frontOn && fire.frontCentroid && !land) {
        const c = this.world(...fire.frontCentroid, this.extent * 0.05);
        this.fireLight.position.copy(c); this.fireLight.distance = this.extent * 0.7;
        this.fireLight.userData.base = clamp(fire.front.length / 25, 0.5, 2.6) * (state.mode === 'historical' ? 0.4 : 1);
      } else this.fireLight.userData.base = 0;
      // Smoke sources: the most recently reached front cells (illustrative layer).
      this.smokeSources = !land && frontOn && L.smoke && state.mode !== 'historical'
        ? fire.front.slice().sort((a, b) => a.age - b.age).slice(0, 80).map(f => this.world((f.col + 0.5) * this.r.grid.cell_size_m, (f.row + 0.5) * this.r.grid.cell_size_m))
        : [];
      this.wind = state.wind;
      this.updateAircraft(state);
      this.updateDrops(state);
      this.updateMarkers(state);
    }

    createAircraftVisual() {
      const first = this.aircraftVisuals.values().next().value;
      const visual = {aircraft: buildAmphibian(), label: makeLabel(),
        leader: new T.Line(first.leader.geometry.clone(), first.leader.material.clone()),
        nadir: new T.Mesh(first.nadir.geometry.clone(), first.nadir.material.clone()),
        trail: new T.Line(first.trail.geometry.clone(), first.trail.material.clone()),
        groundTrack: new T.Line(first.groundTrack.geometry.clone(), first.groundTrack.material.clone())};
      visual.nadir.rotation.x = -Math.PI / 2;
      visual.trail.frustumCulled = visual.groundTrack.frustumCulled = false;
      for (const object of [visual.aircraft, visual.label.sprite, visual.leader, visual.nadir, visual.trail, visual.groundTrack]) this.scene.add(object);
      return visual;
    }
    updateAircraft(state) {
      const fleet = state.fleet || (state.aircraft ? [state.aircraft] : []);
      const indices = new Set(fleet.map(a => a.index ?? 0));
      for (const [index, visual] of this.aircraftVisuals) if (!indices.has(index)) this.updateAircraftUnit({...state, aircraft: null, trail: []}, visual);
      for (const craft of fleet) {
        const index = craft.index ?? 0;
        if (!this.aircraftVisuals.has(index)) this.aircraftVisuals.set(index, this.createAircraftVisual());
        this.updateAircraftUnit({...state, aircraft: craft, trail: craft.trail || state.trail}, this.aircraftVisuals.get(index));
      }
      const selected = this.aircraftVisuals.get(state.aircraft?.index ?? 0);
      if (selected) Object.assign(this, selected); // camera follows the selected unit
    }

    updateAircraftUnit(state, visual) {
      const a = state.aircraft, show = !!a && state.layers.track;
      for (const o of [visual.aircraft, visual.label.sprite, visual.leader, visual.nadir]) o.visible = show;
      const S = this.symbol;
      visual.aircraft.scale.setScalar(S); visual.nadir.scale.setScalar(S * 0.32);
      visual.trail.material.color.set(a?.accent || '#7dd3fc');
      visual.groundTrack.material.dashSize = S * 0.25; visual.groundTrack.material.gapSize = S * 0.2;
      visual.leader.material.dashSize = S * 0.09; visual.leader.material.gapSize = S * 0.06;
      const agl = S * 1.35;
      const trail = show ? state.trail : [];
      const pos = visual.trail.geometry.attributes.position, gpos = visual.groundTrack.geometry.attributes.position;
      const col = visual.trail.geometry.attributes.color;
      const n = Math.min(this.trailMax, trail.length);
      visual.trail.material.opacity = this.openAir ? 0.4 : 0.95;
      for (let i = 0; i < n; i++) {
        const [x, y] = trail[trail.length - n + i], g = this.heightAt(x, y) ?? this.baseY;
        pos.setXYZ(i, x - this.W / 2, g + agl, this.H / 2 - y); gpos.setXYZ(i, x - this.W / 2, g + S * 0.04, this.H / 2 - y);
        // Brightness ramp over the last part of the track; earlier legs stay as a faint trace.
        const recent = n > 1 ? i / (n - 1) : 1, floor = this.openAir ? 0.6 : 0.1, k = floor + (1 - floor) * Math.pow(clamp((recent - 0.55) / 0.45, 0, 1), 1.6);
        col.setXYZ(i, k, k, k);
      }
      // The projected ground track only follows the recent leg.
      const g0 = Math.max(0, n - 60);
      visual.trail.geometry.setDrawRange(0, n); visual.groundTrack.geometry.setDrawRange(g0, n - g0);
      pos.needsUpdate = true; gpos.needsUpdate = true; col.needsUpdate = true; visual.groundTrack.computeLineDistances();
      if (!show) return;
      const ground = this.world(a.position[0], a.position[1]);
      const p = ground.clone(); p.y += agl;
      visual.aircraft.position.copy(p);
      // heading is [east, north]; the model nose (+X) maps to world (east, -north).
      visual.aircraft.rotation.set(0, Math.atan2(a.heading[1], a.heading[0]), 0);
      visual.nadir.position.set(ground.x, ground.y + S * 0.05, ground.z);
      visual.leader.geometry.setFromPoints([p.clone().add(new T.Vector3(0, -S * 0.08, 0)), ground.clone().add(new T.Vector3(0, S * 0.05, 0))]);
      visual.leader.computeLineDistances();
      visual.label.sprite.position.set(p.x, p.y + S * 0.42, p.z);
      visual.label.set(a.labelLines, a.accent || '#7dd3fc');
    }

    updateDrops(state) {
      const drops = state.layers.drops ? state.allDrops || [] : [];
      const visible = drops.filter(d => d.time_s <= state.now);
      const key = [this.replayGen, this.terrainKey, this.exaggeration, Boolean(state.layers.drops), visible.length, drops.length].join('|');
      if (key !== this.dropKey) {
        this.dropKey = key; this.dropGroup.clear(); this.dropGroup.visible = !this.openAir;   // a landscape shows the wetted ground instead
        for (const d of visible) {
          if (!Array.isArray(d.position_m)) continue;
          const g = this.world(d.position_m[0], d.position_m[1], this.symbol * 0.06);
          const ring = new T.Mesh(this.dropGeometry, this.dropMaterial);
          ring.scale.setScalar(this.symbol); ring.rotation.x = -Math.PI / 2; ring.position.copy(g); this.dropGroup.add(ring);
        }
      }
      // Water curtain for 45 s of simulation time after each recorded drop (display effect).
      this.activeDrops = drops.filter(d => state.now >= d.time_s && state.now - d.time_s < 45 && Array.isArray(d.position_m)).map(d => {
        const idx = d.aircraft_index ?? 0;
        const craft = state.fleet?.find(a => a.index === idx) || (state.aircraft && (state.aircraft.index ?? 0) === idx ? state.aircraft : null);
        return {drop: d, age: state.now - d.time_s, heading: craft?.heading || [1, 0]};
      });
    }

    updateMarkers(state) {
      const key = JSON.stringify([this.replayGen, this.terrainKey, this.exaggeration, state.refills, state.waterLabel, state.layers.labels]);
      if (key === this.markerKey) return;
      this.markerKey = key; disposeObject(this.markerGroup); this.markerGroup.clear();
      if (!state.layers.labels) return;
      const add = (position, lines, accent) => {
        const label = makeLabel(); label.set(lines, accent);
        const ground = this.world(position[0], position[1]);
        const pole = new T.Mesh(new T.CylinderGeometry(this.symbol * 0.015, this.symbol * 0.015, this.symbol * 0.9, 8), new T.MeshBasicMaterial({color: new T.Color(accent)}));
        pole.position.set(ground.x, ground.y + this.symbol * 0.45, ground.z);
        label.sprite.position.set(ground.x, ground.y + this.symbol * 0.95, ground.z);
        label.sprite.userData.small = true;
        this.markerGroup.add(pole, label.sprite);
      };
      for (const p of state.refills || []) add(p, ['Refill', 'position recorded'], '#38bdf8');
      if (state.waterLabel) add(state.waterLabel, ['Water', 'scenario mask'], '#0ea5e9');
    }

    // ---- camera ----------------------------------------------------------------
    setCameraMode(mode) {
      const changed = this.mode !== mode;
      this.mode = mode;
      const ortho = mode === '2d';
      if (ortho !== (this.camera === this.ortho)) {
        const target = this.controls.target.clone();
        this.camera = ortho ? this.ortho : this.persp;
        this.controls.object = this.camera;
        this.controls.enableRotate = !ortho;
        this.controls.minPolarAngle = ortho ? 0 : 0.02; this.controls.maxPolarAngle = ortho ? 0 : Math.PI / 2 - 0.05;
        this.controls.target.copy(target);
      }
      if (changed && !this.syncing) this.onModeChange?.(this.mode);
      if (mode === '3d' || mode === '2d') this.resetCamera(false, true);
      else if (mode === 'front') {
        const c = this.fire?.frontCentroid || this.fire?.burnedCentroid;
        const target = c ? this.world(c[0], c[1]) : new T.Vector3(0, this.relief * 0.3, 0);
        const dir = this.persp.position.clone().sub(this.controls.target).normalize();
        if (dir.y < 0.35) { dir.y = 0.55; dir.normalize(); }
        const position = target.clone().addScaledVector(dir, this.extent * (this.terrain?.isLandscape ? 0.34 : 0.5));
        if (this.reducedMotion) { this.camera.position.copy(position); this.controls.target.copy(target); this.transition = null; this.controls.update(); }
        else this.transition = {position, target};
      }
    }
    aircraftSprites() { return [...this.aircraftVisuals.values()].map(v => v.label.sprite); }
    markerSprites() { const out = []; this.markerGroup.traverse(o => { if (o.isSprite) out.push(o); }); return out; }
    allSprites() { return [...this.aircraftSprites(), ...this.markerSprites()]; }
    // Fade static marker labels (refill, water) that an aircraft label covers on screen.
    declutterLabels() {
      const markers = this.markerSprites(), craft = this.aircraftSprites().filter(s => s.visible);
      if (!markers.length || !this.size) return;
      const ratio = this.size[1] / this.size[0];
      const box = (s) => {
        const p = s.position.clone().project(this.camera), h = 0.116 * (s.userData.small ? 0.78 : 1);
        const b = s.userData.box || {w: 1, h: 1}, w = h * (s.userData.aspect || 3.7) * ratio * b.w;
        return {x0: p.x - w / 2, x1: p.x + w / 2, y0: p.y + h * (1 - b.h), y1: p.y + h};
      };
      const covers = craft.map(box);
      for (const m of markers) {
        const b = box(m), hit = covers.some(a => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1);
        m.material.opacity = hit ? 0.15 : 1;
      }
    }
    resetCamera(immediate = false, keepMode = false) {
      if (!this.extent) return;
      if (!keepMode && this.mode !== '2d' && this.mode !== '3d') { this.mode = '3d'; this.onModeChange?.(this.mode); }
      let position, target;
      if (this.camera === this.ortho) {
        target = new T.Vector3(0, 0, 0); position = new T.Vector3(0, this.extent * 3, 0.001);
        this.ortho.zoom = 1; this.ortho.updateProjectionMatrix();
      } else if (this.terrain?.isLandscape) {
        // Low oblique view framed on the ground this fire covers in the compared episodes.
        const f = this.frameBounds || {x: this.W / 2, y: this.H / 2, radius: this.extent * 0.4}, aspect = this.size ? this.size[0] / this.size[1] : 1.5;
        const dist = clamp(f.radius * 2.15, this.extent * 0.35, this.extent * 1.1) * Math.max(1, 1.25 / aspect), polar = 75 * Math.PI / 180, az = -38 * Math.PI / 180;
        target = this.world(f.x, f.y);
        position = target.clone().add(new T.Vector3(Math.sin(az) * Math.sin(polar) * dist, Math.cos(polar) * dist, Math.cos(az) * Math.sin(polar) * dist));
        const ground = this.heightAt(position.x + this.W / 2, this.H / 2 - position.z);
        if (ground !== null) position.y = Math.max(position.y, ground + 120);
      } else {
        const aspect = this.size ? this.size[0] / this.size[1] : 1.5;
        const dist = this.extent * 1.85 * Math.max(1, 1.1 / aspect) + this.relief * 0.5;
        const polar = 54 * Math.PI / 180, az = -24 * Math.PI / 180;
        target = new T.Vector3(0, this.relief * 0.28, 0);
        position = target.clone().add(new T.Vector3(Math.sin(az) * Math.sin(polar) * dist, Math.cos(polar) * dist, Math.cos(az) * Math.sin(polar) * dist));
      }
      if (immediate || this.reducedMotion) { this.camera.position.copy(position); this.controls.target.copy(target); this.transition = null; this.controls.update(); }
      else this.transition = {position, target};
    }
    zoomBy(factor) {
      this.transition = null;
      if (this.camera === this.ortho) { this.ortho.zoom = clamp(this.ortho.zoom * factor, 0.3, 12); this.ortho.updateProjectionMatrix(); }
      else {
        const offset = this.persp.position.clone().sub(this.controls.target);
        offset.setLength(clamp(offset.length() / factor, this.controls.minDistance, this.controls.maxDistance));
        this.persp.position.copy(this.controls.target).add(offset);
      }
      this.controls.update(); this.onCameraChange?.(this);
    }
    orbitBy(dx, dy) {
      if (this.camera !== this.persp) return;
      this.transition = null;
      const offset = this.camera.position.clone().sub(this.controls.target);
      const angle = new T.Spherical().setFromVector3(offset);
      angle.theta += dx * 2;
      angle.phi = clamp(angle.phi + dy * 2, this.controls.minPolarAngle, this.controls.maxPolarAngle);
      this.camera.position.copy(this.controls.target).add(offset.setFromSpherical(angle));
      this.controls.update(); this.onCameraChange?.(this);
    }
    panBy(dx, dy) {
      this.transition = null;
      const forward = new T.Vector3(); this.camera.getWorldDirection(forward);
      if (this.camera === this.ortho) forward.set(0, 0, -1);
      forward.y = 0; forward.normalize();
      const right = new T.Vector3(-forward.z, 0, forward.x);
      const scale = this.camera === this.ortho ? this.extent / this.ortho.zoom : this.persp.position.distanceTo(this.controls.target);
      const delta = right.multiplyScalar(dx * scale).add(forward.multiplyScalar(dy * scale));
      this.camera.position.add(delta); this.controls.target.add(delta); this.controls.update(); this.onCameraChange?.(this);
    }
    cameraState() { return {ortho: this.camera === this.ortho, position: this.camera.position.clone(), target: this.controls.target.clone(), zoom: this.ortho.zoom}; }
    applyCameraState(s) {
      this.syncing = true;
      if (s.ortho !== (this.camera === this.ortho)) this.setCameraMode(s.ortho ? '2d' : '3d');
      this.transition = null; this.camera.position.copy(s.position); this.controls.target.copy(s.target);
      if (s.ortho) { this.ortho.zoom = s.zoom; this.ortho.updateProjectionMatrix(); }
      this.controls.update(); this.syncing = false;
    }
    cameraInfo() {
      const d = this.controls.target.clone().sub(this.camera.position), len = d.length() || 1;
      const ex = this.exaggeration || 1, minElev = this.terrain?.minElev ?? 0;
      const vh = this.camera === this.ortho ? (this.ortho.top - this.ortho.bottom) / this.ortho.zoom : 2 * Math.tan(this.persp.fov * Math.PI / 360) * len;
      return {
        azimuth: this.camera === this.ortho ? 0 : (Math.atan2(d.x, -d.z) * 180 / Math.PI + 360) % 360,
        pitch: this.camera === this.ortho ? 90 : Math.asin(clamp(-d.y / len, -1, 1)) * 180 / Math.PI,
        altitude: this.camera.position.y / ex + minElev,
        metresPerPixel: vh / (this.size ? this.size[1] : 1)
      };
    }
    pick(clientX, clientY) {
      if (!this.terrain) return null;
      const box = this.canvas.getBoundingClientRect();
      const ndc = new T.Vector2((clientX - box.left) / box.width * 2 - 1, -(clientY - box.top) / box.height * 2 + 1);
      this.raycaster.setFromCamera(ndc, this.camera);
      const land = this.terrain.isLandscape ? this.terrain.pick(this.raycaster.ray, this.extent * 5) : null;
      const hit = this.terrain.isLandscape ? land && {point: land} : this.raycaster.intersectObject(this.terrain.mesh)[0];
      if (!hit) return null;
      const x = hit.point.x + this.W / 2, y = this.H / 2 - hit.point.z, size = this.r.grid.cell_size_m;
      const row = Math.floor(y / size), col = Math.floor(x / size);
      if (row < 0 || col < 0 || row >= this.r.grid.rows || col >= this.r.grid.cols) return null;
      return {row, col, point: hit.point};
    }
    focusAt(clientX, clientY) {
      const hit = this.pick(clientX, clientY); if (!hit) return;
      const delta = hit.point.clone().sub(this.controls.target);
      const position = this.camera.position.clone().add(delta), target = hit.point.clone();
      if (this.reducedMotion) { this.camera.position.copy(position); this.controls.target.copy(target); this.transition = null; this.controls.update(); this.onCameraChange?.(this); }
      else this.transition = {position, target};
    }

    // ---- per-frame animation and rendering ---------------------------------------
    frame(wall) {
      if (this.lost) throw new Error('WebGL context lost');
      if (!this.terrain?.isLandscape && window.PandionSurroundings?.waiting(this.r)) {
        const imagery = this.state?.style === 'imagery' && imageryFor(this.r);
        const image = imagery && imageryCache.get(imagery.id);
        if (!window.PandionSurroundings.preview || (image && !image.ready && !image.failed)) {
          this.canvas.style.opacity = '0';
          return;
        }
      }
      if (this.canvas.style.opacity) this.canvas.style.opacity = '';
      this.resize();
      const S = this.symbol || 1, reduced = this.reducedMotion;
      this.controls.enableDamping = !reduced;
      if (this.mode === 'chase' && this.aircraft.visible) {
        let position, target;
        if (this.chaseOutside) {
          const ax = this.aircraft.position.x, az = this.aircraft.position.z;
          const ex = clamp(ax, -this.W / 2, this.W / 2), ez = clamp(az, -this.H / 2, this.H / 2);
          const ey = this.heightAt(clamp(ex + this.W / 2, 0, this.W), clamp(this.H / 2 - ez, 0, this.H)) ?? this.relief * 0.28;
          target = new T.Vector3(ex, ey, ez);
          let dx = ax - ex, dz = az - ez, len = Math.hypot(dx, dz);
          if (len <= 1e-6) { dx = ex; dz = ez; len = Math.hypot(dx, dz) || 1; }
          const out = new T.Vector3(dx / len, 0, dz / len);
          position = target.clone().addScaledVector(out, this.extent * 0.65).add(new T.Vector3(0, this.extent * 0.45 + this.relief * 0.25, 0));
        } else {
          const yaw = this.aircraft.rotation.y, back = new T.Vector3(-Math.cos(yaw), 0, Math.sin(yaw));
          const side = new T.Vector3(Math.sin(yaw), 0, Math.cos(yaw));
          position = this.aircraft.position.clone().addScaledVector(back, S * (this.openAir ? 4.4 : 3)).addScaledVector(side, S * 1.2).add(new T.Vector3(0, S * 1.3, 0));
          target = this.aircraft.position.clone().addScaledVector(back, -S * 1.5);
        }
        if (reduced) { this.camera.position.copy(position); this.controls.target.copy(target); }
        else { this.camera.position.lerp(position, 0.08); this.controls.target.lerp(target, 0.12); }
      } else if (this.transition) {
        if (reduced) { this.camera.position.copy(this.transition.position); this.controls.target.copy(this.transition.target); this.transition = null; }
        else {
          this.camera.position.lerp(this.transition.position, 0.12); this.controls.target.lerp(this.transition.target, 0.12);
          if (this.camera.position.distanceTo(this.transition.position) < this.extent * 0.002) { this.camera.position.copy(this.transition.position); this.controls.target.copy(this.transition.target); this.transition = null; }
        }
        this.onCameraChange?.(this);
      }
      this.controls.update();
      if (this.camera === this.ortho) {   // straight down, north up, whatever view came before
        this.camera.position.set(this.controls.target.x, this.camera.position.y, this.controls.target.z); this.camera.rotation.set(-Math.PI / 2, 0, 0);
      }
      if (this.terrain?.isLandscape) this.keepAboveGround();
      if (!reduced) for (const visual of this.aircraftVisuals.values()) for (const rotor of visual.aircraft.userData.rotors) rotor.rotation.x += 0.9;
      const flicker = reduced ? 1 : 0.92 + 0.08 * Math.sin(wall * 0.011) + 0.05 * Math.sin(wall * 0.027 + 1.3);
      if (this.terrain && !this.terrain.isLandscape) this.terrain.mesh.material.emissiveIntensity = flicker * 0.95;
      this.fireLight.intensity = (this.fireLight.userData.base || 0) * flicker;
      const ortho = this.camera === this.ortho;
      const pxPerUnit = ortho ? this.size[1] / ((this.ortho.top - this.ortho.bottom) / this.ortho.zoom) : this.size[1] / (2 * Math.tan(this.persp.fov * Math.PI / 360));
      for (const p of [this.smoke, this.water]) { p.material.uniforms.uScale.value = pxPerUnit * this.renderer.getPixelRatio(); p.material.uniforms.uOrtho.value = ortho ? 1 : 0; }
      this.animateSmoke(wall); this.animateWater();
      // Fixed on-screen label size: perspective sprites are scaled by depth in the r128 shader.
      const worldPerScreen = ortho ? (this.ortho.top - this.ortho.bottom) / this.ortho.zoom : 2 * Math.tan(this.persp.fov * Math.PI / 360);
      for (const sprite of this.allSprites()) {
        const h = 0.058 * (sprite.userData.small ? 0.78 : 1) * worldPerScreen;
        sprite.scale.set(h * (sprite.userData.aspect || 3.7), h, 1);
      }
      this.camera.updateMatrixWorld();
      if (this.terrain?.isLandscape) this.terrain.frame(reduced ? 0 : wall, this.camera, ortho);
      this.declutterLabels();
      this.renderer.render(this.scene, this.camera);
    }
    /** Keep the view inside the real terrain: not under the ground and not out over its edge. */
    keepAboveGround() {
      const t = this.controls.target, reach = this.extent * 1.4, away = Math.hypot(t.x, t.z);
      if (away > reach && this.mode !== 'chase') { const k = reach / away - 1, dx = t.x * k, dz = t.z * k; t.x += dx; t.z += dz; this.camera.position.x += dx; this.camera.position.z += dz; }
      if (this.camera === this.ortho) return;
      const c = this.camera.position, ground = this.heightAt(c.x + this.W / 2, this.H / 2 - c.z);
      if (ground !== null && c.y < ground + 25) { c.y = ground + 25; this.camera.lookAt(t); }
    }
    animateSmoke(wall) {
      const n = this.smokeSources.length, geo = this.smoke.geometry;
      this.smoke.visible = n > 0; if (!n) return;
      const pos = geo.attributes.position, alpha = geo.attributes.aAlpha, size = geo.attributes.aSize;
      const w = this.wind && finite(this.wind.east) ? this.wind : {east: 0.3, north: 0.3};
      const wl = Math.hypot(w.east, w.north) || 1, drift = clamp(wl / 6, 0.25, 1.5);
      // Soft plumes: puffs are born small and faint at the front, then rise, widen and bend downwind.
      const height = this.extent * 0.2, spread = this.extent * 0.26 * drift, S = this.extent * 0.018;
      const t = this.reducedMotion ? 0 : wall * 0.00004;
      for (let i = 0; i < pos.count; i++) {
        const src = this.smokeSources[i % n], age = (hash(i) + t * (0.8 + hash(i + 7) * 0.6)) % 1;
        const jitter = (hash(i + 3) - 0.5) * S * (1 + age * 5), jz = (hash(i + 5) - 0.5) * S * (1 + age * 5);
        pos.setXYZ(i, src.x + w.east / wl * spread * age * age + jitter, src.y + S * 0.5 + height * Math.pow(age, 0.75), src.z - w.north / wl * spread * age * age + jz);
        alpha.setX(i, Math.pow(Math.sin(Math.PI * Math.min(1, age * 1.05)), 1.4) * (0.5 + hash(i + 9) * 0.5));
        size.setX(i, S * (0.8 + age * 4.5));
      }
      pos.needsUpdate = alpha.needsUpdate = size.needsUpdate = true;
    }
    animateWater() {
      const list = this.activeDrops || [], geo = this.water.geometry;
      this.water.visible = list.length > 0; if (!list.length) return;
      const pos = geo.attributes.position, alpha = geo.attributes.aAlpha, size = geo.attributes.aSize, S = this.symbol;
      const count = pos.count, active = list.slice(-count), per = Math.floor(count / active.length);
      let idx = 0;
      for (const d of active) {
        const ground = this.world(d.drop.position_m[0], d.drop.position_m[1]), drop = S * 1.35;
        const hx = d.heading[0], hz = -d.heading[1], hl = Math.hypot(hx, hz) || 1;
        for (let i = 0; i < per; i++, idx++) {
          const along = (hash(i) - 0.5) * S * 2.4, lateral = (hash(i + 11) - 0.5) * S * 0.5;
          const fall = clamp(d.age / 6 + hash(i + 2) * 0.35, 0, 1);
          const spreadMul = 1 + fall * 1.8;
          pos.setXYZ(idx, ground.x + hx / hl * along + (-hz / hl) * lateral * spreadMul, ground.y + drop * (1 - fall), ground.z + hz / hl * along + (hx / hl) * lateral * spreadMul);
          alpha.setX(idx, (1 - clamp((d.age - 8) / 37, 0, 1)) * (fall < 1 ? 0.85 : 0.4));
          size.setX(idx, S * (0.07 + fall * 0.12));
        }
      }
      geo.setDrawRange(0, idx);
      pos.needsUpdate = alpha.needsUpdate = size.needsUpdate = true;
    }
    dispose() {
      this.resizeObserver.disconnect(); this.controls.dispose();
      this.motionQuery?.removeEventListener('change', this._onMotionChange);
      disposeObject(this.markerGroup); this.markerGroup.clear();
      this.dropGroup.clear(); this.dropGeometry.dispose(); this.dropMaterial.dispose();
      this.colorTexture?.dispose(); this.glowTexture?.dispose(); this.sun.shadow?.dispose?.(); this.painter?.release();
      for (const v of this.aircraftVisuals.values()) for (const o of [v.aircraft, v.label.sprite, v.leader, v.nadir, v.trail, v.groundTrack]) disposeObject(o);
      for (const p of [this.water, this.smoke]) disposeObject(p);
      for (const t of this.terrainCache.values()) disposeObject(t.group);
      this.terrainCache.clear();
      for (const land of this.landscapes?.values() || []) land.dispose();
      this.studioSky.dispose();
      this.renderer.dispose(); this.renderer.forceContextLoss?.(); this.canvas.remove();
    }
  }
  function terrainKey(r) {
    let sum = 0; for (const row of r.elevation_m) for (const v of row) if (finite(v)) sum = (sum * 31 + Math.round(v * 10)) % 2147483647;
    return `${r.grid.rows}x${r.grid.cols}@${r.grid.cell_size_m}#${sum}`;
  }

  // ---------------------------------------------------------------------------
  // 2D compatibility map (used only when WebGL is unavailable)
  // ---------------------------------------------------------------------------
  class PandionFlatMap {
    constructor(host) {
      this.host = host; this.canvas = document.createElement('canvas'); this.canvas.tabIndex = 0; this.canvas.dataset.renderer = 'canvas-fallback';
      this.canvas.style.width = '100%'; this.canvas.style.height = '100%'; this.canvas.style.touchAction = 'none'; host.append(this.canvas);
      this.zoom = 1; this.pan = [0, 0]; this.mode = '2d';
      this.terrain = null; this.aircraft = null; this.aircraftVisuals = new Map();
      this.onCameraChange = null; this.onModeChange = null;
      let drag = null;
      this._onPointerDown = (e) => { if (e.button === 0 || e.button === 1) drag = {id: e.pointerId, x: e.clientX, y: e.clientY}; };
      this._onPointerMove = (e) => {
        if (!drag || e.pointerId !== drag.id) return;
        const box = this.canvas.getBoundingClientRect(); if (!box.width || !box.height) return;
        this.pan[0] += (e.clientX - drag.x) / box.width; this.pan[1] += (e.clientY - drag.y) / box.height;
        drag.x = e.clientX; drag.y = e.clientY; this.onCameraChange?.(this);
      };
      this._onPointerUp = (e) => { if (drag && e.pointerId === drag.id) drag = null; };
      this._onWheel = (e) => {
        if (!this.r) return;
        e.preventDefault();
        const box = this.canvas.getBoundingClientRect(); if (!box.width || !box.height) return;
        const dy = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaMode === 2 ? e.deltaY * 400 : e.deltaY;
        const oldZoom = this.zoom, newZoom = clamp(oldZoom * Math.exp(-dy * 0.0015), 0.4, 8);
        if (newZoom === oldZoom) return;
        const fx = (e.clientX - box.left) / box.width - 0.5, fy = (e.clientY - box.top) / box.height - 0.5, k = newZoom / oldZoom;
        this.pan[0] = fx - (fx - this.pan[0]) * k; this.pan[1] = fy - (fy - this.pan[1]) * k; this.zoom = newZoom;
        this.onCameraChange?.(this);
      };
      this.canvas.addEventListener('pointerdown', this._onPointerDown);
      window.addEventListener('pointermove', this._onPointerMove);
      window.addEventListener('pointerup', this._onPointerUp);
      window.addEventListener('pointercancel', this._onPointerUp);
      this.canvas.addEventListener('wheel', this._onWheel, {passive: false});
    }
    setReplay(r) { if (this.r === r) return; this.r = r; this.painter?.release(); this.painter = new TexturePainter(r); }
    setState(state, fire) { this.state = state; this.fire = fire; this.painter.paint(state, fire); }
    setCameraMode(mode) { const changed = this.mode !== mode; this.mode = mode; if (changed) this.onModeChange?.(mode); }
    resetCamera() { this.zoom = 1; this.pan = [0, 0]; this.onCameraChange?.(this); }
    zoomBy(f) { this.zoom = clamp(this.zoom * f, 0.4, 8); this.onCameraChange?.(this); }
    panBy(dx, dy) { this.pan[0] -= dx; this.pan[1] += dy; this.onCameraChange?.(this); }
    cameraState() { return {zoom: this.zoom, pan: [...this.pan]}; }
    applyCameraState(s) { if (s && s.pan) { this.zoom = s.zoom; this.pan = [...s.pan]; } }
    layout() {
      const box = this.host.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.round(box.width * dpr)), h = Math.max(1, Math.round(box.height * dpr));
      if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
      const {cols, rows, cell_size_m: size} = this.r.grid, scale = Math.min(w * 0.9 / cols, h * 0.9 / rows) * this.zoom;
      return {w, h, dpr, scale, x0: w / 2 - cols * scale / 2 + this.pan[0] * w, y0: h / 2 - rows * scale / 2 + this.pan[1] * h, size};
    }
    toScreen(L, x, y) { return [L.x0 + x / L.size * L.scale, L.y0 + (this.r.grid.rows - y / L.size) * L.scale]; }
    cameraInfo() { const L = this.layout(); return {azimuth: 0, pitch: 90, altitude: null, metresPerPixel: L.size / L.scale * L.dpr}; }
    pick(clientX, clientY) {
      const L = this.layout(), box = this.canvas.getBoundingClientRect();
      const x = ((clientX - box.left) * L.dpr - L.x0) / L.scale, y = ((clientY - box.top) * L.dpr - L.y0) / L.scale;
      const col = Math.floor(x), row = this.r.grid.rows - 1 - Math.floor(y);
      return row >= 0 && col >= 0 && row < this.r.grid.rows && col < this.r.grid.cols ? {row, col} : null;
    }
    focusAt(clientX, clientY) {
      if (!this.r) return;
      const box = this.canvas.getBoundingClientRect();
      if (!box.width || !box.height || !this.pick(clientX, clientY)) return;
      this.pan[0] -= (clientX - box.left) / box.width - 0.5;
      this.pan[1] -= (clientY - box.top) / box.height - 0.5;
      this.onCameraChange?.(this);
    }
    frame() {
      if (!this.r) return;
      const L = this.layout(), ctx = this.canvas.getContext('2d');
      ctx.fillStyle = '#0d141c'; ctx.fillRect(0, 0, L.w, L.h);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(this.painter.color, L.x0, L.y0, this.r.grid.cols * L.scale, this.r.grid.rows * L.scale);
      ctx.globalCompositeOperation = 'lighter'; ctx.globalAlpha = 0.8;
      ctx.drawImage(this.painter.glow, L.x0, L.y0, this.r.grid.cols * L.scale, this.r.grid.rows * L.scale);
      ctx.globalCompositeOperation = 'source-over'; ctx.globalAlpha = 1;
      const s = this.state; if (!s) return;
      if (s.layers.track) for (const craft of s.fleet || (s.aircraft ? [s.aircraft] : [])) {
        const trail = craft.trail || s.trail || [];
        if (trail.length < 2) continue;
        ctx.beginPath(); trail.forEach((p, i) => { const q = this.toScreen(L, p[0], p[1]); i ? ctx.lineTo(...q) : ctx.moveTo(...q); });
        ctx.strokeStyle = craft.accent || '#7dd3fc'; ctx.lineWidth = 2 * L.dpr; ctx.stroke();
      }
      if (s.layers.drops) for (const d of s.drops || []) {
        if (!Array.isArray(d.position_m)) continue; const [x, y] = this.toScreen(L, d.position_m[0], d.position_m[1]);
        ctx.beginPath(); ctx.arc(x, y, 5 * L.dpr, 0, Math.PI * 2); ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2 * L.dpr; ctx.stroke();
      }
      if (s.layers.track) for (const craft of s.fleet || (s.aircraft ? [s.aircraft] : [])) {
        const [x, y] = this.toScreen(L, craft.position[0], craft.position[1]);
        ctx.beginPath(); ctx.arc(x, y, 6 * L.dpr, 0, Math.PI * 2); ctx.fillStyle = craft.accent || '#f2c12e'; ctx.fill(); ctx.strokeStyle = '#0b1220'; ctx.lineWidth = 2 * L.dpr; ctx.stroke();
        if (s.layers.labels && craft.callsign) {
          ctx.font = `600 ${12 * L.dpr}px system-ui`;
          ctx.strokeText(craft.callsign, x + 9 * L.dpr, y + 4 * L.dpr);
          ctx.fillStyle = '#e9ece6'; ctx.fillText(craft.callsign, x + 9 * L.dpr, y + 4 * L.dpr);
        }
      }
    }
    dispose() {
      this.canvas.removeEventListener('pointerdown', this._onPointerDown);
      window.removeEventListener('pointermove', this._onPointerMove);
      window.removeEventListener('pointerup', this._onPointerUp);
      window.removeEventListener('pointercancel', this._onPointerUp);
      this.canvas.removeEventListener('wheel', this._onWheel);
      this.painter?.release();
      this.canvas.remove();
    }
  }

  window.PandionFire = {fireState, isBurnable, imageryFor, elevationBounds};
  window.PandionScene3D = PandionScene3D;
  window.PandionFlatMap = PandionFlatMap;
})();
