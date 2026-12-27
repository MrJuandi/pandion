/* Pandion landscape: real surroundings, light, fire and smoke for the 3D scene.
 * Used when the page embeds an aerial photograph and terrain for the replay's grid (LANDSCAPE global).
 * The recorded cell states decide where the fire is. Smooth outlines, flames, smoke, sky and haze are
 * illustrative; the "Exact cells" layer shows the simulated cells instead.
 */
(() => {
  'use strict';
  const T = window.THREE;
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const mix = (a, b, t) => a + (b - a) * t;
  const PER_CELL = 16, MAX_FLAMES = 1500, PUFFS = 900, MAX_TREES = 60000, EDGE = 0.42;
  const SUN = new T.Vector3(-0.86, 0.42, 0.22).normalize();   // low sun from the west-southwest

  // ---- embedded data ---------------------------------------------------------
  function landscapeInfo(r) {
    const all = typeof LANDSCAPE === 'object' && LANDSCAPE ? LANDSCAPE : {}, id = r?.display_landscape_id;
    return id && all[id] ? {id, ...all[id]} : null;
  }
  const decoded = new Map();
  function decodePart(part) {
    const bytes = Uint8Array.from(atob(part.heights_dm), (c) => c.charCodeAt(0)), view = new DataView(bytes.buffer);
    const heights = new Float32Array(part.n * part.n);
    for (let i = 0; i < heights.length; i++) heights[i] = view.getUint16(i * 2, true) / 10;
    const image = new Image(), entry = {n: part.n, step: part.step_m, x0: part.x0, y0: part.y0, side: part.side_m, heights, image, ready: false};
    image.onload = () => { entry.ready = true; };
    image.src = part.photo;
    return entry;
  }
  function landscapeData(id, info) {
    if (!decoded.has(id)) decoded.set(id, {near: decodePart(info.near), far: decodePart(info.far)});
    return decoded.get(id);
  }
  async function prepare(data) {
    for (const [id, info] of Object.entries(data)) {
      try {
        await Promise.all(Object.values(landscapeData(id, info)).map(async (part) => {
          await part.image.decode();
          part.ready = true;
        }));
      } catch (error) {
        decoded.delete(id);
        throw error;
      }
    }
  }
  function samplePart(p, x, y) {
    const u = (x - p.x0) / p.step, v = (y - p.y0) / p.step;
    if (!(u >= 0 && v >= 0 && u <= p.n - 1 && v <= p.n - 1)) return null;
    const j = Math.min(p.n - 2, Math.floor(u)), i = Math.min(p.n - 2, Math.floor(v)), fu = u - j, fv = v - i, k = i * p.n + j, h = p.heights;
    return (h[k] * (1 - fu) + h[k + 1] * fu) * (1 - fv) + (h[k + p.n] * (1 - fu) + h[k + p.n + 1] * fu) * fv;
  }

  // ---- repeatable noise --------------------------------------------------------
  const hash2 = (x, y) => { const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453; return s - Math.floor(s); };
  function noise2(x, y) {
    const i = Math.floor(x), j = Math.floor(y), u = x - i, v = y - j, a = u * u * (3 - 2 * u), b = v * v * (3 - 2 * v);
    return mix(mix(hash2(i, j), hash2(i + 1, j), a), mix(hash2(i, j + 1), hash2(i + 1, j + 1), a), b) * 2 - 1;
  }
  const fbm = (x, y) => noise2(x, y) * 0.55 + noise2(x * 2.1 + 7, y * 2.1 + 3) * 0.3 + noise2(x * 4.3 + 1, y * 4.3 + 9) * 0.15;
  let noiseData = null;
  /** Tiling fractal noise, four independent channels. */
  function noiseTexture() {
    const n = 256;
    if (!noiseData) {
      noiseData = new Uint8Array(n * n * 4);
      const lattice = (x, y, p, c) => hash2(((x % p) + p) % p + c * 57.3, ((y % p) + p) % p + c * 91.7);
      for (let c = 0; c < 4; c++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
        let sum = 0, amp = 0.5;
        for (let o = 0, p = 8; o < 5; o++, p *= 2, amp *= 0.5) {
          const u = x / n * p, v = y / n * p, i = Math.floor(u), j = Math.floor(v), fu = u - i, fv = v - j, a = fu * fu * (3 - 2 * fu), b = fv * fv * (3 - 2 * fv);
          sum += amp * mix(mix(lattice(i, j, p, c), lattice(i + 1, j, p, c), a), mix(lattice(i, j + 1, p, c), lattice(i + 1, j + 1, p, c), a), b);
        }
        noiseData[(y * n + x) * 4 + c] = clamp(sum / 0.97, 0, 1) * 255;
      }
    }
    const t = new T.DataTexture(noiseData, n, n, T.RGBAFormat);
    t.wrapS = t.wrapT = T.RepeatWrapping; t.magFilter = T.LinearFilter; t.minFilter = T.LinearMipmapLinearFilter; t.generateMipmaps = true; t.needsUpdate = true;
    return t;
  }

  // ---- fire outline from the recorded cells --------------------------------------
  /** Raster of the cell states with irregular outlines: burned (edge at 0.5), front heat, wetted ground, detections. */
  class FireField {
    constructor(r) {
      const {rows, cols} = r.grid;
      Object.assign(this, {r, rows, cols, W: cols * PER_CELL, H: rows * PER_CELL, key: ''});
      this.data = new Uint8Array(this.W * this.H * 4);
      this.flames = [];
      this.base = new Int32Array(this.W * this.H);   // first of the four cells each pixel reads; the warp never changes it
      this.was = null;   // the cell values behind the smooth raster in data, or null when all of it must be redone
      this.warp = new Float32Array(this.W * this.H * 3);
      for (let y = 0, k = 0; y < this.H; y++) for (let x = 0; x < this.W; x++, k += 3) {
        const u = x / PER_CELL, v = y / PER_CELL;
        this.warp[k] = fbm(u * 0.9 + 11, v * 0.9) * 0.5; this.warp[k + 1] = fbm(u * 0.9, v * 0.9 + 23) * 0.5; this.warp[k + 2] = fbm(u * 1.7 + 5, v * 1.7 + 5);
      }
    }
    update(state, fire, exact) {
      const {now, mode, layers} = state, r = this.r, {rows, cols, W, H} = this;
      const observation = mode === 'observation', historical = mode === 'historical', ramp = 90;
      const key = [mode, exact, layers.burn, layers.front, layers.drops, layers.reports, fire.count, fire.front.length, Math.floor(now / 10),
        (state.drops || []).length, (state.reports || []).length, state.reportsTime].join('|');
      if (key === this.key) return false;
      this.key = key;
      const burn = new Float32Array(rows * cols), heat = new Float32Array(rows * cols), wet = new Float32Array(rows * cols), seen = new Float32Array(rows * cols);
      if (!observation) for (let i = 0; i < burn.length; i++) if (fire.burned[i]) {
        const arrival = r.arrival_time_s[Math.floor(i / cols)][i % cols];
        burn[i] = exact || historical || arrival <= 0 ? 1 : clamp(0.35 + (now - arrival) / ramp, 0, 1);
      }
      if (!observation && !historical && layers.front) for (const f of fire.front) {
        const h = clamp(1 - f.age / 1800, 0.4, 1);
        for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) {
          const row = f.row + dr, col = f.col + dc;
          if (row < 0 || col < 0 || row >= rows || col >= cols || (dr && dc)) continue;
          if ((dr || dc) && fire.burned[row * cols + col]) continue;
          heat[row * cols + col] = Math.max(heat[row * cols + col], h);
        }
      }
      const inside = (row, col) => row >= 0 && col >= 0 && row < rows && col < cols;
      if (layers.drops) for (const d of state.drops || []) for (const [row, col] of d.cells || []) if (inside(row, col)) wet[row * cols + col] = 1;
      if (observation || layers.reports) for (const [row, col] of state.reports || []) if (inside(row, col)) seen[row * cols + col] = 1;
      // A smooth pixel depends only on its fixed warp and on four cells: redo it only when one of those changed.
      // Exact cells, and grids without four cells to read, are always redone in full.
      const was = exact ? null : this.was, dirty = was && new Uint8Array(rows * cols), base = this.base;
      if (was) for (let i = 0; i < burn.length; i++) if (burn[i] !== was[0][i] || heat[i] !== was[1][i] || wet[i] !== was[2][i] || seen[i] !== was[3][i])
        for (const c of [i, i - 1, i - cols, i - cols - 1]) if (c >= 0) dirty[c] = 1;   // the pixels that read cell i start at these
      this.was = exact || rows < 2 || cols < 2 ? null : [burn, heat, wet, seen];
      const out = this.data, warp = this.warp;
      for (let y = 0, k = 0, q = 0, p = 0; y < H; y++) for (let x = 0; x < W; x++, k += 4, q += 3, p++) {
        if (dirty && !dirty[base[p]]) continue;
        if (exact) {
          const c = Math.floor(y / PER_CELL) * cols + Math.floor(x / PER_CELL);
          out[k] = burn[c] ? 255 : 0; out[k + 1] = heat[c] * 255; out[k + 2] = wet[c] * 255; out[k + 3] = seen[c] * 255; continue;
        }
        const u = clamp((x + 0.5) / PER_CELL - 0.5 + warp[q], 0, cols - 1), v = clamp((y + 0.5) / PER_CELL - 0.5 + warp[q + 1], 0, rows - 1);
        const j = Math.min(cols - 2, Math.floor(u)), i = Math.min(rows - 2, Math.floor(v)), fu = u - j, fv = v - i, c = i * cols + j;
        base[p] = c;
        const w0 = (1 - fu) * (1 - fv), w1 = fu * (1 - fv), w2 = (1 - fu) * fv, w3 = fu * fv;
        const at = (a) => a[c] * w0 + a[c + 1] * w1 + a[c + cols] * w2 + a[c + cols + 1] * w3;
        out[k] = clamp(0.5 + at(burn) - EDGE + warp[q + 2] * 0.12, 0, 1) * 255;
        out[k + 1] = at(heat) * 255; out[k + 2] = at(wet) * 255; out[k + 3] = at(seen) * 255;
      }
      this.findFlames();
      return true;
    }
    /** Points along the burning edge; each raster position keeps its own seed, so flames do not jump between updates. */
    findFlames() {
      const {W, H, data} = this, size = this.r.grid.cell_size_m / PER_CELL, all = [];
      for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
        const k = (y * W + x) * 4;
        if (data[k] < 128 || data[k + 1] < 60) continue;
        if (data[k - 4] >= 128 && data[k + 4] >= 128 && data[k - W * 4] >= 128 && data[k + W * 4] >= 128) continue;
        all.push([(x + hash2(y, x)) * size, (y + hash2(x + 9, y)) * size, data[k + 1] / 255, hash2(x, y)]);
      }
      const keep = MAX_FLAMES / Math.max(MAX_FLAMES, all.length);
      this.flames = all.filter((f) => hash2(f[3] * 91.7, 3.1) <= keep).slice(0, MAX_FLAMES);
    }
  }

  // ---- shaders -------------------------------------------------------------------
  const COMMON = `
    uniform vec3 uSun;
    vec3 skyAt(vec3 d){
      float h=max(d.y,0.0);
      vec3 c=mix(vec3(.70,.725,.735),vec3(.25,.41,.60),1.0-exp(-h*8.0));
      float s=max(dot(normalize(vec3(d.x,max(d.y,0.0),d.z)),uSun),0.0);
      return c+vec3(1.0,.74,.42)*(pow(s,6.0)*.16+pow(s,90.0)*.35);
    }`;
  const HAZE = `
    uniform float uHaze;uniform vec2 uEdge;
    vec3 haze(vec3 c,vec3 w){
      vec3 v=w-cameraPosition;float d=length(v);
      float f=(1.0-exp(-d*uHaze))*.9;
      return mix(c,skyAt(v/max(d,1.0)),max(f,smoothstep(uEdge.x,uEdge.y,pow(pow(abs(w.x)/1e4,6.0)+pow(abs(w.z)/1e4,6.0),1.0/6.0)*1e4)));
    }`;

  function terrainMaterial(uniforms, detailed) {
    const material = new T.MeshStandardMaterial({color: 0xffffff, roughness: 0.96, metalness: 0});
    material.defines = {...material.defines, ...(detailed ? {NEAR_GROUND: 1} : {})};
    material.extensions = {derivatives: true};
    material.onBeforeCompile = (shader) => {
      Object.assign(shader.uniforms, uniforms);
      shader.vertexShader = shader.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vGround;varying float vRaw;')
        .replace('#include <project_vertex>', '#include <project_vertex>\nvGround=(modelMatrix*vec4(transformed,1.0)).xyz;vRaw=position.y;');
      shader.fragmentShader = shader.fragmentShader.replace('#include <common>', `#include <common>
        varying vec3 vGround;varying float vRaw;
        uniform sampler2D uNear,uFar,uField,uStyleMap,uNoise;uniform vec3 uNearBox,uFarBox;uniform vec2 uGrid;
        uniform float uBurn,uCell,uTime,uStyled,uContours,uContourStep,uCells,uLimit,uObserved,uHistorical,uMinimum;
        ${COMMON}${HAZE}
        vec3 lin(vec3 c){return pow(c,vec3(2.2));}
        float rule(float v,float w){float f=fwidth(v);return 1.0-smoothstep(0.0,w,abs(fract(v-.5)-.5)/max(f,1e-6));}
        vec3 gFire;`)
        .replace('#include <map_fragment>', `
        vec2 p=vec2(vGround.x+uGrid.x*.5,uGrid.y*.5-vGround.z);
        float away=length(vGround-cameraPosition);
        vec3 photo=texture2D(uFar,(p-uFarBox.xy)/uFarBox.z).rgb;
        #ifdef NEAR_GROUND
          vec2 un=(p-uNearBox.xy)/uNearBox.z;vec2 rim=min(un,1.0-un);
          photo=mix(photo,texture2D(uNear,un).rgb,smoothstep(0.0,.035,min(rim.x,rim.y)));
        #endif
        photo=lin(photo);
        float grey=dot(photo,vec3(.3,.59,.11));
        photo=max(mix(vec3(grey),photo,1.22),0.0);photo=pow(photo*1.5,vec3(1.18))*vec3(1.05,.98,.84);
        // Fine grain close to the camera, where the photograph runs out of detail.
        float n1=texture2D(uNoise,p/37.0).r,n2=texture2D(uNoise,p/9.0).g;
        photo*=1.0+((n1-.5)*.7+(n2-.5)*.7)*(1.0-smoothstep(150.0,1400.0,away));
        vec3 ground=photo;gFire=vec3(0.0);
        #ifdef NEAR_GROUND
          vec2 g=p/uGrid;
          if(g.x>0.0&&g.y>0.0&&g.x<1.0&&g.y<1.0){
            if(uStyled>.5){ground=lin(texture2D(uStyleMap,g).rgb)*1.25;}
            else{
              vec4 f=texture2D(uField,g);
              float patchy=texture2D(uNoise,p/170.0).b,grain=texture2D(uNoise,p/43.0).a;
              float burned=smoothstep(.47,.55,f.r)*uBurn;
              float wet=smoothstep(.36,.6,f.b+(patchy-.5)*.25);
              ground=mix(ground,ground*vec3(.50,.60,.68)+vec3(.0,.012,.022),wet*(1.0-burned)*.9);
              ground+=vec3(.05,.30,.42)*(smoothstep(.36,.44,f.b)-smoothstep(.44,.56,f.b))*.55;
              vec3 ash=mix(vec3(.022,.019,.017),vec3(.12,.112,.105),smoothstep(.42,.72,patchy)*.75+grain*.15);
              vec3 scar=mix(ash,photo*.16,.45);
              if(uHistorical>.5)scar=mix(photo*.35,vec3(.32,.12,.06),.45);
              ground=mix(ground,scar,burned*mix(.96,.84,grain));
              // Scorched margin ahead of the edge, then the fire line itself.
              ground*=1.0-.45*smoothstep(.36,.5,f.r)*(1.0-burned)*step(.05,f.g);
              float edge=(f.r-.515)/.035,hot=smoothstep(.12,.55,f.g)*mix(.30,1.0,smoothstep(.36,.62,texture2D(uNoise,p/420.0+uTime*.0012).r));
              float live=.72+.28*sin(uTime*7.0+patchy*40.0)*sin(uTime*4.3+grain*31.0);
              gFire+=vec3(1.0,.23,.03)*exp(-edge*edge)*hot*1.5*live;
              gFire+=vec3(1.0,.62,.22)*exp(-edge*edge*7.0)*hot*1.3*live;
              float ember=smoothstep(.60,.78,grain)*smoothstep(.5,.56,f.r)*(1.0-smoothstep(.62,.95,f.r));
              gFire+=vec3(1.0,.25,.04)*ember*hot*1.5*live;
              gFire+=vec3(.55,.14,.03)*smoothstep(.25,.5,f.r)*(1.0-smoothstep(.5,.8,f.r))*hot*.22;
              if(uObserved>.5){ground=mix(ground,vec3(.80,.24,.05),smoothstep(.42,.52,f.a)*.75);}
              else{float s=(f.a-.40)/.022;ground=mix(ground,vec3(.95,.80,.36),exp(-s*s)*.42);}
            }
            if(uCells>.5)ground=mix(ground,vec3(.9),max(rule(p.x/uCell,1.2),rule(p.y/uCell,1.2))*.2);
          }
          if(uLimit>.5){
            vec2 q=abs(p-uGrid*.5)-uGrid*.5;float box=max(q.x,q.y);
            float dash=step(.5,fract((p.x+p.y)/70.0));
            ground=mix(ground,vec3(.95),(1.0-smoothstep(.4,1.1,abs(box)/max(fwidth(box),1e-4)))*dash*.24);
          }
        #endif
        if(uContours>.5)ground=mix(ground,vec3(.92,.94,.86),max(rule((vRaw+uMinimum)/uContourStep,1.0)*.16,rule((vRaw+uMinimum)/(uContourStep*5.0),1.2)*.34)*(1.0-smoothstep(5000.0,9000.0,away)));
        diffuseColor.rgb=ground;`)
        .replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\ntotalEmissiveRadiance+=gFire;')
        .replace('#include <fog_fragment>', 'gl_FragColor.rgb=haze(gl_FragColor.rgb,vGround);');
    };
    return material;
  }

  function gridGeometry(part, W, H, minimum, hole) {
    const {n, step, x0, y0, heights} = part, positions = new Float32Array(n * n * 3), normals = new Float32Array(n * n * 3);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const k = i * n + j, x = x0 + j * step, y = y0 + i * step;
      positions[k * 3] = x - W / 2; positions[k * 3 + 1] = heights[k] - minimum; positions[k * 3 + 2] = H / 2 - y;
      const dx = (heights[i * n + Math.min(n - 1, j + 1)] - heights[i * n + Math.max(0, j - 1)]) / (2 * step);
      const dy = (heights[Math.min(n - 1, i + 1) * n + j] - heights[Math.max(0, i - 1) * n + j]) / (2 * step), len = Math.hypot(dx, dy, 1);
      normals[k * 3] = -dx / len; normals[k * 3 + 1] = 1 / len; normals[k * 3 + 2] = dy / len;
    }
    const index = new Uint32Array((n - 1) * (n - 1) * 6); let c = 0;
    for (let i = 0; i < n - 1; i++) for (let j = 0; j < n - 1; j++) {
      const x = x0 + j * step, y = y0 + i * step;
      if (hole && x > hole.x0 + step && y > hole.y0 + step && x + step < hole.x0 + hole.side - step && y + step < hole.y0 + hole.side - step) continue;
      const a = i * n + j; index[c++] = a; index[c++] = a + 1; index[c++] = a + n; index[c++] = a + 1; index[c++] = a + n + 1; index[c++] = a + n;
    }
    const g = new T.BufferGeometry();
    g.setAttribute('position', new T.BufferAttribute(positions, 3)); g.setAttribute('normal', new T.BufferAttribute(normals, 3));
    g.setIndex(new T.BufferAttribute(index.slice(0, c), 1)); g.computeBoundingSphere();
    return g;
  }

  function photoTexture(part, renderer) {
    const small = Math.min(renderer.capabilities.maxTextureSize, Math.min(window.innerWidth, window.innerHeight) < 600 ? 2048 : 4096);
    const t = new T.Texture(); t.anisotropy = renderer.capabilities.getMaxAnisotropy();
    t.format = T.RGBFormat;
    const use = () => {
      if (part.image.naturalWidth > small) {
        const c = document.createElement('canvas'); c.width = c.height = small; c.getContext('2d').drawImage(part.image, 0, 0, small, small); t.image = c;
      } else t.image = part.image;
      t.needsUpdate = true;
    };
    if (part.ready) { use(); renderer.initTexture(t); }
    else part.image.addEventListener('load', use, {once: true});
    return t;
  }

  // ---- flames and smoke ------------------------------------------------------------
  function quads(count, attributes) {
    const g = new T.InstancedBufferGeometry();
    g.setAttribute('position', new T.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]);
    for (const [name, size] of attributes) g.setAttribute(name, new T.InstancedBufferAttribute(new Float32Array(count * size), size).setUsage(T.DynamicDrawUsage));
    g.instanceCount = 0; return g;
  }
  function makeFlames(uniforms) {
    const material = new T.ShaderMaterial({uniforms, transparent: true, depthWrite: false, blending: T.CustomBlending, blendEquation: T.AddEquation, blendSrc: T.OneFactor, blendDst: T.OneMinusSrcAlphaFactor,
      vertexShader: `attribute vec3 aBase;attribute vec2 aSeed;varying vec2 vUv;varying vec2 vSeed;uniform sampler2D uNoise;uniform float uTime;uniform vec2 uGrid;uniform float uFlame;uniform vec2 uLean;uniform float uFlat;
        void main(){vUv=position.xy*.5+.5;vSeed=aSeed;float gust=texture2D(uNoise,vec2(aBase.x+uGrid.x*.5,uGrid.y*.5-aBase.z)/420.0+uTime*.0012).r;float s=uFlame*(.30+1.25*aSeed.y*aSeed.y)*(.4+.8*aSeed.x)*mix(.25,1.45,smoothstep(.36,.64,gust));
          vec3 right=vec3(viewMatrix[0][0],viewMatrix[1][0],viewMatrix[2][0]);vec3 up=mix(vec3(0.,1.,0.),vec3(viewMatrix[0][1],viewMatrix[1][1],viewMatrix[2][1]),uFlat);
          vec3 w=aBase+right*position.x*s*.52+up*(vUv.y*1.7-.12)*s+vec3(uLean.x,0.,-uLean.y)*vUv.y*vUv.y*s;
          gl_Position=projectionMatrix*viewMatrix*vec4(w,1.);}`,
      fragmentShader: `uniform sampler2D uNoise;uniform float uTime;varying vec2 vUv;varying vec2 vSeed;
        void main(){vec2 u=vUv;float t=uTime*(.55+vSeed.y*.35);
          float n=texture2D(uNoise,vec2(u.x*.16+vSeed.y*7.1,u.y*.13-t*.42+vSeed.y*3.7)).r,m=texture2D(uNoise,vec2(u.x*.33+vSeed.y*2.3,u.y*.26-t*.8)).g;
          float x=abs(u.x-.5+(n-.5)*.55*u.y)*2.0;
          float body=1.0-smoothstep(0.0,1.0,x/(mix(.72,.10,pow(u.y,.8))+.02));
          float a=body*smoothstep(0.0,.10,u.y)*clamp(1.35-u.y*1.25-(1.0-m)*u.y*1.3,0.0,1.0);
          vec3 c=mix(vec3(1.0,.16,.02),vec3(1.0,.50,.09),smoothstep(.10,.45,a));c=mix(c,vec3(1.0,.86,.48),smoothstep(.45,.85,a));
          float k=a*(.35+.65*vSeed.x);gl_FragColor=vec4(c*k,k*.55);}`});
    const mesh = new T.Mesh(quads(MAX_FLAMES, [['aBase', 3], ['aSeed', 2]]), material); mesh.frustumCulled = false; mesh.renderOrder = 9;
    return mesh;
  }
  function makeSmoke(uniforms) {
    const material = new T.ShaderMaterial({uniforms, transparent: true, depthWrite: false,
      vertexShader: `attribute vec3 aBase;attribute vec4 aSeed;varying vec2 vUv;varying float vAge;varying float vPower;varying vec3 vCentre;varying float vTurn;
        uniform float uTime;uniform vec2 uWind;uniform float uRise;
        void main(){float age=fract(aSeed.x+uTime*.016*(.75+aSeed.y*.5));vAge=age;vPower=aSeed.w;
          vec3 c=aBase;c.y+=12.0+uRise*(.45+aSeed.w*.75)*pow(age,.72);
          c.xz+=vec2(uWind.x,-uWind.y)*uRise*1.75*pow(age,1.35);
          float wob=uRise*.14*age;c.x+=sin(aSeed.z*40.0+age*7.0)*wob;c.z+=cos(aSeed.y*37.0+age*6.0)*wob;c.y+=sin(aSeed.z*23.0+age*5.0)*wob*.5;
          float s=uRise*(.022+.20*pow(age,.85))*(.7+.6*aSeed.z);vCentre=c;
          float turn=aSeed.y*6.28+(aSeed.z-.5)*age*2.5;vUv=position.xy;vTurn=turn;
          vec2 q=vec2(position.x*cos(turn)-position.y*sin(turn),position.x*sin(turn)+position.y*cos(turn));
          vec4 mv=viewMatrix*vec4(c,1.);mv.xy+=q*s;gl_Position=projectionMatrix*mv;}`,
      fragmentShader: `uniform sampler2D uNoise;uniform vec3 uSunView;uniform float uFlat;varying vec2 vUv;varying float vAge;varying float vPower;varying vec3 vCentre;varying float vTurn;
        ${COMMON}${HAZE}
        void main(){float r=length(vUv);if(r>1.0)discard;
          float n=texture2D(uNoise,vUv*.19+vec2(vPower*5.3,vAge*.12)).r*.65+texture2D(uNoise,vUv*.42+vec2(vAge*.1,vPower*3.1)).g*.35;
          float d=smoothstep(1.0,.15,r+(.52-n)*1.25);
          vec2 q=vec2(vUv.x*cos(vTurn)-vUv.y*sin(vTurn),vUv.x*sin(vTurn)+vUv.y*cos(vTurn));
          float lit=clamp(.5+.55*dot(normalize(vec3(q,.75)),uSunView)+(n-.5)*.9,0.0,1.0);
          vec3 c=mix(vec3(.20,.19,.19),vec3(.78,.755,.73),lit);
          c=mix(mix(c*vec3(.62,.56,.52),vec3(.85,.40,.16),.20*(1.0-smoothstep(0.0,.05,vAge))),c,smoothstep(0.0,.22,vAge));
          float a=d*smoothstep(0.0,.13,vAge)*pow(1.0-vAge,1.1)*mix(.74,.36,vAge);
          gl_FragColor=vec4(haze(c,vCentre),a*mix(1.0,.3,uFlat));   // thin from above, so it does not hide the fire
        }`});
    const mesh = new T.Mesh(quads(PUFFS, [['aBase', 3], ['aSeed', 4]]), material); mesh.frustumCulled = false; mesh.renderOrder = 10;
    return mesh;
  }
  /** Volume for the trees visible in the photograph: placed on its dark green pixels and tinted by them. */
  function plantTrees(land) {
    const {near} = land.data, n = 1500, px = near.side / n, canvas = document.createElement('canvas'); canvas.width = canvas.height = n;
    const ctx = canvas.getContext('2d'); ctx.drawImage(near.image, 0, 0, n, n);
    const image = ctx.getImageData(0, 0, n, n).data, found = [];
    for (let y = 1; y < n - 1; y++) for (let x = 1; x < n - 1; x++) {
      const k = (y * n + x) * 4, r = image[k], g = image[k + 1], b = image[k + 2], light = r + g + b;
      if (light > 215 || light < 70 || g < r * 1.04 || b > g * 1.06) continue;          // dark and green, neither burnt nor water
      if (light > (image[k - 4] + image[k - 3] + image[k - 2] + image[k + 4] + image[k + 5] + image[k + 6]) / 2 + 6) continue;
      const h = hash2(x, y); if (h > 0.5) continue;
      found.push(x, y, h * 2);
    }
    const total = found.length / 3, keep = Math.min(1, MAX_TREES / Math.max(1, total)), crown = new T.IcosahedronGeometry(1, 1);
    const g = new T.InstancedBufferGeometry(); g.setAttribute('position', crown.attributes.position); g.setAttribute('normal', crown.attributes.normal);
    const bases = [], sizes = [];
    for (let i = 0; i < total; i++) {
      const x = found[i * 3], y = found[i * 3 + 1], h = found[i * 3 + 2]; if (hash2(h * 71, i * 0.37) > keep) continue;
      const lx = near.x0 + (x + hash2(x, y + 3)) * px, ly = near.y0 + near.side - (y + hash2(x + 3, y)) * px, e = samplePart(near, lx, ly); if (e === null) continue;
      bases.push(lx - land.W / 2, e - land.minElev, land.H / 2 - ly); sizes.push(h);
    }
    g.setAttribute('aBase', new T.InstancedBufferAttribute(new Float32Array(bases), 3)); g.setAttribute('aSize', new T.InstancedBufferAttribute(new Float32Array(sizes), 1));
    g.instanceCount = sizes.length;
    const material = new T.ShaderMaterial({uniforms: land.uniforms,
      vertexShader: `attribute vec3 aBase;attribute float aSize;varying vec3 vN;varying vec3 vW;varying vec2 vP;varying float vBurn;varying float vUp;
        uniform sampler2D uField;uniform vec2 uGrid;uniform float uScaleY,uStyled,uBurn;
        void main(){vec2 p=vec2(aBase.x+uGrid.x*.5,uGrid.y*.5-aBase.z);vP=p;vec2 g=p/uGrid;
          float inGrid=step(0.,g.x)*step(0.,g.y)*step(g.x,1.)*step(g.y,1.);vBurn=inGrid*uBurn*(1.0-uStyled)*smoothstep(.47,.56,texture2D(uField,g).r);
          vec3 base=vec3(aBase.x,aBase.y*uScaleY,aBase.z);float d=distance(base,cameraPosition);
          float s=(1.7+2.2*aSize)*(1.0-smoothstep(2600.0,3600.0,d))*(1.0-inGrid*uStyled);
          vec3 q=position*vec3(1.,1.35,1.)*(1.0+.22*sin(position.x*5.+aSize*40.)*cos(position.z*6.+aSize*17.));q*=mix(vec3(1.),vec3(.35,.95,.35),vBurn);
          vUp=position.y*.5+.5;vN=normal;vec3 w=base+(q+vec3(0.,.8,0.))*s;vW=w;gl_Position=projectionMatrix*viewMatrix*vec4(w,1.);if(s<.05)gl_Position=vec4(2.,2.,2.,1.);}`,
      fragmentShader: `varying vec3 vN;varying vec3 vW;varying vec2 vP;varying float vBurn;varying float vUp;uniform sampler2D uNear;uniform vec3 uNearBox;${COMMON}${HAZE}
        void main(){vec3 c=pow(texture2D(uNear,(vP-uNearBox.xy)/uNearBox.z).rgb,vec3(2.2));float g=dot(c,vec3(.3,.59,.11));
          c=pow(max(mix(vec3(g),c,1.3),0.0)*1.7,vec3(1.12))*vec3(1.05,1.0,.80);c=mix(c,vec3(.016,.014,.013),vBurn*.95);
          float l=max(dot(normalize(vN),uSun),0.0)*1.9+.50*vUp+.28;c*=l;c=pow(c/(1.0+c*.35),vec3(1.0/2.2));gl_FragColor=vec4(haze(c,vW),1.0);}`});
    const mesh = new T.Mesh(g, material); mesh.frustumCulled = false; crown.dispose();
    return mesh;
  }
  function makeSky(uniforms) {
    const mesh = new T.Mesh(new T.SphereGeometry(1, 48, 32), new T.ShaderMaterial({uniforms, side: T.BackSide, depthWrite: false, depthTest: false,
      vertexShader: 'varying vec3 vDir;void main(){vDir=position;gl_Position=projectionMatrix*vec4(mat3(viewMatrix)*position*100.0,1.0);}',
      fragmentShader: `varying vec3 vDir;uniform sampler2D uNoise;${COMMON}
        void main(){vec3 d=normalize(vDir);vec3 c=skyAt(d);
          if(d.y>0.0){vec2 q=d.xz/(d.y+.22);float n=texture2D(uNoise,q*vec2(.055,.13)+.2).r*.7+texture2D(uNoise,q*vec2(.17,.34)).g*.3;
            c=mix(c,vec3(.93,.89,.84),smoothstep(.50,.80,n)*.5*smoothstep(.04,.22,d.y));}
          gl_FragColor=vec4(c,1.0);}`}));
    mesh.frustumCulled = false; mesh.renderOrder = -10; return mesh;
  }

  // ---- assembled landscape -------------------------------------------------------------
  class Landscape {
    constructor(r, info, renderer) {
      const {rows, cols, cell_size_m: size} = r.grid, data = this.data = landscapeData(info.id, info), {near, far} = data;
      const W = cols * size, H = rows * size;
      let minElev = Infinity, maxElev = -Infinity;
      for (const h of near.heights) { if (h < minElev) minElev = h; if (h > maxElev) maxElev = h; }
      const raw = Math.max(1, (maxElev - minElev) / 14), power = 10 ** Math.floor(Math.log10(raw));
      Object.assign(this, {isLandscape: true, info, W, H, size, rows, cols, extent: Math.max(W, H), minElev, maxElev, exaggeration: 1, field: null, fields: new WeakMap(),
        contourStep: (raw / power >= 5 ? 5 : raw / power >= 2 ? 2 : 1) * power, contours: {visible: false}});
      const u = (value) => ({value});
      const nearTexture = photoTexture(near, renderer), farTexture = photoTexture(far, renderer), noise = noiseTexture();
      this.textures = [nearTexture, farTexture, noise];
      this.uniforms = {uSun: u(SUN), uHaze: u(3.6e-5), uEdge: u(new T.Vector2(9800, 11900)), uTime: u(0), uNoise: u(noise), uNear: u(nearTexture), uFar: u(farTexture),
        uField: u(null), uStyleMap: u(null), uNearBox: u(new T.Vector3(near.x0, near.y0, near.side)), uFarBox: u(new T.Vector3(far.x0, far.y0, far.side)),
        uGrid: u(new T.Vector2(W, H)), uCell: u(size), uStyled: u(0), uBurn: u(1), uContours: u(0), uContourStep: u(this.contourStep), uMinimum: u(minElev), uCells: u(0), uLimit: u(1),
        uObserved: u(0), uHistorical: u(0), uScaleY: u(1), uFlame: u(34), uLean: u(new T.Vector2()), uFlat: u(0), uWind: u(new T.Vector2(0.5, 0.5)), uRise: u(900), uSunView: u(new T.Vector3())};
      this.group = new T.Group(); this.ground = new T.Group(); this.group.add(this.ground);
      const hole = {x0: near.x0, y0: near.y0, side: near.side};
      this.mesh = new T.Mesh(gridGeometry(near, W, H, minElev), terrainMaterial(this.uniforms, true));
      const surroundings = new T.Mesh(gridGeometry(far, W, H, minElev, hole), terrainMaterial(this.uniforms, false));
      surroundings.material.polygonOffset = true; surroundings.material.polygonOffsetFactor = 2; surroundings.material.polygonOffsetUnits = 8;
      this.mesh.castShadow = this.mesh.receiveShadow = true;
      this.ground.add(this.mesh, surroundings);
      this.sky = makeSky(this.uniforms); this.flames = makeFlames(this.uniforms); this.smoke = makeSmoke(this.uniforms);
      this.group.add(this.sky, this.smoke, this.flames);
      this.setExaggeration(1);
      this.trees = null;
      const plant = () => { if (!this.disposed) { this.trees = plantTrees(this); this.group.add(this.trees); } };
      if (near.ready) plant(); else near.image.addEventListener('load', plant, {once: true});
    }
    setExaggeration(value) {
      this.exaggeration = value; this.ground.scale.y = value; this.uniforms.uScaleY.value = value;
      this.relief = (this.maxElev - this.minElev) * value; this.baseY = 0;
    }
    /** Real terrain height above the lowest point, in and around the simulated area; null beyond the data. */
    heightAt(x, y) {
      const h = samplePart(this.data.near, x, y) ?? samplePart(this.data.far, x, y);
      return h === null ? null : (h - this.minElev) * this.exaggeration;
    }
    world(x, y) { return new T.Vector3(x - this.W / 2, this.heightAt(x, y) ?? 0, this.H / 2 - y); }
    /** First ground point along a ray; marching the height field avoids testing a million triangles per pointer move. */
    pick(ray, reach) {
      const p = new T.Vector3(), over = (t) => { ray.at(t, p); const h = this.heightAt(p.x + this.W / 2, this.H / 2 - p.z); return h === null ? null : p.y - h; };
      let last = 0;
      for (let t = 0; t < reach;) {
        const gap = over(t);
        if (gap !== null && gap <= 0) {
          let lo = last, hi = t;
          for (let i = 0; i < 24; i++) { const m = (lo + hi) / 2, g = over(m); if (g !== null && g <= 0) hi = m; else lo = m; }
          return ray.at(hi, new T.Vector3());
        }
        last = t; t += gap === null ? 100 : Math.max(6, gap * 0.4);
      }
      return null;
    }
    setState(r, state, fire, styleTexture) {
      const u = this.uniforms, styled = state.style !== 'imagery', L = state.layers, exact = !!L.grid;
      let entry = this.fields.get(r);
      if (!entry) {
        const field = new FireField(r), texture = new T.DataTexture(field.data, field.W, field.H, T.RGBAFormat);
        texture.magFilter = texture.minFilter = T.LinearFilter; entry = {field, texture}; this.fields.set(r, entry);
      }
      if (this.entry && this.entry !== entry) { this.entry.texture.dispose(); entry.field.key = ''; }
      const changed = entry.field.update(state, fire, exact);
      if (changed || this.entry !== entry) { entry.texture.needsUpdate = true; this.placeFire(entry.field, state, styled); }
      this.entry = entry;
      u.uField.value = entry.texture; u.uStyleMap.value = styleTexture; u.uStyled.value = styled ? 1 : 0;
      u.uContours.value = L.contours ? 1 : 0; u.uCells.value = exact ? 1 : 0; u.uLimit.value = L.limit === false ? 0 : 1;
      u.uBurn.value = L.burn ? 1 : 0;
      u.uObserved.value = state.mode === 'observation' ? 1 : 0; u.uHistorical.value = state.mode === 'historical' ? 1 : 0;
      const w = state.wind, speed = w ? Math.hypot(w.east, w.north) : 0;
      if (speed > 0) { const k = clamp(speed / 5, 0.3, 1.2) / speed; u.uWind.value.set(w.east * k, w.north * k); } else u.uWind.value.set(0, 0);
      u.uLean.value.copy(u.uWind.value).multiplyScalar(0.7);
      const shown = L.front && !styled && state.mode !== 'observation' && state.mode !== 'historical';
      this.flames.visible = shown; this.smoke.visible = shown && L.smoke;
    }
    placeFire(field) {
      const list = field.flames, base = this.flames.geometry.attributes.aBase, seed = this.flames.geometry.attributes.aSeed;
      list.forEach(([x, y, heat, h], i) => { const p = this.world(x, y); base.setXYZ(i, p.x, p.y, p.z); seed.setXY(i, heat, h); });
      this.flames.geometry.instanceCount = list.length; base.needsUpdate = seed.needsUpdate = true;
      // Smoke rises from an even sample of the burning edge; a longer edge feeds more of it.
      const sBase = this.smoke.geometry.attributes.aBase, sSeed = this.smoke.geometry.attributes.aSeed;
      const hot = list.filter((f) => f[2] > 0.3), n = hot.length ? Math.round(clamp(hot.length * 4, 160, PUFFS)) : 0;
      for (let i = 0; i < n; i++) {
        const [x, y, heat] = hot[Math.floor(hash2(i, 5.5) * hot.length)], p = this.world(x, y);
        sBase.setXYZ(i, p.x, p.y, p.z); sSeed.setXYZW(i, hash2(i, 1.1), hash2(i, 2.2), hash2(i, 3.3), heat * (0.4 + 0.6 * hash2(i, 4.4)));
      }
      this.uniforms.uRise.value = clamp(380 + Math.sqrt(hot.length) * 30, 380, 1500);
      this.smoke.geometry.instanceCount = n; sBase.needsUpdate = sSeed.needsUpdate = true;
    }
    frame(wall, camera, top) {
      const u = this.uniforms;
      u.uTime.value = (wall / 1000) % 3600; u.uHaze.value = top ? 0 : 3.6e-5; u.uFlat.value = top ? 1 : 0;
      u.uSunView.value.copy(SUN).transformDirection(camera.matrixWorldInverse);
      this.sky.visible = !top; if (this.trees) this.trees.visible = !top;
    }
    dispose() {
      this.disposed = true;
      this.group.traverse((o) => { o.geometry?.dispose(); o.material?.dispose?.(); });
      for (const t of this.textures) t.dispose();
      this.entry?.texture.dispose();
    }
  }

  window.PandionLandscape = {info: landscapeInfo, prepare, Landscape, FireField, SUN,
    HORIZON: new T.Color(0.70, 0.725, 0.735)};
})();
