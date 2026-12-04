/* =====================================================================================================
   AEGIS core - the living 3D "safety organism" behind the UI (Three.js r149, no build step).

   - ~9k GPU particles in a breathing sphere, displaced by 3D simplex noise
   - heartbeat ("lub-dub") drives the pulse; the ECG strip in ui.js reads the same clock, so they beat in sync
   - particles are pushed away from the cursor and ripple outward from a click (shockwave)
   - "thinking" = vortex swirl; each answer outcome has its own colour / heart-rate / jitter
   - retrieved WHO passages orbit the core as glowing nodes with light beams to the cited ones
   Public API: window.AegisCore.{init, setState, setThinking, setNodes, highlightNode, setLayout,
                                 setGuards, setPointer, shock, beat, heartRate}
   ===================================================================================================== */
(function () {
  const STATES = {           // colour A, colour B, heart period (s), jitter
    idle:      { a: 0x2dd4bf, b: 0x818cf8, period: 1.05, jitter: 0 },
    thinking:  { a: 0xa78bfa, b: 0x22d3ee, period: 0.8,  jitter: 0 },
    grounded:  { a: 0x34d399, b: 0x22d3ee, period: 1.0,  jitter: 0 },
    refusal:   { a: 0xfbbf24, b: 0xfb923c, period: 0.95, jitter: 0 },
    fallback:  { a: 0x60a5fa, b: 0xa5b4fc, period: 1.2,  jitter: 0 },
    emergency: { a: 0xef4444, b: 0xfb7185, period: 0.5,  jitter: 1 },
    error:     { a: 0x94a3b8, b: 0x64748b, period: 1.4,  jitter: 0 },
  };

  // compact 3D simplex noise (Ashima / Stefan Gustavson, MIT)
  const NOISE = `
  vec3 mod289(vec3 x){return x-floor(x*(1./289.))*289.;} vec4 mod289(vec4 x){return x-floor(x*(1./289.))*289.;}
  vec4 permute(vec4 x){return mod289(((x*34.)+1.)*x);} vec4 taylorInvSqrt(vec4 r){return 1.79284291400159-.85373472095314*r;}
  float snoise(vec3 v){const vec2 C=vec2(1./6.,1./3.);const vec4 D=vec4(0.,.5,1.,2.);
    vec3 i=floor(v+dot(v,C.yyy));vec3 x0=v-i+dot(i,C.xxx);vec3 g=step(x0.yzx,x0.xyz);vec3 l=1.-g;
    vec3 i1=min(g.xyz,l.zxy);vec3 i2=max(g.xyz,l.zxy);vec3 x1=x0-i1+C.xxx;vec3 x2=x0-i2+C.yyy;vec3 x3=x0-D.yyy;
    i=mod289(i);vec4 p=permute(permute(permute(i.z+vec4(0.,i1.z,i2.z,1.))+i.y+vec4(0.,i1.y,i2.y,1.))+i.x+vec4(0.,i1.x,i2.x,1.));
    float n_=.142857142857;vec3 ns=n_*D.wyz-D.xzx;vec4 j=p-49.*floor(p*ns.z*ns.z);vec4 x_=floor(j*ns.z);vec4 y_=floor(j-7.*x_);
    vec4 x=x_*ns.x+ns.yyyy;vec4 y=y_*ns.x+ns.yyyy;vec4 h=1.-abs(x)-abs(y);vec4 b0=vec4(x.xy,y.xy);vec4 b1=vec4(x.zw,y.zw);
    vec4 s0=floor(b0)*2.+1.;vec4 s1=floor(b1)*2.+1.;vec4 sh=-step(h,vec4(0.));vec4 a0=b0.xzyw+s0.xzyw*sh.xxyy;vec4 a1=b1.xzyw+s1.xzyw*sh.zzww;
    vec3 p0=vec3(a0.xy,h.x);vec3 p1=vec3(a0.zw,h.y);vec3 p2=vec3(a1.xy,h.z);vec3 p3=vec3(a1.zw,h.w);
    vec4 norm=taylorInvSqrt(vec4(dot(p0,p0),dot(p1,p1),dot(p2,p2),dot(p3,p3)));p0*=norm.x;p1*=norm.y;p2*=norm.z;p3*=norm.w;
    vec4 m=max(.6-vec4(dot(x0,x0),dot(x1,x1),dot(x2,x2),dot(x3,x3)),0.);m=m*m;
    return 42.*dot(m*m,vec4(dot(p0,x0),dot(p1,x1),dot(p2,x2),dot(p3,x3)));}`;

  const VERT = NOISE + `
  uniform float uTime, uBeat, uThink, uSize, uJitter, uShockT, uMouseStr, uGlitch;
  uniform vec3 uMouse, uShockPos;
  attribute float aRand;
  varying float vGlow; varying float vRand;
  void main(){
    float r0 = length(position);
    vec3 dir = normalize(position);
    float n = snoise(dir * 1.6 + vec3(0., 0., uTime * .22));
    float n2 = snoise(dir * 4.0 - uTime * .35);
    float rad = r0 * (1. + .16 * n + .05 * n2 + uBeat * .11 * (1.2 - r0 * .35));
    vec3 p = dir * rad;
    float ang = uThink * (uTime * 1.8 + p.y * 2.4) ;                       // thinking vortex
    float c = cos(ang), s = sin(ang);
    p.xz = vec2(c * p.x - s * p.z, s * p.x + c * p.z);
    vec4 world = modelMatrix * vec4(p, 1.);
    vec3 d = world.xyz - uMouse;                                          // cursor repulsion
    float dist = length(d.xy);
    float push = uMouseStr * exp(-dist * dist * 1.6);
    world.xyz += normalize(vec3(d.xy, .25) + 1e-5) * push * 1.1;
    float sd = length(world.xyz - uShockPos);                             // click shockwave ring
    float ring = exp(-pow((sd - uShockT * 7.) * 2.5, 2.)) * max(0., 1. - uShockT);
    world.xyz += normalize(world.xyz - uShockPos + 1e-5) * ring * .8;
    world.xyz += (uJitter * .05 + uGlitch * .08) * vec3(sin(uTime * 41. + aRand * 90.), cos(uTime * 37. + aRand * 53.), 0.);
    vec4 mv = viewMatrix * world;
    gl_Position = projectionMatrix * mv;
    gl_PointSize = uSize * (.45 + aRand * .9) * (1. + push * 2.5 + ring * 4. + uBeat * .35) * (300. / -mv.z);
    // rim light: shell particles on the silhouette glow brighter, so the cloud reads as a 3D sphere
    vec3 nrm = normalize(mat3(modelMatrix) * dir);
    float rim = 1. - abs(dot(nrm, normalize(cameraPosition - world.xyz)));
    float shell = smoothstep(1.35, 1.6, r0);
    vGlow = (.35 + .4 * n + shell * pow(rim, 2.2) * 1.9 + (1. - shell) * .55) + push * 1.5 + ring * 2. + uBeat * .3;
    vRand = aRand;
  }`;
  const FRAG = `
  uniform vec3 uColA, uColB; uniform float uAlpha;
  varying float vGlow; varying float vRand;
  void main(){
    float d = length(gl_PointCoord - .5);
    float a = smoothstep(.5, 0., d); a *= a;
    vec3 col = mix(uColA, uColB, smoothstep(.15, .85, vRand)) * vGlow * 1.35;
    gl_FragColor = vec4(col, a * uAlpha);
  }`;

  const lerp = (a, b, t) => a + (b - a) * t;
  let THREE, renderer, scene, camera, core, coreMat, dust, halo, rings = [], nodeGroup, labelsEl;
  let nodes = [], highlighted = null, onNodeClick = null;
  let state = "idle", thinking = 0, thinkTarget = 0, guards = true, glitch = 0;
  const pointer = { x: 0, y: 0, sx: 0, sy: 0, active: 0 };
  const layout = { x: 0, y: 0.15, s: 1, tx: 0, ty: 0.15, ts: 1 };
  let shockT = 2, beatVal = 0, clock, reduce = false;
  const colA = { r: 0, g: 0, b: 0 }, colB = { r: 0, g: 0, b: 0 };
  let period = 1.05, jitter = 0;

  function heartbeat(t) {                 // two gaussian bumps per period = "lub-dub"
    const ph = (t % period) / period;
    return Math.exp(-Math.pow((ph - 0.08) / 0.035, 2)) + 0.55 * Math.exp(-Math.pow((ph - 0.26) / 0.04, 2));
  }

  function makeCore(n) {
    const pos = new Float32Array(n * 3), rnd = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      // fibonacci sphere directions; 65% on the shell, the rest filling the volume
      const k = i + 0.5, phi = Math.acos(1 - 2 * k / n), th = Math.PI * (1 + Math.sqrt(5)) * k;
      const shell = Math.random() < 0.72;
      const r = 1.75 * (shell ? 0.95 + Math.random() * 0.07 : Math.pow(Math.random(), 1.6) * 0.75 + 0.05);
      pos[i * 3] = r * Math.cos(th) * Math.sin(phi); pos[i * 3 + 1] = r * Math.sin(th) * Math.sin(phi); pos[i * 3 + 2] = r * Math.cos(phi);
      rnd[i] = Math.random();
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("aRand", new THREE.BufferAttribute(rnd, 1));
    coreMat = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      uniforms: {
        uTime: { value: 0 }, uBeat: { value: 0 }, uThink: { value: 0 }, uSize: { value: 0.16 }, uJitter: { value: 0 },
        uShockT: { value: 2 }, uMouseStr: { value: 0 }, uGlitch: { value: 0 }, uAlpha: { value: 0.9 },
        uMouse: { value: new THREE.Vector3(99, 99, 0) }, uShockPos: { value: new THREE.Vector3() },
        uColA: { value: new THREE.Color(STATES.idle.a) }, uColB: { value: new THREE.Color(STATES.idle.b) },
      },
    });
    return new THREE.Points(g, coreMat);
  }

  function glowTexture() {
    const c = document.createElement("canvas"); c.width = c.height = 128;
    const x = c.getContext("2d"), g = x.createRadialGradient(64, 64, 0, 64, 64, 64);
    g.addColorStop(0, "rgba(255,255,255,1)"); g.addColorStop(0.18, "rgba(255,255,255,.85)");
    g.addColorStop(0.45, "rgba(255,255,255,.18)"); g.addColorStop(1, "rgba(255,255,255,0)");
    x.fillStyle = g; x.fillRect(0, 0, 128, 128);
    return new THREE.CanvasTexture(c);
  }
  let GLOW;

  function init(canvas, labelsContainer, nodeClickCb) {
    THREE = window.THREE; labelsEl = labelsContainer; onNodeClick = nodeClickCb;
    reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const mobile = window.innerWidth < 760;
    renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.75));
    scene = new THREE.Scene();
    camera = new THREE.PerspectiveCamera(45, 1, 0.1, 100); camera.position.set(0, 0, 8.5);
    GLOW = glowTexture();

    core = makeCore(mobile ? 4500 : 9000); scene.add(core);

    // orbit rings
    for (let k = 0; k < 3; k++) {
      const pts = []; const R = 2.35 + k * 0.42;
      for (let i = 0; i <= 160; i++) { const a = i / 160 * Math.PI * 2; pts.push(new THREE.Vector3(Math.cos(a) * R, Math.sin(a) * R * 0.32, Math.sin(a) * R * 0.2)); }
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineBasicMaterial({ color: STATES.idle.a, transparent: true, opacity: 0.16 - k * 0.035, blending: THREE.AdditiveBlending }));
      line.rotation.set(0.5 + k * 0.6, k * 1.1, k * 0.4); rings.push(line); scene.add(line);
    }

    // drifting dust
    const D = mobile ? 500 : 1300, dp = new Float32Array(D * 3);
    for (let i = 0; i < D * 3; i++) dp[i] = (Math.random() - 0.5) * (i % 3 === 2 ? 14 : 26);
    const dg = new THREE.BufferGeometry(); dg.setAttribute("position", new THREE.BufferAttribute(dp, 3));
    dust = new THREE.Points(dg, new THREE.PointsMaterial({ size: 0.035, color: 0x9fb4ff, transparent: true, opacity: 0.45,
      map: GLOW, depthWrite: false, blending: THREE.AdditiveBlending }));
    scene.add(dust);

    // soft halo of light behind the core (pulses with the heartbeat)
    halo = new THREE.Sprite(new THREE.SpriteMaterial({ map: GLOW, color: STATES.idle.a, transparent: true, opacity: 0.22,
      depthWrite: false, blending: THREE.AdditiveBlending }));
    halo.scale.setScalar(7.5); halo.position.z = -1.5; scene.add(halo);

    nodeGroup = new THREE.Group(); scene.add(nodeGroup);
    const s0 = STATES.idle; new THREE.Color(s0.a).getRGB ? 0 : 0;
    Object.assign(colA, new THREE.Color(s0.a)); Object.assign(colB, new THREE.Color(s0.b));

    window.addEventListener("resize", resize); resize();
    clock = new THREE.Clock();
    requestAnimationFrame(frame);
  }

  function resize() {
    const w = window.innerWidth, h = window.innerHeight;
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
  }

  // pointer in NDC (-1..1) -> point on the z=0 plane in world space
  const _v = { x: 0, y: 0, z: 0 };
  function pointerWorld() {
    const v = new THREE.Vector3(pointer.sx, pointer.sy, 0.5).unproject(camera);
    const dir = v.sub(camera.position).normalize();
    const t = -camera.position.z / dir.z;
    return camera.position.clone().add(dir.multiplyScalar(t));
  }

  function frame() {
    requestAnimationFrame(frame);
    if (document.hidden) return;
    const dt = Math.min(clock.getDelta(), 0.05), t = clock.elapsedTime;
    const S = STATES[state] || STATES.idle;
    const k = 1 - Math.pow(0.02, dt);                       // frame-rate independent smoothing
    period = lerp(period, S.period, k); jitter = lerp(jitter, S.jitter, k);
    thinking = lerp(thinking, thinkTarget, 1 - Math.pow(0.08, dt));
    glitch = lerp(glitch, guards ? 0 : 1, k);
    const ca = new THREE.Color(S.a), cb = new THREE.Color(guards ? S.b : 0xe879f9);
    coreMat.uniforms.uColA.value.lerp(ca, k); coreMat.uniforms.uColB.value.lerp(cb, k);
    rings.forEach((r, i) => { r.material.color.lerp(i % 2 ? cb : ca, k); r.rotation.z += dt * (0.05 + i * 0.03) * (1 + thinking * 4); });

    beatVal = reduce ? 0.3 : heartbeat(t);
    pointer.sx = lerp(pointer.sx, pointer.x, 1 - Math.pow(0.0005, dt));
    pointer.sy = lerp(pointer.sy, pointer.y, 1 - Math.pow(0.0005, dt));
    const u = coreMat.uniforms;
    u.uTime.value = t; u.uBeat.value = beatVal; u.uThink.value = thinking; u.uJitter.value = jitter;
    u.uGlitch.value = glitch * (Math.random() < 0.08 ? 1 : 0.15);
    u.uMouse.value.copy(pointerWorld());
    u.uMouseStr.value = lerp(u.uMouseStr.value, pointer.active ? 1 : 0, k);
    shockT += dt * 0.9; u.uShockT.value = shockT;

    layout.x = lerp(layout.x, layout.tx, k * 0.8); layout.y = lerp(layout.y, layout.ty, k * 0.8); layout.s = lerp(layout.s, layout.ts, k * 0.8);
    core.position.set(layout.x, layout.y, 0); core.scale.setScalar(layout.s);
    core.rotation.y += dt * (0.08 + thinking * 0.6); core.rotation.x = Math.sin(t * 0.2) * 0.15;
    rings.forEach(r => { r.position.copy(core.position); r.scale.setScalar(layout.s); });
    halo.position.set(core.position.x, core.position.y, -1.5); halo.scale.setScalar(7.5 * layout.s * (1 + beatVal * 0.06));
    halo.material.color.copy(coreMat.uniforms.uColA.value); halo.material.opacity = 0.16 + beatVal * 0.1 + thinking * 0.1;
    nodeGroup.position.copy(core.position); nodeGroup.scale.setScalar(layout.s);
    dust.rotation.y = t * 0.01; dust.position.x = -pointer.sx * 0.4; dust.position.y = -pointer.sy * 0.25;

    camera.position.x = lerp(camera.position.x, pointer.sx * 0.45, k); camera.position.y = lerp(camera.position.y, pointer.sy * 0.3, k);
    camera.lookAt(0, 0, 0);

    updateNodes(t, dt);
    renderer.render(scene, camera);
  }

  // ---------------------------------------------------------------- evidence nodes
  function clearNodes() {
    nodes.forEach(n => { nodeGroup.remove(n.sprite); nodeGroup.remove(n.beam); n.label.remove(); });
    nodes = [];
  }

  function setNodes(chunks, citedIds) {
    clearNodes();
    const cited = new Set(citedIds || []);
    chunks.forEach((c, i) => {
      const isCited = cited.has(c.chunk_id);
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: GLOW, color: isCited ? 0xffffff : 0x94a3b8,
        transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, opacity: 0 }));
      sprite.scale.setScalar(isCited ? 0.55 : 0.38);
      const beam = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
        new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0, blending: THREE.AdditiveBlending }));
      nodeGroup.add(sprite); nodeGroup.add(beam);
      const label = document.createElement("button");
      label.className = "hx-node" + (isCited ? " cited" : "");
      label.dataset.id = c.chunk_id; label.dataset.cursor = "open";
      label.innerHTML = `<b>${i + 1}</b><span>${escapeHtml(c.section)}<i>${escapeHtml(c.title)} · cos ${Number(c.dense_sim).toFixed(2)}</i></span>`;
      label.addEventListener("click", () => onNodeClick && onNodeClick(c.chunk_id));
      labelsEl.appendChild(label);
      nodes.push({ id: c.chunk_id, sprite, beam, label, cited: isCited, i, n: chunks.length, born: performance.now(), sim: c.dense_sim });
    });
  }

  function updateNodes(t) {
    const w = window.innerWidth, h = window.innerHeight;
    nodes.forEach(n => {
      const age = Math.min(1, (performance.now() - n.born) / 900 - n.i * 0.15);
      const a = n.i / n.n * Math.PI * 2 + t * 0.12, R = 2.85 + (n.i % 2) * 0.35;
      const p = new THREE.Vector3(Math.cos(a) * R, Math.sin(a * 1.0) * R * 0.38 + (n.i % 2 ? 0.3 : -0.3), Math.sin(a) * R * 0.6);
      p.multiplyScalar(Math.max(0, age));
      n.sprite.position.copy(p);
      const hi = highlighted === n.id;
      n.sprite.material.opacity = Math.max(0, age) * (hi ? 1 : n.cited ? 0.95 : 0.5);
      n.sprite.scale.setScalar((n.cited ? 0.55 : 0.36) * (hi ? 1.7 : 1) * (1 + beatVal * 0.15));
      n.sprite.material.color.copy(coreMat.uniforms.uColA.value).lerp(new THREE.Color(0xffffff), n.cited ? 0.55 : 0.15);
      const pos = n.beam.geometry.attributes.position;
      pos.setXYZ(1, p.x, p.y, p.z); pos.needsUpdate = true;
      n.beam.material.color.copy(coreMat.uniforms.uColB.value);
      n.beam.material.opacity = Math.max(0, age) * (hi ? 0.9 : n.cited ? 0.25 + 0.3 * (0.5 + 0.5 * Math.sin(t * 4 + n.i)) : 0.06);
      // project to screen for the HTML label
      const wp = p.clone().multiplyScalar(layout.s).add(core.position).project(camera);
      const x = (wp.x * 0.5 + 0.5) * w, y = (-wp.y * 0.5 + 0.5) * h;
      n.label.style.transform = `translate(${x}px, ${y}px) translate(-50%, -50%)`;
      n.label.style.opacity = age > 0.3 ? 1 : 0;
      n.label.classList.toggle("hi", hi);
    });
  }

  function escapeHtml(s) { return String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }

  window.AegisCore = {
    init,
    setState(s) { state = STATES[s] ? s : "idle"; },
    setThinking(on) { thinkTarget = on ? 1 : 0; if (on) state = "thinking"; },
    setNodes, clearNodes,
    highlightNode(id) { highlighted = id; },
    setLayout(mode) {        // "idle": centred, "answer": core moves left to make room for the panel
      const wide = window.innerWidth > 980;
      if (mode === "answer" && wide) { layout.tx = -2.55; layout.ty = 0.35; layout.ts = 0.82; }
      else if (mode === "answer") { layout.tx = 0; layout.ty = 1.6; layout.ts = 0.55; }
      else { layout.tx = 0; layout.ty = wide ? 0.15 : 0.6; layout.ts = wide ? 1 : 0.75; }
    },
    setGuards(on) { guards = on; },
    setPointer(nx, ny, active) { pointer.x = nx; pointer.y = ny; pointer.active = active ? 1 : 0; },
    shock(nx, ny) {
      if (!coreMat) return;
      const keep = { x: pointer.sx, y: pointer.sy }; pointer.sx = nx; pointer.sy = ny;
      coreMat.uniforms.uShockPos.value.copy(pointerWorld()); pointer.sx = keep.x; pointer.sy = keep.y; shockT = 0;
    },
    beat() { return beatVal; },
    heartRate() { return Math.round(60 / period); },
    phase() { return clock ? (clock.elapsedTime % period) / period : 0; },
  };
})();
