// 3D view. Display only: the robot and the models never see this scene, they see the Gazebo camera.
import * as THREE from "three";
import { Sky } from "./vendor/Sky.js";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { ColladaLoader } from "./vendor/ColladaLoader.js";

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const SIZE = 10, GRASS = 0, GRAVEL = 1, MULCH = 3, FRAME_MS = 1000 / 21;  // Gazebo may share this GPU: every frame drawn here slows the robot

// ---------------------------------------------------------------- helpers
function random(seed) { return () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
const hash = (i, j) => { const s = Math.sin(i * 127.1 + j * 311.7) * 43758.5453; return s - Math.floor(s); };
function noise(x, y) {
  const i = Math.floor(x), j = Math.floor(y), u = x - i, v = y - j, a = u * u * (3 - 2 * u), b = v * v * (3 - 2 * v);
  return (hash(i, j) * (1 - a) + hash(i + 1, j) * a) * (1 - b) + (hash(i, j + 1) * (1 - a) + hash(i + 1, j + 1) * a) * b;
}
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const outside = (x, y) => Math.hypot(x - clamp(x, 0, SIZE), y - clamp(y, 0, SIZE));

const OVERLAY_GLSL = `
uniform sampler2D uOverlay; uniform float uOverlayOn;
vec3 paint(vec3 c, vec2 p) {
  if (p.x < 0. || p.y < 0. || p.x > 10. || p.y > 10.) return c;
  vec4 o = texture2D(uOverlay, p / 10.);
  float l = dot(c, vec3(.3, .59, .11));
  return mix(c, o.rgb * (.35 + 1.7 * l), o.a * uOverlayOn * .62);
}`;

export class TerrainScene {
  constructor(canvas, colors) {
    this.canvas = canvas;
    this.colors = colors.map((c) => new THREE.Color(c));
    const r = this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
    r.setPixelRatio(Math.min(devicePixelRatio, 1));
    r.toneMapping = THREE.ACESFilmicToneMapping;
    r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFSoftShadowMap; r.shadowMap.autoUpdate = false;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(48, 1, 0.05, 400);
    this.controls = new OrbitControls(this.camera, canvas);
    Object.assign(this.controls, { enableDamping: true, maxPolarAngle: 1.5, minDistance: 0.6, maxDistance: 32 });

    this.overlay = new THREE.DataTexture(new Uint8Array(40 * 40 * 4), 40, 40);
    this.overlay.colorSpace = THREE.SRGBColorSpace; this.overlay.needsUpdate = true;
    this.shared = { uOverlay: { value: this.overlay }, uOverlayOn: { value: 1 }, uTime: { value: 0 } };
    const loader = new THREE.TextureLoader();
    this.textures = ["grass", "gravel", "hard_surface", "mulch"].map((n) => {
      const t = loader.load(`texture/${n}.png`);
      t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.SRGBColorSpace;
      t.anisotropy = Math.min(4, r.capabilities.getMaxAnisotropy());
      return t;
    });

    this.sky = new Sky(); this.sky.scale.setScalar(380);
    this.sky.material.uniforms.up.value.set(0, 0, 1);
    this.scene.add(this.sky);
    this.sun = new THREE.DirectionalLight(0xffffff, 3);
    this.sun.castShadow = true; this.sun.shadow.mapSize.set(1024, 1024);
    Object.assign(this.sun.shadow.camera, { left: -9, right: 9, top: 9, bottom: -9, near: 1, far: 60 });
    this.sun.shadow.bias = -0.0004; this.sun.shadow.normalBias = 0.02;
    this.hemi = new THREE.HemisphereLight(0xcfe3f2, 0x4a4a38, 0.5);
    this.scene.add(this.sun, this.sun.target, this.hemi);

    this.world = null; this.group = null;
    this.robot = this.makeRobot(); this.scene.add(this.robot);
    this.target = null; this.shown = { x: 5, y: 5, yaw: 0 };
    this.flagA = this.makeFlag(0x2c8a4b); this.flagB = this.makeFlag(0xd23c2c, true); this.scene.add(this.flagA, this.flagB);
    this.plan = this.makeRibbon(0x38b6ff, 0.95); this.track = this.makeRibbon(0xffffff, 0.8);
    this.mode = "chase"; this.last = 0; this.clock = performance.now();
    addEventListener("resize", () => this.resize()); this.resize();
    const loop = (t) => { requestAnimationFrame(loop); if (t - this.last >= FRAME_MS) { this.last = t; this.frame(t); } };
    requestAnimationFrame(loop);
  }

  resize() {
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
  }

  // -------------------------------------------------------------- terrain
  classAt(x, y) {
    let k = this.world.base;
    for (const { rect: [x0, y0, x1, y1], index } of this.world.regions) if (x >= x0 && x < x1 && y >= y0 && y < y1) k = index;
    return k;
  }

  /** Class with a ragged border, so grass grows over a road edge instead of ending in a ruler line. */
  softClassAt(x, y) {
    const wx = x + 0.13 * (noise(x * 4, y * 4) - .5) + 0.05 * (noise(x * 17, y * 17) - .5);
    const wy = y + 0.13 * (noise(x * 4 + 50, y * 4) - .5) + 0.05 * (noise(x * 17 + 50, y * 17) - .5);
    return this.classAt(clamp(wx, 0, SIZE - 1e-3), clamp(wy, 0, SIZE - 1e-3));
  }

  heightAt(x, y) {
    const H = this.world.height, n = H.length - 1, gx = clamp(x, 0, SIZE) / SIZE * n, gy = clamp(y, 0, SIZE) / SIZE * n;
    const i = Math.min(n - 1, Math.floor(gx)), j = Math.min(n - 1, Math.floor(gy)), u = gx - i, v = gy - j;
    const h = (H[j][i] * (1 - u) + H[j][i + 1] * u) * (1 - v) + (H[j + 1][i] * (1 - u) + H[j + 1][i + 1] * u) * v;
    const d = outside(x, y);
    if (!d) return h;
    const s = clamp(d / 4, 0, 1), hills = 0.4 + 0.35 * (noise(x * .25, y * .25) - .5) + clamp((d - 6) / 40, 0, 1) * 7 * noise(x * .06 + 9, y * .06);
    return h * (1 - s) + hills * s;
  }

  load(world) {
    this.world = world;
    if (this.group) { this.scene.remove(this.group); this.group.traverse((o) => { o.geometry?.dispose(); o.material?.dispose?.(); }); }
    this.group = new THREE.Group(); this.scene.add(this.group);
    this.light(world.dim);
    this.group.add(this.makeGround(), this.makeGrass());
    this.scatter(GRAVEL, 9000, new THREE.IcosahedronGeometry(1, 0), [0x8d8a86, 0x6d6a6a, 0xa8a39c, 0x55524f], (r) => { const s = .006 + .012 * r() ** 2; return [s, s * (.7 + .5 * r()), s * .7]; });
    this.scatter(MULCH, 9000, new THREE.BoxGeometry(1, 1, 1), [0x5a3b28, 0x432a1d, 0x74503a, 0x35231a], (r) => [.02 + .045 * r(), .006 + .009 * r(), .004]);
    this.makeTrees(); this.makeRocks();
    const { start, goal } = world;
    const side = start.yaw + 2.2, ax = start.x + .55 * Math.cos(side), ay = start.y + .55 * Math.sin(side);
    this.flagA.position.set(ax, ay, this.heightAt(ax, ay));
    this.setGoal(goal.x, goal.y);
    this.reset();
    Object.assign(this.shown, start); this.target = { ...start };
    this.setCamera(this.mode);
  }

  light(dim) {
    const elevation = dim ? 5 : 38, azimuth = dim ? 205 : 235;
    const dir = new THREE.Vector3().setFromSphericalCoords(1, 0, 0);
    const e = elevation * Math.PI / 180, a = azimuth * Math.PI / 180;
    dir.set(Math.cos(e) * Math.cos(a), Math.cos(e) * Math.sin(a), Math.sin(e));
    const u = this.sky.material.uniforms;
    u.sunPosition.value.copy(dir); u.turbidity.value = dim ? 7 : 3; u.rayleigh.value = dim ? 2.4 : 1.1;
    u.mieCoefficient.value = .004; u.mieDirectionalG.value = .8;
    const light = dir.clone(); if (dim) light.z = .42;  // long but usable shadows
    this.sun.position.copy(light.normalize().multiplyScalar(28)).add(new THREE.Vector3(5, 5, 0)); this.sun.target.position.set(5, 5, 0);
    this.sun.color.set(dim ? 0xffb27a : 0xfff1dc); this.sun.intensity = dim ? 1.1 : 3.1;
    this.hemi.color.set(dim ? 0x8fa3c8 : 0xcfe3f2); this.hemi.intensity = dim ? .55 : .75;
    this.renderer.toneMappingExposure = dim ? .78 : .66;
    this.scene.fog = new THREE.Fog(dim ? 0xa08f8c : 0xc3d3dc, 22, dim ? 85 : 120);
    const pmrem = new THREE.PMREMGenerator(this.renderer), env = new THREE.Scene();
    const sky = this.sky.clone(); env.add(sky);
    this.environment?.dispose();
    this.environment = pmrem.fromScene(env, 0, .1, 500).texture; pmrem.dispose();
    this.scene.environment = this.environment; this.envStrength = dim ? .22 : .28;
  }

  makeGround() {
    const coords = [];
    for (let d = 58, i = 0; i < 34; i++) { coords.push(-d); d *= .86; }
    coords.push(...Array.from({ length: 201 }, (_, i) => i * .05));
    coords.push(...coords.slice(0, 34).map((v) => SIZE - v).reverse());
    const n = coords.length, pos = new Float32Array(n * n * 3), index = [];
    coords.forEach((y, j) => coords.forEach((x, i) => pos.set([x, y, this.heightAt(x, y)], (j * n + i) * 3)));
    for (let j = 0; j < n - 1; j++) for (let i = 0; i < n - 1; i++) { const a = j * n + i; index.push(a, a + 1, a + n, a + 1, a + n + 1, a + n); }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(pos, 3)); geometry.setIndex(index); geometry.computeVertexNormals();

    const N = 512, data = new Uint8Array(N * N * 4);
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) data[(j * N + i) * 4 + this.softClassAt((i + .5) / N * SIZE, (j + .5) / N * SIZE)] = 255;
    const splat = new THREE.DataTexture(data, N, N); splat.magFilter = splat.minFilter = THREE.LinearFilter; splat.needsUpdate = true;

    const base = [0, 0, 0, 0]; base[this.world.base] = 1;
    const uniforms = { ...this.shared, uSplat: { value: splat }, uBase: { value: new THREE.Vector4(...base) }, uPeriod: { value: this.world.texture_period },
      ...Object.fromEntries(this.textures.map((t, i) => [`uT${i}`, { value: t }])) };
    const material = new THREE.MeshStandardMaterial({ roughness: .96, metalness: 0, envMapIntensity: .28 });
    material.onBeforeCompile = (s) => {
      Object.assign(s.uniforms, uniforms);
      s.vertexShader = s.vertexShader.replace("#include <common>", "#include <common>\nvarying vec2 vP;").replace("#include <begin_vertex>", "#include <begin_vertex>\nvP = position.xy;");
      s.fragmentShader = s.fragmentShader.replace("#include <common>", `#include <common>
varying vec2 vP; uniform sampler2D uSplat, uT0, uT1, uT2, uT3; uniform vec4 uBase; uniform float uPeriod;
${OVERLAY_GLSL}
float h2(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float vn(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
  return mix(mix(h2(i), h2(i + vec2(1, 0)), f.x), mix(h2(i + vec2(0, 1)), h2(i + vec2(1, 1)), f.x), f.y); }
// Two differently turned copies, mixed by noise: hides the repeat of the 4 m texture.
vec3 tile(sampler2D t, vec2 p) { vec2 q = mat2(.8, .6, -.6, .8) * p * .83 + 3.7;
  return mix(texture2D(t, p / uPeriod).rgb, texture2D(t, q / uPeriod).rgb, smoothstep(.35, .65, vn(p * .9))); }
vec4 weights(vec2 p) {
  vec4 w = texture2D(uSplat, p / 10.);
  float d = length(p - clamp(p, 0., 10.)) + .25 * (vn(p * 5.) - .5);
  w = mix(w, uBase, smoothstep(0., .12, d));
  w = mix(w, vec4(1, 0, 0, 0), smoothstep(4.5, 7.5, d + 3. * (vn(p * .5) - .5)) * (1. - uBase.w * step(d, 16.)));
  return w / max(dot(w, vec4(1)), .001); }
vec3 ground(vec2 p, vec4 w) {
  vec3 c = vec3(0);
  c += w.x * tile(uT0, p) * vec3(1.0, 1.12, .78);
  { vec3 g = tile(uT1, p); c += w.y * mix(g, vec3(dot(g, vec3(.3, .59, .11))) * vec3(1.12, 1.06, .98), .75) * 1.9; }
  c += w.z * tile(uT2, p) * .82;
  { vec3 m = tile(uT3, p); c += w.w * mix(m, vec3(dot(m, vec3(.3, .59, .11))) * vec3(1.5, 1.0, .72), .7) * 1.75; }
  return c; }`)
        .replace("#include <map_fragment>", `vec4 W = weights(vP); vec3 G = ground(vP, W);
float lum = dot(G, vec3(.3, .59, .11));
diffuseColor.rgb = paint(G * (.82 + .36 * vn(vP * .7)), vP);`)
        .replace("#include <normal_fragment_maps>", `{
  float fade = 1. - smoothstep(3., 12., length(vViewPosition));
  vec3 dpx = dFdx(-vViewPosition), dpy = dFdy(-vViewPosition), r1 = cross(dpy, normal), r2 = cross(normal, dpx);
  float det = dot(dpx, r1), k = .012 * fade * (W.z * .35 + 1. - W.z);
  vec3 grad = sign(det) * (dFdx(lum) * r1 + dFdy(lum) * r2) * k;
  normal = normalize(abs(det) * normal - grad); }`);
    };
    const mesh = new THREE.Mesh(geometry, material); mesh.receiveShadow = true;
    return mesh;
  }

  makeGrass() {
    const blades = 6, pos = [], tip = [], r = random(3);
    for (let b = 0; b < blades; b++) {
      const a = r() * 6.28, lean = .2 + .5 * r(), h = .6 + .4 * r(), w = .07, ox = (r() - .5) * .5, oy = (r() - .5) * .5, c = Math.cos(a), s = Math.sin(a);
      pos.push(ox - s * w, oy + c * w, 0, ox + s * w, oy - c * w, 0, ox + c * lean, oy + s * lean, h); tip.push(0, 0, 1);
    }
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); geometry.setAttribute("tip", new THREE.Float32BufferAttribute(tip, 1));
    const at = [], look = [], R = random(11), add = (x, y, tall) => {
      at.push(x, y, this.heightAt(x, y) - .004); look.push(R() * 6.28, tall * (.6 + .7 * noise(x * 1.7, y * 1.7)) * (.7 + .6 * R()), .6 + .4 * R() + .3 * (noise(x * .9, y * .9) - .5)); };
    for (let i = 0; i < 38000; i++) {
      const x = R() * SIZE, y = R() * SIZE; if (this.softClassAt(x, y) === GRASS) add(x, y, .042); }
    const far = this.world.base === GRASS ? 0 : this.world.base === MULCH ? 15 : 5;
    for (let i = 0; i < 26000; i++) {
      const a = R() * 6.28, d = 5 + 22 * R() ** 1.5, x = 5 + Math.cos(a) * d, y = 5 + Math.sin(a) * d, o = outside(x, y);
      if (o > .1 && o + 3 * (noise(x * .5, y * .5) - .5) > far) add(x, y, .05 + .1 * clamp(o / 8, 0, 1)); }
    geometry.setAttribute("at", new THREE.InstancedBufferAttribute(new Float32Array(at), 3));
    geometry.setAttribute("look", new THREE.InstancedBufferAttribute(new Float32Array(look), 3));
    geometry.instanceCount = at.length / 3;
    const material = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: .8, side: THREE.DoubleSide, envMapIntensity: .25 });
    material.onBeforeCompile = (s) => {
      Object.assign(s.uniforms, this.shared);
      s.vertexShader = s.vertexShader.replace("#include <common>", "#include <common>\nattribute float tip; attribute vec3 at, look; uniform float uTime; varying float vTip, vTone; varying vec2 vP;")
        .replace("#include <beginnormal_vertex>", "vec3 objectNormal = normalize(vec3(.15 * cos(look.x), .15 * sin(look.x), 1.));")
        .replace("#include <begin_vertex>", `float ca = cos(look.x), sa = sin(look.x);
vec3 transformed = vec3(mat2(ca, sa, -sa, ca) * position.xy, position.z) * vec3(look.y * .75, look.y * .75, look.y);
transformed.xy += tip * look.y * .16 * vec2(sin(uTime * 1.6 + at.x * 1.3 + at.y * .7), sin(uTime * 1.3 + at.y * 1.1));
transformed += at; vTip = tip; vTone = look.z; vP = at.xy;`);
      s.fragmentShader = s.fragmentShader.replace("#include <common>", `#include <common>\nvarying float vTip, vTone; varying vec2 vP;\n${OVERLAY_GLSL}`)
        .replace("#include <map_fragment>", "diffuseColor.rgb = paint(mix(vec3(.045, .075, .02), mix(vec3(.15, .235, .055), vec3(.27, .29, .10), clamp(vTone - .5, 0., 1.)), vTip) * (.6 + .5 * vTone), vP);")
        .replace("#include <normal_fragment_begin>", "#include <normal_fragment_begin>\nnormal = normalize(vNormal);");
    };
    const mesh = new THREE.Mesh(geometry, material); mesh.frustumCulled = false; mesh.receiveShadow = true;
    return mesh;
  }

  /** Loose stones or wood chips on one terrain class. */
  scatter(kind, count, geometry, palette, shape) {
    const r = random(40 + kind), m = new THREE.Matrix4(), q = new THREE.Quaternion(), list = [], outer = this.world.base === kind;
    for (let i = 0; i < count; i++) {
      const x = outer ? -3 + 16 * r() : SIZE * r(), y = outer ? -3 + 16 * r() : SIZE * r(), s = shape(r), yaw = r() * 6.28;
      if (outside(x, y) ? !outer : this.softClassAt(x, y) !== kind) continue;
      q.setFromEuler(new THREE.Euler((r() - .5) * .5, (r() - .5) * .5, yaw));
      list.push([m.compose(new THREE.Vector3(x, y, this.heightAt(x, y) + s[2] * .3), q, new THREE.Vector3(...s)).clone(), palette[Math.floor(r() * palette.length)]]);
    }
    if (!list.length) return;
    const mesh = new THREE.InstancedMesh(geometry, new THREE.MeshStandardMaterial({ roughness: .95, envMapIntensity: .28, flatShading: true }), list.length);
    const c = new THREE.Color(); list.forEach(([mat, col], i) => { mesh.setMatrixAt(i, mat); mesh.setColorAt(i, c.set(col)); });
    mesh.receiveShadow = true; this.group.add(mesh);
  }

  leafTexture() {
    if (this.leaf) return this.leaf;
    const c = document.createElement("canvas"); c.width = c.height = 256;
    const g = c.getContext("2d"), r = random(5);
    for (let i = 0; i < 190; i++) {
      const a = r() * 6.28, d = 108 * Math.sqrt(r()), l = 9 + 9 * r();
      g.save(); g.translate(128 + Math.cos(a) * d, 128 + Math.sin(a) * d); g.rotate(r() * 6.28);
      g.fillStyle = `hsl(${78 + 30 * r()} ${32 + 18 * r()}% ${20 + 20 * r()}%)`;
      g.beginPath(); g.ellipse(0, 0, l, l * .45, 0, 0, 7); g.fill(); g.restore();
    }
    this.leaf = new THREE.CanvasTexture(c); this.leaf.colorSpace = THREE.SRGBColorSpace;
    return this.leaf;
  }

  makeTrees() {
    const r = random(21), forest = this.world.base === MULCH, spots = [];
    for (let i = 0; i < 4000 && spots.length < (forest ? 130 : 60); i++) {
      const a = r() * 6.28, d = 8 + (forest ? 30 : 38) * r(), x = 5 + Math.cos(a) * d, y = 5 + Math.sin(a) * d, o = outside(x, y);
      if (o < (forest ? 1.6 : 5) || (x < 4 && y < 4 && o < 14) || spots.some((s) => Math.hypot(s[0] - x, s[1] - y) < 2.2)) continue;
      spots.push([x, y, .8 + .6 * r(), r() * 6.28]);
    }
    const pos = [], nor = [], uv = [], q = new THREE.Quaternion(), v = new THREE.Vector3();
    const crown = new THREE.Vector3(0, 0, 4.1);
    for (let i = 0; i < 95; i++) {  // leaf cards on an egg-shaped crown
      const a = r() * 6.28, z = 2 * r() - 1, ring = Math.sqrt(1 - z * z), k = .55 + .45 * r();
      const c = new THREE.Vector3(Math.cos(a) * ring * 1.55 * k, Math.sin(a) * ring * 1.55 * k, 4.1 + z * 1.9 * k), s = .55 + .35 * r();
      q.setFromEuler(new THREE.Euler(r() * 6.28, r() * 6.28, r() * 6.28));
      const n = c.clone().sub(crown).normalize().add(new THREE.Vector3(0, 0, .35)).normalize();
      for (const [x, y] of [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]) {
        v.set(x * s, y * s, 0).applyQuaternion(q).add(c); pos.push(v.x, v.y, v.z); nor.push(n.x, n.y, n.z); uv.push((x + 1) / 2, (y + 1) / 2); }
    }
    const leaves = new THREE.BufferGeometry();
    leaves.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); leaves.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3)); leaves.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    const trunk = new THREE.CylinderGeometry(.07, .15, 4.2, 9, 5); trunk.rotateX(Math.PI / 2); trunk.translate(0, 0, 1.95);
    const p = trunk.attributes.position;
    for (let i = 0; i < p.count; i++) { const z = p.getZ(i); p.setX(i, p.getX(i) + .07 * Math.sin(z * 1.3)); p.setY(i, p.getY(i) + .05 * Math.sin(z * 1.9 + 1)); }
    trunk.computeVertexNormals();
    const leafMat = new THREE.MeshStandardMaterial({ map: this.leafTexture(), alphaTest: .5, side: THREE.DoubleSide, roughness: .85, envMapIntensity: .3 });
    leafMat.onBeforeCompile = (s) => { s.fragmentShader = s.fragmentShader.replace("#include <normal_fragment_begin>", "#include <normal_fragment_begin>\nif (length(vViewPosition) < 4.) discard;  // never block the viewer\nnormal = normalize(vNormal);"); };
    const A = new THREE.InstancedMesh(trunk, new THREE.MeshStandardMaterial({ color: 0x5b4a3b, roughness: 1, envMapIntensity: .25 }), spots.length);
    const B = new THREE.InstancedMesh(leaves, leafMat, spots.length), m = new THREE.Matrix4(), c = new THREE.Color();
    spots.forEach(([x, y, s, yaw], i) => {
      m.compose(new THREE.Vector3(x, y, this.heightAt(x, y) - .08), q.setFromAxisAngle(new THREE.Vector3(0, 0, 1), yaw), new THREE.Vector3(s, s, s * (.85 + .4 * r())));
      A.setMatrixAt(i, m); B.setMatrixAt(i, m); B.setColorAt(i, c.setHSL(.2 + .06 * r(), .25, .62 + .3 * r()));
    });
    A.castShadow = B.castShadow = true; this.group.add(A, B);
  }

  makeRocks() {
    const geometry = new THREE.IcosahedronGeometry(1, 3), p = geometry.attributes.position, r = random(31);
    for (let i = 0; i < p.count; i++) { const x = p.getX(i), y = p.getY(i), z = p.getZ(i), k = .72 + .5 * noise(x * 1.6 + 5 + z, y * 1.6 + 5 - z) + .1 * noise(x * 6 + z * 3, y * 6); p.setXYZ(i, x * k, y * k, z * k * .65); }
    geometry.computeVertexNormals();
    const spots = [];
    while (spots.length < 34) { const x = -8 + 26 * r(), y = -8 + 26 * r(); if (outside(x, y) > .7) spots.push([x, y]); }
    const mesh = new THREE.InstancedMesh(geometry, new THREE.MeshStandardMaterial({ roughness: .95, envMapIntensity: .28 }), spots.length), m = new THREE.Matrix4(), q = new THREE.Quaternion(), c = new THREE.Color();
    spots.forEach(([x, y], i) => { const s = .1 + .33 * r() ** 2; m.compose(new THREE.Vector3(x, y, this.heightAt(x, y) + s * .1), q.setFromAxisAngle(new THREE.Vector3(0, 0, 1), r() * 6.28), new THREE.Vector3(s, s, s)); mesh.setMatrixAt(i, m); mesh.setColorAt(i, c.setHSL(.09, .06, .3 + .15 * r())); });
    mesh.castShadow = mesh.receiveShadow = true; this.group.add(mesh);
  }

  // -------------------------------------------------------------- robot and markers
  makeRobot() {
    const body = new THREE.Group(), loader = new ColladaLoader();
    const mat = (color, roughness = .55, metalness = .1) => new THREE.MeshStandardMaterial({ color, roughness, metalness, envMapIntensity: .6 });
    const dark = mat(0x24282c), grey = mat(0x53595e), light = mat(0xd9dcdd, .45), metal = mat(0xb9bec2, .35, .7), black = mat(0x0d0f11, .25);
    const part = (name, material, parent, xyz, rpy = [0, 0, 0]) => loader.load(`mesh/${name}.dae`, (dae) => {
      const holder = new THREE.Group(); dae.scene.rotation.set(0, 0, 0); holder.add(dae.scene);
      holder.position.set(...xyz); holder.rotation.set(...rpy, "ZYX");
      holder.traverse((o) => { if (o.isMesh) { o.material = material; o.castShadow = o.receiveShadow = true; } if (o.isLight) o.visible = false; });
      parent.add(holder);
    }, undefined, (e) => console.error(name, e));
    const H = Math.PI / 2, shell = new THREE.Group(); shell.position.z = .0942; body.add(shell);
    part("body_visual", light, body, [0, 0, .0392], [0, 0, H]); part("bumper_visual", grey, body, [0, 0, .0392], [0, 0, H]);
    part("shell", dark, shell, [0, 0, 0], [H, 0, H]);
    for (const [x, y] of [[.03063, .11431], [.03063, -.11431], [-.07607, .09066], [-.07607, -.09066]]) part("tower_standoff", metal, shell, [x, y, .14757], [0, H, 0]);
    part("tower_sensor_plate", dark, shell, [0, 0, .25257]);
    part("rplidar", black, shell, [-.04, 0, .098715], [0, 0, H]);
    part("camera_bracket", grey, shell, [-.118, 0, .05257]);
    const box = (w, d, h, x, y, z, material) => { const b = new THREE.Mesh(new THREE.BoxGeometry(w, d, h), material); b.position.set(x, y, z); b.castShadow = true; shell.add(b); return b; };
    box(.018, .097, .03, -.0596, 0, .14933, metal); box(.002, .09, .024, -.0498, 0, .14933, black);
    for (const y of [-.0375, 0, .0375]) { const l = new THREE.Mesh(new THREE.CylinderGeometry(.006, .006, .004, 20), mat(0x31506e, .1, .4)); l.rotation.z = H; l.position.set(-.048, y, .14933); shell.add(l); }
    this.wheels = [-.1165, .1165].map((y) => { const w = new THREE.Mesh(new THREE.CylinderGeometry(.03575, .03575, .015, 24), black); w.position.set(0, y, .03575); w.castShadow = true; body.add(w); return w; });
    const robot = new THREE.Group(); robot.add(body); return robot;
  }

  makeFlag(color, ring = false) {
    const flag = new THREE.Group();
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(.009, .009, .9, 10), new THREE.MeshStandardMaterial({ color: 0xf2f2f2, roughness: .4 })); pole.rotation.x = Math.PI / 2; pole.position.z = .45;
    const cloth = new THREE.Mesh(new THREE.PlaneGeometry(.34, .2, 14, 4), new THREE.MeshStandardMaterial({ color, side: THREE.DoubleSide, roughness: .7 })); cloth.rotation.x = Math.PI / 2; cloth.position.set(.18, 0, .79);
    pole.castShadow = cloth.castShadow = true; flag.add(pole, cloth); flag.userData.cloth = cloth;
    if (ring) { flag.userData.ring = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ color, transparent: true, opacity: .75, side: THREE.DoubleSide, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4 })); this.scene.add(flag.userData.ring); }
    return flag;
  }

  setGoal(x, y) {
    if (!this.world) return;
    const r = this.world.goal_tolerance, d = Math.atan2(y - this.world.start.y, x - this.world.start.x);
    const fx = x + r * Math.cos(d), fy = y + r * Math.sin(d);  // on the far side of the ring, clear of the robot
    this.flagB.position.set(fx, fy, this.heightAt(fx, fy)); const pts = Array.from({ length: 65 }, (_, i) => [x + r * Math.cos(i / 64 * 6.2832), y + r * Math.sin(i / 64 * 6.2832)]);
    this.ribbon(this.flagB.userData.ring, pts, .035, .03);
  }

  makeRibbon(color, opacity) {
    const mesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ color, transparent: true, opacity, side: THREE.DoubleSide, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4 }));
    mesh.frustumCulled = false; this.scene.add(mesh); return mesh;
  }

  /** Flat band draped over the ground along ``points``. */
  ribbon(mesh, points, width, lift) {
    mesh.visible = points?.length > 1;
    if (!mesh.visible) return;
    const pos = [], index = [];
    points.forEach(([x, y], i) => {
      const a = points[Math.max(0, i - 1)], b = points[Math.min(points.length - 1, i + 1)], l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
      const nx = -(b[1] - a[1]) / l * width / 2, ny = (b[0] - a[0]) / l * width / 2;
      for (const s of [1, -1]) pos.push(x + s * nx, y + s * ny, this.heightAt(x + s * nx, y + s * ny) + lift);
      if (i) index.push(2 * i - 2, 2 * i - 1, 2 * i, 2 * i - 1, 2 * i + 1, 2 * i);
    });
    mesh.geometry.dispose(); mesh.geometry = new THREE.BufferGeometry();
    mesh.geometry.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); mesh.geometry.setIndex(index);
  }

  // -------------------------------------------------------------- live updates
  reset() { this.overlay.image.data.fill(0); this.overlay.needsUpdate = true; this.plan.visible = this.track.visible = false; }
  showOverlay(on) { this.shared.uOverlayOn.value = on ? 1 : 0; }

  update(s) {
    if (!this.world) return;
    if (s.pose) this.target = { x: s.pose[0], y: s.pose[1], yaw: s.pose[2] };
    if (s.labels) {
      const d = this.overlay.image.data;
      s.labels.forEach((k, i) => { if (k < 0) d[i * 4 + 3] = 0; else { const c = this.colors[k].getHex(); d.set([c >> 16, c >> 8 & 255, c & 255, 255], i * 4); } });
      this.overlay.needsUpdate = true;
    }
    this.ribbon(this.track, s.track, .05, .022);
    this.ribbon(this.plan, s.busy ? s.plan : null, .07, .03);
  }

  setCamera(mode) {
    this.mode = mode; this.snap = true; this.controls.enabled = mode !== "chase";
    this.controls.enableRotate = mode === "free";
    if (mode === "free") { this.camera.position.set(-3.2, -4.2, 6.2); this.controls.target.set(4.8, 4.6, .2); }
    if (mode === "top") { this.camera.position.set(5, 4.99, 14.5); this.controls.target.set(5, 5, 0); }
  }

  frame(t) {
    const dt = Math.min(.1, (t - this.clock) / 1000); this.clock = t; this.shared.uTime.value = t / 1000;
    if (!this.world) return;
    const p = this.shown, g = this.target, k = 1 - Math.exp(-dt * 7);
    if (g) {
      if (Math.hypot(g.x - p.x, g.y - p.y) > 1) Object.assign(p, g), this.snap = true;
      const turn = Math.atan2(Math.sin(g.yaw - p.yaw), Math.cos(g.yaw - p.yaw)), dx = (g.x - p.x) * k, dy = (g.y - p.y) * k;
      p.x += dx; p.y += dy; p.yaw += turn * k;
      const roll = (dx * Math.cos(p.yaw) + dy * Math.sin(p.yaw)) / .03575; for (const w of this.wheels) w.rotation.y += roll;
    }
    const e = .13, c = Math.cos(p.yaw), s = Math.sin(p.yaw), h = (a, b) => this.heightAt(p.x + a * c - b * s, p.y + a * s + b * c);
    this.robot.position.set(p.x, p.y, (h(e, 0) + h(-e, 0) + h(0, e) + h(0, -e)) / 4);
    this.robot.rotation.set(Math.atan2(h(0, e) - h(0, -e), 2 * e), -Math.atan2(h(e, 0) - h(-e, 0), 2 * e), p.yaw, "ZYX");
    for (const f of [this.flagA, this.flagB]) { const a = f.userData.cloth.geometry.attributes.position; for (let i = 0; i < a.count; i++) a.setZ(i, (a.getX(i) + .17) * .16 * Math.sin(t / 260 + a.getX(i) * 16)); a.needsUpdate = true; }
    if (this.mode === "chase") {
      const want = new THREE.Vector3(p.x - 1.75 * c, p.y - 1.75 * s, 0); want.z = Math.max(this.robot.position.z, this.heightAt(want.x, want.y)) + .95;
      const look = new THREE.Vector3(p.x + .75 * c, p.y + .75 * s, this.robot.position.z + .1), f = this.snap ? 1 : 1 - Math.exp(-dt * 2.2);
      this.camera.position.lerp(want, f); this.eye = this.snap || !this.eye ? look : this.eye.lerp(look, f * 1.4 > 1 ? 1 : f * 1.4); this.camera.lookAt(this.eye); this.snap = false;
    } else this.controls.update();
    this.sky.position.copy(this.camera.position);
    if (!(this.count = (this.count + 1 || 0) % 3)) this.renderer.shadowMap.needsUpdate = true;
    this.renderer.render(this.scene, this.camera);
  }
}
