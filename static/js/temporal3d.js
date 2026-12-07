import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export class TemporalKnowledgeGraph3D {
  constructor(container, onHover) {
    this.container = container;
    this.onHover = onHover;
    this.pickables = [];
    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();

    try {
      this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch (e) {
      container.innerHTML = '<div style="display:grid;place-items:center;height:100%;color:var(--text-muted)">WebGL unavailable.</div>';
      return;
    }

    const w = container.clientWidth || 600;
    const h = container.clientHeight || 520;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(45, w / h, 0.1, 200);
    this.camera.position.set(4.8, 3.6, 5.4);
    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.prepend(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.85));

    const grid = new THREE.GridHelper(6.5, 14, 0x334155, 0x1e293b);
    grid.position.y = -2.3;
    this.scene.add(grid);

    this.bgGroup = new THREE.Group();
    this.evGroup = new THREE.Group();
    this.scene.add(this.bgGroup, this.evGroup);

    window.addEventListener('resize', () => {
      const nw = this.container.clientWidth || 600;
      const nh = this.container.clientHeight || 520;
      this.camera.aspect = nw / nh;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(nw, nh);
    });

    this.renderer.domElement.addEventListener('pointermove', (e) => {
      const rect = this.renderer.domElement.getBoundingClientRect();
      this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      this.raycaster.setFromCamera(this.pointer, this.camera);
      const hits = this.raycaster.intersectObjects(this.pickables, false);
      if (hits.length > 0) this.onHover(hits[0].object.userData.label);
    });

    this.animate();
  }

  setBackground(sample) {
    if (!this.renderer) return;
    const pos = [];
    const col = [];
    const c = new THREE.Color();
    (sample || []).forEach((p) => {
      pos.push(p.xyz[0], p.xyz[1], p.xyz[2]);
      const t = (p.year - 1987) / 30;
      c.setHSL(0.55 - t * 0.42, 0.75, 0.55);
      col.push(c.r, c.g, c.b);
    });
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    this.bgGroup.add(new THREE.Points(geo, new THREE.PointsMaterial({ size: 0.055, vertexColors: true, transparent: true, opacity: 0.45 })));
  }

  highlightEvidence(evidence) {
    if (!this.renderer) return;
    while (this.evGroup.children.length > 0) {
      const o = this.evGroup.children.pop();
      o.geometry?.dispose();
      o.material?.dispose();
    }
    this.pickables = [];

    const sorted = [...(evidence || [])].sort((a, b) => a.year - b.year);
    const pts = [];
    sorted.forEach((p) => {
      const v = new THREE.Vector3(p.xyz[0], p.xyz[1], p.xyz[2]);
      pts.push(v);
      const mesh = new THREE.Mesh(
        new THREE.SphereGeometry(0.12, 16, 16),
        new THREE.MeshStandardMaterial({ color: 0xf59e0b, emissive: 0xf59e0b, emissiveIntensity: 0.55 })
      );
      mesh.position.copy(v);
      mesh.userData = { label: `(${p.year}) ${p.title} · score ${p.score}` };
      this.evGroup.add(mesh);
      this.pickables.push(mesh);
    });

    if (pts.length > 1) {
      const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
      this.evGroup.add(new THREE.Line(lineGeo, new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.8 })));
    }
  }

  animate() {
    if (!this.renderer) return;
    requestAnimationFrame(() => this.animate());
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
