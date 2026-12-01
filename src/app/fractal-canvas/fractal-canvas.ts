import {
  ChangeDetectionStrategy,
  Component,
  DestroyRef,
  ElementRef,
  afterNextRender,
  computed,
  inject,
  signal,
  viewChild,
} from '@angular/core';
import { FRAGMENT_SHADER, LAGOON_PALETTE, PALETTES, TEMPLE_PALETTE, VERTEX_SHADER } from './fractal-shaders';
import { KALEIDO_SHADER } from './kaleido-shader';
import { MANDELBULB_SHADER } from './mandelbulb-shader';
import { Mat3, axisAngle, identity, multiply, orthonormalize, toColumnMajor } from './mat3';

export type Mode = 'julia' | 'mandelbrot' | 'mandelbulb' | 'kaleido';
type FlatMode = Exclude<Mode, 'mandelbulb'>;

export const MODES: { id: Mode; label: string; title: string }[] = [
  { id: 'julia', label: 'Julia', title: 'Julia Set' },
  { id: 'mandelbrot', label: 'Mandelbrot', title: 'Mandelbrot Set' },
  { id: 'mandelbulb', label: 'Mandelbulb 3D', title: 'Mandelbulb' },
  { id: 'kaleido', label: 'Sacred Geometry', title: 'Sacred Geometry' },
];

interface View {
  cx: number;
  cy: number;
  scale: number;
  /** Rotation of the fractal on screen, in radians. */
  angle: number;
}

interface GlProgram {
  program: WebGLProgram;
  aPos: number;
  u: Record<string, WebGLUniformLocation | null>;
}

const DEFAULT_VIEW: Record<FlatMode, View> = {
  julia: { cx: 0, cy: 0, scale: 3.2, angle: 0 },
  mandelbrot: { cx: -0.6, cy: 0, scale: 3.0, angle: 0 },
  kaleido: { cx: 0, cy: 0, scale: 2.0, angle: 0 },
};

// Sacred-geometry kaleidoscope.
export const KALEIDO_LIMITS = {
  speed: { min: -3, max: 3, default: 1 },
  folds: { min: 3, max: 16, default: 8 },
  twist: { min: -1.5, max: 1.5, default: 0 },
};
/** Flight speed 1 = this many log-radius units per ms. */
const KALEIDO_BASE_SPEED = 0.00035;
const KALEIDO_MIN_SCALE = 0.02;
const KALEIDO_MAX_SCALE = 20;

const MIN_SCALE = 2e-5;
const MAX_SCALE = 10;
const ORBIT_RADIUS = 0.7885;
/**
 * After a right-drag, the auto-animation resumes immediately; the user's
 * manual offset from the animated value decays with this per-ms factor
 * (~1.5 s time constant) so nothing pauses or jumps.
 */
const STEER_OFFSET_DECAY_PER_MS = 0.99933;

// Mandelbrot geometry morph.
// The iteration becomes  z -> (1-t)·z^k + t·z^(k+1) + c  with degree d = k + t,
// sweeping 2 -> 5 -> 2. Blending integer powers (instead of a real exponent)
// keeps the set seam-free at every intermediate degree.
const MORPH_MIN_DEGREE = 2;
const MORPH_MAX_DEGREE = 5;
/** Absolute limits for manual control. Must not exceed the shader's power loop. */
const MANUAL_MAX_DEGREE = 6;
/** Full 2 -> 5 -> 2 sweep period. */
const MORPH_PERIOD_MS = 72000;
/** Max distance of the drifting start point z0 from the origin ("warp"). */
const WARP_MAX = 0.45;

// Spin physics (shared by 2D rotation and 3D tumbling).
/** Fraction of angular velocity kept per millisecond (viscous drag). */
const SPIN_DRAG_PER_MS = 0.9985;
/** Constant (Coulomb-style) friction, rad/ms², so the spin comes to a clean stop. */
const SPIN_FRICTION = 2e-7;
/** Cap on fling speed, rad/ms (~6 revolutions per second). */
const MAX_SPIN = 0.04;
/** Below this radius (CSS px) from the centre, dragging is damped to avoid wild spins. */
const MIN_SPIN_RADIUS = 60;

// Mandelbulb.
const BULB_DEFAULT_DIST = 4.4;
const BULB_MIN_DIST = 1.12;
const BULB_MAX_DIST = 8;
const BULB_BASE_POWER = 8;
const BULB_POWER_SWING = 2;
const BULB_MIN_POWER = 2;
const BULB_MAX_POWER = 16;

@Component({
  selector: 'app-fractal-canvas',
  templateUrl: './fractal-canvas.html',
  styleUrl: './fractal-canvas.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
  host: {
    '(window:keydown)': 'onKey($event)',
  },
})
export class FractalCanvas {
  private readonly canvasRef = viewChild.required<ElementRef<HTMLCanvasElement>>('canvas');
  private readonly destroyRef = inject(DestroyRef);

  // UI state
  protected readonly modes = MODES;
  protected readonly mode = signal<Mode>(initialMode());
  private readonly paletteByMode = signal<Record<Mode, number>>({
    julia: 0,
    mandelbrot: 0,
    mandelbulb: LAGOON_PALETTE,
    kaleido: TEMPLE_PALETTE,
  });
  protected readonly paletteIndex = computed(() => this.paletteByMode()[this.mode()]);
  protected readonly paletteName = computed(() => PALETTES[this.paletteIndex()].name);
  protected readonly showHint = signal(true);
  protected readonly dragging = signal(false);
  protected readonly webglError = signal<string | null>(null);

  // Render state (not signals: updated every frame, no change detection needed)
  private gl!: WebGLRenderingContext;
  private quad: WebGLBuffer | null = null;
  private prog2d!: GlProgram;
  private prog3d!: GlProgram;
  private progKaleido!: GlProgram;
  private rafId = 0;
  private startTime = performance.now();
  private lastFrame = performance.now();

  // Adaptive resolution for the (expensive) 3D renderer.
  private renderScale = 1;
  private perfFrames = 0;
  private perfTime = 0;

  // 2D state
  private view: View = { ...DEFAULT_VIEW[this.mode() === 'mandelbulb' ? 'julia' : (this.mode() as FlatMode)] };

  // Kaleidoscope state (signals: bound to the HUD controls)
  protected readonly kLimits = KALEIDO_LIMITS;
  protected readonly kSpeed = signal(KALEIDO_LIMITS.speed.default);
  protected readonly kFolds = signal(KALEIDO_LIMITS.folds.default);
  protected readonly kTwist = signal(KALEIDO_LIMITS.twist.default);
  protected readonly kPaused = signal(false);
  private kDepth = 0;
  private c = { x: -0.8, y: 0.156 };
  private orbitAngle = Math.atan2(0.156, -0.8);

  // Mandelbrot morph state
  private degree = MORPH_MIN_DEGREE;
  private morphPhase = 0; // drives degree
  private warpPhase = 0; // drives z0
  private warp = 0; // |z0| scale, 0..WARP_MAX
  private z0 = { x: 0, y: 0 };
  /** Keep the morphing shape framed until the user zooms/pans themselves. */
  private autoFrame = true;
  private angularVelocity = 0; // rad per ms (2D spin inertia)

  // 3D state
  private rot: Mat3 = identity(); // world-from-object; identity looks down the pole
  private bulbDist = BULB_DEFAULT_DIST;
  private power = BULB_BASE_POWER;
  private powerPhase = 0;
  private spin3d = { x: 0, y: 0 }; // angular velocity about screen X / Y axes, rad per ms

  // Pointer / gesture state
  private pointers = new Map<number, { x: number; y: number }>();
  private steering = false;
  /** Manual offsets from the auto-animated values, left over from right-dragging. */
  private steerOff = { cx: 0, cy: 0, degree: 0, warp: 0, power: 0 };
  private lastMoveTime = 0;
  private pinchStartDist = 0;
  private pinchStartScale = 1;
  private pinchStartBulbDist = BULB_DEFAULT_DIST;

  constructor() {
    afterNextRender(() => this.init());
    this.destroyRef.onDestroy(() => {
      cancelAnimationFrame(this.rafId);
      window.removeEventListener('resize', this.resize);
    });
  }

  private get is3d(): boolean {
    return this.mode() === 'mandelbulb';
  }

  // ---------------------------------------------------------------------------
  // WebGL setup
  // ---------------------------------------------------------------------------

  private init(): void {
    const canvas = this.canvasRef().nativeElement;
    const gl = canvas.getContext('webgl', { antialias: false, preserveDrawingBuffer: false });
    if (!gl) {
      this.webglError.set('WebGL is not available in this browser.');
      return;
    }
    this.gl = gl;

    try {
      this.prog2d = this.createProgram(FRAGMENT_SHADER, [
        'uRes', 'uCenter', 'uScale', 'uAngle', 'uC', 'uTime', 'uMode', 'uMaxIter', 'uDegree', 'uZ0',
        'uPalA', 'uPalB', 'uPalC', 'uPalD',
      ]);
      this.progKaleido = this.createProgram(KALEIDO_SHADER, [
        'uRes', 'uCenter', 'uScale', 'uAngle', 'uTime', 'uDepth', 'uFolds', 'uTwist',
        'uPalA', 'uPalB', 'uPalC', 'uPalD',
      ]);
      this.prog3d = this.createProgram(MANDELBULB_SHADER, [
        'uRes', 'uRot', 'uDist', 'uPower', 'uTime', 'uPalA', 'uPalB', 'uPalC', 'uPalD',
      ]);
    } catch (e) {
      this.webglError.set(String(e));
      return;
    }

    // Full-screen quad (two triangles), shared by both programs.
    this.quad = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]), gl.STATIC_DRAW);

    canvas.addEventListener('webglcontextlost', (e) => {
      e.preventDefault();
      cancelAnimationFrame(this.rafId);
    });
    canvas.addEventListener('webglcontextrestored', () => this.init());

    window.addEventListener('resize', this.resize);
    this.resize();
    this.rafId = requestAnimationFrame(this.frame);
  }

  private createProgram(fsSrc: string, uniformNames: string[]): GlProgram {
    const gl = this.gl;
    const compile = (type: number, src: string) => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
        throw new Error(gl.getShaderInfoLog(s) ?? 'Shader compile error');
      }
      return s;
    };
    const program = gl.createProgram()!;
    gl.attachShader(program, compile(gl.VERTEX_SHADER, VERTEX_SHADER));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(program) ?? 'Program link error');
    }
    const u: GlProgram['u'] = {};
    for (const name of uniformNames) u[name] = gl.getUniformLocation(program, name);
    return { program, aPos: gl.getAttribLocation(program, 'aPos'), u };
  }

  private readonly resize = (): void => {
    const canvas = this.canvasRef().nativeElement;
    const dpr = window.devicePixelRatio || 1;
    // 3D raymarching is costly: cap the pixel ratio lower and apply adaptive scaling.
    const ratio = this.is3d ? Math.min(dpr, 1.5) * this.renderScale : Math.min(dpr, 2);
    canvas.width = Math.max(1, Math.floor(canvas.clientWidth * ratio));
    canvas.height = Math.max(1, Math.floor(canvas.clientHeight * ratio));
    this.gl?.viewport(0, 0, canvas.width, canvas.height);
  };

  // ---------------------------------------------------------------------------
  // Animation loop
  // ---------------------------------------------------------------------------

  private readonly frame = (now: number): void => {
    const rawDt = now - this.lastFrame;
    const dt = Math.min(rawDt, 50);
    this.lastFrame = now;
    if (this.is3d) {
      this.adaptResolution(rawDt);
      this.step3d(now, dt);
      this.render3d(now);
    } else {
      this.step2d(now, dt);
      if (this.mode() === 'kaleido') {
        this.stepKaleido(dt);
        this.renderKaleido(now);
      } else {
        this.render2d(now);
      }
    }
    this.rafId = requestAnimationFrame(this.frame);
  };

  /** Lower/raise the 3D render resolution to hold a smooth frame rate. */
  private adaptResolution(rawDt: number): void {
    this.perfFrames++;
    this.perfTime += rawDt;
    if (this.perfFrames < 20) return;
    const avg = this.perfTime / this.perfFrames;
    this.perfFrames = 0;
    this.perfTime = 0;
    const prev = this.renderScale;
    if (avg > 24) this.renderScale = Math.max(0.35, this.renderScale * 0.85);
    else if (avg < 14 && this.renderScale < 1) this.renderScale = Math.min(1, this.renderScale * 1.1);
    if (this.renderScale !== prev) this.resize();
  }

  /** Apply viscous drag + constant friction to a speed (rad/ms). */
  private static decaySpin(speed: number, dt: number): number {
    const w = speed * Math.pow(SPIN_DRAG_PER_MS, dt);
    const f = SPIN_FRICTION * dt;
    return Math.abs(w) <= f ? 0 : w - Math.sign(w) * f;
  }

  private step2d(now: number, dt: number): void {
    // Spin inertia after the user lets go.
    if (this.pointers.size === 0 && this.angularVelocity !== 0) {
      this.view.angle += this.angularVelocity * dt;
      this.angularVelocity = FractalCanvas.decaySpin(this.angularVelocity, dt);
      // Keep the angle bounded so float precision never degrades.
      this.view.angle %= Math.PI * 2;
    }

    if (this.mode() === 'mandelbrot') this.stepMorph(dt);

    // Julia constant drifts along an orbit when the user isn't steering it.
    if (this.mode() === 'julia') {
      const o = this.steerOff;
      if (this.steering) {
        // The user drives c; remember how far it is from the orbit.
        o.cx = this.c.x - ORBIT_RADIUS * Math.cos(this.orbitAngle);
        o.cy = this.c.y - ORBIT_RADIUS * Math.sin(this.orbitAngle);
      } else {
        this.orbitAngle += dt * 0.00012;
        const k = Math.pow(STEER_OFFSET_DECAY_PER_MS, dt);
        o.cx *= k;
        o.cy *= k;
        this.c.x = ORBIT_RADIUS * Math.cos(this.orbitAngle) + o.cx;
        this.c.y = ORBIT_RADIUS * Math.sin(this.orbitAngle) + o.cy;
      }
    }
  }

  /** Auto-animate the Mandelbrot's geometry (degree + warp); right-drag offsets it. */
  private stepMorph(dt: number): void {
    this.morphPhase += (dt / MORPH_PERIOD_MS) * Math.PI * 2;
    this.warpPhase += dt * 0.00021;

    // Ping-pong 2..5 linearly, then smoothstep within each integer step so the
    // animation lingers on every pure multibrot (z^2, z^3, ...) before moving on.
    const span = MORPH_MAX_DEGREE - MORPH_MIN_DEGREE;
    const tri = 1 - Math.abs(((this.morphPhase / Math.PI) % 2) - 1); // 0..1..0
    const raw = MORPH_MIN_DEGREE + span * tri;
    const k = Math.min(Math.floor(raw), MORPH_MAX_DEGREE - 1);
    const f = raw - k;
    const target = k + f * f * (3 - 2 * f);

    // Warp breathes in and out on a separate, incommensurate rhythm.
    const warpTarget = WARP_MAX * (0.5 - 0.5 * Math.cos(this.warpPhase * 0.61));

    // While steering, the user owns degree/warp; afterwards the animation
    // carries on from there, with the manual offset fading out smoothly.
    const o = this.steerOff;
    if (this.steering) {
      o.degree = this.degree - target;
      o.warp = this.warp - warpTarget;
    } else {
      const decay = Math.pow(STEER_OFFSET_DECAY_PER_MS, dt);
      o.degree *= decay;
      o.warp *= decay;
      this.degree = clamp(target + o.degree, MORPH_MIN_DEGREE, MANUAL_MAX_DEGREE);
      this.warp = Math.max(0, warpTarget + o.warp);
    }

    // z0 traces a slow Lissajous loop; warp sets its size.
    this.z0.x = this.warp * Math.cos(this.warpPhase);
    this.z0.y = this.warp * Math.sin(this.warpPhase * 1.37);

    if (this.autoFrame) {
      // Degree 2 sits left of the origin; degree >= 3 is centred and a bit larger.
      // Blends between integer degrees bulge outward, so pull back mid-transition.
      const d = Math.min(Math.max(this.degree - 2, 0), 1);
      const bulge = Math.sin(Math.PI * (this.degree - Math.floor(this.degree)));
      const e = 1 - Math.pow(0.996, dt);
      this.view.cx += (-0.6 * (1 - d) - this.view.cx) * e;
      this.view.cy += (0 - this.view.cy) * e;
      this.view.scale += (3.0 + 0.3 * d + 0.8 * bulge + 0.6 * this.warp - this.view.scale) * e;
    }
  }

  private stepKaleido(dt: number): void {
    if (this.kPaused()) return;
    // Integrate (rather than multiply time by speed) so speed changes never jump.
    this.kDepth += this.kSpeed() * KALEIDO_BASE_SPEED * dt;
    // The pattern repeats every log-radius unit / ring density; keep depth bounded for precision.
    if (Math.abs(this.kDepth) > 1000) this.kDepth %= 1000;
  }

  private renderKaleido(now: number): void {
    const gl = this.gl;
    const { u } = this.progKaleido;
    const canvas = this.canvasRef().nativeElement;

    this.useProgram(this.progKaleido);
    gl.uniform2f(u['uRes'], canvas.width, canvas.height);
    gl.uniform2f(u['uCenter'], this.view.cx, this.view.cy);
    gl.uniform1f(u['uScale'], this.view.scale);
    gl.uniform1f(u['uAngle'], this.view.angle);
    gl.uniform1f(u['uTime'], (now - this.startTime) / 1000);
    gl.uniform1f(u['uDepth'], this.kDepth);
    gl.uniform1f(u['uFolds'], this.kFolds());
    gl.uniform1f(u['uTwist'], this.kTwist());
    this.setPalette(u);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

  }

  private step3d(now: number, dt: number): void {
    // Tumble inertia after release.
    const speed = Math.hypot(this.spin3d.x, this.spin3d.y);
    if (this.pointers.size === 0 && speed > 0) {
      this.rot = multiply(axisAngle(this.spin3d.x, this.spin3d.y, 0, speed * dt), this.rot);
      const next = FractalCanvas.decaySpin(speed, dt);
      this.spin3d.x *= next / speed;
      this.spin3d.y *= next / speed;
    }

    const idle = this.pointers.size === 0 && !this.steering;
    if (idle) {
      // Slow twirl about the bulb's own pole axis.
      this.rot = multiply(this.rot, axisAngle(0, 0, 1, dt * 0.00006));
    }

    // Power breathes slowly around 8, morphing the number of lobes.
    const o = this.steerOff;
    if (this.steering) {
      o.power = this.power - (BULB_BASE_POWER + BULB_POWER_SWING * Math.sin(this.powerPhase));
    } else {
      this.powerPhase += dt * 0.00008;
      o.power *= Math.pow(STEER_OFFSET_DECAY_PER_MS, dt);
      const target = BULB_BASE_POWER + BULB_POWER_SWING * Math.sin(this.powerPhase);
      this.power = clamp(target + o.power, BULB_MIN_POWER, BULB_MAX_POWER);
    }

    this.rot = orthonormalize(this.rot);
  }

  private setPalette(u: GlProgram['u']): void {
    const gl = this.gl;
    const pal = PALETTES[this.paletteIndex()];
    gl.uniform3fv(u['uPalA'], pal.a);
    gl.uniform3fv(u['uPalB'], pal.b);
    gl.uniform3fv(u['uPalC'], pal.c);
    gl.uniform3fv(u['uPalD'], pal.d);
  }

  private useProgram(p: GlProgram): void {
    const gl = this.gl;
    gl.useProgram(p.program);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quad);
    gl.enableVertexAttribArray(p.aPos);
    gl.vertexAttribPointer(p.aPos, 2, gl.FLOAT, false, 0, 0);
  }

  private render2d(now: number): void {
    const gl = this.gl;
    const { u } = this.prog2d;
    const canvas = this.canvasRef().nativeElement;
    const mode = this.mode() as 'julia' | 'mandelbrot';
    const zoom = DEFAULT_VIEW[mode].scale / this.view.scale;
    // More iterations as we zoom deeper.
    const maxIter = Math.min(1000, Math.floor(150 + 60 * Math.log2(Math.max(zoom, 1))));

    this.useProgram(this.prog2d);
    gl.uniform2f(u['uRes'], canvas.width, canvas.height);
    gl.uniform2f(u['uCenter'], this.view.cx, this.view.cy);
    gl.uniform1f(u['uScale'], this.view.scale);
    gl.uniform1f(u['uAngle'], this.view.angle);
    gl.uniform2f(u['uC'], this.c.x, this.c.y);
    gl.uniform1f(u['uTime'], (now - this.startTime) / 1000);
    gl.uniform1i(u['uMode'], mode === 'julia' ? 0 : 1);
    gl.uniform1i(u['uMaxIter'], maxIter);
    gl.uniform1f(u['uDegree'], mode === 'julia' ? 2 : this.degree);
    gl.uniform2f(u['uZ0'], this.z0.x, this.z0.y);
    this.setPalette(u);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

  }

  private render3d(now: number): void {
    const gl = this.gl;
    const { u } = this.prog3d;
    const canvas = this.canvasRef().nativeElement;

    this.useProgram(this.prog3d);
    gl.uniform2f(u['uRes'], canvas.width, canvas.height);
    gl.uniformMatrix3fv(u['uRot'], false, toColumnMajor(this.rot));
    gl.uniform1f(u['uDist'], this.bulbDist);
    gl.uniform1f(u['uPower'], this.power);
    gl.uniform1f(u['uTime'], (now - this.startTime) / 1000);
    this.setPalette(u);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

  }

  // ---------------------------------------------------------------------------
  // 2D coordinate helpers
  // ---------------------------------------------------------------------------

  /** World units per CSS pixel. */
  private get unitsPerPx(): number {
    return this.view.scale / this.canvasRef().nativeElement.clientHeight;
  }

  /**
   * Convert a screen-space offset (CSS px, y down) into a fractal-plane offset,
   * accounting for zoom and rotation. Mirrors the rotation in the shader.
   */
  private screenToWorldDelta(dx: number, dy: number): { x: number; y: number } {
    const k = this.unitsPerPx;
    const ox = dx * k;
    const oy = -dy * k;
    const c = Math.cos(this.view.angle);
    const s = Math.sin(this.view.angle);
    return { x: ox * c - oy * s, y: ox * s + oy * c };
  }

  /** Convert a CSS-pixel position on the canvas to fractal-plane coordinates. */
  private toWorld(px: number, py: number): { x: number; y: number } {
    const el = this.canvasRef().nativeElement;
    const d = this.screenToWorldDelta(px - el.clientWidth / 2, py - el.clientHeight / 2);
    return { x: this.view.cx + d.x, y: this.view.cy + d.y };
  }

  /** Zoom by `factor` (<1 zooms in) keeping the point under (px, py) fixed. */
  private zoomAt(px: number, py: number, factor: number): void {
    if (this.is3d) {
      this.bulbDist = clamp(1 + (this.bulbDist - 1) * factor, BULB_MIN_DIST, BULB_MAX_DIST);
      return;
    }
    if (this.mode() === 'kaleido') {
      // Zoom about the screen centre so the tunnel stays centred.
      this.view.scale = clamp(this.view.scale * factor, KALEIDO_MIN_SCALE, KALEIDO_MAX_SCALE);
      return;
    }
    this.autoFrame = false; // the user is choosing their own framing now
    const before = this.toWorld(px, py);
    this.view.scale = clamp(this.view.scale * factor, MIN_SCALE, MAX_SCALE);
    const after = this.toWorld(px, py);
    this.view.cx += before.x - after.x;
    this.view.cy += before.y - after.y;
  }

  /** Rotate the 2D view by `da` radians about the screen point (px, py). */
  private rotateAt(px: number, py: number, da: number): void {
    const before = this.toWorld(px, py);
    this.view.angle += da;
    const after = this.toWorld(px, py);
    this.view.cx += before.x - after.x;
    this.view.cy += before.y - after.y;
  }

  /**
   * Angle swept (radians, clockwise-positive in screen space) when the pointer
   * moves from `prev` to `cur` around the screen centre. Uses the tangential
   * component of the motion; near the centre the radius is clamped so tiny
   * movements can't cause huge jumps.
   */
  private sweptAngle(prev: { x: number; y: number }, cur: { x: number; y: number }): number {
    const el = this.canvasRef().nativeElement;
    const rx = prev.x - el.clientWidth / 2;
    const ry = prev.y - el.clientHeight / 2;
    const dx = cur.x - prev.x;
    const dy = cur.y - prev.y;
    const r2 = Math.max(rx * rx + ry * ry, MIN_SPIN_RADIUS * MIN_SPIN_RADIUS);
    return (rx * dy - ry * dx) / r2;
  }

  // ---------------------------------------------------------------------------
  // Pointer interaction
  // ---------------------------------------------------------------------------

  private stopSpin(): void {
    this.angularVelocity = 0;
    this.spin3d = { x: 0, y: 0 };
  }

  protected onPointerDown(e: PointerEvent): void {
    (e.target as HTMLElement).setPointerCapture(e.pointerId);
    this.pointers.set(e.pointerId, { x: e.offsetX, y: e.offsetY });
    // Grabbing the fractal stops any spin, like catching a spinning disc.
    this.stopSpin();
    this.lastMoveTime = performance.now();
    this.showHint.set(false);
    this.dragging.set(true);

    // Right button or Shift+drag steers the shape (Julia c / Mandelbrot morph / bulb power) instead of rotating.
    this.steering = this.pointers.size === 1 && (e.button === 2 || e.shiftKey);

    if (this.pointers.size === 2) {
      this.steering = false;
      const [a, b] = [...this.pointers.values()];
      this.pinchStartDist = Math.hypot(a.x - b.x, a.y - b.y);
      this.pinchStartScale = this.view.scale;
      this.pinchStartBulbDist = this.bulbDist;
    }
  }

  protected onPointerMove(e: PointerEvent): void {
    const prev = this.pointers.get(e.pointerId);
    if (!prev) return;
    const cur = { x: e.offsetX, y: e.offsetY };
    const dx = cur.x - prev.x;
    const dy = cur.y - prev.y;
    const now = performance.now();
    const elapsed = Math.max(now - this.lastMoveTime, 1);
    this.lastMoveTime = now;
    const h = this.canvasRef().nativeElement.clientHeight;

    if (this.pointers.size === 2) {
      this.onTwoFingerMove(e.pointerId, prev, cur);
    } else if (this.steering) {
      if (this.is3d) {
        // Drag up to raise the power (more lobes), down to lower it.
        this.power = clamp(this.power - (dy / h) * 6, BULB_MIN_POWER, BULB_MAX_POWER);
        this.powerPhase = Math.asin(clamp((this.power - BULB_BASE_POWER) / BULB_POWER_SWING, -1, 1));
      } else if (this.mode() === 'kaleido') {
        // Horizontal = flight speed (incl. reverse), vertical (up) = twist.
        const L = KALEIDO_LIMITS;
        this.kSpeed.set(round1(clamp(this.kSpeed() + (dx / h) * 4, L.speed.min, L.speed.max)));
        this.kTwist.set(round2(clamp(this.kTwist() - (dy / h) * 2, L.twist.min, L.twist.max)));
      } else if (this.mode() === 'mandelbrot') {
        // Horizontal scrubs the degree, vertical (up) increases the warp.
        this.degree = clamp(this.degree + (dx / h) * 3, MORPH_MIN_DEGREE, MANUAL_MAX_DEGREE);
        this.warp = clamp(this.warp - (dy / h) * 0.8, 0, WARP_MAX * 1.5);
      } else {
        // Steer c: sensitivity is independent of zoom so it always feels the same.
        this.c.x += (dx / h) * 1.2;
        this.c.y -= (dy / h) * 1.2;
        this.orbitAngle = Math.atan2(this.c.y, this.c.x);
      }
    } else if (this.is3d) {
      // Trackball: horizontal drag spins about the screen Y axis, vertical about X.
      // Dragging the full screen height turns the bulb 180°.
      const k = Math.PI / h;
      const ax = dy * k;
      const ay = dx * k;
      this.rot = multiply(axisAngle(ax, ay, 0, Math.hypot(ax, ay)), this.rot);
      const wx = this.spin3d.x * 0.5 + (ax / elapsed) * 0.5;
      const wy = this.spin3d.y * 0.5 + (ay / elapsed) * 0.5;
      const w = Math.hypot(wx, wy);
      const s = w > MAX_SPIN ? MAX_SPIN / w : 1;
      this.spin3d = { x: wx * s, y: wy * s };
    } else {
      // One pointer: rotate the fractal about the screen centre, following the cursor.
      const da = this.sweptAngle(prev, cur);
      this.view.angle += da;
      // Smoothed angular velocity, used for the fling when released.
      this.angularVelocity = clamp(this.angularVelocity * 0.5 + (da / elapsed) * 0.5, -MAX_SPIN, MAX_SPIN);
    }

    this.pointers.set(e.pointerId, cur);
  }

  /** Two fingers: pan with the midpoint (2D), pinch to zoom, twist to rotate. */
  private onTwoFingerMove(id: number, prev: { x: number; y: number }, cur: { x: number; y: number }): void {
    const other = [...this.pointers.entries()].find(([pid]) => pid !== id)![1];
    const midCur = { x: (cur.x + other.x) / 2, y: (cur.y + other.y) / 2 };
    const rawTwist =
      Math.atan2(cur.y - other.y, cur.x - other.x) - Math.atan2(prev.y - other.y, prev.x - other.x);
    const twist = Math.atan2(Math.sin(rawTwist), Math.cos(rawTwist));
    const dist = Math.hypot(cur.x - other.x, cur.y - other.y);
    const ratio = this.pinchStartDist > 0 && dist > 0 ? this.pinchStartDist / dist : 1;

    if (this.is3d) {
      // Clockwise on screen = negative rotation about the camera's +z axis.
      this.rot = multiply(axisAngle(0, 0, 1, -twist), this.rot);
      this.bulbDist = clamp(1 + (this.pinchStartBulbDist - 1) * ratio, BULB_MIN_DIST, BULB_MAX_DIST);
      return;
    }

    const midPrev = { x: (prev.x + other.x) / 2, y: (prev.y + other.y) / 2 };
    const pan = this.screenToWorldDelta(midCur.x - midPrev.x, midCur.y - midPrev.y);
    this.view.cx -= pan.x;
    this.view.cy -= pan.y;
    this.rotateAt(midCur.x, midCur.y, twist);
    this.zoomAt(midCur.x, midCur.y, (this.pinchStartScale * ratio) / this.view.scale);
  }

  protected onPointerUp(e: PointerEvent): void {
    this.pointers.delete(e.pointerId);
    // If the pointer was held still before release, don't fling.
    if (performance.now() - this.lastMoveTime > 80) this.stopSpin();
    if (this.steering) this.stopSpin();
    if (this.pointers.size === 0) {
      this.steering = false;
      this.dragging.set(false);
    } else {
      // Lifting one finger of a pinch shouldn't fling.
      this.stopSpin();
    }
  }

  protected onWheel(e: WheelEvent): void {
    e.preventDefault();
    this.showHint.set(false);
    const delta = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
    this.zoomAt(e.offsetX, e.offsetY, Math.exp(delta * 0.0015));
  }

  protected onDoubleClick(e: MouseEvent): void {
    // Zoom in at the clicked point (Shift = zoom out).
    this.zoomAt(e.offsetX, e.offsetY, e.shiftKey ? 2 : this.is3d ? 0.7 : 0.5);
  }

  protected onKey(e: KeyboardEvent): void {
    if (e.target instanceof HTMLInputElement) return; // let sliders handle their own keys
    if (this.mode() === 'kaleido' && this.onKaleidoKey(e)) {
      e.preventDefault();
      return;
    }
    switch (e.key.toLowerCase()) {
      case 'm': this.cycleMode(); break;
      case '1': this.setMode('julia'); break;
      case '2': this.setMode('mandelbrot'); break;
      case '3': this.setMode('mandelbulb'); break;
      case '4': this.setMode('kaleido'); break;
      case 'p': this.nextPalette(); break;
      case 'r': this.reset(); break;
    }
  }

  // ---------------------------------------------------------------------------
  // HUD actions
  // ---------------------------------------------------------------------------

  protected setMode(mode: Mode): void {
    if (mode === this.mode()) return;
    this.mode.set(mode);
    this.reset();
    this.perfFrames = 0;
    this.perfTime = 0;
    this.resize(); // 2D and 3D use different render resolutions
  }

  protected cycleMode(): void {
    const i = MODES.findIndex((m) => m.id === this.mode());
    this.setMode(MODES[(i + 1) % MODES.length].id);
  }

  /** Kaleidoscope-only shortcuts. Returns true if handled. */
  private onKaleidoKey(e: KeyboardEvent): boolean {
    const L = KALEIDO_LIMITS;
    switch (e.key) {
      case ' ': this.toggleKaleidoPause(); return true;
      case ']': this.setKSpeed(this.kSpeed() + 0.25); return true;
      case '[': this.setKSpeed(this.kSpeed() - 0.25); return true;
      case '=': case '+': this.setKFolds(this.kFolds() + 1); return true;
      case '-': case '_': this.setKFolds(this.kFolds() - 1); return true;
      case '.': this.kTwist.set(round2(clamp(this.kTwist() + 0.1, L.twist.min, L.twist.max))); return true;
      case ',': this.kTwist.set(round2(clamp(this.kTwist() - 0.1, L.twist.min, L.twist.max))); return true;
    }
    return false;
  }

  protected toggleKaleidoPause(): void {
    this.kPaused.update((p) => !p);
  }

  protected setKSpeed(v: number): void {
    const L = KALEIDO_LIMITS.speed;
    this.kSpeed.set(round1(clamp(v, L.min, L.max)));
  }

  protected setKFolds(v: number): void {
    const L = KALEIDO_LIMITS.folds;
    this.kFolds.set(Math.round(clamp(v, L.min, L.max)));
  }

  protected setKTwist(v: number): void {
    const L = KALEIDO_LIMITS.twist;
    this.kTwist.set(round2(clamp(v, L.min, L.max)));
  }

  /** Slider handler: reads the numeric value of an <input type="range">. */
  protected sliderValue(e: Event): number {
    return (e.target as HTMLInputElement).valueAsNumber;
  }

  protected nextPalette(): void {
    const mode = this.mode();
    this.paletteByMode.update((p) => ({ ...p, [mode]: (p[mode] + 1) % PALETTES.length }));
  }

  protected reset(): void {
    this.stopSpin();
    this.steerOff = { cx: 0, cy: 0, degree: 0, warp: 0, power: 0 };
    const mode = this.mode();
    if (mode === 'mandelbulb') {
      this.rot = identity();
      this.bulbDist = BULB_DEFAULT_DIST;
    } else {
      this.view = { ...DEFAULT_VIEW[mode] };
      this.autoFrame = true;
      if (mode === 'kaleido') {
        this.kSpeed.set(KALEIDO_LIMITS.speed.default);
        this.kFolds.set(KALEIDO_LIMITS.folds.default);
        this.kTwist.set(KALEIDO_LIMITS.twist.default);
        this.kPaused.set(false);
      }
    }
  }
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

function round1(v: number): number {
  return Math.round(v * 10) / 10;
}

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}


function initialMode(): Mode {
  const q = new URLSearchParams(globalThis.location?.search ?? '').get('mode');
  return MODES.some((m) => m.id === q) ? (q as Mode) : 'julia';
}
