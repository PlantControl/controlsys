package controlsys

import (
	"errors"
	"math"
	"testing"
)

func TestPIDCrossingFrequencyRange(t *testing.T) {
	for _, w := range []float64{2e155, 2e-165, 2e-159, 2} {
		grid := []float64{.75 * w, 1.25 * w}
		target := .5 * w
		p := pidTuningPlant{at: func(x float64) complex128 { return complex(0, -w/x) }}
		for _, g := range []struct {
			name string
			f    func(pidTuningPlant, PID2, []float64, float64) ([]float64, []float64)
		}{{"coarse", pidTuningCoarseCrossings}, {"refined", pidTuningCrossings}} {
			crossings, margins := g.f(p, PID2{Kp: 1}, grid, target)
			if len(crossings) != 2 || len(margins) != 2 || !(math.Abs(crossings[1]/w-1) < 2e-8) || margins[1] != 90 {
				t.Errorf("%s at %g: crossings %v and margins %v, want second crossing at %g with margin 90", g.name, w, crossings, margins, w)
			}
		}
		at := func(x float64) complex128 { return 1 / complex(1, x/w) }
		got, _, ok := pidTuningPhaseWalk(at, 1, -45, grid[0], grid[1], 0, true)
		if !ok || !(math.Abs(got/w-1) < 1e-13) {
			t.Errorf("phase walk found %g (%t), want %g", got, ok, w)
		}
		got, ok = pidTuningNearestPhase(at, 1, -45, .87*w, grid[0], grid[1], 0)
		if !ok || !(math.Abs(got/w-1) < 1e-13) {
			t.Errorf("nearest phase found %g (%t), want %g", got, ok, w)
		}
	}
}
func TestPIDMarkovTailExtreme(t *testing.T) {
	p := exactMarginCase{a: []float64{-1e170}, b: []float64{1e170}, c: []float64{1}}.system(t)
	g := pidtuneGate{plant: p, p: pidTuningPlant{high: 1, maxSensitivity: 4}}
	grid, _ := g.beyond(&PID2{Kp: 3})
	if len(grid) < 2 {
		t.Fatal("no tail grid for first-order loop")
	} else if w := grid[len(grid)-1]; !finitePID(w) || !(3/math.Hypot(1, w/1e170) <= .75) {
		t.Errorf("bound stopped at %g, want |L| <= 3/4", w)
	}
	q := exactMarginCase{a: []float64{0, 1, 0, 0}, b: []float64{0, 1e200}, c: []float64{1, 0}}.system(t)
	tail := newPIDMarkovTail(q)
	if v := tail.at(1e170, 0); !finitePID(v) || !(v >= .999999999e-140) {
		t.Errorf("bound %g for |1e200/s²|=1e-140", v)
	}
	g.tail = func(_ *PID2, w float64) float64 {
		if w == 2 {
			return math.NaN()
		}
		return 3 / w
	}
	grid, _ = g.beyond(&PID2{Kp: 3})
	if len(grid) < 2 || grid[len(grid)-1] < 4 {
		t.Errorf("unresolved endpoint accepted: %v", grid)
	}
}

func TestPIDGridCrossings(t *testing.T) {
	for _, scan := range []struct {
		name string
		f    func(pidTuningPlant, PID2, []float64, float64) ([]float64, []float64)
	}{{"coarse", pidTuningCoarseCrossings}, {"refined", pidTuningCrossings}} {
		for _, w := range []float64{2, 2e155, 2e-165} {
			grid := []float64{.75 * w, w, 1.25 * w}
			p := pidTuningPlant{at: func(x float64) complex128 { return complex(0, -w/x) }}
			c := PID2{Kp: 1}
			got, pm := scan.f(p, c, grid, .5*w)
			if len(got) != 2 || got[1] != w || len(pm) != 2 || pm[1] != 90 {
				t.Errorf("%s %g: crossings %v, margins %v", scan.name, w, got, pm)
			}
			got, _ = scan.f(p, c, grid, w)
			if len(got) != 1 || got[0] != w {
				t.Errorf("%s target %g duplicated: %v", scan.name, w, got)
			}
			p.at = func(x float64) complex128 { return complex(1+(x/w-1)*(x/w-1), 0) }
			got, _ = scan.f(p, c, grid, .5*w)
			if len(got) != 1 {
				t.Errorf("%s tangency at %g counted: %v", scan.name, w, got)
			}
		}
	}
}

func TestPIDGridExtent(t *testing.T) {
	check := func(grid []float64, lo, hi float64) {
		t.Helper()
		if len(grid) < 2 {
			t.Fatalf("short grid: %v", grid)
		}
		if len(grid) > 2*pidExtensionLimit+2 || !(grid[0] > 0 && grid[0] <= lo*(1+1e-10)) || !(grid[len(grid)-1] >= hi*(1-1e-10)) || !finitePID(grid[len(grid)-1]) {
			t.Fatalf("bad extent [%g,%g] with %d points, want [%g,%g]", grid[0], grid[len(grid)-1], len(grid), lo, hi)
		}
		for i := 1; i < len(grid); i++ {
			if !(grid[i] > grid[i-1]) {
				t.Fatalf("points %d and %d: %g %g", i-1, i, grid[i-1], grid[i])
			}
		}
	}
	p := pidTuningPlant{hasCrossFloor: true, crossLow: 1e-165, crossHigh: 2e155}
	for _, w := range [][]float64{{1e155, 2e155}, {1e-165, 2e-165}, {1, math.Nextafter(1, 2)}} {
		check(pidTuningCrossGrid(p, w), p.crossLow, p.crossHigh)
	}
	p = pidTuningPlant{at: func(float64) complex128 { return 2 }}
	for _, tc := range []struct{ dt, hi float64 }{{0, 1e305}, {1e-310, 1e100}, {1e-310, 1e-100}} {
		p.dt = tc.dt
		w := []float64{tc.hi / 2, tc.hi}
		out := pidTuningZeroGrid(p, PID2{Kp: 1}, w, math.Ln2, make(map[float64]complex128))
		check(out, w[0], math.MaxFloat64)
	}
}

func TestPIDExtremeTailProducts(t *testing.T) {
	for _, a := range []float64{0x1p-600, 1e5} {
		p := exactMarginCase{a: []float64{-a, a, 0, -a}, b: []float64{0, a}, c: []float64{1, 0}}.system(t)
		tail := pidTuningLoopTail(p)
		if got := tail(&PID2{Kp: 4}, a); !(got >= 2) {
			t.Errorf("a=%g bound %g, want at least 2", a, got)
		}
		if a == 1e5 {
			top := pidTuningZeroGridTop(pidTuningPlant{loopTail: tail}, PID2{Kd: 3e-5}, 1, math.Ln2, nil)
			if !(top >= (3+math.Sqrt(5))*a/2) || !finitePID(top) {
				t.Fatalf("upper crossover at 261803, scan stopped at %g", top)
			}
		}
	}
}

func TestPIDConsecutiveUnity(t *testing.T) {
	grid := []float64{1, 2, math.Nextafter(2, 3), 3}
	p := pidTuningPlant{at: func(w float64) complex128 { return complex(1-(w-2)/8, 0) }}
	for _, f := range []func(pidTuningPlant, PID2, []float64, float64) ([]float64, []float64){pidTuningCoarseCrossings, pidTuningCrossings} {
		for _, wc := range []float64{.5, 2, grid[2]} {
			got, _ := f(p, PID2{Kp: 1}, grid, wc)
			if wc == .5 && (len(got) != 2 || got[1] < 2 || got[1] > grid[2]) || wc != .5 && len(got) != 1 {
				t.Errorf("grid crossing at 2 with target %g: %v", wc, got)
			}
		}
	}
}

func TestPIDSensitivityGridProgress(t *testing.T) {
	for _, p := range []pidTuningPlant{{low: 1, high: 2, tau: 1e18}, {low: 1e-322, high: 1e-320}, {low: 1, high: 2, tau: 1e8}} {
		p.at = func(float64) complex128 { return 1 }
		if peak := pidTuningSensitivityPeak(p, PID2{Kp: 1}); !math.IsInf(peak, 1) {
			t.Errorf("sensitivity from incomplete grid %g", peak)
		}
	}
	tiny := math.SmallestNonzeroFloat64
	unresolved := func(float64) (complex128, bool) { return 0, false }
	for _, lo := range []float64{0, tiny} {
		if w := pidTuningResolvedFloor(unresolved, lo, 100*tiny); w != lo {
			t.Errorf("floor %g, want %g", w, lo)
		}
	}
	p := exactMarginCase{a: []float64{-1}, b: []float64{1}, c: []float64{1}}.system(t)
	e, err := newSISOEval(p)
	if err != nil {
		t.Fatal(err)
	}
	g := newPidtuneGate(p, p, e, 1, 1e-319)
	if err := g.sensitive(&PID{Kp: 1}, PidtuneP, 1); !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("sensitivity: got %v, want unresolved grid", err)
	}
	if g.winds(PID2{Kp: 1}) {
		t.Error("counted a winding on an incomplete grid")
	}
}

func TestPIDCrossingRightOfTarget(t *testing.T) {
	for _, s := range []float64{1, 1e155, 1e-165} {
		p := pidTuningPlant{at: func(w float64) complex128 {
			x := w / s
			return complex(0, -(1 + (x-1)*(1.5-x)))
		}}
		ws, ms := pidTuningCrossings(p, PID2{Kp: 1}, []float64{s, 2 * s}, s)
		if len(ws) != 2 || len(ms) != 2 || !(math.Abs(ws[1]/s-1.5) < 1e-7) || ms[1] != 90 {
			t.Errorf("scale %g: crossings %v, margins %v, want second crossing at %g with margin 90", s, ws, ms, 1.5*s)
		}
	}
}

func TestPIDFRDCrossingRange(t *testing.T) {
	c := PID2{Kp: 1}
	for _, s := range []float64{1, 1e155, 1e-165} {
		check := func(label string, w, pm, want, margin float64) {
			t.Helper()
			if !(math.Abs(w/s-want) < 2e-11 && math.Abs(pm-margin) < 1e-8) {
				t.Errorf("%s scale %g: crossing %g, margin %g, want %g, %g", label, s, w, pm, want*s, margin)
			}
		}

		p := pidTuningPlant{lowAnchored: true, dcGain: .5, low: 2 * s, at: func(float64) complex128 { return 1.5 }}
		ws, ms := pidTuningFRDLowCrossings(p, c)
		if len(ws) != 1 || len(ms) != 1 {
			t.Fatalf("low scale %g: %v %v", s, ws, ms)
		}
		check("low", ws[0], ms[0], 1, 180)

		p = pidTuningPlant{
			samples: []float64{s / 2, s, 2 * s, 4 * s},
			at: func(w float64) complex128 {
				x := w / s
				if x > 1 && x < 2 {
					return complex(0, .625*x-1.875)
				}
				return complex(0, -1.25/x)
			},
		}
		w, pm, smooth, _, _ := pidTuningFRDStepReading(p, c, 1.4*s)
		if !smooth {
			t.Errorf("step scale %g not resolved", s)
		}
		check("step", w, pm, 1.25, 90)

		m := pidTuningFRDMode{pole: complex(2*s, .3*s), r: complex(.5*s, 0)}
		p = pidTuningPlant{samples: []float64{s, 3 * s}, at: m.at, crossArcs: [][]pidTuningFRDMode{{m, m}}}
		checkPair := func(label string, ws, ms []float64) {
			t.Helper()
			if len(ws) != 4 || len(ms) != 4 {
				t.Fatalf("%s scale %g: %v %v", label, s, ws, ms)
			}
			theta := math.Atan(.75) * 180 / math.Pi
			for i := 0; i < 4; i += 2 {
				check(label, ws[i], ms[i], 1.6, -theta)
				check(label, ws[i+1], ms[i+1], 2.4, theta-180)
			}
		}
		ws, ms = pidTuningFRDFitCrossings(p, c)
		checkPair("fit", ws, ms)
		ws, ms = pidTuningFRDArcCrossings(p.crossArcs, p.samples, p.at, c)
		checkPair("arc", ws, ms)

		p = pidTuningPlant{
			samples: []float64{s, 3 * s}, low: s, high: 3 * s, dcGain: -.5, highGain: -.5 + .75i,
			at: func(w float64) complex128 { return complex(-.5, .75*(w/s-2)) },
		}
		if stable, known, _ := pidTuningFRDNyquistVerdict(c, p); !stable || !known {
			t.Errorf("Nyquist scale %g: stable %v, known %v", s, stable, known)
		}
	}
}
