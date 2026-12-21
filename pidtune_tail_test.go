package controlsys

import (
	"errors"
	"math"
	"slices"
	"testing"
)

// C2CTYX: the stable PI loops cross again at 8.32e14 and 1.64e15 rad/s.
// The first needs the asymptote bound, the second the Markov bound.
// Recover the transfer polynomials in exact rationals before sweeping them.
func TestPidtuneDistantCrossovers(t *testing.T) {
	for _, tc := range []struct {
		exactMarginCase
		old    PID
		lastPM float64
	}{
		{
			name: "nse-rot/1540 grad",
			a: []float64{
				0x1.8a14c028b9fe3p+47, 0x1.204f54fd7b103p-413, -0x1.0f9086233c14ap+111,
				0x1.204f54fd7b115p+509, 0x1.a5daf58414c0dp+48, -0x1.8d5a7f5824b2bp+572,
				-0x1.0f9086233c14ep-15, -0x1.8d5a7f5824b25p-476, 0x1.764658d7eb194p+48,
			},
			b:      []float64{-0x1.ae6d4581dc21fp-372, -0x1.3ae6862136dc4p+90, 0x1.289c58d584ac2p-434},
			c:      []float64{0x1.25300978de9ddp+555, 0x1.b655dc175fdfap+101, -0x1.4d7a49945d6d8p+624},
			d:      -0x1.a47ab893f67a7p+143,
			old:    PID{Kp: 0x1.a112843697dd7p-144, Ki: 0x1.4a5399afeb4fp-146},
			lastPM: -16.878315,
		},
		{
			name: "nse-rot/1258 gradR",
			a: []float64{
				0x1.86046a1f63dd2p+49, -0x1.23d2ea184eff4p-532, 0x1.0e2d4a68df1ap+301,
				-0x1.23d2ea184f00bp+628, 0x1.b4b4667527c84p+46, -0x1.944f8ba55afd9p+879,
				0x1.0e2d4a68df1aap-209, -0x1.944f8ba55b148p-791, 0x1.7651d6f7f91f4p+42,
			},
			b:      []float64{-0x1.7dd6d7b5888e1p-204, 0x1.1db46f29a794p+375, -0x1.088302561ce35p-462},
			c:      []float64{0x1.620a61217a3fdp+253, -0x1.064414d23c0c5p-328, -0x1.f4ec192ce01eep+507},
			d:      0x1.44def683df306p+00,
			old:    PID{Kp: -0x1.2d07b6af4a356p-01, Ki: -0x1.dc500bd10f48cp-07},
			lastPM: 19.25566,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			plant := fzMgNewLoop(len(tc.b), tc.a, tc.b, tc.c, tc.d, 0, 0, 0)
			num, den := fzRatFloats(plant.num), fzRatFloats(plant.den)
			slices.Reverse(num)
			slices.Reverse(den)
			margins := func(pid *PID) ([]float64, float64) {
				return pidtuneSignedMargins(pidtuneOracleLoop(pid, num, den, 0, 0), 1e-10, 1e19)
			}
			pms, ms := margins(&tc.old)
			if len(pms) < 2 || !(math.Abs(pms[len(pms)-1]-tc.lastPM) < 1e-5) || !(ms <= 4) {
				t.Fatalf("old PI margins %v, |S| %g, want final margin %g and |S| ≤ 4", pms, ms, tc.lastPM)
			}
			pid, err := Pidtune(tc.system(t), PidtunePI, 0, nil)
			if err != nil {
				if pid != nil || !errors.Is(err, ErrPIDTuningTargetUnattainable) && !errors.Is(err, ErrAccuracyUnverified) {
					t.Fatalf("Pidtune returned %+v, %v", pid, err)
				}
				return
			}
			pms, ms = margins(pid)
			if len(pms) == 0 || !(ms <= 4.01) {
				t.Fatalf("%+v: margins %v, |S| %g", pid, pms, ms)
			}
			for _, pm := range pms {
				if !(math.Abs(pm) >= 58.5-1e-6) {
					t.Errorf("%+v: margins %v, want |PM| ≥ 58.5° at every crossover", pid, pms)
					break
				}
			}
		})
	}
}

// For L(s) = −0.7/(1 + 0.2s/a + (s/a)²), |S| exceeds 6 at √0.3·a,
// beyond 4096 logarithmic samples from the top of the band.
func TestPidtuneDistantSensitivityPeak(t *testing.T) {
	const a = 0x1p80
	p := exactMarginCase{a: []float64{0, a, -a, -.2 * a}, b: []float64{0, a}, c: []float64{1, 0}}.system(t)
	eval, err := newSISOEval(p)
	if err != nil {
		t.Fatal(err)
	}
	gate := newPidtuneGate(p, p, eval, 1, 1)
	if err := gate.sensitive(&PID{Kp: -.7}, PidtuneP, 1); !errors.Is(err, ErrPIDTuningTargetUnattainable) {
		t.Fatalf("distant sensitivity peak: %v", err)
	}
}

func TestPidtuneTailRatioOverflow(t *testing.T) {
	p := exactMarginCase{a: []float64{-1}, b: []float64{0}, c: []float64{0}, d: 1}.system(t)
	gate := pidtuneGate{plant: p, p: pidTuningPlant{high: 1e-200, maxSensitivity: 4}}
	grid, _ := gate.beyond(&PID2{Ki: 1e120})
	if len(grid) < 2 || grid[0] != gate.p.high || !slices.IsSorted(grid) {
		t.Fatalf("invalid grid of length %d", len(grid))
	}
	if top := grid[len(grid)-1]; !finitePID(top) || !(1e120/top <= .75) {
		t.Fatalf("tail reaches %g, want finite endpoint with |L| ≤ 3/4", top)
	}
}
