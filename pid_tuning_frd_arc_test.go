package controlsys

import (
	"context"
	"math"
	"math/cmplx"
	"testing"
)

// pidFRDDenseAngles returns the gain crossings of c on num/den·e^(−sτ) over
// [lo, hi], on a 2e5-point log sweep, each one's angle from −1 either way
// round, and the least of them.
func pidFRDDenseAngles(num, den []float64, tau float64, c PID2, lo, hi float64) (ws, angles []float64, least float64) {
	L := func(w float64) complex128 {
		s := complex(0, w)
		return pidPolyAt(num, s) / pidPolyAt(den, s) * cmplx.Exp(-s*complex(tau, 0)) * pidTuningFeedback(c, w)
	}
	least = math.Inf(1)
	const n = 200000
	prev := cmplx.Abs(L(lo)) - 1
	for k := 1; k <= n; k++ {
		w := lo * math.Exp(float64(k)*math.Log(hi/lo)/n)
		v := cmplx.Abs(L(w)) - 1
		if prev*v < 0 {
			a := 180 - math.Abs(cmplx.Phase(L(w)))*180/math.Pi
			ws, angles, least = append(ws, w), append(angles, a), math.Min(least, a)
		}
		prev = v
	}
	return ws, angles, least
}

// N4MOKA regression: the resonance at 0.601 rad/s (ζ = 0.0106) on data
// 4.5% apart, behind a 0.399 s delay, is resolved: its fits agree. The
// count's fitted walk left a loop passing within ¼ of 0 unknown, which
// kept the search from ranking such loops by their |S| excess, and
// TunePIDFRD failed, where base returned a PIDF at 0.3364 rad/s; that |S|
// is now the gate's, along the same fits, and the design is back. Oracles:
// a dense Nyquist winding of the delayed exact loop (+90°, a stable one
// with the PIDF's integrator), and dense |S| and crossing sweeps.
func TestTunePIDFRDResolvedResonanceBehindDelay(t *testing.T) {
	num, den, tau := []float64{-0.13113919091951914}, []float64{1, 3.724214374357123, 0.4087683494656266, 1.3421413021487942}, 0.39917469426356833
	frd := pidFRDStrictData(t, num, den, 0, 0.004935767889998792, 183.37835802704285, 244)
	for k, w := range frd.Omega {
		frd.Response[k][0][0] *= cmplx.Exp(complex(0, -w*tau))
	}
	r, err := pidTuneFRDKept(t, context.Background(), frd, PidtunePIDF, PIDTuningOptions{PhaseMargin: 70})
	if err != nil {
		t.Fatal(err)
	}
	k := *r.Controller
	exact := func(w float64) complex128 {
		s := complex(0, w)
		return pidPolyAt(num, s) / pidPolyAt(den, s) * cmplx.Exp(-s*complex(tau, 0))
	}
	if wind := pidWindingDeg(func(w float64) complex128 { return exact(w) * pidTuningFeedback(k, w) }, 1e-7, 1e8); math.Abs(wind-90) > 1 {
		t.Errorf("%+v winding %g°, want 90°", k, wind)
	}
	if peak, at := pidDenseSensitivity(k, exact, 1e-3, 1e3); peak > 4 {
		t.Errorf("%+v dense |S| %g at %g", k, peak, at)
	}
	if _, _, least := pidFRDDenseAngles(num, den, tau, k, 1e-3, 1e3); least < 66.5 {
		t.Errorf("%+v dense margin %g", k, least)
	}
}

// 5G6YXU margins: on those plants TunePIDFRD certified designs whose
// margin it reported at 42.7° (PIDF, PM 45) and 61.0° (PID, PM 60) against
// dense crossings 27° and 16.5° from −1. With a step's crossings read
// along both fits even where they disagree on the pole by more than σ,
// light-damping sweep designs it certified at reported/dense PM
// 45.4/21.3 (PID, ζ 0.0037 pair at 4.88 rad/s), 69.4/12.5 (PID) and
// 72.5/22.6 (PDF) are searched past too. A design it returns now, as the
// need cases must, reports no margin over 2° above the dense least (a
// chord elsewhere reads 1° high), and a certified one is stable with
// dense |S| <= 4. Oracles: companion roots
// and dense |S| and crossing sweeps of the exact plant.
func TestTunePIDFRDArcMarginNotOverstated(t *testing.T) {
	for _, c := range []struct {
		name     string
		num, den []float64
		lo, hi   float64
		n        int
		family   PidtuneType
		pm       float64
		need     bool
	}{
		{"PIDF", []float64{-6.006874817954687, -9.631465973111077}, []float64{1, 0.6088284763961694, 5.978223314083145, 3.2080336945155454, 1.8717858124577227}, 1e-3, 1e3, 100, PidtunePIDF, 45, true},
		{"PID", []float64{-309.2560361793322, -9.876174638164844}, []float64{1, 0.34438666780163185, 70.49826361184176, 9.517500357530164, 216.6471488211492}, 0.011090121808060715, 508.14582362123843, 104, PidtunePID, 0, false},
		{"PID ζ 0.0037", []float64{-0.4944554133143628}, []float64{1, 5.493895541186261, 24.20621446543021, 130.05050211477177, 4.264133670222141}, 0.002062975969084916, 108.75773056507813, 87, PidtunePID, 45, true},
		{"PID PM70", []float64{-0.005034873797725784, -0.05598667953091903}, []float64{1, 2.222234948304132, 3.130121092047051, 0.8076176658434646, 0.6042408441564, 0.07143831148872529}, 0.0012313965410032392, 387.83025629669464, 94, PidtunePID, 70, true},
		{"PDF PM70", []float64{12.814587929147747}, []float64{1, 1.2010774041842307, 51.12700861229407, 58.99906242837587, 71.23608811076774, 26.913291945463417}, 0.011569937342781517, 3091.200908811155, 88, PidtunePDF, 70, true},
	} {
		frd := pidFRDStrictWithDC(t, pidFRDStrictData(t, c.num, c.den, 0, c.lo, c.hi, c.n), c.num, c.den)
		r, err := pidTuneFRDKept(t, context.Background(), frd, c.family, PIDTuningOptions{PhaseMargin: c.pm})
		if err != nil {
			if c.need {
				t.Errorf("%s: %v", c.name, err)
			}
			continue
		}
		k := *r.Controller
		if _, _, least := pidFRDDenseAngles(c.num, c.den, 0, k, c.lo, c.hi); r.Evidence.AchievedPhaseMargin > least+2 {
			t.Errorf("%s: %+v reports PM %g, dense least %g", c.name, k, r.Evidence.AchievedPhaseMargin, least)
		}
		if pidHasWarning(r, "not certified") {
			continue
		}
		if re := pidClosedLoopMaxRe(c.num, c.den, k); !(re < 0) {
			t.Errorf("%s: %+v certified with a closed-loop root at Re %g", c.name, k, re)
			continue
		}
		exact := func(w float64) complex128 {
			s := complex(0, w)
			return pidPolyAt(c.num, s) / pidPolyAt(c.den, s)
		}
		if peak, at := pidDenseSensitivity(k, exact, c.lo, c.hi); peak > 4 {
			t.Errorf("%s: %+v dense |S| %g at %g", c.name, k, peak, at)
		}
	}
}
