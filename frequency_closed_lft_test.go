package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"strings"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// closedOracle is the closed pencil's response h = c·P⁻¹·b + D at the
// point s for the given Δ, solved in frBigPrec bits, with the
// within-terms bar δ = u(|c||M||P_d||M||b| + |c||M||b| + |D|), u =
// termsU(n+N), the identities of the loop and of a missing E exact.
func closedOracle(sys *System, s complex128, delta []complex128) (h []complex128, bar []float64) {
	n, m, p := sys.Dims()
	L := sys.LFT
	N := len(L.Tau)
	q := n + N
	at := func(d *mat.Dense, i, j int) float64 {
		if d == nil || d.IsEmpty() {
			return 0
		}
		return d.At(i, j)
	}
	eAt := func(i, j int) float64 {
		if sys.E != nil {
			return sys.E.At(i, j)
		}
		if i == j {
			return 1
		}
		return 0
	}
	sb := frBigC(s)
	P := make([][]frBig, q)
	absPd := make([]float64, q*q)
	for i := range q {
		P[i] = make([]frBig, 2*q+m)
		for j := range 2*q + m {
			P[i][j] = frBigC(0)
		}
		P[i][q+m+i] = frBigC(1)
	}
	for i := range n {
		for j := range n {
			P[i][j] = sb.mul(frBigC(complex(eAt(i, j), 0))).sub(frBigC(complex(sys.A.At(i, j), 0)))
			absPd[i*q+j] = math.Abs(sys.A.At(i, j))
			if sys.E != nil {
				absPd[i*q+j] += cmplx.Abs(s) * math.Abs(sys.E.At(i, j))
			}
		}
		for k := range N {
			P[i][n+k] = frBigC(complex(-at(L.B2, i, k), 0) * delta[k])
			absPd[i*q+n+k] = math.Abs(at(L.B2, i, k)) * cmplx.Abs(delta[k])
		}
		for j := range m {
			P[i][q+j] = frBigC(complex(sys.B.At(i, j), 0))
		}
	}
	for k := range N {
		r := n + k
		for j := range n {
			P[r][j] = frBigC(complex(-at(L.C2, k, j), 0))
			absPd[r*q+j] = math.Abs(at(L.C2, k, j))
		}
		for l := range N {
			v := frBigC(complex(-at(L.D22, k, l), 0) * delta[l])
			if l == k {
				v = v.add(frBigC(1))
			}
			P[r][n+l] = v
			absPd[r*q+n+l] = math.Abs(at(L.D22, k, l)) * cmplx.Abs(delta[l])
		}
		for j := range m {
			P[r][q+j] = frBigC(complex(at(L.D21, k, j), 0))
		}
	}
	w := 2*q + m
	for k := range q {
		piv := k
		for i := k + 1; i < q; i++ {
			if P[i][k].abs2().Cmp(P[piv][k].abs2()) > 0 {
				piv = i
			}
		}
		P[k], P[piv] = P[piv], P[k]
		for i := range q {
			if i == k {
				continue
			}
			f := P[i][k].quo(P[k][k])
			for j := k; j < w; j++ {
				P[i][j] = P[i][j].sub(f.mul(P[k][j]))
			}
		}
	}
	X := make([][]complex128, q)
	xb := make([][]frBig, q)
	for i := range q {
		X[i] = make([]complex128, q+m)
		xb[i] = make([]frBig, q+m)
		for j := range q + m {
			xb[i][j] = P[i][q+j].quo(P[i][i])
			X[i][j] = xb[i][j].complex()
		}
	}
	absM := make([]float64, q*q)
	for i := range q {
		for j := range q {
			absM[i*q+j] = cmplx.Abs(X[i][m+j])
		}
	}
	u := termsU(q)
	h, bar = make([]complex128, p*m), make([]float64, p*m)
	for j := range m {
		absB := make([]float64, q)
		for l := range q {
			if l < n {
				absB[l] = math.Abs(sys.B.At(l, j))
			} else {
				absB[l] = math.Abs(at(L.D21, l-n, j))
			}
		}
		mv := mulAbs(absM, absB, q)
		z := mulAbs(absM, mulAbs(absPd, mv, q), q)
		for i := range p {
			acc := frBigC(complex(sys.D.At(i, j), 0))
			var cc float64
			for l := range q {
				var c complex128
				if l < n {
					c = complex(sys.C.At(i, l), 0)
				} else {
					c = complex(at(L.D12, i, l-n), 0) * delta[l-n]
				}
				acc = acc.add(frBigC(c).mul(xb[l][j]))
				cc += cmplx.Abs(c) * (z[l] + mv[l])
			}
			h[i*m+j] = acc.complex()
			bar[i*m+j] = u * (cc + math.Abs(sys.D.At(i, j)))
		}
	}
	return h, bar
}

func mulAbs(a, x []float64, q int) []float64 {
	out := make([]float64, q)
	for i := range q {
		for l := range q {
			out[i] += a[i*q+l] * x[l]
		}
	}
	return out
}

// closedTestLoop is a non-symmetric 3-state plant with two internal delays
// τ = (0.1, 0.25), a dynamic loop and a feedthrough loop D22.
func closedTestLoop(t testing.TB, descriptor bool) *System {
	t.Helper()
	A := mat.NewDense(3, 3, []float64{-1, 2, 0.5, -0.3, -0.8, 1, 0.2, -1.5, -2})
	B := mat.NewDense(3, 2, []float64{1, 0, 0.5, -1, 0, 2})
	C := mat.NewDense(2, 3, []float64{1, 0.3, 0, 0, -0.7, 1})
	D := mat.NewDense(2, 2, []float64{0.1, 0, 0, 0.2})
	var E *mat.Dense
	if descriptor {
		E = mat.NewDense(3, 3, []float64{2, 0.5, 0, 0, 1, 0, 0.25, 0, 4})
	}
	sys, err := NewDescriptor(A, B, C, D, E, 0)
	if err != nil {
		t.Fatal(err)
	}
	sys.LFT = &LFTDelay{
		Tau: []float64{0.1, 0.25},
		B2:  mat.NewDense(3, 2, []float64{0.5, 0, -1, 0.3, 0, 1}),
		C2:  mat.NewDense(2, 3, []float64{0, 1, 0.4, 0.6, 0, -0.2}),
		D12: mat.NewDense(2, 2, []float64{0.3, 0, 0, -0.5}),
		D21: mat.NewDense(2, 2, []float64{0, 0.2, 0.1, 0}),
		D22: mat.NewDense(2, 2, []float64{0.4, 0.1, 0, -0.3}),
	}
	return sys
}

// The internal delay factor at ωτ up to 1e11 is e^{−jωτ} of the stored τ
// exactly (PPXVDS): the response is within δ of the closed pencil with Δ
// exact, which the rounded product sτ misses by ε·ωτ.
func TestFreqResponseInternalDelayExactDelta(t *testing.T) {
	for _, descriptor := range []bool{false, true} {
		sys := closedTestLoop(t, descriptor)
		for _, w := range []float64{0.7, 1e4, 1e6, 1e12} {
			resp, err := sys.FreqResponse([]float64{w})
			if err != nil {
				t.Fatalf("descriptor=%v ω=%g: %v", descriptor, w, err)
			}
			delta := []complex128{delayFactor(complex(0, w), 0.1), delayFactor(complex(0, w), 0.25)}
			h, bar := closedOracle(sys, complex(0, w), delta)
			for k := range h {
				if d := cmplx.Abs(resp.Data[k] - h[k]); !(d <= bar[k]) {
					t.Errorf("descriptor=%v ω=%g entry %d: %v, want %v within %.3g: off %.3g bars", descriptor, w, k, resp.Data[k], h[k], bar[k], d/bar[k])
				}
			}
		}
	}
}

// EvalFr off the axis takes the same contract with |Δ| = e^{−Re(s)τ}, on
// either side, and EvalFr(jω) is bitwise FreqResponse at ω.
func TestEvalFrInternalDelayOffAxis(t *testing.T) {
	sys := closedTestLoop(t, false)
	for _, s := range []complex128{complex(2, 1e5), complex(-2, 1e5), complex(0.5, 3), complex(-3, 0.2)} {
		g, err := sys.EvalFr(s)
		if err != nil {
			t.Fatalf("EvalFr(%v): %v", s, err)
		}
		h, bar := closedOracle(sys, s, []complex128{delayFactor(s, 0.1), delayFactor(s, 0.25)})
		for i := range 2 {
			for j := range 2 {
				if d := cmplx.Abs(g[i][j] - h[i*2+j]); !(d <= bar[i*2+j]) {
					t.Errorf("EvalFr(%v)[%d][%d] = %v, want %v within %.3g", s, i, j, g[i][j], h[i*2+j], bar[i*2+j])
				}
			}
		}
	}
	omega := []float64{0.3, 2, 1e3, 1e8}
	resp, err := sys.FreqResponse(omega)
	if err != nil {
		t.Fatal(err)
	}
	pw, err := sys.FreqResponsePointwise(omega)
	if err != nil {
		t.Fatal(err)
	}
	for k, w := range omega {
		g, err := sys.EvalFr(complex(0, w))
		if err != nil {
			t.Fatal(err)
		}
		one, err := sys.FreqResponse([]float64{w})
		if err != nil {
			t.Fatal(err)
		}
		for i := range 2 {
			for j := range 2 {
				v := resp.At(k, i, j)
				if g[i][j] != v || pw.At(k, i, j) != v || one.At(0, i, j) != v {
					t.Errorf("ω=%g [%d][%d]: EvalFr %v, Pointwise %v, one-point %v, sweep %v", w, i, j, g[i][j], pw.At(k, i, j), one.At(0, i, j), v)
				}
			}
		}
	}
}

// Next to a pole of the delay loop, where I − D22·Δ nearly vanishes, the
// closed pencil is solved directly: the frozen K = Δ(I − D22Δ)⁻¹ route was
// off by up to 69 relative there (census strad2-lft:d22s/432).
func TestFreqResponseInternalDelayNearLoopPole(t *testing.T) {
	sys := closedTestLoop(t, false)
	sys.LFT.D22 = mat.NewDense(2, 2, []float64{1, 0, 0, 0})
	sys.LFT.C2 = mat.NewDense(2, 3, []float64{0, 1e-9, 0, 0.6, 0, -0.2})
	for _, k := range []float64{1, 10, 100} {
		w := 2 * math.Pi * k / 0.1
		resp, err := sys.FreqResponse([]float64{w})
		if err != nil {
			t.Fatalf("ω=%g: %v", w, err)
		}
		h, bar := closedOracle(sys, complex(0, w), []complex128{delayFactor(complex(0, w), 0.1), delayFactor(complex(0, w), 0.25)})
		for e := range h {
			if d := cmplx.Abs(resp.Data[e] - h[e]); !(d <= bar[e]) || cmplx.IsInf(resp.Data[e]) {
				t.Errorf("ω=%g entry %d: %v, want %v within %.3g", w, e, resp.Data[e], h[e], bar[e])
			}
		}
	}
}

// A block the delay loop does not reach with an exact pole on the axis
// (λI − A singular at s = j): FreqResponse is Inf with nil in the entries
// the pole reaches and finite in the others; one ulp off, every entry is
// finite.
func TestFreqResponseInternalDelayExactBlockPole(t *testing.T) {
	A := mat.NewDense(3, 3, []float64{0, 1, 0, -1, 0, 0, 0, 0, -2})
	B := mat.NewDense(3, 2, []float64{0, 0, 1, 0, 0, 1})
	C := mat.NewDense(2, 3, []float64{1, 0, 0, 0, 0, 1})
	sys, err := New(A, B, C, mat.NewDense(2, 2, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	sys.LFT = &LFTDelay{
		Tau: []float64{0.5},
		B2:  mat.NewDense(3, 1, []float64{0, 0, 1}),
		C2:  mat.NewDense(1, 3, []float64{0, 0, 0.5}),
		D12: mat.NewDense(2, 1, nil),
		D21: mat.NewDense(1, 2, nil),
		D22: mat.NewDense(1, 1, []float64{0.2}),
	}
	resp, err := sys.FreqResponse([]float64{1})
	if err != nil {
		t.Fatal(err)
	}
	if g := resp.At(0, 0, 0); !cmplx.IsInf(g) {
		t.Errorf("pole entry = %v, want Inf", g)
	}
	for _, e := range [][2]int{{1, 1}, {1, 0}, {0, 1}} {
		if g := resp.At(0, e[0], e[1]); cmplx.IsInf(g) || cmplx.IsNaN(g) {
			t.Errorf("entry %v = %v, want finite", e, g)
		}
	}
	resp, err = sys.FreqResponse([]float64{math.Nextafter(1, 2)})
	if err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatal(err)
	}
	for _, g := range resp.Data {
		if cmplx.IsInf(g) || cmplx.IsNaN(g) {
			t.Errorf("one ulp off the pole: %v, want finite", resp.Data)
		}
	}
}

// A point left unverified keeps its value: the sweep fills every point and
// returns ErrAccuracyUnverified naming the first such ω, here DC of a loop
// with I − D22 singular there (user decision, PPXVDS), and the certified
// points equal their one-point calls. Off DC, where η = u·ρ(|M||P_d|) > 1
// makes the bar unprovable, EvalFr keeps its value with the error too.
func TestFreqResponseInternalDelayUnverifiedSweep(t *testing.T) {
	sys := poleSys(t, 1, 1, 1, []float64{-1}, []float64{0}, []float64{0}, []float64{0}, 0)
	if err := sys.SetInternalDelay([]float64{1}, mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil),
		mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{1})); err != nil {
		t.Fatal(err)
	}
	omega := []float64{math.Pi, 0, 3, 0}
	resp, err := sys.FreqResponse(omega)
	if !errors.Is(err, ErrAccuracyUnverified) || resp == nil || !strings.Contains(err.Error(), "at ω = 0:") {
		t.Fatalf("FreqResponse = %v, %v; want values with ErrAccuracyUnverified at ω = 0", resp, err)
	}
	for k, w := range omega {
		one, oerr := sys.FreqResponse([]float64{w})
		if v := one.At(0, 0, 0); resp.At(k, 0, 0) != v && !(cmplx.IsInf(v) && cmplx.IsInf(resp.At(k, 0, 0))) {
			t.Errorf("ω=%g: sweep %v, one-point %v", w, resp.At(k, 0, 0), v)
		}
		if (oerr != nil) != (w == 0) {
			t.Errorf("ω=%g one-point error %v", w, oerr)
		}
	}
	a, b := wideSpanPair(t, 1.8, 0)
	par, err := Parallel(a, b)
	if err != nil {
		t.Fatal(err)
	}
	if g, err := par.EvalFr(complex(-0.4933, 0.9495)); !errors.Is(err, ErrAccuracyUnverified) || g == nil {
		t.Errorf("EvalFr = %v, %v; want the value with ErrAccuracyUnverified", g, err)
	}
}

// With C2 = D21 = D22 = 0 the delays do not reach the response: an
// explicit core's FreqResponse, EvalFr and Pointwise are bitwise the
// core's.
func TestFreqResponseInternalDelayWFreeCore(t *testing.T) {
	sys := closedTestLoop(t, false)
	sys.LFT.C2 = mat.NewDense(2, 3, nil)
	sys.LFT.D21 = mat.NewDense(2, 2, nil)
	sys.LFT.D22 = mat.NewDense(2, 2, nil)
	core := sys.Copy()
	core.LFT = nil
	omega := []float64{0, 0.3, 4, 1e3}
	for _, f := range []func(*System, []float64) (*FreqResponseMatrix, error){(*System).FreqResponse, (*System).FreqResponsePointwise} {
		got, err := f(sys, omega)
		if err != nil {
			t.Fatal(err)
		}
		want, err := f(core, omega)
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range want.Data {
			if got.Data[i] != v {
				t.Errorf("entry %d: %v, core %v", i, got.Data[i], v)
			}
		}
	}
	g, _ := sys.EvalFr(complex(0.2, 3))
	h, _ := core.EvalFr(complex(0.2, 3))
	for i := range g {
		for j := range g[i] {
			if g[i][j] != h[i][j] {
				t.Errorf("EvalFr[%d][%d]: %v, core %v", i, j, g[i][j], h[i][j])
			}
		}
	}
}

// I/O delays on an internal-delay model keep the exact phase at ωτ ≥ 1e6.
func TestFreqResponseInternalDelayIODelayExactPhase(t *testing.T) {
	sys := closedTestLoop(t, false)
	io := sys.Copy()
	io.InputDelay = []float64{0.125, 0.25}
	io.OutputDelay = []float64{0.5, 0}
	for _, w := range []float64{1e7, 1e11} {
		got, err := io.FreqResponse([]float64{w})
		if err != nil {
			t.Fatal(err)
		}
		bare, err := sys.FreqResponse([]float64{w})
		if err != nil {
			t.Fatal(err)
		}
		for i := range 2 {
			for j := range 2 {
				f := delayFactorSum(complex(0, w), ioDelaySum(io, i, j))
				entryErrWithin(t, "I/O delayed", got.At(0, i, j), bare.At(0, i, j)*f, 8*termsEps)
			}
		}
	}
}

// The data bar gives the identities no room: a model without E has no
// |λ| on the state diagonal, and the loop rows no 1.
func TestClosedLFTIdentityNoRoom(t *testing.T) {
	sys := closedTestLoop(t, false)
	cl := newClosedLFT(sys)
	if !cl.setPoint(pointAt(complex(0, 1e3))) {
		t.Fatal("setPoint failed")
	}
	q := cl.q
	for i := range cl.n {
		if want := math.Abs(cl.a[i*cl.n+i]); cl.absPd[i*q+i] != want {
			t.Errorf("state diagonal %d: %g, want |a_ii| = %g", i, cl.absPd[i*q+i], want)
		}
	}
	for k := range cl.N {
		r := cl.n + k
		if want := math.Abs(cl.d22[k*cl.N+k]) * cl.dUp[k]; cl.absPd[r*q+r] != want {
			t.Errorf("loop diagonal %d: %g, want |D22_kk||Δ_k| = %g", k, cl.absPd[r*q+r], want)
		}
	}
}

func BenchmarkBodeInternalDelay(b *testing.B) {
	sys := closedTestLoop(b, false)
	for b.Loop() {
		if _, err := sys.Bode(nil, 0); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkEvalFrInternalDelay(b *testing.B) {
	sys := closedTestLoop(b, false)
	for b.Loop() {
		if _, err := sys.EvalFr(complex(0.1, 3)); err != nil {
			b.Fatal(err)
		}
	}
}

// FR(0) of an internal-delay model is DCGain's value bitwise, a sweep
// containing ω = 0 included.
func TestFreqResponseInternalDelayDCIsDCGain(t *testing.T) {
	for _, descriptor := range []bool{false, true} {
		sys := closedTestLoop(t, descriptor)
		g, err := sys.DCGain()
		if err != nil {
			t.Fatal(err)
		}
		for _, omega := range [][]float64{{0}, {1, 0, 2}} {
			resp, err := sys.FreqResponse(omega)
			if err != nil {
				t.Fatal(err)
			}
			k := 0
			if len(omega) > 1 {
				k = 1
			}
			for i := range 2 {
				for j := range 2 {
					if v := resp.At(k, i, j); v != complex(g.At(i, j), 0) {
						t.Errorf("descriptor=%v FR(0)[%d][%d] = %v, DCGain %v", descriptor, i, j, v, g.At(i, j))
					}
				}
			}
		}
		ev, err := sys.EvalFr(0)
		if err != nil || ev[0][0] != complex(g.At(0, 0), 0) {
			t.Errorf("descriptor=%v EvalFr(0) = %v, %v; DCGain %v", descriptor, ev, err, g.At(0, 0))
		}
	}
}

// The sweep's ErrAccuracyUnverified names its first unverified ω.
func TestFreqResponseInternalDelayFirstUnverifiedOmega(t *testing.T) {
	a, b := wideSpanPair(t, 1.8, 0)
	par, err := Parallel(a, b)
	if err != nil {
		t.Fatal(err)
	}
	_, err = par.FreqResponse([]float64{0.01, 0.02})
	if !errors.Is(err, ErrAccuracyUnverified) || !strings.Contains(err.Error(), "at ω = 0.01:") {
		t.Errorf("err = %v, want ErrAccuracyUnverified at ω = 0.01", err)
	}
}

// The comparison bound fails its q check where the closed pencil's terms
// have η > 1 (no |M| bound from the factors), and the row test charges the
// computed Δ̂: θ' is at least the charge's share of each row.
func TestClosedLFTCertificateBounds(t *testing.T) {
	a, b := wideSpanPair(t, 1.8, 0)
	par, err := Parallel(a, b)
	if err != nil {
		t.Fatal(err)
	}
	cl := newClosedLFT(par)
	if !cl.setPoint(pointAt(complex(-0.4933, 0.9495))) {
		t.Fatal("setPoint failed")
	}
	cl.solveInto(true)
	cl.certify()
	y := append([]float64(nil), cl.sAll...)
	if cl.upper(y) {
		t.Error("comparison bound passed its q check at η > 1")
	}
	cl = newClosedLFT(closedTestLoop(t, false))
	if !cl.setPoint(pointAt(complex(0, 1e3))) {
		t.Fatal("setPoint failed")
	}
	cl.solveInto(true)
	for j := range cl.m {
		ok, th := cl.rows(j)
		if !ok {
			t.Fatalf("column %d rows fail", j)
		}
		for i := range cl.q {
			c := cl.deltaCharge(i, j)
			if i < cl.n {
				c /= termsAbs(cl.kappa)
			}
			if s := cl.s[j*cl.q+i]; c > 0 && !(th >= c/s) {
				t.Errorf("column %d row %d: θ' %g below the Δ̂ charge's share %g", j, i, th, c/s)
			}
		}
	}
}

// Census cells (PPXVDS) where the old route returned nil far over the bar:
// the exact Δ at ε·ωτ ≥ 1 (mimo/212, d22n/356) and the closed pencil next
// to a delay-loop pole (d22s/432, ωτ = 10π, D22 = 1). Each is now nil,
// finite and within δ of the closed pencil with Δ exact.
func TestFreqResponseInternalDelayCensusRows(t *testing.T) {
	for _, c := range []struct {
		key string
		w   float64
	}{
		{"strad1m-lft:mimo/212", 976344322922331.25},
		{"strad1m-lft:d22n/356", 2.7695895739173386e+18},
		{"strad2-lft:d22s/432", 628.31853071795854},
	} {
		sys := censusLFTRows[c.key]()
		resp, err := sys.FreqResponse([]float64{c.w})
		if err != nil {
			t.Fatalf("%s ω=%g: %v", c.key, c.w, err)
		}
		s := complex(0, c.w)
		delta := make([]complex128, len(sys.LFT.Tau))
		for k, tau := range sys.LFT.Tau {
			delta[k] = delayFactor(s, tau)
		}
		h, bar := closedOracle(sys, s, delta)
		for k := range h {
			if d := cmplx.Abs(resp.Data[k] - h[k]); !(d <= bar[k]) || cmplx.IsInf(resp.Data[k]) {
				t.Errorf("%s ω=%g entry %d: %v, want %v within %.3g", c.key, c.w, k, resp.Data[k], h[k], bar[k])
			}
		}
	}
}

// FR(0) on census rows is DCGain's: the task's repro d22n/392 finite with
// nil, singnz/8 −Inf with nil, and on the ZOH of singnz/140 DCGain's value
// and class (unverified at +Inf on arm64; the ZOH data differs by an ulp on
// amd64, where DCGain certifies it).
func TestFreqResponseInternalDelayCensusDC(t *testing.T) {
	for _, c := range []struct {
		key        string
		discrete   bool
		unverified bool
	}{
		{"strad1m-lft:d22n/392", false, false},
		{"strad1h-lft:singnz/8", false, false},
		{"strad1h-lft:singnz/140", true, true},
	} {
		sys := censusLFTRows[c.key]()
		if c.discrete {
			d, err := sys.C2D(0.05, C2DOptions{Method: C2DMethodZOH})
			if d == nil {
				t.Fatalf("%s C2D: %v", c.key, err)
			}
			sys = d
		}
		g, gerr := sys.DCGain()
		resp, err := sys.FreqResponse([]float64{0})
		if g == nil || resp == nil {
			t.Fatalf("%s: DCGain %v, FR %v", c.key, gerr, err)
		}
		if (gerr != nil) != (err != nil) || (err != nil && !errors.Is(err, ErrAccuracyUnverified)) || (!c.discrete && (gerr != nil) != c.unverified) {
			t.Errorf("%s: DCGain err %v, FR err %v", c.key, gerr, err)
		}
		if v := resp.At(0, 0, 0); v != complex(g.At(0, 0), 0) {
			t.Errorf("%s: FR(0) %v, DCGain %v", c.key, v, g.At(0, 0))
		}
	}
	if g, _ := censusLFTRows["strad1h-lft:singnz/8"]().DCGain(); !math.IsInf(g.At(0, 0), -1) {
		t.Errorf("singnz/8 DCGain %v, want −Inf", g.At(0, 0))
	}
}

// Beside the pole at z = 1 (ZOH of singnz/216, ω = 6.7e-16) the bar is
// larger than |g|; a nil there may not come from the rounded z^{−k}: the
// point is either unverified or within δ of the closed pencil with z^{−k}
// in double-double.
func TestFreqResponseInternalDelayCensusBesideZ1(t *testing.T) {
	d, err := censusLFTRows["strad2-lft:singnz/216"]().C2D(0.05, C2DOptions{Method: C2DMethodZOH})
	if d == nil {
		t.Fatal(err)
	}
	const w = 6.6613381477509501e-16
	resp, err := d.FreqResponse([]float64{w})
	if err != nil {
		if !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatal(err)
		}
		return
	}
	pt := newTimeDomain(d.Dt).frequencyPoint(w)
	delta := make([]complex128, len(d.LFT.Tau))
	for k, tau := range d.LFT.Tau {
		dd, _ := sampleDelayFactorDD(pt, tau)
		delta[k] = complex(dd.re.hi, dd.im.hi)
	}
	h, bar := closedOracle(d, pt.value(), delta)
	if dist := cmplx.Abs(resp.Data[0] - h[0]); !(dist <= bar[0]) {
		t.Errorf("nil %v, want %v within %.3g", resp.Data[0], h[0], bar[0])
	}
}

// A row and its exactly equivalent rescalings (sc+6, rs20; n2 and n2s)
// have the same class at every frequency of the grid.
func TestFreqResponseInternalDelayCensusRescaled(t *testing.T) {
	for _, set := range [][]string{
		{"strad1h-lft:lftc/0", "strad1h-lft:sc+6/0", "strad1h-lft:rs20/0"},
		{"strad1h-lft:n2/0", "strad1h-lft:n2s/0"},
	} {
		omega, err := censusLFTRows[set[0]]().DefaultFrequencyGrid(20)
		if err != nil {
			t.Fatal(err)
		}
		omega = append(omega, 0)
		for _, w := range omega {
			var first error
			for k, key := range set {
				_, err := censusLFTRows[key]().FreqResponse([]float64{w})
				if k == 0 {
					first = err
				} else if (err == nil) != (first == nil) {
					t.Errorf("ω=%g: %s %v, %s %v", w, set[0], first, key, err)
				}
			}
		}
	}
}

// The row test rejects a solution off by more than the rounding of the
// terms: x̂ perturbed by 1e-8 relative fails it, on both tiers.
func TestClosedLFTRowTestRejects(t *testing.T) {
	cl := newClosedLFT(closedTestLoop(t, false))
	if !cl.setPoint(pointAt(complex(0, 2))) {
		t.Fatal("setPoint failed")
	}
	cl.solveInto(true)
	if ok, _ := cl.rows(0); !ok {
		t.Fatal("refined solution fails the row test")
	}
	cl.x[0] *= 1 + 1e-8
	if ok, _ := cl.rows(0); ok {
		t.Error("row test passed a perturbed solution")
	}
}

// The row test charges the computed Δ̂: a factor known only to 1e-6
// relative cannot pass rows whose terms carry Δ.
func TestClosedLFTRowTestChargesDelta(t *testing.T) {
	cl := newClosedLFT(closedTestLoop(t, false))
	if !cl.setPoint(pointAt(complex(0, 2))) {
		t.Fatal("setPoint failed")
	}
	cl.solveInto(true)
	if ok, _ := cl.rows(0); !ok {
		t.Fatal("refined solution fails the row test")
	}
	cl.deltaErr = 1e-6
	if ok, _ := cl.rows(0); ok {
		t.Error("row test passed with a 1e-6 charge on Δ")
	}
}
