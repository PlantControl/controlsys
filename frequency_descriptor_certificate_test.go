package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// descriptorFROracle is the delay-free descriptor response h = C(zE − A)⁻¹B
// + D at the exact point z in frBigPrec bits and its within-terms bar δ =
// u(|C||M||P_d||M||B| + |C||M||B| + |D|), M = (zE − A)⁻¹, |P_d| =
// |z||E| + |A|, u = termsU(n).
func descriptorFROracle(sys *System, z frBig) (h []complex128, bar []float64) {
	n, m, p := sys.Dims()
	w := n + m + n
	P := make([][]frBig, n)
	absPd := make([]float64, n*n)
	za, _ := z.abs2().Float64()
	za = math.Sqrt(za)
	for i := range n {
		P[i] = make([]frBig, w)
		for j := range w {
			P[i][j] = frBigC(0)
		}
		for j := range n {
			P[i][j] = z.mul(frBigC(complex(sys.E.At(i, j), 0))).sub(frBigC(complex(sys.A.At(i, j), 0)))
			absPd[i*n+j] = za*math.Abs(sys.E.At(i, j)) + math.Abs(sys.A.At(i, j))
		}
		for j := range m {
			P[i][n+j] = frBigC(complex(sys.B.At(i, j), 0))
		}
		P[i][n+m+i] = frBigC(1)
	}
	for k := range n {
		piv := k
		for i := k + 1; i < n; i++ {
			if P[i][k].abs2().Cmp(P[piv][k].abs2()) > 0 {
				piv = i
			}
		}
		P[k], P[piv] = P[piv], P[k]
		for i := range n {
			if i == k {
				continue
			}
			f := P[i][k].quo(P[k][k])
			for j := k; j < w; j++ {
				P[i][j] = P[i][j].sub(f.mul(P[k][j]))
			}
		}
	}
	x := make([][]frBig, n)
	absM := make([]float64, n*n)
	for i := range n {
		x[i] = make([]frBig, w)
		for j := n; j < w; j++ {
			x[i][j] = P[i][j].quo(P[i][i])
		}
		for j := range n {
			absM[i*n+j] = cmplx.Abs(x[i][n+m+j].complex())
		}
	}
	u := termsU(n)
	h, bar = make([]complex128, p*m), make([]float64, p*m)
	for j := range m {
		absB := make([]float64, n)
		for l := range n {
			absB[l] = math.Abs(sys.B.At(l, j))
		}
		mv := mulAbs(absM, absB, n)
		zv := mulAbs(absM, mulAbs(absPd, mv, n), n)
		for i := range p {
			acc := frBigC(complex(sys.D.At(i, j), 0))
			var cc float64
			for l := range n {
				c := sys.C.At(i, l)
				acc = acc.add(frBigC(complex(c, 0)).mul(x[l][n+j]))
				cc += math.Abs(c) * (zv[l] + mv[l])
			}
			h[i*m+j] = acc.complex()
			bar[i*m+j] = u * (cc + math.Abs(sys.D.At(i, j)))
		}
	}
	return h, bar
}

// checkDescriptorGridWithinTerms checks the p×m response g of the
// descriptor model sys at the exact point z against the oracle's bar.
func checkDescriptorGridWithinTerms(t *testing.T, label string, sys *System, z frBig, g [][]complex128) {
	t.Helper()
	h, bar := descriptorFROracle(sys, z)
	_, m, _ := sys.Dims()
	for i, row := range g {
		for j, v := range row {
			if want, b := h[i*m+j], bar[i*m+j]; cmplx.IsInf(v) || cmplx.IsNaN(v) || !(cmplx.Abs(v-want) <= b) {
				t.Errorf("%s: [%d][%d] = %v, want %v within %.3g", label, i, j, v, want, b)
			}
		}
	}
}

// checkDescriptorFRWithinTerms checks every entry FreqResponse returns with
// nil at omega against the oracle's bar, and that no entry is infinite.
func checkDescriptorFRWithinTerms(t *testing.T, sys *System, omega []float64) {
	t.Helper()
	_, m, p := sys.Dims()
	for _, w := range omega {
		resp, err := sys.FreqResponse([]float64{w})
		if err != nil && !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("ω = %g: %v", w, err)
		}
		h, bar := descriptorFROracle(sys, frExactPoint(w, sys.Dt))
		for i := range p {
			for j := range m {
				got, k := resp.At(0, i, j), i*m+j
				if cmplx.IsInf(got) || cmplx.IsNaN(got) {
					t.Errorf("ω = %g entry (%d,%d): %v (err %v), exact %v", w, i, j, got, err, h[k])
					continue
				}
				if err == nil && cmplx.Abs(got-h[k]) > bar[k] {
					t.Errorf("ω = %g entry (%d,%d): %v nil, exact %v, |Δ| %.3g over δ %.3g", w, i, j, got, h[k], cmplx.Abs(got-h[k]), bar[k])
				}
			}
		}
	}
}

func descriptorFRTestCore(t *testing.T) *System {
	t.Helper()
	sys := closedTestLoop(t, true)
	sys.LFT = nil
	return sys
}

// A delay-free descriptor model's FreqResponse is within the terms of its
// stored data (7MLOE7, R4.1), continuous and discrete, with the sweep, the
// pointwise sweep, the one-point calls and EvalFr(jω) bitwise equal.
func TestFreqResponseDescriptorWithinTerms(t *testing.T) {
	cont := descriptorFRTestCore(t)
	disc := cont.Copy()
	disc.Dt = 0.1
	for _, sys := range []*System{cont, disc} {
		omega := []float64{0.3, 1, 4, 10, 31}
		if sys.IsContinuous() {
			omega = append(omega, 1e3, 1e8)
		}
		checkDescriptorFRWithinTerms(t, sys, omega)
		sweep, serr := sys.FreqResponse(omega)
		pw, perr := sys.FreqResponsePointwise(omega)
		if serr != nil || perr != nil {
			t.Fatalf("dt %g: sweep %v, pointwise %v", sys.Dt, serr, perr)
		}
		for k, w := range omega {
			one, _ := sys.FreqResponse([]float64{w})
			var ev [][]complex128
			if sys.IsContinuous() {
				ev, _ = sys.EvalFr(complex(0, w))
			}
			for i := range 2 {
				for j := range 2 {
					v := one.At(0, i, j)
					if sweep.At(k, i, j) != v || pw.At(k, i, j) != v {
						t.Errorf("dt %g ω = %g (%d,%d): sweep %v, pointwise %v, one point %v", sys.Dt, w, i, j, sweep.At(k, i, j), pw.At(k, i, j), v)
					}
					if ev != nil && ev[i][j] != v {
						t.Errorf("ω = %g (%d,%d): EvalFr %v, FreqResponse %v", w, i, j, ev[i][j], v)
					}
				}
			}
		}
	}
}

// descriptorNearSingularA is a discrete descriptor model whose A − E is
// singular within rounding (σ_min ≈ 1e-16 relative) but exactly
// nonsingular: beside z = 1 the double solve sees a pole that the stored
// pencil does not have.
func descriptorNearSingularA(t *testing.T) *System {
	t.Helper()
	A := mat.NewDense(3, 3, []float64{1.0999734276142035, 0.36052634542712814, 0.33654980364867826, -1.0477937279446579, -0.17487689799206274, 0.956995047963324, 0.5101099040275785, 0.770622357269344, 0.7365999265905372})
	E := mat.NewDense(3, 3, []float64{0.02904392710011945, 0.19557734178870928, -0.20791705393531754, -0.40577866840561244, -0.60669657808733, -0.09012054830943045, 0.45351056783712773, 0.5804657285011791, 0.23824199390300363})
	B := mat.NewDense(3, 1, []float64{0.42382146511912056, -0.7034360402304036, -1.2413170079102338})
	C := mat.NewDense(1, 3, []float64{-1.2077433460523923, 0.9624077808629179, 1.2721661743038508})
	sys, err := NewDescriptor(A, B, C, mat.NewDense(1, 1, []float64{0.11270878183960403}), E, 1)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// Beside z = 1 of a model whose pencil is singular only within rounding,
// FreqResponse returned +Inf with a nil error (7MLOE7, dcunv rows): the
// pole limit took the computed pole for one of the stored model. The
// pencil is exactly nonsingular there, so the response is finite.
func TestFreqResponseDescriptorNearSingularPencilFinite(t *testing.T) {
	sys := descriptorNearSingularA(t)
	omega := []float64{2.220446049250316e-17, 2.2204460492503131e-16, 2.220446049250313e-22}
	checkDescriptorFRWithinTerms(t, sys, omega)
	for _, w := range omega {
		pt := newTimeDomain(sys.Dt).frequencyPoint(w)
		if exactPencilBlockSingular(denseData(sys.E), denseData(sys.A), 3, []int{0, 1, 2}, pt) {
			t.Fatalf("ω = %g: pencil exactly singular", w)
		}
	}
}

// descriptorStiffE is a continuous descriptor model with E singular within
// about 1e-5 of its scale: at ω ≈ 1e15 the double certificate cannot bound
// the solve, and the double-double retry certifies it (7MLOE7, desc/472).
func descriptorStiffE(t *testing.T) *System {
	t.Helper()
	A := mat.NewDense(2, 2, []float64{-0.6348346852582218, -1.2016668466127454, -0.7183844723455061, -0.9334027232281815})
	E := mat.NewDense(2, 2, []float64{1.023407239122519, -0.9804978682116244, 0.34853316582744165, -0.33391988353322816})
	B := mat.NewDense(2, 1, []float64{-1.1147267297405639, 0.4338350831786389})
	C := mat.NewDense(1, 2, []float64{1.2573603394775006, 0.04459897175143493})
	sys, err := NewDescriptor(A, B, C, mat.NewDense(1, 1, []float64{-1.5935168955088113}), E, 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// descriptorStiffDiscrete is the discrete twin (A + E, Dt 1) of a 5-state
// model with A of order 1e15 against E of order 1: on the unit circle the
// double certificate leaves points open that the double-double retry
// certifies (7MLOE7, strad1h/69).
func descriptorStiffDiscrete(t *testing.T) *System {
	t.Helper()
	A := []float64{1.4494168075518775e+14, -3.7281200827742394e+14, -2.2622537196439055e+13, -1.3199082375447838e+14, -1.8673657587588535e+13, 6.422210511182069e+14, -2.0706215408767128e+15, 3.448844654514529e+13, -9.880451222489915e+14, 2.6156084187014172e+14, 6.714313239503225e+14, -5.41831034570741e+13, -6.430320240897436e+14, 9.993858081606092e+14, -1.4619965396740412e+15, 8.943867070280256e+13, -5.807106502184339e+14, 9.886519015469356e+13, -4.1910794932975875e+14, 2.7680783200475747e+14, 7.953479308522358e+14, -7.48119516208341e+14, -5.416513824982365e+14, 5.252472145526414e+14, -1.1694499956886195e+15}
	E := []float64{0.792931562126091, 0.39154266073245675, -0.2168822463010263, -0.2379234862332299, 0.2824014454591169, -0.14216005722120786, -0.0015391948812239192, 0.12170044827676965, -0.14183389138136615, -0.21573331018590247, -0.04810540907458202, -0.057930791491676834, -0.028124492659328128, 0.10639784369998061, 0.06525202403742143, -0.01374321806792225, -0.2490260959013181, -0.28886480741735976, 0.656043035203168, 0.5784054050290853, 0.012377156253049209, 0.006889780893592357, -0.002482532602240514, -0.005726757273026935, 0.002682447144961155}
	for i := range A {
		A[i] += E[i]
	}
	B := mat.NewDense(5, 1, []float64{-1.282780633046293, 1.1209936092136428, 0.7408367602325473, 1.3127537121670978, -0.22584811723458334})
	C := mat.NewDense(1, 5, []float64{-0.1116589904093155, -0.2660869193694629, -1.0157462346917263, -1.6079973063359485, -0.25881056360791255})
	sys, err := NewDescriptor(mat.NewDense(5, 5, A), B, C, mat.NewDense(1, 1, nil), mat.NewDense(5, 5, E), 1)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// Points the double certificate leaves open take the double-double retry
// (7MLOE7, R4.4): nil and within the terms, where without it they were
// unverified.
func TestFreqResponseDescriptorDoubleDoubleRetry(t *testing.T) {
	stiff := descriptorStiffE(t)
	disc := descriptorStiffDiscrete(t)
	for _, c := range []struct {
		sys   *System
		omega []float64
	}{
		{stiff, []float64{1033654505414511.6, 10336545054145116}},
		{disc, []float64{0.031415926535897934, 0.047749414923146445, 0.11030734157555463}},
	} {
		resp, err := c.sys.FreqResponse(c.omega)
		if err != nil {
			t.Fatalf("dt %g: %v", c.sys.Dt, err)
		}
		_ = resp
		checkDescriptorFRWithinTerms(t, c.sys, c.omega)
	}
}

// With the double certificate switched off every point goes through the
// double-double retry, on any architecture: its values stay within the
// terms, and EvalFr off the axis too.
func TestFreqResponseDescriptorDoubleDoubleOnly(t *testing.T) {
	closedFloatCertOff = true
	defer func() { closedFloatCertOff = false }()
	before := closedDDCount.Load()
	cont := descriptorFRTestCore(t)
	disc := cont.Copy()
	disc.Dt = 0.1
	for _, sys := range []*System{cont, disc, descriptorStiffE(t), descriptorStiffDiscrete(t), descriptorNearSingularA(t)} {
		omega := []float64{1e-3, 0.3, 4, 31}
		resp, err := sys.FreqResponse(omega)
		if err != nil {
			t.Fatalf("dt %g: %v", sys.Dt, err)
		}
		_ = resp
		checkDescriptorFRWithinTerms(t, sys, omega)
	}
	if closedDDCount.Load() == before {
		t.Fatal("double-double retry never ran")
	}
	g, err := cont.EvalFr(complex(0.4, 2))
	if err != nil {
		t.Fatal(err)
	}
	h, bar := descriptorFROracle(cont, frBigC(complex(0.4, 2)))
	for i := range 2 {
		for j := range 2 {
			if d := cmplx.Abs(g[i][j] - h[i*2+j]); d > bar[i*2+j] {
				t.Errorf("EvalFr (%d,%d): %v, exact %v, over δ", i, j, g[i][j], h[i*2+j])
			}
		}
	}
}

// At an exactly singular pencil the double-double retry certifies nothing:
// the response is the pole limit, an entry the pole reaches infinite.
func TestFreqResponseDescriptorDoubleDoubleRefusesExactPole(t *testing.T) {
	closedFloatCertOff = true
	defer func() { closedFloatCertOff = false }()
	A := mat.NewDense(2, 2, []float64{-1, -4, 0.25, -2})
	E := mat.NewDense(2, 2, []float64{1, 4, 0, 0})
	sys, err := NewDescriptor(A, mat.NewDense(2, 1, []float64{1, 0.5}), mat.NewDense(1, 2, []float64{1, -0.3}), mat.NewDense(1, 1, nil), E, 0)
	if err != nil {
		t.Fatal(err)
	}
	poles, err := sys.Poles()
	if err != nil || len(poles) != 1 {
		t.Fatalf("poles %v, %v", poles, err)
	}
	cl := newClosedLFT(sys)
	dst := make([]complex128, 1)
	for _, s := range []complex128{-1, complex(0, 1)} {
		pt := pointAt(s)
		cl.setPoint(pt)
		got := cl.ddCertified(pt, dst)
		if want := s != -1; got != want {
			t.Errorf("s = %v: ddCertified %t, want %t", s, got, want)
		}
	}
}

// FreqResponse of a w-free internal-delay row with a descriptor core is
// bitwise its core's (7MLOE7, R4.5), DC included.
func TestFreqResponseDescriptorWFreeCore(t *testing.T) {
	sys := closedTestLoop(t, true)
	sys.LFT.C2 = mat.NewDense(2, 3, nil)
	sys.LFT.D21 = mat.NewDense(2, 2, nil)
	sys.LFT.D22 = mat.NewDense(2, 2, nil)
	core := sys.Copy()
	core.LFT = nil
	omega := []float64{0, 0.3, 4, 1e3, 1e9}
	for _, f := range []func(*System, []float64) (*FreqResponseMatrix, error){(*System).FreqResponse, (*System).FreqResponsePointwise} {
		got, gerr := f(sys, omega)
		want, werr := f(core, omega)
		if (gerr == nil) != (werr == nil) || got == nil || want == nil {
			t.Fatalf("errors %v, core %v", gerr, werr)
		}
		for i, v := range want.Data {
			if got.Data[i] != v {
				t.Errorf("entry %d: %v, core %v", i, got.Data[i], v)
			}
		}
	}
	g, gerr := sys.EvalFr(complex(0.2, 3))
	h, herr := core.EvalFr(complex(0.2, 3))
	if (gerr == nil) != (herr == nil) {
		t.Fatalf("EvalFr errors %v, core %v", gerr, herr)
	}
	for i := range g {
		for j := range g[i] {
			if g[i][j] != h[i][j] {
				t.Errorf("EvalFr[%d][%d]: %v, core %v", i, j, g[i][j], h[i][j])
			}
		}
	}

	a := 0x1p-109
	unv, err := NewDescriptor(mat.NewDense(2, 2, []float64{a, 2, -2, a}), mat.NewDense(2, 1, []float64{1, 0.5}),
		mat.NewDense(1, 2, []float64{1, -0.3}), mat.NewDense(1, 1, []float64{0.25}), mat.NewDense(2, 2, []float64{2, 0, 0, 2}), 0)
	if err != nil {
		t.Fatal(err)
	}
	wf := unv.Copy()
	wf.LFT = &LFTDelay{Tau: []float64{2}, B2: mat.NewDense(2, 1, []float64{1, 0.5}), C2: mat.NewDense(1, 2, nil),
		D12: mat.NewDense(1, 1, []float64{0.3}), D21: mat.NewDense(1, 1, nil), D22: mat.NewDense(1, 1, nil)}
	got, gerr := wf.FreqResponse([]float64{1})
	want, werr := unv.FreqResponse([]float64{1})
	if gerr == nil || werr == nil || gerr.Error() != werr.Error() || got.Data[0] != want.Data[0] {
		t.Errorf("unverified point: %v %v, core %v %v", got, gerr, want, werr)
	}

	near := descriptorPoleNearDCCase().system(t)
	nn, nm, np := near.Dims()
	b2 := mat.NewDense(nn, 1, nil)
	b2.Set(0, 0, 1)
	wfNear := near.Copy()
	wfNear.LFT = &LFTDelay{Tau: []float64{1}, B2: b2, C2: mat.NewDense(1, nn, nil), D12: mat.NewDense(np, 1, nil),
		D21: mat.NewDense(1, nm, nil), D22: mat.NewDense(1, 1, nil)}
	got, gerr = wfNear.FreqResponse([]float64{0})
	want, werr = near.FreqResponse([]float64{0})
	if !errors.Is(werr, ErrAccuracyUnverified) || gerr == nil || gerr.Error() != werr.Error() {
		t.Fatalf("DC errors %v, core %v", gerr, werr)
	}
	for i, v := range want.Data {
		if !sameComplexBits(got.Data[i], v) {
			t.Errorf("DC entry %d: %v, core %v", i, got.Data[i], v)
		}
	}
}

// A descriptor sweep holding a point it cannot certify, here s = j at
// distance 2⁻¹¹⁰ from a pole pair (κ ≈ 2¹¹⁰, past the double-double
// retry), keeps every value and names the first such ω with
// ErrAccuracyUnverified; the stored pencil is exactly nonsingular there.
func TestFreqResponseDescriptorUnverifiedSweepKeepsValues(t *testing.T) {
	a := 0x1p-109
	A := mat.NewDense(2, 2, []float64{a, 2, -2, a})
	E := mat.NewDense(2, 2, []float64{2, 0, 0, 2})
	sys, err := NewDescriptor(A, mat.NewDense(2, 1, []float64{1, 0.5}), mat.NewDense(1, 2, []float64{1, -0.3}), mat.NewDense(1, 1, []float64{0.25}), E, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !sys.IsDescriptor() {
		t.Fatal("not a descriptor model")
	}
	omega := []float64{0.5, 1, 3}
	resp, err := sys.FreqResponse(omega)
	if !errors.Is(err, ErrAccuracyUnverified) || resp == nil {
		t.Fatalf("resp %v, err %v", resp, err)
	}
	for _, v := range resp.Data {
		if cmplx.IsNaN(v) || cmplx.IsInf(v) {
			t.Fatalf("value lost: %v", resp.Data)
		}
	}
	if want := "at ω = 1: " + errDescriptorUnverified.Error(); err.Error() != want {
		t.Errorf("error %q, want %q", err, want)
	}
	if exactPencilBlockSingular(denseData(sys.E), denseData(sys.A), 2, []int{0, 1}, pointAt(complex(0, 1))) {
		t.Fatal("pencil exactly singular at s = j")
	}
	checkDescriptorFRWithinTerms(t, sys, []float64{0.5, 3})
}

// The double-double retry's bounds hold against the oracle (7MLOE7): each
// entry's error bound o covers |ĥ − h| and its bar is at most δ.
func TestFreqResponseDescriptorDoubleDoubleBounds(t *testing.T) {
	closedFloatCertOff = true
	type bound struct {
		g      complex128
		o, bar float64
	}
	got := map[int]bound{}
	ddBoundsHook = func(e int, g complex128, o, bar float64) { got[e] = bound{g, o, bar} }
	defer func() { closedFloatCertOff, ddBoundsHook = false, nil }()
	cont := descriptorFRTestCore(t)
	disc := cont.Copy()
	disc.Dt = 0.1
	checked := 0
	for _, sys := range []*System{cont, disc, descriptorStiffE(t), descriptorNearSingularA(t)} {
		for _, w := range []float64{1e-3, 0.3, 4, 31} {
			clear(got)
			if _, err := sys.FreqResponse([]float64{w}); err != nil && !errors.Is(err, ErrAccuracyUnverified) {
				t.Fatal(err)
			}
			h, bar := descriptorFROracle(sys, frExactPoint(w, sys.Dt))
			for e, b := range got {
				checked++
				if d := cmplx.Abs(b.g - h[e]); d > b.o {
					t.Errorf("dt %g ω %g entry %d: |ĥ − h| %.3g over bound %.3g", sys.Dt, w, e, d, b.o)
				}
				if b.bar > bar[e]*(1+1e-12) {
					t.Errorf("dt %g ω %g entry %d: bar %.6g over δ %.6g", sys.Dt, w, e, b.bar, bar[e])
				}
			}
		}
	}
	for _, k := range []int{88, 90, 92, 93} {
		a := math.Ldexp(1, -k)
		sys, err := NewDescriptor(mat.NewDense(2, 2, []float64{a, 2, -2, a}), mat.NewDense(2, 1, []float64{1, 0.5}),
			mat.NewDense(1, 2, []float64{1, -0.3}), mat.NewDense(1, 1, []float64{0.25}), mat.NewDense(2, 2, []float64{2, 0, 0, 2}), 0)
		if err != nil {
			t.Fatal(err)
		}
		clear(got)
		if _, err := sys.FreqResponse([]float64{1}); err != nil && !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatal(err)
		}
		h, bar := descriptorFROracle(sys, frExactPoint(1, 0))
		for e, b := range got {
			checked++
			if d := cmplx.Abs(b.g - h[e]); d > b.o {
				t.Errorf("a = 2^-%d: |ĥ − h| %.3g over bound %.3g", k, d, b.o)
			}
			if b.bar > bar[e]*(1+1e-12) {
				t.Errorf("a = 2^-%d: bar %.6g over δ %.6g", k, b.bar, bar[e])
			}
		}
	}
	if checked == 0 {
		t.Fatal("double-double retry never ran")
	}
}

// The double-double retry charges the I/O delay factor (7MLOE7): at
// ω = 1e18 the charge for the delay sum 0.1 + 0.2, not a double, is
// ε²ωτ relative (ioDelayFactorErr), past the bar, and the point stays
// unverified.
func TestFreqResponseDescriptorDoubleDoubleIODelayCharge(t *testing.T) {
	closedFloatCertOff = true
	defer func() { closedFloatCertOff = false }()
	sys := descriptorFRTestCore(t)
	sys.InputDelay = []float64{0.1, 0.1}
	sys.OutputDelay = []float64{0.2, 0.2}
	if _, err := sys.FreqResponse([]float64{1e15}); err != nil {
		t.Fatalf("ω = 1e15: %v", err)
	}
	if _, err := sys.FreqResponse([]float64{1e18}); !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("ω = 1e18: err %v, want ErrAccuracyUnverified", err)
	}
}

// An entry whose bordered pattern [[P, b], [c, 0]] has no perfect matching
// is D exactly though every unknown is reached (7MLOE7): the grounded
// reaction of a mass, E = diag(1, 0), A = [[−1, 1], [1, 0]], B = e₁,
// C = e₁ᵀ, where row 2 forces u₁ = 0. Both tiers write D: the float
// certificate, and the double-double retry alone, where its value would
// be 1.2e-34 at ω = 10 against a δ of 0.
func TestFreqResponseDescriptorStructuralZero(t *testing.T) {
	sys, err := NewDescriptor(mat.NewDense(2, 2, []float64{-1, 1, 1, 0}), mat.NewDense(2, 1, []float64{1, 0}),
		mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 1, nil), mat.NewDense(2, 2, []float64{1, 0, 0, 0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	check := func(label string) {
		t.Helper()
		resp, err := sys.FreqResponse([]float64{1, 10})
		if err != nil {
			t.Fatalf("%s: %v", label, err)
		}
		for k, v := range resp.Data {
			if v != 0 {
				t.Errorf("%s: point %d = %v, want 0", label, k, v)
			}
		}
	}
	check("both tiers")

	// Row 3 forces u₁ = 0 where the float solve leaves roundoff in it
	// (−8.4e-33 + 8.5e-33j at ω = 1.3): the float row test refuses the
	// point, and the double-double retry writes D.
	three, err := NewDescriptor(
		mat.NewDense(3, 3, []float64{-0.10275106104846077, 1.8268653052149597, -0.990512302847927, -0.7225796537773153, 1.0904802848668083, -0.7300203913941405, 1, 0, 0}),
		mat.NewDense(3, 1, []float64{-0.27117170355969683, 0.03793424094899356, 0}), mat.NewDense(1, 3, []float64{1, 0, 0}), mat.NewDense(1, 1, []float64{0.5}),
		mat.NewDense(3, 3, []float64{1.5384064637362704, 0.0053511061804220605, 0, 0.564186570225042, 0.27068908409043474, 0, 0, 0, 0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	cl := newClosedLFT(three)
	cl.setPoint(pointAt(complex(0, 1.3)))
	cl.solveInto(true)
	if cl.h[0] == 0.5 {
		t.Fatal("float solve exact; literal no longer leaves roundoff")
	}
	if resp, err := three.FreqResponse([]float64{1.3}); err != nil || resp.Data[0] != 0.5 {
		t.Errorf("3×3: %v, %v; want 0.5, nil", resp, err)
	}

	closedFloatCertOff = true
	defer func() { closedFloatCertOff = false }()
	check("double-double only")
}

// The float tier writes D on a structural zero (7MLOE7 post-fix ruling):
// rows 2 and 3 force x₁ = x₂ = 0 through a 2×2 block within 2⁻⁴⁹ of
// singular, so the row test accepts the float solve's roundoff in x̂ and
// the float tier certifies the point with a computed value that is not D.
// The result is exactly D and no double-double retry runs. Not parallel:
// closedDDCount is process-wide.
func TestFreqResponseDescriptorStructuralZeroFloatTier(t *testing.T) {
	const w = 7.1458863661301555
	for _, d := range []float64{0.5, 0} {
		sys, err := NewDescriptor(
			mat.NewDense(3, 3, []float64{4.7410689231017304, 2.2939833234449445, -2.8188508117462865, 1, 1, 0, 1, 1.0000000000000018, 0}),
			mat.NewDense(3, 1, []float64{0.9690458055400732, 0, 0}), mat.NewDense(1, 3, []float64{1, 0, 0}), mat.NewDense(1, 1, []float64{d}),
			mat.NewDense(3, 3, []float64{0.5414442689223027, -0.46514413843295643, 0.28377824009815633, 0, 0, 0, 0, 0, 0}), 0)
		if err != nil {
			t.Fatal(err)
		}
		cl := newClosedLFT(sys)
		cl.setPoint(pointAt(complex(0, w)))
		cl.solveInto(true)
		if cl.h[0] == complex(d, 0) {
			t.Fatalf("D = %g: float solve exact; literal no longer exercises the float-tier write", d)
		}
		before := closedDDCount.Load()
		resp, err := sys.FreqResponse([]float64{w})
		if err != nil || resp.Data[0] != complex(d, 0) {
			t.Errorf("D = %g: %v, %v; want exactly D, nil", d, resp, err)
		}
		if n := closedDDCount.Load() - before; n != 0 {
			t.Errorf("D = %g: %d double-double retries, want the float tier", d, n)
		}
	}
}

// The improper MIMO realization mimo2 (smallLeadImproperTFs' StateSpace,
// frozen) at s = 1e5j (7MLOE7): exact in
// double, certified by the double-double retry's componentwise lower bound
// of δ, where θ's row form loses it to |R̂| columns the right side does
// not touch; each entry's bar is at most δ.
func TestFreqResponseDescriptorImproperComponentwiseBound(t *testing.T) {
	sys, err := NewDescriptor(
		mat.NewDense(9, 9, []float64{0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, -0.0001, 0, 0, 0, 0, 0, 0, 0, 0, 0.1055586262352306, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0.0001, 0, 0, 0, 0, 0, 0, 0, 1, -0.1725151738543682, 0, 0, 0, 0, 0, 0, 0, 0, -0.1, 0, 0, 0, 0, 0, 1, 0, 0, 0}),
		mat.NewDense(9, 2, []float64{-0.1, 0, -0.1993887553408169, 0, -0.30642349668173696, 0.7565525086413452, -0.5369234008000192, -0.1419383497003357, -0.9263237687574055, 0, 0.24488351265430963, -0.9754162343234949, -0.6763385390544612, 0.9711035703301518, 0.1758680017468892, 0.9087729468976515, 0, 0.9647417611427}),
		mat.NewDense(2, 9, []float64{0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1}),
		mat.NewDense(2, 2, nil),
		mat.NewDense(9, 9, []float64{1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	s := complex(0, 1e5)
	_, m, _ := sys.Dims()
	h, bar := descriptorFROracle(sys, frBigC(s))
	seen := 0
	ddBoundsHook = func(e int, g complex128, o, b float64) {
		seen++
		if b > bar[e]*(1+1e-12) {
			t.Errorf("entry %d: bar %.6g over δ %.6g", e, b, bar[e])
		}
		if d := cmplx.Abs(g - h[e]); d > o {
			t.Errorf("entry %d: |ĥ − h| %.3g over bound %.3g", e, d, o)
		}
	}
	defer func() { ddBoundsHook = nil }()
	g, err := sys.EvalFr(s)
	if err != nil {
		t.Fatal(err)
	}
	if seen == 0 {
		t.Fatal("double-double retry never ran")
	}
	for i := range g {
		for j := range g[i] {
			if d := cmplx.Abs(g[i][j] - h[i*m+j]); d > bar[i*m+j] {
				t.Errorf("(%d,%d): %v, exact %v, over δ", i, j, g[i][j], h[i*m+j])
			}
		}
	}
}

// A pencil near singular at double-double precision (7MLOE7): s = 1/2,
// E = 2I, A = I − [[3, y], [z, w]], z = 3/y rounded, w = 1 − a₂₂ within
// 2⁻⁹⁰ and 2⁻⁹² of yz/3, so M̂'s elimination carries a relative error
// near 1e-5 and θ is far from 0. The retry's error bound covers |ĥ − h|
// through du, and its bar stays at most δ through the lower bound's
// correction.
func TestFreqResponseDescriptorDoubleDoubleNearSingular(t *testing.T) {
	closedFloatCertOff = true
	defer func() { closedFloatCertOff, ddBoundsHook = false, nil }()
	y := 1.2345678901234567
	for _, a22 := range []float64{8.2306683683906e-17, 8.230668368451184e-17} {
		sys, err := NewDescriptor(mat.NewDense(2, 2, []float64{-2, -y, -3 / y, a22}), mat.NewDense(2, 1, []float64{1, 0.5}),
			mat.NewDense(1, 2, []float64{0.7, -1}), mat.NewDense(1, 1, nil), mat.NewDense(2, 2, []float64{2, 0, 0, 2}), 0)
		if err != nil {
			t.Fatal(err)
		}
		h, bar := descriptorFROracle(sys, frBigC(0.5))
		seen := false
		ddBoundsHook = func(e int, g complex128, o, b float64) {
			seen = true
			if d := cmplx.Abs(g - h[e]); !(d > 0) || d > o {
				t.Errorf("a22 %g: |ĥ − h| %.3g, bound %.3g", a22, d, o)
			}
			if b > bar[e]*(1+1e-12) {
				t.Errorf("a22 %g: bar %.9g over δ %.9g", a22, b, bar[e])
			}
		}
		if _, err := sys.EvalFr(0.5); err != nil {
			t.Errorf("a22 %g: %v", a22, err)
		}
		if !seen {
			t.Errorf("a22 %g: double-double retry never ran", a22)
		}
	}
}
