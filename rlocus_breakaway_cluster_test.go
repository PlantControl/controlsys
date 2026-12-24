package controlsys

import (
	"fmt"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// Pinned wave-19 review blockers of the rlocus track (base correct in every
// case). Expected sets come from the exact big.Rat oracle on the float
// coefficients (rlpExactOracle).

func rlqObservable(num, den []float64) (a, b, c []float64, d float64) {
	n := len(den) - 1
	num = append(make([]float64, len(den)-len(num)), num...)
	a, b, c = make([]float64, n*n), make([]float64, n), make([]float64, n)
	d = num[0]
	for i := range n {
		a[i*n] = -den[i+1]
		if i+1 < n {
			a[i*n+i+1] = 1
		}
		b[i] = num[i+1] - den[i+1]*d
	}
	c[0] = 1
	return a, b, c, d
}

func rlqUnique(t *testing.T, name string, bp []complex128) {
	t.Helper()
	if x, dup := rlswDuplicate(bp); dup {
		t.Errorf("%s: Breakaway %v lists %v twice", name, bp, x)
	}
}

func rlqOracleCheck(t *testing.T, name string, n int, a, b, c []float64, d float64, nwant int) {
	t.Helper()
	o := rlpExactOracle(t, n, a, b, c, d)
	if len(o.required) != nwant {
		t.Fatalf("%s: oracle breakaways %v, want %d", name, o.required, nwant)
	}
	res, err := RootLocus(rlpSys(t, n, a, b, c, d, 0), []float64{0, 1})
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	rlqUnique(t, name, res.Breakaway)
	if !o.accepts(res.Breakaway) {
		t.Errorf("%s: Breakaway = %v, want %v", name, res.Breakaway, o.required)
	}
}

// TestRootLocus_NegativeFeedthroughNoFarBreakaway: D < 0 with a strictly
// proper part of relative degree 2; noise in the high coefficients of
// N'D−ND' must not give a far real breakaway (exact oracle: none).
func TestRootLocus_NegativeFeedthroughNoFarBreakaway(t *testing.T) {
	a := []float64{-0.0341796875, -0.00019097328186035156, 4.6100467443466187e-07, 5.4637894209008664e-08, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0}
	b := []float64{1, 0, 0, 0}
	c := []float64{0, 0, 0.00011444091796875, -6.146728992462158e-07}
	for _, d := range []float64{-1.625, -1.375, -0.875, -0.25} {
		rlqOracleCheck(t, "D<0 companion", 4, a, b, c, d, 0)
	}
}

// TestRootLocus_MultiplePoleBreakawayOnce: a multiple pole breakaway is
// listed once, both for 1/s² in nilpotent non-triangular forms and for a
// biproper loop with a double pole at −2.5.
func TestRootLocus_MultiplePoleBreakawayOnce(t *testing.T) {
	for _, al := range []float64{0.5, -0.5, 0.25, 2, 0.125} {
		for _, k := range []float64{1, -1, 36, 0.0054} {
			a := []float64{al, 1, -al * al, -al}
			res, err := RootLocus(rlpSys(t, 2, a, []float64{0, 1}, []float64{k, 0}, 0, 0), []float64{0, 1})
			if err != nil {
				t.Fatal(err)
			}
			if len(res.Breakaway) != 1 || cmplx.Abs(res.Breakaway[0]) > 1e-8 {
				t.Errorf("a=%g k=%g: Breakaway = %v, want [0]", al, k, res.Breakaway)
			}
		}
	}
	num := []float64{1.5, 42, 424.875, 2075.625, 6393.75, -4182022.75, 10496072.5}
	den := []float64{1, 28, 283.25, 1383.75, 4262.5, 8187.5, 6875}
	a, b, c, d := rlqObservable(num, den)
	rlqOracleCheck(t, "biproper double pole", 6, a, b, c, d, 3)
}

// TestRootLocus_SlowLoopNonOrthogonalSimilarity: breakaways of a slow loop
// (poles ~1e-5) survive a unit upper triangular dyadic similarity T·A·T⁻¹
// of its observable companion, done exactly (rounded once) or in float as
// the reviewer did; G'(s) must not come from an inaccurate unbalanced solve.
func TestRootLocus_SlowLoopNonOrthogonalSimilarity(t *testing.T) {
	r := func(p int64, e int) float64 { return math.Ldexp(float64(p), -e) }
	num := []float64{-1.0 / 16384, -r(143, 35), -r(9061, 56), -r(120303, 77), r(1362465, 96)}
	den := []float64{1, r(49179, 29), r(2345031, 49), r(136879713, 70), r(134782623, 86), r(13177079595, 110)}
	const n = 5
	for _, full := range []bool{false, true} {
		a, b, c, d := rlqObservable(num, den)
		rlsxSimilarAt(0, n, a, b, c, full)
		rlqOracleCheck(t, "slow similar exact", n, a, b, c, d, 4)
	}
	for _, tc := range []struct {
		full bool
		off  int
	}{{false, 5}, {false, 6}, {true, 1}, {true, 2}, {true, 9}} {
		a, b, c, d := rlqObservable(num, den)
		T := mat.NewDense(n, n, nil)
		k := 0
		for i := range n {
			T.Set(i, i, 1)
			for j := i + 1; j < n; j++ {
				if j == i+1 || tc.full {
					T.Set(i, j, rlsxCycle[(tc.off+k)%len(rlsxCycle)])
					k++
				}
			}
		}
		var ti, ta, tat, tb, ctt mat.Dense
		if err := ti.Inverse(T); err != nil {
			t.Fatal(err)
		}
		ta.Mul(T, mat.NewDense(n, n, a))
		tat.Mul(&ta, &ti)
		tb.Mul(T, mat.NewDense(n, 1, b))
		ctt.Mul(mat.NewDense(1, n, c), &ti)
		rlqOracleCheck(t, "slow similar float", n, tat.RawMatrix().Data, tb.RawMatrix().Data, ctt.RawMatrix().Data, d, 4)
	}
}

// TestRootLocus_RotatedOriginDoublePole (w17 #66): Givens-rotated
// companions of k(s+z)/(s²(s+p)). The origin double pole is a breakaway
// where the float data keep it; where the rotation's rounding splits it
// (into a real pair of about ±5e-9 or a complex pair) the break set is
// that of the float realization (c = 0, J7OYOY).
func TestRootLocus_RotatedOriginDoublePole(t *testing.T) {
	rng := rand.New(rand.NewPCG(66, 611))
	miss := 0
	for i := range 600 {
		p := float64(1+rng.IntN(64)) / 32
		z := float64(1+rng.IntN(64)) / 64
		k := float64(rng.IntN(2)*2-1) * float64(1+rng.IntN(16)) / 8
		if i == 0 {
			p, z, k = 1.375, 0.03125, -0.5
		}
		a := []float64{0, 1, 0, 0, 0, 1, 0, 0, -p}
		b := []float64{0, 0, 1}
		c := []float64{k * z, k, 0}
		cs := rlswCase{n: 3, a: slices.Clone(a), b: slices.Clone(b), c: slices.Clone(c)}
		_, exact := cs.oracles()
		if !exact.posed {
			continue
		}
		want := slices.Sorted(slices.Values(exact.required))
		rlswRotate(rng, 3, a, b, c)
		res, err := RootLocus(rlpSys(t, 3, a, b, c, 0, 0), []float64{0, 1})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.EqualFunc(res.Breakaway, want, func(got complex128, w float64) bool { return math.Abs(real(got)-w) <= 1e-5 }) {
			miss++
			if miss <= 3 {
				t.Errorf("p=%g z=%g k=%g A=%v: Breakaway = %v, want %v", p, z, k, a, res.Breakaway, want)
			}
		}
	}
	if miss > 0 {
		t.Errorf("%d/600 rotated cases miss the float-realization break set", miss)
	}
}

// TestRootLocus_MultiplePoleBreakawayListedOnce: PAOH7X review (wave 20).
// A multiple pole or a near-real stationary pair is one break point:
//   - exact delay poles z^L beside a nilpotent A whose eig returns an equal
//     pair −5.7e-18: one 4- or 5-fold pole at 0 (eig and delay clusters were
//     kept apart and both listed);
//   - a rotated+similar triple pole at 10.5 whose N'D − ND' roots near it
//     are a conjugate pair within 1e-6 of real (each listed);
//   - observable companions with a triple zero at −1.335144e-5, D = −1.75
//     and a pole at 2.25 or −2.75 (double) nearly cancelled by a zero, whose
//     stationary point there is the same near-real pair (oracle ill posed).
func TestRootLocus_MultiplePoleBreakawayListedOnce(t *testing.T) {
	for _, L := range []float64{2, 3} {
		sys := rlpSys(t, 2, []float64{0.5, 1, -0.25, -0.5}, []float64{0, 1}, []float64{1, 0}, 0, 1)
		if err := sys.SetInputDelay([]float64{L}); err != nil {
			t.Fatal(err)
		}
		res, err := RootLocus(sys, []float64{0, 1})
		if err != nil {
			t.Fatal(err)
		}
		if len(res.Breakaway) != 1 || res.Breakaway[0] != 0 {
			t.Errorf("delay %g: Breakaway = %v, want [0]", L, res.Breakaway)
		}
	}

	a := []float64{39.47763330898467, 351.3792695398101, 803.2895398100804, 108.07267348429517, 961.0695288531774, 2192.113853177502, -48.41540540540544, -424.72716216216213, -969.0471621621621}
	b := []float64{-0.4972972972972973, -1.3567567567567567, 0.6}
	c := []float64{-4550.918918918919, 14864.432432432433, 29840.432432432433}
	o := rlpExactOracle(t, 3, a, b, c, 0)
	res, err := RootLocus(rlpSys(t, 3, a, b, c, 0, 0), []float64{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	rlqUnique(t, "rotated triple pole 10.5", res.Breakaway)
	for _, x := range o.required {
		if !slices.ContainsFunc(res.Breakaway, func(z complex128) bool { return cmplx.Abs(z-complex(x, 0)) <= 1e-6*math.Abs(x) }) {
			t.Errorf("rotated triple pole 10.5: Breakaway = %v, missing %v", res.Breakaway, x)
		}
	}

	for _, tc := range []struct{ num, den []float64 }{
		{[]float64{-1.75, 3.93742990494, 0.00015771294913001212, 2.105703307673736e-09, 9.371408993299497e-15}, []float64{1, -1.625, -2.71875, 2.953125, 0}},
		{[]float64{-1.75, 1.5311799049400001, 17.44537383224163, 0.0006987609482570744, 9.329457586179378e-09, 4.152054817864638e-14}, []float64{1, 2.25, -12.6875, -35.765625, -7.6484375, 14.1796875}},
	} {
		a, b, c, d := rlqObservable(tc.num, tc.den)
		n := len(tc.den) - 1
		res, err := RootLocus(rlpSys(t, n, a, b, c, d, 0), []float64{0, 1})
		if err != nil {
			t.Fatal(err)
		}
		rlqUnique(t, "triple zero companion", res.Breakaway)
	}
}

// TestRootLocus_DoublePoleBesideSimplePoleExact: an exact double real pole
// beside a simple pole keeps its K = 0 breakaway in an observable companion.
func TestRootLocus_DoublePoleBesideSimplePoleExact(t *testing.T) {
	for _, e := range []int{-6, -8} {
		q := math.Ldexp(15, -17)
		poles := []complex128{complex(-q, 0), complex(-q, 0), complex(-q*(1+math.Ldexp(1, e)), 0), complex(-4*q, 0), complex(math.Ldexp(3, -14), 0)}
		zeros := []complex128{complex(-math.Ldexp(3, -16), math.Ldexp(25, -17)), complex(-math.Ldexp(3, -16), -math.Ldexp(25, -17))}
		num := rlsdNum(5, rlswPolyFromRoots(poles), zeros, math.Ldexp(13, -38), 0)
		c := rlsdCase(nil, poles, zeros, num, 0, 1)
		rlqOracleCheck(t, fmt.Sprintf("separation 2^%d", e), 5, c.a, c.b, c.c, 0, 3)
	}
}

// TestRootLocus_MultipleZeroBreakOnce: a triple zero is one break point.
// Companion of −1024s³(s−512)/((s+3072)³(s−1024)²) (w17 #60): the triple
// zero at 0 is split by rounding past √u·σ but within u^(1/3)·σ, base gave
// [409.15]. Third sweep 850/325/856 (D ≠ 0, triple zero −0.03125, −1.831e-4,
// −9.52e-3: base listed it twice or the converted numerator lost it) and 2
// (triple zero at 0, amd64).
func TestRootLocus_MultipleZeroBreakOnce(t *testing.T) {
	den := rlswPolyFromRoots([]complex128{-3072, -3072, -3072, 1024, 1024})
	df := make([]float64, len(den))
	for i, x := range den {
		df[i] = rlswF(x)
	}
	a, b, c := rlpCompanion(df, []float64{-1024, 524288, 0, 0, 0})
	rlqOracleCheck(t, "w17 #60", 5, a, b, c, 0, 3)

	cases := rlsdGenerate()
	for _, i := range []int{2, 325, 850, 856} {
		sys, err := cases[i].system()
		if err != nil {
			t.Fatal(err)
		}
		res, err := RootLocus(sys, []float64{0, 1})
		if err != nil {
			t.Fatalf("case %d: %v", i, err)
		}
		oi, of := cases[i].oracles()
		if !oi.accepts(res.Breakaway) && !of.accepts(res.Breakaway) {
			t.Errorf("sweep %d: Breakaway = %v, oracles %v / %v", i, res.Breakaway, oi.required, of.required)
		}
	}
}

// Pinned wave-20 review-4 cases of the rlocus track. Expected sets come
// from the exact big.Rat oracles of the intended and the float TF
// (rlswCase.oracles).

func rlrcCompanion(n int, lastRow, c []float64) (a, b []float64) {
	a, b = make([]float64, n*n), make([]float64, n)
	for i := range n - 1 {
		a[i*n+i+1] = 1
	}
	copy(a[(n-1)*n:], lastRow)
	b[n-1] = 1
	return a, b
}

// TestRootLocus_TripleZeroListedOnce: −16(s+1)³/((s+38)(s+41)(s−10)(s−17)),
// integer companion: the triple zero −1 is one break point. amd64 tzero
// splits it by 1.5e-4, so both split roots of N'D − ND' were listed (base
// [12.4695], wrong too).
func TestRootLocus_TripleZeroListedOnce(t *testing.T) {
	a, b := rlrcCompanion(4, []float64{-264860, 28636, 405, -52}, nil)
	rlqOracleCheck(t, "triple zero -1", 4, a, b, []float64{-16, -48, -48, -16}, 0, 2)
}

// TestRootLocus_MultipleZeroOfStrictlyProperPartOnce: with D ≠ 0 a triple
// zero of G − D (no zero of G) is a double root of N'D − ND', one break
// point (base missed it).
func TestRootLocus_MultipleZeroOfStrictlyProperPartOnce(t *testing.T) {
	a := []float64{0, 0, 0, -2.575143298599869e-07, 1, 0, 0, -2.7045607566833496e-06, 0, 1, 0, -0.0010194778442382812, 0, 0, 1, -0.005859375}
	res, err := RootLocus(rlpSys(t, 4, a, []float64{2.6520865503698587e-09, -2.7157366275787354e-06, 0.000926971435546875, -0.10546875}, []float64{0, 0, 0, 1}, -0.25, 0), []float64{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	// Exact oracle (arm64; its float posedness check fails on amd64).
	o := rlswOracle{posed: true, required: []float64{0.0029296875, 0.04708051704829962}, scale: 0.0059}
	if !o.accepts(res.Breakaway) {
		t.Errorf("observable triple zero 0.0029296875: Breakaway = %v, want %v", res.Breakaway, o.required)
	}
	a, b := rlrcCompanion(4, []float64{695625, 14450, -2360, -98}, nil)
	rlqOracleCheck(t, "companion triple zero -12", 4, a, b, []float64{193536, 48384, 4032, 112}, -0.25, 2)
}

// TestRootLocus_SlowSixPoleBreakaways (U3H63X): companion of poles
// 1.220703125e-4, −4.8828125e-4, −7.9345703125e-4, 3.0517578125e-4,
// −3.0517578125e-4 ± 5.4931640625e-4i with C = [0.00201416015625 −3 0 0 0 0]
// has three K > 0 break points (exact oracle −6.763e-4, 2.387e-4,
// 8.360e-4; not 1-ulp sensitive). Base and branch give []: the converted
// TF (rationalTransferFunction) is −3/(degree-5 D), dropping the zero
// 6.714e-4 with a pole the loop does not have, so N'D − ND' has no real
// root there; rlocus.go cannot recover it.
func TestRootLocus_SlowSixPoleBreakaways(t *testing.T) {
	t.Skip("TransferFunction drops zero 6.714e-4 and a pole of this slow companion (transfer.go)")
	poles := []complex128{1.220703125e-4, -4.8828125e-4, -7.9345703125e-4, 3.0517578125e-4, complex(-3.0517578125e-4, 5.4931640625e-4), complex(-3.0517578125e-4, -5.4931640625e-4)}
	den := rlswPolyFromRoots(poles)
	row := make([]float64, 6)
	for j := range 6 {
		row[j] = -rlswF(den[6-j])
	}
	a, b := rlrcCompanion(6, row, nil)
	rlqOracleCheck(t, "U3H63X six-pole", 6, a, b, []float64{0.00201416015625, -3, 0, 0, 0, 0}, 0, 3)
}
