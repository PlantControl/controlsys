package controlsys

import (
	"errors"
	"math"
	"math/big"
	"math/cmplx"
	"math/rand/v2"
	"runtime"
	"slices"
	"strconv"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// exactPencilRoots returns the roots of det(sE − A) for the stored float64
// data: the polynomial is interpolated exactly from big.Rat determinants at
// s = 0..n, and its trailing zero coefficients (infinite eigenvalues) dropped.
func exactPencilRoots(t *testing.T, A, E *mat.Dense) []complex128 {
	t.Helper()
	n, _ := A.Dims()
	r := func(x float64) *big.Rat { return new(big.Rat).SetFloat64(x) }
	coef := make([]*big.Rat, n+1)
	for i := range coef {
		coef[i] = new(big.Rat)
	}
	for k := 0; k <= n; k++ {
		M := make([][]*big.Rat, n)
		for i := range n {
			M[i] = make([]*big.Rat, n)
			for j := range n {
				M[i][j] = new(big.Rat).Sub(new(big.Rat).Mul(big.NewRat(int64(k), 1), r(E.At(i, j))), r(A.At(i, j)))
			}
		}
		basis := []*big.Rat{big.NewRat(1, 1)}
		den := big.NewRat(1, 1)
		for m := 0; m <= n; m++ {
			if m == k {
				continue
			}
			next := make([]*big.Rat, len(basis)+1)
			for i := range next {
				next[i] = new(big.Rat)
			}
			for i, c := range basis {
				next[i].Sub(next[i], new(big.Rat).Mul(c, big.NewRat(int64(m), 1)))
				next[i+1].Add(next[i+1], c)
			}
			basis = next
			den.Mul(den, big.NewRat(int64(k-m), 1))
		}
		w := new(big.Rat).Quo(ratDet(M), den)
		for i, c := range basis {
			coef[i].Add(coef[i], new(big.Rat).Mul(c, w))
		}
	}
	for len(coef) > 1 && coef[len(coef)-1].Sign() == 0 {
		coef = coef[:len(coef)-1]
	}
	if len(coef) == 1 {
		return nil
	}
	l := big.NewInt(1)
	for _, c := range coef {
		g := new(big.Int).GCD(nil, nil, l, c.Denom())
		l.Mul(l, new(big.Int).Quo(c.Denom(), g))
	}
	for _, c := range coef {
		c.Mul(c, new(big.Rat).SetInt(l))
	}
	z, ok := aberthRoots(coef)
	if !ok {
		t.Fatal("exact roots did not converge")
	}
	out := make([]complex128, len(z))
	for i, v := range z {
		out[i] = v.complex()
	}
	return out
}

// requirePolesMatch fails unless got and want pair up one to one within
// rel·max(1, |want|).
func requirePolesMatch(t *testing.T, got, want []complex128, rel float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("poles %v, want %v", got, want)
	}
	used := make([]bool, len(got))
	for _, w := range want {
		best := -1
		for i, g := range got {
			if !used[i] && (best < 0 || cmplx.Abs(g-w) < cmplx.Abs(got[best]-w)) {
				best = i
			}
		}
		if cmplx.Abs(got[best]-w) > rel*math.Max(1, cmplx.Abs(w)) {
			t.Fatalf("poles %v, want %v", got, want)
		}
		used[best] = true
	}
}

func denseFromHex(t *testing.T, n int, v []string) *mat.Dense {
	t.Helper()
	return rectFromHex(t, n, n, v)
}

func rectFromHex(t *testing.T, r, c int, v []string) *mat.Dense {
	t.Helper()
	out := make([]float64, len(v))
	for i, s := range v {
		x, err := strconv.ParseFloat(s, 64)
		if err != nil {
			t.Fatal(err)
		}
		out[i] = x
	}
	return mat.NewDense(r, c, out)
}

// A pencil graded from 1e-12 to 1e8 with an algebraic state (the
// kalman-d8 PI closed loop of PC5MJF, frozen in hex). Unbalanced QZ put
// every pole inside the unit disk; the exact roots of det(sE − A) include
// 1.874 and −2.021.
func TestPolesDescriptorGradedPencil(t *testing.T) {
	A := denseFromHex(t, 7, []string{
		"-0x1.07f336827dae2p-01", "0x1.df070b89cff01p-20", "-0x1.f1ccda3c51cdap-04", "0x0p+00", "0x0p+00", "-0x1.ba7b661701d0dp-29", "-0x1.e7aabd33ea85bp-25",
		"-0x1.32d9fada56a8cp+12", "-0x1.aaaeee1f8a108p-03", "-0x1.e719aa885bf5ep+12", "0x0p+00", "0x0p+00", "-0x1.1079926b4714dp-12", "-0x1.2c4cae684b00ep-08",
		"0x1.ac4fe72f547ecp-01", "0x1.5adeaf91bfa3fp-18", "0x1.d716debf693ddp-04", "0x0p+00", "0x0p+00", "0x1.6d9f9a5cc5ba7p-30", "0x1.92f5b5ed25205p-26",
		"-0x1.9b8801ac1728bp+17", "-0x1.0e5b00ca74e0cp+00", "0x1.8e63941eb2f16p+15", "0x1.9c4f99e5ce73dp+00", "-0x1.1267fdf99d61dp+27", "-0x1.fce7dc4bea54dp-10", "-0x1.186fd28bf25c6p-05",
		"-0x1.46e10dcdd427bp-15", "0x1.1488c812c6d1fp-27", "0x1.ad869164c5988p-15", "-0x1.c9398108259bbp-28", "-0x1.c1d969d817771p+00", "0x1.09a60b0567534p-40", "0x1.24c69d2dcedep-36",
		"-0x1.3cc64e1fbdb87p-18", "0x1.4afe85c412faep-34", "0x1.40005c4c5a7bdp-01", "0x0p+00", "0x0p+00", "-0x1.ffffffffff961p-01", "0x1.d3184ff5b6b58p-39",
		"-0x1.32262486d6b31p+22", "0x1.3fe4416826438p+06", "0x1.64cf21a83b628p+21", "0x0p+00", "0x0p+00", "0x1.999999999999ap-03", "0x1p+00",
	})
	E := mat.NewDense(7, 7, nil)
	for i := range 7 {
		if i != 5 {
			E.Set(i, i, 1)
		}
	}
	sys, err := NewDescriptor(A, mat.NewDense(7, 1, nil), mat.NewDense(1, 7, nil), mat.NewDense(1, 1, nil), E, 0x1.999999999999ap-04)
	if err != nil {
		t.Fatal(err)
	}
	want := exactPencilRoots(t, A, E)
	got, err := sys.Poles()
	if err != nil {
		t.Fatal(err)
	}
	requirePolesMatch(t, got, want, 1e-8)
	stable, err := sys.IsStable()
	if err != nil || stable {
		t.Errorf("IsStable = %v, %v, want false, nil", stable, err)
	}
	tr, err := sys.timeResponsePoles()
	if err != nil {
		t.Fatal(err)
	}
	stored, err := storedGeneralizedPoles(A, E, 7)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(tr, stored) {
		t.Errorf("timeResponsePoles = %v, want stored-scaling QZ poles %v", tr, stored)
	}
}

// A well-scaled non-symmetric pencil has trivial balancing, so its poles
// are those of QZ on the stored data, bit for bit.
func TestPolesDescriptorWellScaledUnbalanced(t *testing.T) {
	A := mat.NewDense(3, 3, []float64{-1, 2, 0.5, -0.3, -2, 1, 0.7, 0.4, -3})
	E := mat.NewDense(3, 3, []float64{1, 0.2, 0, 0.1, 0.8, 0.3, 0, 0, 0})
	if _, scaled := newBalancedPencil(A, E, 3); scaled {
		t.Fatal("well-scaled pencil balanced")
	}
	sys, err := NewDescriptor(A, mat.NewDense(3, 1, nil), mat.NewDense(1, 3, nil), mat.NewDense(1, 1, nil), E, 0)
	if err != nil {
		t.Fatal(err)
	}
	got, err := sys.Poles()
	if err != nil {
		t.Fatal(err)
	}
	stored, err := storedGeneralizedPoles(A, E, 3)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(stored) {
		t.Fatalf("poles %v, want %v", got, stored)
	}
	for i := range got {
		if got[i] != stored[i] {
			t.Fatalf("poles %v, want %v", got, stored)
		}
	}
	requirePolesMatch(t, got, exactPencilRoots(t, A, E), 1e-12)
}

// Balancing that cannot be applied exactly (a scaled entry overflows or
// underflows) leaves the pole values unverified.
func TestPolesDescriptorLossyBalancing(t *testing.T) {
	A := mat.NewDense(2, 2, []float64{1, 1e300, 0x1p-1000, 0x1p-1060})
	E := mat.NewDense(2, 2, []float64{1e300, 1, 1e300, 0x1p-1000})
	bp, scaled := newBalancedPencil(A, E, 2)
	if !scaled || !bp.lossy {
		t.Fatalf("newBalancedPencil scaled %v, want a lossy balancing", scaled)
	}
	sys, err := NewDescriptor(A, mat.NewDense(2, 1, nil), mat.NewDense(1, 2, nil), mat.NewDense(1, 1, nil), E, 0)
	if err != nil {
		t.Fatal(err)
	}
	p, err := sys.Poles()
	if !errors.Is(err, ErrAccuracyUnverified) || len(p) == 0 {
		t.Errorf("Poles = %v, %v, want value + ErrAccuracyUnverified", p, err)
	}
	ny, err := sys.Nyquist([]float64{1, 10}, 0)
	if !errors.Is(err, ErrAccuracyUnverified) || ny == nil {
		t.Errorf("Nyquist = %v, %v, want value + ErrAccuracyUnverified", ny, err)
	}
	want := true
	for _, z := range p {
		if poleOnOrOutsideStabilityBoundary(z, true, poleStabilityTolerance(z)) {
			want = false
		}
	}
	if st, err := sys.IsStable(); st != want || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("IsStable = %v, %v, want verdict %v on the poles + ErrAccuracyUnverified (poles %v)", st, err, want, p)
	}
	if pd, err := sys.PolesDetail(); !errors.Is(err, ErrAccuracyUnverified) || len(pd) == 0 {
		t.Errorf("PolesDetail = %v, %v, want value + ErrAccuracyUnverified", pd, err)
	}
}

// A graded pencil (PC5MJF census grd/dsc/rotfast/3) whose dense contour
// solve finds sE − A singular at s = j by its normwise pivot test, far from
// every pole (−0.706, −1.131, −1.739, −6.99e14). Nyquist counts it through
// the closed-pencil evaluation instead of failing. The poles near the axis
// lie within their rounding (150–370) of it, so whether a closed-loop pole
// hides in their indentation is not decided: value + ErrAccuracyUnverified
// (K5S6VG).
func TestNyquistDescriptorGradedPencilContour(t *testing.T) {
	A := denseFromHex(t, 4, []string{
		"-0x1.a4dbf316930d2p+66", "0x1.03b04feccb6a9p+49", "-0x1.06d176d9dcdd3p+52", "0x1.0a1d3bc966669p+74",
		"0x1.0a1d3bc966661p+34", "-0x1.48688fdf8f7a6p+16", "0x1.4c5db7ba1839bp+19", "-0x1.5088c4a278c2ap+41",
		"0x1.03b04feccb69dp+74", "-0x1.407a9568bc809p+56", "0x1.445746aed3079p+59", "-0x1.48688fdf8f7aep+81",
		"-0x1.06d176d9dce0cp+61", "0x1.445746aed309ep+43", "-0x1.483fe21eb9635p+46", "0x1.4c5db7ba1838fp+68",
	})
	E := mat.NewDense(4, 4, []float64{0x1p+19, 0, 0, 0, 0, 0, 0, 0x1p-05, 0, 0x1p+08, 0, 0, 0, 0, 0x1p+02, 0})
	B := mat.NewDense(4, 1, []float64{0x1.991a4b4f2d7bbp+10, 0x1.35f15842a9cd9p-21, -0x1.615c7b121d58bp+07, -0x1.c21b7b94c0b9cp+03})
	C := mat.NewDense(1, 4, []float64{0x1.86a912cb395f8p+08, 0x1.6edc3f3b95256p-11, -0x1.7cd45ef09d2ccp-05, 0x1.965b0992ece22p+14})
	sys, err := NewDescriptor(A, B, C, mat.NewDense(1, 1, nil), E, 0)
	if err != nil {
		t.Fatal(err)
	}
	r, err := sys.Nyquist(nil, 0)
	if !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Nyquist error = %v", err)
	}
	if r.RHPPoles != 0 {
		t.Errorf("RHPPoles = %d, want 0", r.RHPPoles)
	}
}

// A pencil whose E is within a few ulps of singular has a pole near
// −3.4e15 beside an unstable one at 0.497 (exact roots of det(sE − A)).
// Relative to the largest pole the boundary band is ~1e8 wide, so without
// per-pole error bounds the unstable pole was taken onto the boundary and
// RHPPoles was 0 (PC5MJF census, nsdt/44); main failed the contour with a
// singular matrix.
func TestNyquistDescriptorHugePoleKeepsUnstableCount(t *testing.T) {
	A := denseFromHex(t, 2, []string{"0x1.57359eecc7f41p-02", "0x1.cd8deeddc2c18p-01", "0x0p+00", "-0x1.c460000b37748p-01"})
	E := denseFromHex(t, 2, []string{"0x1.58fe91867b331p-01", "0x0p+00", "0x0p+00", "0x1.2fa31a111c8e3p-52"})
	B := mat.NewDense(2, 1, []float64{0x1.5ac2c9d38e52bp-02, -0x1.1f15c086c9cap-03})
	C := mat.NewDense(1, 2, []float64{0x1.38bda7bae25c1p+00, 0x1.106feb95cfef8p-01})
	sys, err := NewDescriptor(A, B, C, mat.NewDense(1, 1, []float64{-0x1.3cbf4fc41146fp+00}), E, 0)
	if err != nil {
		t.Fatal(err)
	}
	r, err := sys.Nyquist(nil, 0)
	if err != nil {
		t.Fatalf("Nyquist error = %v", err)
	}
	if r.RHPPoles != 1 {
		t.Errorf("RHPPoles = %d, want 1", r.RHPPoles)
	}
}

// Cluster membership needs each pole inside the other's error bound: a huge
// pole whose bound covers a small one on the other side (an E near
// singular) is no cluster, and a pole on the boundary joins none.
func TestNyquistDescriptorClusterStraddleOverlap(t *testing.T) {
	sys, err := NewDescriptor(mat.NewDense(2, 2, []float64{-1, 2, 0, 3}), mat.NewDense(2, 1, []float64{1, 1}),
		mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 1, []float64{0}), mat.NewDense(2, 2, []float64{1, 0, 0, 0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	if !sys.IsDescriptor() {
		t.Fatal("IsDescriptor = false")
	}
	for _, tc := range []struct {
		name    string
		poles   []complex128
		errs    []float64
		cluster []int
		want    bool
	}{
		{"mutual", []complex128{-1e-3, 1e-3}, []float64{2e-3, 2e-3}, []int{-1, -1}, true},
		{"one-sided", []complex128{-1, 1e15}, []float64{1e-15, 1e17}, []int{-1, -1}, false},
		{"bridged-by-boundary-pole", []complex128{-1e-3, 0, 1e-3}, []float64{6e-4, 1e-2, 6e-4}, []int{-1, 0, -1}, false},
		{"same-side", []complex128{-1e-3, -2e-3}, []float64{1, 1}, []int{-1, -1}, false},
	} {
		bd := nyquistBoundary{continuous: true, cluster: tc.cluster, errs: tc.errs}
		if got := descriptorClusterStraddles(sys, tc.poles, bd); got != tc.want {
			t.Errorf("%s: descriptorClusterStraddles = %v, want %v", tc.name, got, tc.want)
		}
	}
}

// A split cluster near 1 (bounds far above its spread) widens to its
// diameter; a pole of small bound inside the spread joins it (the census
// cell sing/lit/matched-hid/312: true error 1.1e-4 against a bound of
// 1e-6); a pole inside a member's bound but beyond the spread, and an
// isolated pole, keep their own bounds.
func TestNyquistDescriptorWidenClusterErrors(t *testing.T) {
	poles := []complex128{0.998, 0.999, 0.9995, 1.9, -5}
	errs := []float64{100, 100, 1e-6, 1e-9, 1e-12}
	got := widenClusterErrors(poles, errs)
	want := []float64{100, 100, 0.0015, 1e-9, 1e-12}
	for i := range want {
		if math.Abs(got[i]-want[i]) > 1e-12*max(1, want[i]) {
			t.Errorf("pole %v: widened bound %g, want %g", poles[i], got[i], want[i])
		}
	}
	if errs[2] != 1e-6 {
		t.Errorf("errs modified: %v", errs)
	}
}

// A PI loop around a descriptor plant with near-defective hidden modes at
// z ≈ 1 (dt 0.001): QZ splits the modes into a cluster whose first-order
// bounds exceed its spread, and one member near the unit circle came back
// with a bound of 1e-6 against a true error of 1.1e-4, three times its
// distance to the circle (PC5MJF calibration, ho amd64
// loop/tp/sing/lit/matched-hid/312-unobs-true). Every exact root of
// det(zE − A) (census oracle, rounded to float64) must lie within the
// Nyquist bound of a distinct pole.
func TestNyquistDescriptorPoleErrorsCoverSplitCluster(t *testing.T) {
	A := mat.NewDense(8, 8, []float64{
		-0x1.b723bf25cf43ep-04, 0x1.578021c766e87p-03, -0x1.343774de16aeap-07, 0x1.f6db5d782036fp-04, -0x1.6ea040c536edp-01, -0x1.f66638c5060cbp-03, -0x1.870cfaaeecfb1p-03, -0x1.19bd84aabc097p-04,
		-0x1.da879b81ab5adp-01, 0x1.908f393c8cccp-01, -0x1.11e7d4e891ddcp+00, 0x1.7e6a4940ac419p-01, -0x1.41e7a76ae17f4p-02, 0x1.3effe402a1174p-01, -0x1.207fe52b47678p+00, 0x1.3de85dbd88f53p-04,
		0x1.81874914351c5p-01, 0x1.057bcdb2a74bap-01, 0x1.74556d83f0e4ap+00, 0x1.9c4e18ab60c47p-02, 0x1.78740b16c38bp-02, 0x1.efb59a161cdd1p-02, -0x1.73804fcc9e073p-03, -0x1.0ba7ce29e97f8p-04,
		-0x1.0606900448fb2p-03, 0x1.10a74e0285d77p-02, 0x1.7c0b2c5c5d381p-02, 0x1.f69f7862348abp-01, -0x1.79a0efbdf3badp-03, -0x1.2acc38a21e8cp-03, 0x1.2e7794e93c7b6p-01, 0x1.b3d6442f6ab5ep-03,
		0x1.7b5c92fe68e5ep-01, -0x1.f966d4c869bfap+00, -0x1.9e51f6ee5c485p+00, -0x1.2077432baff9fp+00, 0x1.2ba832198577bp+01, -0x1.7d8ca6d032aadp-01, 0x1.89c602f915a6p-05, 0x1.1bb3b58bc2a76p-06,
		0x1.84eba48e6579fp-03, -0x1.7c83b00b3b9c9p-01, -0x1.15a935e7c785p-01, -0x1.0084587162833p-01, 0x1.fe65fbe7ce33dp-02, 0x1.15aef59dd1b9dp-01, -0x1.4b09168ad7b42p-03, -0x1.dd00972b7c188p-05,
		-0x1.8baf06c0471e8p-33, 0x1.ba07767d6ba15p-32, 0x1.b9f8b7866983bp-32, 0x1.3c1b2e1bf00aap-33, -0x1.4de05cffbf039p-32, 0x1.71be1e61e4c39p-35, -0x1.3e777a531b538p+00, -0x1.680b0af2f511bp-04,
		0x1.9f20234d1613fp-42, -0x1.cfbf87fa7cf7ap-41, -0x1.cfb00f880b6fp-41, -0x1.4ba3532d7b971p-42, 0x1.5e480803feefap-41, -0x1.83e8ee349bbd5p-44, 0x1.0624dd2f1a9fcp-11, 0x1p+00,
	})
	E := mat.NewDense(8, 8, []float64{
		0x1p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00,
		0x0p+00, 0x1p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00,
		0x0p+00, 0x0p+00, 0x1p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00,
		0x0p+00, 0x0p+00, 0x0p+00, 0x1p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00,
		0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x1p+00, 0x0p+00, 0x0p+00, 0x0p+00,
		0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x1p+00, 0x0p+00, 0x0p+00,
		0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00,
		0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x1p+00,
	})
	B := mat.NewDense(8, 1, []float64{
		0x1.90a639a3bdf1dp-02,
		-0x1.c414c96c7bb42p-02,
		0x1.7c9eb6eb0c563p-02,
		-0x1.35e431de0cb0ep+00,
		-0x1.93705ddf70c94p-04,
		0x1.53293763fddccp-02,
		0x1p-01,
		0x0p+00,
	})
	C := mat.NewDense(1, 8, []float64{
		0x1.95656279478f7p-32, -0x1.c4e10aca9e09dp-31, -0x1.c4d1ef2adb2a6p-31, -0x1.43dd7f3a6ab18p-32, 0x1.561257d3e6f6p-31, -0x1.7ad1789f6016ep-34, 0x1p-01, -0x0p+00,
	})
	D := mat.NewDense(1, 1, []float64{
		0x0p+00,
	})
	sys, err := NewDescriptor(A, B, C, D, E, 0.001)
	if err != nil {
		t.Fatal(err)
	}
	poles, err := sys.Poles()
	if poles == nil {
		t.Fatalf("Poles error = %v", err)
	}
	errs := nyquistPoleErrors(sys, poles)
	used := make([]bool, len(poles))
	exact := []complex128{
		0x1.ff4efdd5c1e67p-01, 0x1.fee62da410d2ap-01, 0x1.ffa6f1449ed6p-01, 0x1.ffcbfc9bae128p-01, 0x1.ffece9a0e6e15p-01,
		complex(0x1.ffd59727d037p-01, 0x1.051f893e0f2e1p-10), complex(0x1.ffd59727d037p-01, -0x1.051f893e0f2e1p-10),
	}
	for _, z := range exact {
		best := -1
		for i, p := range poles {
			if !used[i] && (best < 0 || cmplx.Abs(p-z) < cmplx.Abs(poles[best]-z)) {
				best = i
			}
		}
		if best < 0 {
			t.Fatalf("exact root %v has no pole in %v", z, poles)
		}
		used[best] = true
		if d := cmplx.Abs(poles[best] - z); errs[best] < d {
			t.Errorf("exact root %v: pole %v bound %g < error %g", z, poles[best], errs[best], d)
		}
	}
}

// A graded pencil whose E is close to singular: QZ leaves the finite pole
// 394 ulps from the exact root −0x1.110acca9e28cdp+00 of det(sE − A), 44
// times the first-order bound at the QR unit 2n·eps. The bound at the
// backward error Poles accepts, 64(n+5)·eps, covers it (PC5MJF calibration,
// grd/nsd/106).
func TestNyquistDescriptorPoleErrorsCoverGradedPencil(t *testing.T) {
	A := denseFromHex(t, 2, []string{"0x1.fe2506114eb24p+10", "0x1.c8ea35c70801cp-09", "0x1.3ca43eefd7dadp+25", "-0x1.d59050f1a326fp+05"})
	E := denseFromHex(t, 2, []string{"0x1.f192b01718618p+09", "-0x1.791530149e3d7p-10", "-0x1.2469136ff0886p+25", "0x1.bb33fcd0dc0dcp+05"})
	B := mat.NewDense(2, 1, []float64{-0x1.cdd13197896c6p-11, 0x1.45d1694da821dp+04})
	C := mat.NewDense(1, 2, []float64{-0x1.be4474e46540fp+16, 0x1.0ae235bd73ba2p-03})
	sys, err := NewDescriptor(A, B, C, mat.NewDense(1, 1, []float64{0x1.b98e822841c58p-02}), E, 0)
	if err != nil {
		t.Fatal(err)
	}
	poles, err := sys.Poles()
	if err != nil {
		t.Fatalf("Poles error = %v", err)
	}
	exact := complex(-0x1.110acca9e28cdp+00, 0)
	errs := descriptorPoleErrors(sys.A, sys.E, poles)
	found := false
	for i, p := range poles {
		if cmplx.Abs(p-exact) > 1e-6 {
			continue
		}
		found = true
		if d := cmplx.Abs(p - exact); errs[i] < d {
			t.Errorf("pole %v: bound %g < error %g", p, errs[i], d)
		}
	}
	if !found {
		t.Fatalf("Poles = %v, want one near %v", poles, exact)
	}
}

// The rank-one dominated pencil of TestPolesDescriptorBalancedBackwardStable
// (entries to 2^71): its pole bounds are taken in the DGGBAL-balanced
// coordinates, where they stay near 1e3, not in the stored ones, where the
// condition numbers of the slow poles push them past 1e9 and would put
// every pole inside the boundary band.
func TestNyquistDescriptorPoleErrorsBalancedCoordinates(t *testing.T) {
	A := denseFromHex(t, 3, []string{
		"0x1.a749d0f8e09ap+59", "0x1.1334e8ca6024dp+71", "-0x1.9a46e0d24a874p+61",
		"-0x1.1bef3ed2c4a1ap+50", "-0x1.7135340b6e9ebp+61", "0x1.1334e8ca60258p+52",
		"-0x1.b4b66432f0066p+37", "-0x1.1bef3ed2c4a55p+49", "0x1.a749d0f8e0973p+39",
	})
	E := mat.NewDense(3, 3, []float64{0, 0, 0x1p+14, 0, 0x1p+13, 0, 0x1p-10, 0, 0})
	sys, err := NewDescriptor(A, mat.NewDense(3, 1, nil), mat.NewDense(1, 3, nil), mat.NewDense(1, 1, nil), E, 0)
	if err != nil {
		t.Fatal(err)
	}
	poles, err := sys.Poles()
	if err != nil || len(poles) != 3 {
		t.Fatalf("Poles = %v, %v", poles, err)
	}
	for i, e := range descriptorPoleErrors(A, E, poles) {
		if !(e <= 1e5) {
			t.Errorf("pole %v: bound %g, want ≤ 1e5 (balanced coordinates)", poles[i], e)
		}
	}
}

// A discrete pencil with singular E and near-defective hidden modes: the
// exact roots of det(zE − A) put two pairs outside the unit circle
// (|z| − 1 = 0.0144, 0.0515), while Poles (rank decision on E, QZ of the
// deflated block) returns a pair and a real pole outside. The nine poles,
// 0.03 from the exact roots, have error bounds near 150 that overlap: one
// split cluster straddling the unit circle. Nyquist must not return
// RHPPoles 3 with nil (PC5MJF census, ho sing/matched-hid/6-unc-true).
func TestNyquistDescriptorClusterStraddleUnverified(t *testing.T) {
	A := mat.NewDense(11, 11, []float64{
		0x1.1bd869208e5bp+09, 0x1.b15afb0abc445p+10, 0x1.969668277d71cp+08, 0x1.73691d5d6fbap+09, -0x1.17ea22287f28ep+11, 0x1.36d9db3e05747p+10, -0x1.20baab2bf1ccbp+10, 0x1.2ae304eb46529p+10, -0x1.7c7ca9b25acbbp+06, 0, 0,
		-0x1.301ccbf3603bp+08, -0x1.4795ff92bbc49p+09, -0x1.05f7e3cc3a533p+08, -0x1.e54e76552c688p+07, 0x1.7e5d92c5a896fp+09, -0x1.00e9e35c620f8p+09, 0x1.88dd2b2faa858p+08, -0x1.2b2582c6826f6p+09, -0x1.b6cf0d5322b46p+05, 0, 0,
		-0x1.2db317aeb8825p+10, -0x1.c3d62504ab114p+11, -0x1.b79a660f7c0dp+09, -0x1.803a3a1793d52p+10, 0x1.2256bf62b9707p+12, -0x1.455941508669p+11, 0x1.2b9815b8bce84p+11, -0x1.3d143de0c6b54p+11, 0x1.60da19a26d61p+07, 0, 0,
		-0x1.02d87d6cf376ap+11, -0x1.1ad5c8e2b509dp+11, -0x1.0abffbfd2ca14p+11, -0x1.a917ea3fc7d3ap+08, 0x1.a8d8f2d9c5711p+10, -0x1.19b727d7ed4b8p+11, 0x1.a354843ee6c69p+09, -0x1.ccb25e6ae1c12p+11, -0x1.312ba8ce176ebp+10, 0, 0,
		-0x1.89d0d8b71d456p+10, -0x1.02bf8dcbc876ap+11, -0x1.87ceb69cc12e6p+10, -0x1.0408e3bc6a9c4p+09, 0x1.ce8908000f892p+10, -0x1.dddbdb9227e57p+10, 0x1.d068a17e2638bp+09, -0x1.65bf86d1819eap+11, -0x1.8d06d832bd435p+09, 0, 0,
		-0x1.84be82b1d052fp+08, -0x1.8071563bf85c1p+10, -0x1.c156aa548a171p+07, -0x1.60e5178b195bep+09, 0x1.05586328305fap+11, -0x1.05a81af6eeaap+10, 0x1.0e7841440a37p+10, -0x1.b76dd3dd402e8p+09, 0x1.9280563b48d4dp+07, 0, 0,
		0x1.1868889849567p+11, 0x1.90575f2ed19c2p+11, 0x1.121cfe2c1f6fap+11, 0x1.ba070cc7712cfp+09, -0x1.7bcf614c7674cp+11, 0x1.660388e5bdc76p+11, -0x1.7f81c43dc7188p+10, 0x1.016f1971424e5p+12, 0x1.01b746279d1cep+10, 0, 0,
		0x1.540bea3619e5bp+10, 0x1.a4d4541ad1e95p+11, 0x1.13942d5de52e4p+10, 0x1.4db5088b0d03bp+10, -0x1.00f66e6fe9b6ep+12, 0x1.3d3cbc06986c2p+11, -0x1.084df3c7a67e7p+11, 0x1.567f4893cc4e1p+11, 0x1.2cb6e72bd7f91p+06, 0, 0,
		-0x1.90ec607230db9p+10, -0x1.47b013e1bd8bep+11, -0x1.7abd4828f878fp+10, -0x1.987f4d03d79e1p+09, 0x1.5178b41fc42eep+11, -0x1.174db671dfb87p+11, 0x1.572c6188f224dp+10, -0x1.774dc9ce483bep+11, -0x1.3067aac8f3ec4p+09, 0, 0,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0x1p+00, 0,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x1p+00,
	})
	E := mat.NewDense(11, 11, []float64{
		0x1p+00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
		0, 0x1p+00, 0, 0, 0, 0, 0, 0, 0, 0, 0,
		0, 0, 0x1p+00, 0, 0, 0, 0, 0, 0, 0, 0,
		0, 0, 0, 0x1p+00, 0, 0, 0, 0, 0, 0, 0,
		0, 0, 0, 0, 0x1p+00, 0, 0, 0, 0, 0, 0,
		0, 0, 0, 0, 0, 0x1p+00, 0, 0, 0, 0, 0,
		0, 0, 0, 0, 0, 0, 0x1p+00, 0, 0, 0, 0,
		0, 0, 0, 0, 0, 0, 0, 0x1p+00, 0, 0, 0,
		0, 0, 0, 0, 0, 0, 0, 0, 0x1p+00, 0, 0,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x1p+00,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	})
	B := mat.NewDense(11, 1, []float64{
		0x1.e2342a14ceb4dp-62,
		-0x1.9d48cae0916cdp-61,
		-0x1.145d2368741f5p-60,
		0x1.76ba175e3d618p-63,
		-0x1.a4b97ed642343p-61,
		-0x1.7b0ba839fa47fp-60,
		0x1.2d1d73345ee43p-64,
		0x1.4b734dd479506p-60,
		0x1.037600c9d500ep-62,
		0x1p+00,
		0x1.8p-01,
	})
	C := mat.NewDense(1, 11, []float64{
		-0x1.88690ba1472d8p+00, -0x1.99e74b92f33dep+00, -0x1.818bcd68b86bfp-01, -0x1.ee67fe3e8546cp-01, 0x1.6877d82b930d6p-05, 0x1.2b2e00074e808p+00, -0x1.c2dfda486d85ap-01, 0x1.d5e35d04d0a7cp+00, -0x1.05ea486a868e5p+00, 0x1.8p-01, 0x1.4p+00,
	})
	D := mat.NewDense(1, 1, []float64{
		0,
	})
	sys, err := NewDescriptor(A, B, C, D, E, 0.01)
	if err != nil {
		t.Fatal(err)
	}
	r, err := sys.Nyquist(nil, 0)
	if r == nil {
		t.Fatalf("Nyquist error = %v", err)
	}
	if r.RHPPoles != 4 && !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("RHPPoles = %d with err %v, want 4 or ErrAccuracyUnverified", r.RHPPoles, err)
	}
}

// A discrete loop with a cluster of seven poles near 1 and one row of
// 1e-14 couplings: DGGBAL scales that row by 2^40, and QZ on the balanced
// pencil spreads the cluster to 3e-2, past the unit circle. exact holds
// the roots of det(zE − A) (census oracle, Aberth at 256+ bits). The stored
// poles are backward stable in both scalings and are kept (PC5MJF census,
// matched-hid/287 PI loop).
func TestPolesDescriptorClusterKeepsStoredScaling(t *testing.T) {
	A := denseFromHex(t, 7, []string{
		"0x1.81adbfb84a0f5p+05", "-0x1.8c161064b4c0cp+05", "0x1.84071ef5663a4p+06", "0x1.19384a85396bfp+04", "-0x1.57af17acee8bap+04", "-0x1.adc3debdcd83ap+04", "-0x1.0312e797b39a7p-06",
		"0x1.1821646327b09p+08", "-0x1.202799fbef60bp+08", "0x1.147d89e1ec8ap+09", "0x1.a7a00e3d58edbp+06", "-0x1.e70da1e8678d2p+06", "-0x1.3957b01c466d2p+07", "-0x1.01214bd517008p-04",
		"0x1.93f4ef34f9322p+04", "-0x1.7a5e23cda61f5p+04", "0x1.ba2071d592b32p+05", "0x1.2871eec66051ap+03", "-0x1.acea9acb225e3p+03", "-0x1.c92d1a452b335p+03", "0x1.82d6afabf550cp-06",
		"-0x1.580ad39ae43a3p+06", "0x1.64ab68fc4c9c4p+06", "-0x1.549a90d3bb541p+07", "-0x1.08edb6b7f674p+05", "0x1.3e0e102550e0cp+05", "0x1.810df3324ae6ep+05", "-0x1.0792e5a96f186p-02",
		"-0x1.cc68085a907bfp+03", "0x1.141b805ee6248p+04", "-0x1.ca07135202ff5p+04", "-0x1.a5b79e9a8cfccp+02", "0x1.c32246113bf51p+02", "0x1.0211fe82ea754p+03", "0x1.1e3c223254fb1p-04",
		"-0x1.07dc93e024fffp+07", "0x1.117bb45884246p+07", "-0x1.099329ae0d1dap+08", "-0x1.b876c59e814ccp+05", "0x1.017f3fd1cfd76p+06", "0x1.2abd1239a53b3p+06", "-0x1.5990c729e86cbp-03",
		"-0x1.61b61eaa3db04p-45", "-0x1.6664a7e840941p-42", "-0x1.3f160377960acp-43", "0x1.48c798a0761dbp-46", "0x1.e7a3e27610161p-45", "-0x1.40e6b3ac54b83p-46", "0x1p+00",
	})
	E := mat.NewDense(7, 7, nil)
	for _, v := range [][3]int{{0, 2, 2}, {1, 5, 4}, {2, 1, 2}, {3, 3, 2}, {4, 0, 2}, {5, 4, 2}, {6, 6, 1}} {
		E.Set(v[0], v[1], float64(v[2]))
	}
	sys, err := NewDescriptor(A, mat.NewDense(7, 1, nil), mat.NewDense(1, 7, nil), mat.NewDense(1, 1, nil), E, 0.01)
	if err != nil {
		t.Fatal(err)
	}
	got, err := sys.Poles()
	if err != nil {
		t.Fatal(err)
	}
	exact := []complex128{0.9800533721123101, 0.9973056610293543, 0.9993327153930702,
		complex(0.9869747154105626, 0.014912523807017417), complex(0.9869747154105626, -0.014912523807017417),
		complex(0.9981379992723031, 0.0052908607965560525), complex(0.9981379992723031, -0.0052908607965560525)}
	requirePolesMatch(t, got, exact, 5e-3)
}

// A rank-one dominated pencil (entries to 2^71) whose two slow poles hang
// on cancellation: QZ on the stored pencil misses them by 4e3, beyond its
// backward error; the balanced poles are backward stable and replace them
// (PC5MJF census, nse-rot/1518 graded).
func TestPolesDescriptorBalancedBackwardStable(t *testing.T) {
	A := denseFromHex(t, 3, []string{
		"0x1.a749d0f8e09ap+59", "0x1.1334e8ca6024dp+71", "-0x1.9a46e0d24a874p+61",
		"-0x1.1bef3ed2c4a1ap+50", "-0x1.7135340b6e9ebp+61", "0x1.1334e8ca60258p+52",
		"-0x1.b4b66432f0066p+37", "-0x1.1bef3ed2c4a55p+49", "0x1.a749d0f8e0973p+39",
	})
	E := mat.NewDense(3, 3, []float64{0, 0, 0x1p+14, 0, 0x1p+13, 0, 0x1p-10, 0, 0})
	sys, err := NewDescriptor(A, mat.NewDense(3, 1, nil), mat.NewDense(1, 3, nil), mat.NewDense(1, 1, nil), E, 0)
	if err != nil {
		t.Fatal(err)
	}
	got, err := sys.Poles()
	if err != nil {
		t.Fatal(err)
	}
	bp, ok := newBalancedPencil(A, E, 3)
	if !ok || bp.lossy {
		t.Fatal("pencil not balanced")
	}
	stored, err := storedGeneralizedPoles(A, E, 3)
	if err != nil {
		t.Fatal(err)
	}
	if eta := bp.backwardError(stored); !(eta > bp.tol) {
		t.Fatalf("stored poles backward error %g within %g; the case no longer tests the switch", eta, bp.tol)
	}
	if eta := bp.backwardError(got); !(eta <= bp.tol) || len(got) != 3 {
		t.Errorf("Poles %v: backward error %g, want ≤ %g", got, eta, bp.tol)
	}
}

// BenchmarkDescriptorPoles_Graded_N40 is the N40 index-1 pencil with rows
// and columns scaled by powers of two up to 2^±20, which DGGBAL undoes.
func BenchmarkDescriptorPoles_Graded_N40(b *testing.B) {
	sys := benchSingularDescriptor(b, 30, []int{1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
	n, _, _ := sys.Dims()
	rng := rand.New(rand.NewPCG(3, 4))
	l, r := make([]int, n), make([]int, n)
	for i := range n {
		l[i], r[i] = rng.IntN(41)-20, rng.IntN(41)-20
	}
	for _, m := range []*mat.Dense{sys.A, sys.E} {
		for i := range n {
			for j := range n {
				m.Set(i, j, math.Ldexp(m.At(i, j), l[i]+r[j]))
			}
		}
	}
	benchDescriptorPoles(b, sys)
}

// A PI loop on a graded descriptor plant (PC5MJF census
// loop/pt/dsc/planted/10) whose poles QZ certifies in neither scaling: the
// stored-scaling set misplaces four slow poles, the balanced set matches the
// exact roots of det(sE − A) but its backward error exceeds the bar. Poles
// returns the balanced set with ErrAccuracyUnverified, and IsStable,
// PolesDetail and Nyquist their results on them (stable, no unstable pole)
// with ErrAccuracyUnverified.
func TestPolesDescriptorUnverifiedKeepsValue(t *testing.T) {
	A := denseFromHex(t, 7, []string{
		"0x1.2f40a9fe33a2ap+47", "-0x1.3043a7e4af518p+47", "0x1.829ee67c861e8p+48", "0x1.016c3a1300f46p+49", "-0x1.cc4507f7b7d49p+45", "-0x1.4b32d913315f6p+48", "0x1.834e3369f91b2p+45",
		"0x1.1390591ff6acfp+40", "0x1.0a2cb538ad3ecp+41", "0x1.5f51e9dea7cbfp+41", "-0x1.c5a0643bc434p+45", "-0x1.a23e8d5136334p+38", "-0x1.2cf55031c677ep+41", "0x1.5ff13545845a8p+38",
		"-0x1.0aafe487239cp-07", "-0x1.8aa9f1769afcap-02", "-0x1.8a890bdf689e7p-03", "-0x1.791cf45229559p-02", "0x1.d5b1255d29dcap-06", "-0x1.4773df5251768p-01", "-0x1.8b3bef7d63857p-06",
		"-0x1.12c241bb8ebc9p-02", "0x1.9ddd05fe58bf4p-03", "0x1.81d7e2588a819p-01", "0x1.852dc90296dep+01", "-0x1.3d4ba20812b88p-01", "0x1.83ccab8361517p+01", "0x1.8286d5093966p-04",
		"-0x1.93aad02199204p-05", "-0x1.ab4ae9184cb9ap+00", "-0x1.ce2bd6e70e8aap+00", "0x1.94d0fe7a444bcp+03", "0x1.8ffa0cd25054ap-03", "0x1.11fe53a4c6ac2p+02", "-0x1.433816595ee21p-04",
		"-0x1.3a99e27597deep+02", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "-0x0p+00",
		"0x1.4161bdd4b41cdp-02", "0x1.366e72d3748efp-01", "0x1.99bbdeee99fbap-01", "0x1.10cfe8d522652p+00", "-0x1.e7c9263c4109p-04", "-0x1.5eff9ee5d66dp-01", "0x0p+00",
	})
	E := denseFromHex(t, 7, []string{
		"0x0p+00", "0x1p+01", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x1p+03", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p+01", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p-01", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x1p+01", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x1p+03", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p+00",
	})
	sys, err := NewDescriptor(A, mat.NewDense(7, 1, nil), mat.NewDense(1, 7, nil), mat.NewDense(1, 1, nil), E, 0)
	if err != nil {
		t.Fatal(err)
	}
	p, err := sys.Poles()
	if !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Poles error = %v, want ErrAccuracyUnverified", err)
	}
	requirePolesMatch(t, p, []complex128{
		-0.06344642929738058, -0.6144552963777963, complex(-0.5398364496884406, 0.6089681595423463),
		complex(-0.5398364496884406, -0.6089681595423463), -2.4143129088541504, -6741236026708.178, -84687537016207.9,
	}, 1e-7)
	st, err := sys.IsStable()
	if !st || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("IsStable = %v, %v, want true + ErrAccuracyUnverified", st, err)
	}
	pd, err := sys.PolesDetail()
	if len(pd) != 7 || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("PolesDetail = %v, %v, want 7 poles + ErrAccuracyUnverified", pd, err)
	}
	r, err := sys.Nyquist(nil, 0)
	if r == nil || r.RHPPoles != 0 || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("Nyquist = %+v, %v, want RHPPoles 0 + ErrAccuracyUnverified", r, err)
	}
}

// A graded copy (2^±24 diagonal scaling) of a pencil with exact poles
// 0.782, −0.236, −1.720 and one in-floor infinite eigenvalue (PC5MJF census
// grd/nsd/13). QZ in the stored scaling returns two misplaced poles that are
// not backward stable; the balanced pencil, its rank floor measured there,
// finds the three exact poles backward stable, and Poles returns them with
// nil (MV6EDX: a balanced set of another count is not refused).
func TestPolesDescriptorGradedBalancedCountReplacesStored(t *testing.T) {
	A := denseFromHex(t, 4, []string{
		"-0x1.738db350a331ep+27", "-0x1.146eb14b2a97ep-08", "0x1.1963da788605dp+15", "-0x1.bd06324c48e6bp+14",
		"-0x1.bce52a0ab2f6cp-01", "-0x1.f02c9e9cc45b3p-30", "0x1.a3eef3a5aa8abp-10", "-0x1.f27413189f967p-16",
		"0x1.b37f4e3e3183cp+27", "0x1.5ab841c6a49ccp+00", "0x1.09b21cdac911fp+19", "-0x1.0d9131a67329cp+17",
		"-0x1.2ac188a018c4p+46", "-0x1.52adffe0fbd7dp+15", "-0x1.ebc0b18136bf6p+36", "-0x1.2e2ef54780a27p+34",
	})
	E := denseFromHex(t, 4, []string{
		"0x1.1b3aecfeefb07p+25", "-0x1.7ba6853f3e964p-06", "0x1.129898fc2ed84p+18", "-0x1.3b1f643c2cc37p+14",
		"-0x1.5a4d6dee4961fp-01", "0x1.ef750af78e561p-32", "0x1.f53a0bf8d6568p-11", "0x1.af7d3e48bf3e9p-15",
		"-0x1.790ce6311d4cfp+27", "-0x1.0b0b4d4007d7ep-03", "0x1.7bd0f3bcc199p+18", "0x1.1b4b4b92444b1p+19",
		"0x1.5f075f3235efcp+45", "-0x1.01091772a7246p+15", "-0x1.188a66dcd26dap+36", "-0x1.9ab410890317bp+30",
	})
	sys, err := NewDescriptor(A, mat.NewDense(4, 1, nil), mat.NewDense(1, 4, nil), mat.NewDense(1, 1, nil), E, 0)
	if err != nil {
		t.Fatal(err)
	}
	p, err := sys.Poles()
	if err != nil {
		t.Fatalf("Poles = %v, %v, want nil error", p, err)
	}
	requirePolesMatch(t, p, []complex128{0.7823228917797787, -0.23629375202783787, -1.7200908719174939}, 1e-9)
}

// A discrete graded descriptor plant (PC5MJF census
// grd/dsc/matched-hid/0-unobs-false) whose poles are certified but where the
// dense solve of the contour finds the pencil singular at a point near a
// pole: the closed-pencil fallback evaluates that point unverified, so
// Nyquist returns its counts with ErrAccuracyUnverified, not nil.
func TestNyquistDescriptorFallbackPointUnverified(t *testing.T) {
	A := denseFromHex(t, 8, []string{
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "-0x1.05eb7a97b6ab9p-09", "0x1.ff9052fe2a4ep-41", "0x0p+00",
		"0x0p+00", "0x1.ff13931a58f8bp+08", "0x1.9189b95227015p+18", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "-0x1.4bcafaf916ef1p-18", "0x1.ff78b337dd8cdp+01", "0x1.f40062fb061f2p+37", "0x1.ffc8297f1527p-14", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1.ff9052fe2a4ep+01", "0x1.05eb7a97b6ab9p-49", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x1.ff78b337dd8cdp+01", "0x1.4bcafaf916ef1p-02", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x1.ff58ac09fd20ap-01", "0x1.45d6198d02932p+02", "0x1.ff89c98d2c7c6p+11", "0x1.8ad6750567127p+07", "0x1p+03", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x1.e3606bfa3cd58p-03", "0x1.767364ccffc9ap-10", "0x1.0258821838e78p+11", "-0x1.21f7808c82ecp-06", "0x1.4c5199052dbdp+00", "0x1.57577cbc64451p+26", "0x1.4b79a732176b6p-13", "0x1.ff215373702f3p+01",
		"0x0p+00", "-0x1.9189b95227015p-50", "0x1.ff13931a58f8bp-20", "0x1.8ad6750567127p-22", "0x1p-26", "0x0p+00", "0x0p+00", "0x0p+00",
	})
	E := denseFromHex(t, 8, []string{
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p-40", "0x0p+00",
		"0x0p+00", "0x1p+09", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p+02", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p+02", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x1p+02", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x1p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p+02",
		"0x0p+00", "0x0p+00", "0x1p-19", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
	})
	B := rectFromHex(t, 8, 1, []string{"0x1.b0973a842b081p-83", "0x0p+00", "0x1.b0973a842b081p-58", "0x0p+00", "0x0p+00", "0x0p+00", "0x1.92d147cff11f4p+07", "0x0p+00"})
	C := rectFromHex(t, 1, 8, []string{"0x1.54e182d50cp-22", "0x1.45d6198d02932p-06", "0x1.ff89c98d2c7c6p+03", "0x1.8ad6750567127p-01", "0x1p-05", "0x0p+00", "0x0p+00", "0x0p+00"})
	sys, err := NewDescriptor(A, B, C, mat.NewDense(1, 1, nil), E, 0.001)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := sys.Poles(); err != nil {
		t.Fatalf("Poles error = %v, want nil", err)
	}
	r, err := sys.Nyquist(nil, 0)
	if r == nil || r.RHPPoles != 0 || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("Nyquist = %+v, %v, want RHPPoles 0 + ErrAccuracyUnverified", r, err)
	}
}

// A PI loop on a graded descriptor plant (PC5MJF census
// loop/tp/dsc/planted/76, all exact poles stable) whose poles QZ certifies
// in neither scaling: the stored-scaling set puts a pole in the right half
// plane, the balanced set (returned by Poles with ErrAccuracyUnverified)
// does not. Nyquist counts the poles of Poles, RHPPoles 0, with
// ErrAccuracyUnverified, not the stored-scaling poles.
func TestNyquistDescriptorCountsUnverifiedPoles(t *testing.T) {
	A := denseFromHex(t, 7, []string{
		"0x1.b09274d24979cp+03", "0x1.3233e9d86975ep-01", "-0x1.52799872caca2p-01", "-0x1.f876f73e9dddep-02", "0x1.a4d15ef78702ep-03", "-0x1.25d4bc8514ad3p+00", "-0x1.bdbeed68eb8a1p+04",
		"0x0p+00", "-0x1.f4e9a241c9f62p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "-0x0p+00",
		"0x1.40d555a3dace9p+54", "-0x1.eafb6b02d80e2p+50", "-0x1.dbc4caefaa1e3p+52", "0x1.91608760f3ea7p+48", "0x1.381d888b0dc78p+48", "-0x1.b3dc914ecc45bp+50", "-0x1.4a9aa781e58cap+55",
		"0x1.0a66712286ccp+06", "-0x1.178af5b3d3324p+03", "-0x1.b362d0dcb413bp+01", "0x1.55127897e24f8p-01", "0x1.243961acfbdb2p+00", "-0x1.1e72d8663a1f3p+03", "-0x1.3588dbedb4392p+07",
		"-0x1.7f367dd694216p+03", "0x1.3a39dd5dc44c2p+00", "0x1.36cf77c2c5001p-01", "0x1.ce6601381fdffp-03", "-0x1.3ff8d22790878p-03", "0x1.bed54840dcd9ep-01", "0x1.52ed159849ae5p+04",
		"-0x1.7a848c479a68fp+05", "0x1.4449788b19916p+01", "0x1.12c5faeb8fc25p+00", "-0x1.4e5e61fccae58p-01", "-0x1.0f0d1d4625aa3p-01", "0x1.6173730fa95e4p+01", "0x1.54f627fb0add7p+05",
		"-0x1.bf3981298aed5p+02", "0x1.5633944e6c59cp-01", "0x1.5df0ae45bc748p-02", "-0x1.17bfc86e7bd2cp-03", "-0x1.b3127e076907dp-04", "0x1.2fc8b102d8108p-01", "0x0p+00",
	})
	E := denseFromHex(t, 7, []string{
		"0x0p+00", "0x0p+00", "0x0p+00", "0x1p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x1p+03", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x1p+03", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p+03", "0x0p+00",
		"0x1p+03", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p-03", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p+00",
	})
	B := rectFromHex(t, 7, 1, []string{"-0x1.921a225eb16bcp-01", "0x0p+00", "-0x1.2a3beec8b4aa6p+50", "-0x1.173a40caf87b6p+02", "0x1.31bdc4cf2ca76p-01", "0x1.3393d25375d8cp+00", "0x0p+00"})
	C := rectFromHex(t, 1, 7, []string{"-0x1.bf3981298aed5p+02", "0x1.5633944e6c59cp-01", "0x1.5df0ae45bc748p-02", "-0x1.17bfc86e7bd2cp-03", "-0x1.b3127e076907dp-04", "0x1.2fc8b102d8108p-01", "-0x0p+00"})
	sys, err := NewDescriptor(A, B, C, mat.NewDense(1, 1, nil), E, 0)
	if err != nil {
		t.Fatal(err)
	}
	r, err := sys.Nyquist(nil, 0)
	if r == nil || r.RHPPoles != 0 || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("Nyquist = %+v, %v, want RHPPoles 0 + ErrAccuracyUnverified", r, err)
	}
}

// A graded discrete descriptor plant with near-defective hidden modes
// (PC5MJF census grd/dsc/matched-hid/2-unobs-true): its eight finite
// exact poles lie inside the unit circle, but the rank decision on E keeps
// one pole, 1.0089, whose error bound (4.6) reaches far past the circle
// while QZ of the whole pencil finds eight finite eigenvalues. The balanced
// pencil, its rank floor measured there, has the eight poles backward
// stable (MV6EDX). The cluster near 1 is near defective, so its computed
// poles depend on the rounding of the build: a -race build puts two just
// outside the circle (on main its one pole already differs from the plain
// build's, 0x1.0246dc1de8defp+00 vs 0x1.0246dc1dea798p+00). Each verdict is
// that of a pencil within the rounding of the data, so Nyquist may count
// either; with nil its count is that of the returned poles, and when the
// bounds straddle it returns its counts with ErrAccuracyUnverified (amd64
// does). The plain arm64 build is pinned exactly: all eight inside, 0 with nil.
func TestNyquistDescriptorBoundReachRankDropCounted(t *testing.T) {
	A := denseFromHex(t, 8, []string{
		"-0x1.eb6e60fad80f7p+43", "0x1.7e43bd35a352ap+32", "0x1.af3f79de4b8fbp+37", "-0x1.3141750562116p+11", "0x1.0a8892593336ap+54", "-0x1.cdbc6160e230dp+18", "0x1.aeb0bf19ab897p+23", "0x1.4966a13a8ca37p+14",
		"-0x1.c1b0a6023f74ap+22", "0x1.477ad59a795e9p+11", "0x1.54feae5fae5fdp+17", "-0x1.751c7ad10b512p-12", "0x1.dfd6e6141cb42p+32", "-0x1.2cc8a3e69c6f3p-02", "0x1.6b8b640f49f39p+02", "0x1.9e7233e2203aep-07",
		"0x1.000d2cc52c1b9p+38", "-0x1.2990e40269a57p+26", "-0x1.0700933014fdcp+32", "0x1.276a2653173c3p+04", "-0x1.b64307e5c2da1p+47", "0x1.ed814689aad4bp+12", "-0x1.5ddd4fc232142p+17", "-0x1.2561f4bb27497p+08",
		"0x1.e8e22b7fd7f4cp+41", "-0x1.77b461d935672p+30", "-0x1.c0e3e6f56676cp+35", "0x1.17ce0649f59a5p+09", "-0x1.04fe24988b6b1p+52", "0x1.bd991e8d21562p+16", "-0x1.a95ce0e049506p+21", "-0x1.4c9bf4976e39p+12",
		"0x1.dcfbf8a8e3843p-05", "-0x1.56a0fef0a5818p-16", "-0x1.935dac39de88ep-11", "0x1.0d1a900a4246ep-37", "-0x1.ebc7d839a0aadp+05", "0x1.8427633adb833p-30", "-0x1.8fa811c1f7dfdp-25", "-0x1.328126dfeee14p-34",
		"0x1.3565c84e4d72ap+36", "-0x1.cb3384cbb8892p+24", "-0x1.20589b9e101b8p+30", "0x1.6231f72a76e7fp+03", "-0x1.452dab76a53bep+46", "0x1.240630b6652a1p+11", "-0x1.048af52a135ap+16", "-0x1.94c7047160373p+06",
		"0x1.d74207e47c149p+25", "-0x1.9208a90cf88f6p+14", "-0x1.4895c572ab04cp+20", "0x1.6574711d8c274p-07", "-0x1.074861a34d415p+36", "0x1.331534f9f290bp+01", "-0x1.cfde6a38a222p+05", "-0x1.257ae3893b8ep-04",
		"0x1.754a4ef3b1c64p-03", "-0x1.006257d51a933p-13", "0x1.df0dc62e99691p-11", "0x1.47dce989235c9p-34", "-0x1.3f35322ef0c0ap+08", "0x1.c2591d4531a7cp-28", "-0x1.295226ee95bb6p-22", "-0x1.585d5354d7206p-32",
	})
	E := denseFromHex(t, 8, []string{
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p+48", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p-08",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p+11", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p+17", "0x0p+00",
		"0x1p-08", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x1p+19", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x1p-08", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x1p-09", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
	})
	B := rectFromHex(t, 8, 1, []string{"0x1.ee667cf98249p+20", "-0x1.66cd611586157p+04", "-0x1.20daf6c3e52c4p+18", "0x1.11eadc6ca9ea8p+20", "-0x1.7c9a3c85826e2p-26", "-0x1.306a2f36dde79p+14", "0x1.8aff14bb09e3cp+01", "-0x1.fff9eca79f1a1p-22"})
	C := rectFromHex(t, 1, 8, []string{"0x1.57d6d3764ac32p+16", "0x1.670d64f25266fp+03", "-0x1.66a8204c4418dp+12", "-0x1.18113f1b40f77p-16", "-0x1.88a7248f504b8p+21", "0x1.cb1be6a4bd2efp-08", "-0x1.5cd4a7fc288e8p-08", "-0x1.bcddb4aef507p-14"})
	sys, err := NewDescriptor(A, B, C, rectFromHex(t, 1, 1, []string{"0x0p+00"}), E, 0.01)
	if err != nil {
		t.Fatal(err)
	}
	p, err := sys.Poles()
	if err != nil || len(p) != 8 {
		t.Fatalf("Poles = %v, %v, want 8 poles, nil", p, err)
	}
	out := 0
	for _, z := range p {
		if cmplx.Abs(z) >= 1 {
			out++
		}
	}
	r, err := sys.Nyquist(nil, 0)
	if !raceEnabled && runtime.GOARCH == "arm64" {
		if out != 0 || err != nil || r.RHPPoles != 0 {
			t.Errorf("Nyquist = %v, %v with %d poles outside, want RHPPoles 0 with nil, all inside", r, err, out)
		}
		return
	}
	if r == nil || err == nil && r.RHPPoles != out || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("Nyquist = %v, %v, want RHPPoles %d with nil, or a result with ErrAccuracyUnverified", r, err, out)
	}
}

// A graded descriptor plant (PC5MJF census grd/dsc/nse-rot/8, entries to
// 2^93) with exact poles −1.49, −2.07 and −5.2e15: the rank decision on E
// drops the huge one and keeps −0.81 and −2.22, whose bounds reach the
// imaginary axis; QZ of the whole pencil finds three finite eigenvalues.
// The balanced pencil has three poles backward stable (MV6EDX); its two
// slow ones, -0.90 and -2.18, are those of a pencil within the rounding of
// the balanced data (census set witness at 0.05 of the bar), and Nyquist
// counts none unstable. A pole bound still reaches the axis, so the
// indentation there may hide a closed-loop pole that a descriptor loop has
// no eigenvalues to clear (K5S6VG): the count comes with
// ErrAccuracyUnverified.
func TestNyquistDescriptorBoundReachExtraFiniteCounted(t *testing.T) {
	A := denseFromHex(t, 3, []string{
		"-0x1.4be566c8e99b1p+93", "-0x1.e8d9360fe5b0ep+71", "-0x1.99ed0380fe209p+57",
		"-0x1.99ed0380fe209p+78", "-0x1.2de39b467dfap+57", "-0x1.fa4cf3403bdcdp+42",
		"-0x1.e8d9360fe5b33p+78", "-0x1.6802f2de7f4f1p+57", "-0x1.2de39b467df99p+43",
	})
	E := denseFromHex(t, 3, []string{
		"0x1p+44", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x1p-09",
		"0x0p+00", "0x1p+13", "0x0p+00",
	})
	B := rectFromHex(t, 3, 1, []string{"0x1.f318dae0ea172p+75", "0x1.3437d772154fap+61", "0x1.6f8f20496223dp+61"})
	C := rectFromHex(t, 1, 3, []string{"0x1.5661e1c8aca9ap+17", "-0x1.375afc0fdbda3p+00", "-0x1.8aaa190e2787cp-22"})
	sys, err := NewDescriptor(A, B, C, rectFromHex(t, 1, 1, []string{"-0x1.3d450652b4669p-01"}), E, 0)
	if err != nil {
		t.Fatal(err)
	}
	r, err := sys.Nyquist(nil, 0)
	if r == nil || r.RHPPoles != 0 || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("Nyquist = %+v, %v, want RHPPoles 0 + ErrAccuracyUnverified", r, err)
	}
	p, err := sys.Poles()
	if err != nil {
		t.Fatal(err)
	}
	if len(p) != 3 {
		t.Fatalf("Poles = %v, want three", p)
	}
	for _, v := range p {
		if !(real(v) < 0) {
			t.Errorf("pole %v not stable", v)
		}
	}
}

// A graded discrete descriptor plant (PC5MJF census grd/nsdz/71) whose huge
// pole, about -2^49, sits on a QZ block of the balanced pencil whose T is
// within 64(n+5)ε·‖Ê‖F: clearing it is a pencil within the rounding of the
// balanced data with that pole infinite (MV6EDX), so Poles drops it and
// Nyquist counts none outside with nil (the band verdict of some pencil
// within K·ε of the balanced data, PAOVL7).
func TestNyquistDescriptorBoundReachNearInfiniteDropped(t *testing.T) {
	A := denseFromHex(t, 2, []string{
		"0x1.dff0e83ebec81p-31", "0x1.c660a1052aa37p+01",
		"0x1.4b80387480449p-06", "-0x1.b819650e5f83fp+25",
	})
	E := denseFromHex(t, 2, []string{
		"0x1.4b6d2cb6fbe27p-31", "0x1.21a2f1b524c63p+04",
		"0x1.cbdad930c7e32p-08", "0x1.91df084703367p+27",
	})
	B := rectFromHex(t, 2, 1, []string{"-0x1.79db7062ae73ep-14", "0x1.7782551dde48bp+11"})
	C := rectFromHex(t, 1, 2, []string{"-0x1.148d26916d2b9p-18", "0x1.400f11525ffcep+15"})
	sys, err := NewDescriptor(A, B, C, rectFromHex(t, 1, 1, []string{"0x1.12fa529e7f52cp-04"}), E, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	p, err := sys.Poles()
	if err != nil || len(p) != 1 {
		t.Fatalf("Poles = %v, %v, want one pole, nil", p, err)
	}
	r, err := sys.Nyquist(nil, 0)
	if err != nil || r.RHPPoles != 0 {
		t.Errorf("Nyquist RHPPoles %d, %v, want 0, nil", r.RHPPoles, err)
	}
}
