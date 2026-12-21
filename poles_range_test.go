package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func poleRangeSystem(t *testing.T, n int, a []float64) *System {
	t.Helper()
	sys, err := New(mat.NewDense(n, n, a), mat.NewDense(n, 1, nil), mat.NewDense(1, n, nil), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func checkGradedPoleEstimates(t *testing.T, sys *System, stable bool) []complex128 {
	t.Helper()
	n, _, _ := sys.Dims()
	p, err := sys.Poles()
	if !errors.Is(err, ErrAccuracyUnverified) || len(p) != n || !allFiniteComplex(p) {
		t.Fatalf("Poles = %v, %v, want %d finite estimates and a warning", p, err, n)
	}
	detail, err := sys.PolesDetail()
	if msg := polesDetailContractBreach(sys, detail, err); msg != "" || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("PolesDetail = %v, %v: %s", detail, err, msg)
	}
	damp, err := Damp(sys)
	if !errors.Is(err, ErrAccuracyUnverified) || len(damp) != n {
		t.Fatalf("Damp = %v, %v", damp, err)
	}
	for i, d := range damp {
		if d.Pole != p[i] || !isFinite(d.Wn) || !isFinite(d.Zeta) || !isFinite(d.Tau) {
			t.Fatalf("Damp[%d] = %+v for pole %v", i, d, p[i])
		}
	}
	if got, err := sys.IsStable(); !errors.Is(err, ErrAccuracyUnverified) || got != stable {
		t.Fatalf("IsStable = %v, %v, want %v with warning", got, err, stable)
	}
	if q, warning, err := nyquistPoles(sys); err != nil || !errors.Is(warning, ErrAccuracyUnverified) || !polesBitsEqual(p, q) {
		t.Fatalf("Nyquist poles = %v, %v, %v, want %v with warning", q, warning, err, p)
	}
	return p
}

func TestPolesGradedDisconnectedBlocks(t *testing.T) {
	// States 0 and 2 have poles -1±i. Uniform scaling before balancing
	// would drop the backward edge and turn both poles into -1.
	sys := poleRangeSystem(t, 4, []float64{
		-1, 0, 0x1p800, 1,
		0, -0x1p700, 0, 1,
		-0x1p-800, 0, -1, 0,
		0, 0, 0, -0x1p-900,
	})
	sys.E = eye(4)
	p := checkGradedPoleEstimates(t, sys, false)
	requirePolesMatch(t, p, []complex128{-1 + 1i, -1 - 1i, -0x1p700, -0x1p-900}, 1e-13)

	const h = 0x1p-900
	sys = poleRangeSystem(t, 3, []float64{
		-0x1p700, 0, 0,
		0, -h, 2 * h,
		0, -h, -h,
	})
	p = checkGradedPoleEstimates(t, sys, false)
	var small []complex128
	for _, z := range p {
		if z != -0x1p700 {
			small = append(small, z/h)
		}
	}
	requirePolesNear(t, small, []complex128{complex(-1, math.Sqrt2), complex(-1, -math.Sqrt2)}, 1e-13)
}

func TestPolesGradedSingleBlock(t *testing.T) {
	// Every row is strictly diagonally dominant with a negative diagonal.
	sys := poleRangeSystem(t, 3, []float64{
		-0x1p610, 0x1p600, 0x1p-900,
		0x1p598, -0x1p610, 0x1p600,
		0x1p600, 0x1p598, -0x1p610,
	})
	checkGradedPoleEstimates(t, sys, true)
}

func TestPolesGradedNoRepresentableEstimate(t *testing.T) {
	const h = 0x1.8p1023
	sys := poleRangeSystem(t, 3, []float64{h, h, 0, h, h, 0, 0, 0, -0x1p-900})
	for _, poles := range []func() ([]complex128, error){sys.Poles, sys.PolesDetail} {
		if p, err := poles(); p != nil || !errors.Is(err, ErrOverflow) || errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("unrepresentable pole 2h: %v, %v", p, err)
		}
	}
	if got, err := Damp(sys); got != nil || !errors.Is(err, ErrOverflow) {
		t.Fatalf("Damp = %v, %v", got, err)
	}
	if got, err := sys.Nyquist(nil, 0); got != nil || !errors.Is(err, ErrOverflow) {
		t.Fatalf("Nyquist = %v, %v", got, err)
	}
	sys = poleRangeSystem(t, 2, []float64{h, h, h, h})
	if p, err := sys.Poles(); p != nil || !errors.Is(err, ErrOverflow) {
		t.Fatalf("non-graded unrepresentable pole: %v, %v", p, err)
	}
	sys = poleRangeSystem(t, 2, []float64{1e300, 1, 0, math.SmallestNonzeroFloat64})
	if got, err := Damp(sys); got != nil || !errors.Is(err, ErrOverflow) {
		t.Fatalf("unrepresentable time constant: %v, %v", got, err)
	}
	sys = poleRangeSystem(t, 1, []float64{2})
	sys.Dt = math.SmallestNonzeroFloat64
	if got, err := Damp(sys); got != nil || !errors.Is(err, ErrOverflow) {
		t.Fatalf("unrepresentable discrete frequency: %v, %v", got, err)
	}
	sys = poleRangeSystem(t, 1, []float64{math.Nextafter(1, 2)})
	sys.Dt = math.MaxFloat64
	if got, err := Damp(sys); got != nil || !errors.Is(err, ErrOverflow) {
		t.Fatalf("underflowed real part hides unrepresentable time constant: %v, %v", got, err)
	}
}

func TestPolesDescriptorOverflow(t *testing.T) {
	for _, a := range []float64{1e308, -1e308} {
		sys := poleRangeSystem(t, 1, []float64{a})
		sys.E = mat.NewDense(1, 1, []float64{0.25})
		for _, poles := range []func() ([]complex128, error){sys.Poles, sys.PolesDetail} {
			if p, err := poles(); p != nil || !errors.Is(err, ErrOverflow) || errors.Is(err, ErrAccuracyUnverified) {
				t.Fatalf("pole %g/0.25: %v, %v", a, p, err)
			}
		}
		if d, err := Damp(sys); d != nil || !errors.Is(err, ErrOverflow) {
			t.Fatalf("Damp: %v, %v", d, err)
		}
		if stable, err := sys.IsStable(); stable || !errors.Is(err, ErrOverflow) {
			t.Fatalf("IsStable: %v, %v", stable, err)
		}
	}

	sys := poleRangeSystem(t, 1, []float64{0x1p1020})
	sys.E = mat.NewDense(1, 1, []float64{0.25})
	for _, poles := range []func() ([]complex128, error){sys.Poles, sys.PolesDetail} {
		p, err := poles()
		if err != nil || len(p) != 1 || p[0] != 0x1p1022 {
			t.Fatalf("large finite pole: %v, %v", p, err)
		}
	}
	sys.E = mat.NewDense(1, 1, nil)
	if p, err := sys.Poles(); err != nil || len(p) != 0 {
		t.Fatalf("infinite mode: %v, %v", p, err)
	}
	if p, err := sys.PolesDetail(); !errors.Is(err, ErrAccuracyUnverified) || p == nil || len(p) != 0 {
		t.Fatalf("uncertified count for singular E: %v, %v", p, err)
	}
}

func TestPoleModelValidation(t *testing.T) {
	for _, tc := range []struct {
		sys  *System
		want error
	}{
		{nil, ErrInvalidArgument},
		{&System{B: eye(2), C: eye(2)}, ErrDimensionMismatch},
		{&System{A: mat.NewDense(2, 3, nil)}, ErrDimensionMismatch},
		{&System{A: mat.NewDense(3, 2, nil)}, ErrDimensionMismatch},
		{&System{A: eye(2), E: eye(1)}, ErrDimensionMismatch},
		{&System{A: eye(1), E: eye(2)}, ErrDimensionMismatch},
	} {
		for _, poles := range []func() ([]complex128, error){tc.sys.Poles, tc.sys.PolesDetail} {
			if p, err := poles(); p != nil || !errors.Is(err, tc.want) {
				t.Fatalf("poles = %v, %v, want nil with %v", p, err, tc.want)
			}
		}
	}
	sys := &System{A: mat.NewDense(2, 2, []float64{-1, 1, 0, -2})}
	for _, e := range []*mat.Dense{nil, mat.NewDense(2, 2, []float64{2, 0, 0, 2})} {
		sys.E = e
		for _, poles := range []func() ([]complex128, error){sys.Poles, sys.PolesDetail} {
			p, err := poles()
			if err != nil || len(p) != 2 {
				t.Fatalf("autonomous system: %v, %v", p, err)
			}
		}
	}
}

func TestFiniteComplexPolesBeyondMagnitudeRange(t *testing.T) {
	const h = 1.5e308
	sys := poleRangeSystem(t, 2, []float64{-h, h, -h, -h})
	if stable, err := sys.IsStable(); err != nil || !stable {
		t.Fatalf("stable complex pair: %v, %v", stable, err)
	}
	if got, err := Damp(sys); got != nil || !errors.Is(err, ErrOverflow) {
		t.Fatalf("unrepresentable frequency: %v, %v", got, err)
	}
	sys.Dt = 0.25
	if stable, err := sys.IsStable(); err != nil || stable {
		t.Fatalf("discrete poles outside unit circle: %v, %v", stable, err)
	}
	info, err := Damp(sys)
	if err != nil || len(info) != 2 {
		t.Fatalf("discrete Damp = %v, %v", info, err)
	}
	sigma := (math.Log(h) + 0.5*math.Ln2) / sys.Dt
	wn := math.Hypot(sigma, 0.75*math.Pi/sys.Dt)
	for _, d := range info {
		if !math.IsInf(cmplx.Abs(d.Pole), 1) || !isFinite(d.Wn) || math.Abs(d.Wn/wn-1) > 1e-14 ||
			!isFinite(d.Zeta) || math.Abs(d.Zeta+sigma/wn) > 1e-14 || !isFinite(d.Tau) || math.Abs(d.Tau*sigma+1) > 1e-14 {
			t.Errorf("Damp = %+v, want Wn=%g, σ=%g", d, wn, sigma)
		}
	}
}
