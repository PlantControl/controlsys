package controlsys

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestZeroDelayGradedLoop(t *testing.T) {
	const h = 0x1p80
	for _, dt := range []float64{0, 0.25} {
		for _, n := range []int{0, 1} {
			t.Run(fmt.Sprintf("dt=%g/n=%d", dt, n), func(t *testing.T) {
				sys, err := NewGain(mat.NewDense(1, 1, nil), dt)
				var b2, c2 *mat.Dense
				if n != 0 {
					sys, err = NewFromSlices(1, 1, 1, []float64{-1}, []float64{0}, []float64{0}, nil, dt)
					b2, c2 = mat.NewDense(1, 2, nil), mat.NewDense(2, 1, nil)
				}
				if err != nil {
					t.Fatal(err)
				}
				if err := sys.SetInternalDelay([]float64{1, 1}, b2, c2,
					mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(2, 1, []float64{0, 1}),
					mat.NewDense(2, 2, []float64{0, h, 0, 0})); err != nil {
					t.Fatal(err)
				}
				z, err := sys.ZeroDelayApprox()
				if err != nil || z == nil || z.D.At(0, 0) != h || z.HasInternalDelay() || z.Dt != dt {
					t.Fatalf("closed model = %v, %v, want gain %g", z, err, h)
				}
				for _, query := range []func() ([]complex128, error){sys.Poles, sys.PolesDetail} {
					p, err := query()
					if err != nil || len(p) != n || n == 1 && p[0] != -1 {
						t.Errorf("poles = %v, %v", p, err)
					}
				}
				d, err := Damp(sys)
				if err != nil || len(d) != n || n == 1 && d[0].Pole != -1 {
					t.Errorf("damping = %v, %v", d, err)
				}
			})
		}
	}
}

func TestZeroDelayGradedBlocks(t *testing.T) {
	const h = 0x1p80
	sys, err := NewDescriptor(mat.NewDense(2, 2, []float64{-2, 1, 0, -3}), mat.NewDense(2, 1, []float64{0, 3}),
		mat.NewDense(1, 2, []float64{4, 0}), mat.NewDense(1, 1, []float64{-h}),
		mat.NewDense(2, 2, []float64{2, 0, 0, 3}), 0.25)
	if err != nil {
		t.Fatal(err)
	}
	sys.InputDelay, sys.OutputDelay = []float64{1}, []float64{2}
	sys.InputName, sys.OutputName, sys.StateName = []string{"in"}, []string{"out"}, []string{"x", "y"}
	if err := sys.SetInternalDelay([]float64{1, 1}, eyeDense(2), mat.NewDense(2, 2, []float64{0, 2, 1 / h, 0}),
		mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(2, 1, []float64{0, 1}),
		mat.NewDense(2, 2, []float64{0, h, 0, 0})); err != nil {
		t.Fatal(err)
	}
	z, err := sys.ZeroDelayApprox()
	if err != nil {
		t.Fatal(err)
	}
	if !mat.Equal(z.A, mat.NewDense(2, 2, []float64{-1, 3, 1 / h, -3})) ||
		!mat.Equal(z.B, mat.NewDense(2, 1, []float64{h, 4})) ||
		!mat.Equal(z.C, mat.NewDense(1, 2, []float64{5, 2})) || z.D.At(0, 0) != 0 || !mat.Equal(z.E, sys.E) {
		t.Fatalf("closed descriptor = %+v", z)
	}
	if z.Dt != sys.Dt || z.LFT != nil || !slices.Equal(z.InputDelay, sys.InputDelay) || !slices.Equal(z.OutputDelay, sys.OutputDelay) ||
		!slices.Equal(z.InputName, sys.InputName) || !slices.Equal(z.OutputName, sys.OutputName) || !slices.Equal(z.StateName, sys.StateName) {
		t.Fatalf("metadata = %+v", z)
	}
}

func TestZeroDelayShiftedLoop(t *testing.T) {
	sys, err := NewGain(mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	d12 := mat.NewDense(1, 2, []float64{1, 0})
	d21 := mat.NewDense(2, 1, []float64{0, 1})
	// The shift rounds to a singular matrix, but its exact determinant is −2⁻⁶⁰.
	if err := sys.SetInternalDelay([]float64{1, 1}, nil, nil, d12, d21,
		mat.NewDense(2, 2, []float64{0x1p-60, 2, 0.5, 0})); err != nil {
		t.Fatal(err)
	}
	z, err := sys.ZeroDelayApprox()
	if err != nil || z == nil || z.D.At(0, 0) != -0x1p61 {
		t.Fatalf("rounded singular: %v, %v", z, err)
	}
	// (1−2⁻²⁷)(1+2⁻²⁷) = 1−2⁻⁵⁴, but 1−2⁻⁵⁴ rounds to one.
	if err := sys.SetInternalDelay([]float64{1, 1}, nil, nil, d12, d21,
		mat.NewDense(2, 2, []float64{0x1p-54, 1 - 0x1p-27, 1 + 0x1p-27, 0})); err != nil {
		t.Fatal(err)
	}
	z, err = sys.ZeroDelayApprox()
	var loop *AlgebraicLoopError
	if z != nil || !errors.Is(err, ErrAlgebraicLoop) || !errors.As(err, &loop) || !math.IsInf(loop.Condition, 1) {
		t.Fatalf("exactly singular: %v, %v", z, err)
	}
}

func TestZeroDelayOverflowKeepsPoles(t *testing.T) {
	sys, err := NewFromSlices(1, 1, 1, []float64{-2}, []float64{0}, []float64{0}, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInternalDelay([]float64{1, 1}, mat.NewDense(1, 2, []float64{0x1p-80, 0}),
		mat.NewDense(2, 1, []float64{0, 1}), mat.NewDense(1, 2, []float64{0x1p1000, 0}),
		mat.NewDense(2, 1, []float64{0, 1}), mat.NewDense(2, 2, []float64{0, 0x1p80, 0, 0})); err != nil {
		t.Fatal(err)
	}
	z, err := sys.ZeroDelayApprox()
	if z != nil || !errors.Is(err, ErrOverflow) {
		t.Fatalf("gain = 2^1080: %v, %v", z, err)
	}
	if p, err := sys.Poles(); err != nil || !slices.Equal(p, []complex128{-1}) {
		t.Fatalf("poles = %v, %v, want −1", p, err)
	}
}

func TestZeroDelayGradedLargeLoop(t *testing.T) {
	const n = exactDetMaxOrder + 1
	const h = 0x1p80
	sys, err := NewGain(mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	tau := make([]float64, n)
	for i := range tau {
		tau[i] = 1
	}
	d12, d21, d22 := mat.NewDense(1, n, nil), mat.NewDense(n, 1, nil), mat.NewDense(n, n, nil)
	d12.Set(0, 0, 1)
	d21.Set(1, 0, 1)
	d22.Set(0, 1, h)
	if err := sys.SetInternalDelay(tau, nil, nil, d12, d21, d22); err != nil {
		t.Fatal(err)
	}
	z, err := sys.ZeroDelayApprox()
	if err != nil || z == nil || z.D.At(0, 0) != h {
		t.Fatalf("graded loop: %v, %v, want gain %g", z, err, h)
	}
	sys.LFT.D22.Set(n-1, n-1, 1)
	if z, err := sys.ZeroDelayApprox(); z != nil || !errors.Is(err, ErrAlgebraicLoop) {
		t.Fatalf("hidden singular loop: %v, %v", z, err)
	}
}

func TestZeroDelayProductRange(t *testing.T) {
	const h = 0x1p1023
	for _, tc := range []struct {
		name                         string
		base, left, right, d22, want float64
	}{
		{"underflow", 0, 0x1p1004, 0x1p-1074, -1, 0x1p-71},
		{"overflow before scaling", 0, 0x1p-1023, h, 0.5, 2},
		{"overflow before addition", -h, h, 2, 0, math.Inf(1)},
		{"true overflow", 0, h, 2, 0, math.Inf(1)},
	} {
		for _, k := range []int{1, exactDetMaxOrder + 1} {
			for _, n := range []int{0, 1} {
				t.Run(fmt.Sprintf("%s/%d channels/%d states", tc.name, k, n), func(t *testing.T) {
					tau := make([]float64, k)
					for i := range tau {
						tau[i] = 1
					}
					left, right, d22 := mat.NewDense(1, k, nil), mat.NewDense(k, 1, nil), mat.NewDense(k, k, nil)
					left.Set(0, 0, tc.left)
					right.Set(0, 0, tc.right)
					d22.Set(0, 0, tc.d22)
					// Keep the large loop active without changing the gain.
					for i := 1; i+1 < k; i += 2 {
						left.Set(0, i, 1)
						left.Set(0, i+1, -1)
						right.Set(i, 0, 1)
						right.Set(i+1, 0, 1)
					}
					base := mat.NewDense(1, 1, []float64{tc.base})
					var a, b, c, b2, c2 *mat.Dense
					if n != 0 {
						a, b, c, b2, c2 = base, base, base, left, right
					}
					sys, err := New(a, b, c, base, 0)
					if err != nil {
						t.Fatal(err)
					}
					if err := sys.SetInternalDelay(tau, b2, c2, left, right, d22); err != nil {
						t.Fatal(err)
					}
					z, err := sys.ZeroDelayApprox()
					poles, pe := sys.Poles()
					if math.IsInf(tc.want, 1) {
						if z != nil || !errors.Is(err, ErrOverflow) || len(poles) != 0 ||
							n == 0 && pe != nil || n > 0 && !errors.Is(pe, ErrOverflow) {
							t.Fatalf("overflow: %v, %v, poles %v, %v", z, err, poles, pe)
						}
						return
					}
					if err != nil || z == nil || z.D.At(0, 0) != tc.want || n > 0 &&
						(z.A.At(0, 0) != tc.want || z.B.At(0, 0) != tc.want || z.C.At(0, 0) != tc.want) {
						t.Fatalf("closed model = %+v, %v, want %g per entry", z, err, tc.want)
					}
					if pe != nil || len(poles) != n || n > 0 && poles[0] != complex(tc.want, 0) {
						t.Errorf("poles = %v, %v", poles, pe)
					}
				})
			}
		}
	}
}

func TestZeroDelayInverseUnderflow(t *testing.T) {
	sys, err := NewGain(mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	// The (0,2) entry of the inverse is 2⁻¹²⁰⁰.
	if err := sys.SetInternalDelay([]float64{1, 1, 1}, nil, nil,
		mat.NewDense(1, 3, []float64{0x1p1000, 0, 0}), mat.NewDense(3, 1, []float64{0, 0, 1}),
		mat.NewDense(3, 3, []float64{0, 0x1p-600, 0, 0, 0, 0x1p-600, 0, 0, 0})); err != nil {
		t.Fatal(err)
	}
	if z, err := sys.ZeroDelayApprox(); err != nil || z == nil || z.D.At(0, 0) != 0x1p-200 {
		t.Fatalf("inverse underflow: %v, %v, want gain 2^-200", z, err)
	}
}
