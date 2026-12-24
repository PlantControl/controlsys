package controlsys

import (
	"errors"
	"math"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func bitsEqualDense(a, b *mat.Dense) bool {
	if a == nil || b == nil {
		return a == b
	}
	ar, ac := a.Dims()
	br, bc := b.Dims()
	if ar != br || ac != bc {
		return false
	}
	for i := range ar {
		for j := range ac {
			if math.Float64bits(a.At(i, j)) != math.Float64bits(b.At(i, j)) {
				return false
			}
		}
	}
	return true
}

func bitsEqualSystem(a, b *System) bool {
	return bitsEqualDense(a.A, b.A) && bitsEqualDense(a.B, b.B) && bitsEqualDense(a.C, b.C) && bitsEqualDense(a.D, b.D) &&
		a.Dt == b.Dt && slices.Equal(a.InputDelay, b.InputDelay) && slices.Equal(a.OutputDelay, b.OutputDelay) &&
		bitsEqualDense(a.Delay, b.Delay) && slices.Equal(a.StateName, b.StateName)
}

func c2dMapRowSystem(t testing.TB, name string) *System {
	t.Helper()
	for _, rows := range [][]descriptorDCGateRow{descriptorDCGateRows, c2dMapRows} {
		for _, r := range rows {
			if r.name == name {
				sys, err := r.system()
				if err != nil {
					t.Fatal(err)
				}
				return sys
			}
		}
	}
	t.Fatalf("no row %s", name)
	return nil
}

// mapResponse returns y[k], k < K, of discrete d from x[0] = G·[x0; u[0]]
// under the inputs u (m × K+1; nil for none).
func mapResponse(d *System, G *mat.Dense, x0 []float64, u *mat.Dense, K int) *mat.Dense {
	nd, m, p := d.Dims()
	n := len(x0)
	z := make([]float64, n+m)
	copy(z, x0)
	if u != nil {
		for j := range m {
			z[n+j] = u.At(j, 0)
		}
	}
	x := mat.NewVecDense(nd, nil)
	x.MulVec(G.Slice(0, nd, 0, n+m), mat.NewVecDense(n+m, z))
	Y := mat.NewDense(p, K, nil)
	uk := mat.NewVecDense(m, nil)
	for k := range K {
		for j := range m {
			if u != nil {
				uk.SetVec(j, u.At(j, k))
			}
		}
		var y mat.VecDense
		y.MulVec(d.C, x)
		var du mat.VecDense
		du.MulVec(d.D, uk)
		y.AddVec(&y, &du)
		for i := range p {
			Y.Set(i, k, y.AtVec(i))
		}
		var nx, bu mat.VecDense
		nx.MulVec(d.A, x)
		bu.MulVec(d.B, uk)
		nx.AddVec(&nx, &bu)
		x = &nx
	}
	return Y
}

// responseError is max over outputs of max_k |got − ref| / max_k |ref|.
func responseError(got, ref *mat.Dense) float64 {
	p, K := ref.Dims()
	worst := 0.0
	for i := range p {
		scale, diff := 0.0, 0.0
		for k := range K {
			scale = math.Max(scale, math.Abs(ref.At(i, k)))
			d := math.Abs(got.At(i, k) - ref.At(i, k))
			if math.IsNaN(d) {
				d = math.Inf(1)
			}
			diff = math.Max(diff, d)
		}
		if diff > 0 {
			worst = math.Max(worst, diff/scale)
		}
	}
	return worst
}

// A descriptor whose E is singular by the MATLAB rule is reduced; its
// algebraic states have no image (EJDS3U ruling R8). x2 is algebraic in
// both models: in the first the slow pole 1000 overflows ZOH at dt = 1
// after C2D's plan reduced the model, and in the second the reduced pole 2
// = 2/dt makes Tustin's bilinear solve fail before the plan records it.
// C2DMap reports the reduction either way.
func TestC2DMapDescriptorReducedKeepsInitialStateError(t *testing.T) {
	E := mat.NewDense(2, 2, []float64{1, 0, 0, 0})
	B, C, D := mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(1, 2, []float64{1, 1}), mat.NewDense(1, 1, nil)
	for _, tc := range []struct {
		pole   float64
		method C2DMethod
		c2dErr error
	}{{1000, C2DMethodZOH, ErrOverflow}, {2, C2DMethodTustin, nil}} {
		sys, err := NewDescriptor(mat.NewDense(2, 2, []float64{tc.pole, 0, 0, 1}), B, C, D, E, 0)
		if err != nil {
			t.Fatal(err)
		}
		opts := C2DOptions{Method: tc.method}
		if d, err := sys.C2D(1, opts); d != nil || tc.c2dErr != nil && !errors.Is(err, tc.c2dErr) {
			t.Errorf("pole %g/%s: C2D %v; the case no longer fails in C2D", tc.pole, tc.method, err)
		}
		for _, meth := range []C2DMethod{tc.method, C2DMethodFOH, C2DMethodImpulse} {
			if d, g, err := sys.C2DMap(1, C2DOptions{Method: meth}); !errors.Is(err, ErrDescriptorInitialState) || d != nil || g != nil {
				t.Errorf("pole %g/%s: %v, want ErrDescriptorInitialState with no model", tc.pole, meth, err)
			}
		}
	}
}

func c2dMapRefX0(n int) []float64 {
	x := make([]float64, n)
	for i := range n {
		x[i] = (1 + 0.25*float64(i)) * float64(1-2*(i%2))
	}
	return x
}
