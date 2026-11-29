package controlsys

import (
	"strconv"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func hexDense(tb testing.TB, r, c int, vals ...string) *mat.Dense {
	tb.Helper()
	data := make([]float64, len(vals))
	for i, v := range vals {
		f, err := strconv.ParseFloat(v, 64)
		if err != nil {
			tb.Fatal(err)
		}
		data[i] = f
	}
	return mat.NewDense(r, c, data)
}

// c2dMapIntegratorFold is census integ/4 (4CL6F3): an exact integrator
// (first column of A zero) and cond(E) 3.6e11, which C2D takes by the E⁻¹A
// fold and returns with nil (its DC gain is all pole, so the hold gate
// judges nothing; the model's own error is ZQKYZF).
func c2dMapIntegratorFold(t testing.TB) *System {
	A := hexDense(t, 3, 3,
		"0x0p+0", "-0x1.13c665e3065e7p-2", "0x1.5aab650e4d762p-1",
		"0x0p+0", "-0x1.47e937dae6a70p-2", "-0x1.c1b7335c18874p-1",
		"0x0p+0", "0x1.35ca6cc5ceba6p-1", "-0x1.64e40d0dcee6cp+0")
	E := hexDense(t, 3, 3,
		"0x1p+0", "-0x1.496e210236cf8p-2", "-0x1.be81b69c69050p-2",
		"0x0p+0", "0x1p+0", "0x1.e4a827c084c4ep-2",
		"0x0p+0", "0x0p+0", "0x1.595c74765d3a4p-38")
	B := hexDense(t, 3, 1, "-0x1.4f28baf3a2ce6p-2", "-0x1.587e927fd82c0p-2", "-0x1.66739adf96700p-8")
	C := hexDense(t, 1, 3, "-0x1.a1693b7fd2e48p+0", "0x1.597feeb7f2aaep-1", "0x1.d7e4f958bf927p+0")
	D := hexDense(t, 1, 1, "0x1.d3c91990f56bap-1")
	sys, err := NewDescriptor(A, B, C, D, E, 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// BenchmarkC2DMapTustinFold times C2DMap by Tustin on the plan route: the
// fold of integ/4 and the dense fold of cond/644.
func BenchmarkC2DMapTustinFold(b *testing.B) {
	integ := c2dMapIntegratorFold(b)
	var dense *System
	for _, r := range descriptorDCGateRows {
		if r.name == "cond/644" {
			var err error
			if dense, err = r.system(); err != nil {
				b.Fatal(err)
			}
		}
	}
	for _, tc := range []struct {
		name string
		sys  *System
		dt   float64
	}{
		{"integ4/dt1", integ, 1},
		{"cond644/dt0.01", dense, 0.01},
		{"cond644/dt1", dense, 1},
	} {
		b.Run(tc.name, func(b *testing.B) {
			for b.Loop() {
				_, _, _ = tc.sys.C2DMap(tc.dt, C2DOptions{Method: C2DMethodTustin})
			}
		})
	}
}
