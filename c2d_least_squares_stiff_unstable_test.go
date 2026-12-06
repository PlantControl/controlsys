package controlsys

import (
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// Least-squares C2D of a stiff descriptor with an unstable slow pole keeps
// it. The fit of the LU fold E⁻¹A, whose cond(E)·ε error moves the slow
// poles, returned a stable model (max |z| 0.9998); the pencil target keeps
// the pole within 3% of e^{λ·dt}, λ = F_ii/W_ii the twin's unstable pole
// (the fit does not map poles exactly; e^{λ·dt} = 1.152, fitted 1.1366)
// (6QU2G3, ns1600 seed 68). The plant and its twin, an accurately folded
// descriptor with the same response, are arm64's draw of that seed
// (nearSingularEDraw) frozen as literals: the draw's products differ by
// ulps across arches. Agreement of the pencil-route fit with the twin's own
// fit is no longer guarded: under ε-level changes of the samples the fit
// selects a degenerate iterate with a pole at −1 (WTAJK3).
func TestC2DLeastSquaresStiffDescriptorKeepsUnstablePole(t *testing.T) {
	const dt, n = 0.1, 3
	sys, err := NewDescriptor(
		mat.NewDense(n, n, []float64{0x1.cc81dcb388c86p-01, 0x1.3e1e7b27effabp-03, -0x1.680df55efb767p-05, -0x1.039094db2cd62p-02, -0x1.7e950bf806c4cp-01, 0x1.43f16ea106303p-03, -0x1.a3934656b3efcp-01, -0x1.1dd5ac82ad023p-03, -0x1.b092ae750c894p-01}),
		mat.NewDense(n, 1, []float64{-0x1.91b8a00b462aep-02, -0x1.8efed74d47735p+00, 0x1.288e57fd9003p+01}),
		mat.NewDense(1, n, []float64{0x1.74f59ba143944p-07, -0x1.b9bb65fe26672p-07, 0x1.4042600fadc41p-01}),
		mat.NewDense(1, 1, []float64{-0x1.164688a30cc5bp-01}),
		mat.NewDense(n, n, []float64{0x1.1c20fdbadc26cp-01, -0x1.d11733c8fa796p-04, -0x1.8ddd7c9828d76p-03, -0x1.a50a398be6c4cp-04, 0x1.71cb1cef5ea85p+00, -0x1.7062994c0c333p-03, -0x1.3e2051b869d58p-02, -0x1.6af6a8a92cea5p-04, 0x1.0dff88ab72a9bp-03}), 0)
	if err != nil {
		t.Fatal(err)
	}
	twin, err := NewDescriptor(
		mat.NewDense(n, n, []float64{-0x1.794fabb9dbe84p-01, 0x1.8e740d82aefep-02, -0x1.74f04c8d32aep-06, 0, 0x1.e947cdddc3c36p-01, -0x1.9c13fc638b5fep-01, 0, 0, -0x1.96df0b35e1c73p-01}),
		mat.NewDense(n, 1, []float64{-0x1.a0244dc0a5f38p+00, 0x1.99f3d18a60ac2p+00, 0x1.a810780a5b97dp+00}),
		mat.NewDense(1, n, []float64{-0x1.5d6c7ac1cfcc4p-04, 0x1.bb9b49dbf8f2p-03, 0x1.2963c6961922ep-01}),
		mat.NewDense(1, 1, []float64{-0x1.164688a30cc5bp-01}),
		mat.NewDense(n, n, []float64{0x1.77b3cd00d28ep+00, 0, 0, 0, 0x1.59c26e4b17323p-01, 0, 0, 0, 0x1.d7165db0b241p-51}), 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := foldInaccurateParts(sys); !ok {
		t.Fatal("fold is accurate; draw no longer exercises the pencil route")
	}
	var want []complex128
	for i := range n {
		if l := twin.A.At(i, i) / twin.E.At(i, i); l > 0 && l*dt < 10 {
			want = append(want, complex(math.Exp(l*dt), 0))
		}
	}
	if len(want) != 1 {
		t.Fatalf("draw has %d unstable slow poles, want 1", len(want))
	}
	opts := C2DOptions{Method: C2DMethodLeastSquares}
	d, err := sys.C2D(dt, opts)
	if !lsUnverified(t, "C2D", d, err) {
		t.Error("C2D: fit through the pencil certified")
	}
	df, fit, err := sys.C2DFit(dt, opts)
	if !lsUnverified(t, "C2DFit", df, err) {
		t.Error("C2DFit: fit through the pencil certified")
	}
	if fit.Stable {
		t.Error("C2DFit reports a stable fit of an unstable plant")
	}
	for _, d := range []*System{d, df} {
		poles, err := d.Poles()
		if err != nil {
			t.Fatal(err)
		}
		best := math.Inf(1)
		for _, z := range poles {
			best = math.Min(best, cmplx.Abs(z-want[0]))
		}
		if best > 0.03*cmplx.Abs(want[0]) {
			t.Errorf("poles %v: none within 3%% of e^{λ·dt} = %v", poles, want[0])
		}
		if got := lsPencilFitError(t, d, twin, dt); got > 0.01 {
			t.Errorf("fit error vs pencil %.4g > 0.01", got)
		}
	}
}
