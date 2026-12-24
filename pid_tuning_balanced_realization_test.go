package controlsys

import (
	"errors"
	"strings"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

type pidGradedPlant struct {
	name       string
	n          int
	a, b, c, d []float64
}

func (g pidGradedPlant) system(t *testing.T) *System {
	t.Helper()
	sys, err := New(mat.NewDense(g.n, g.n, g.a), mat.NewDense(g.n, 1, g.b), mat.NewDense(1, g.n, g.c), mat.NewDense(1, 1, g.d), 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// Graded similarity twins (diagonal power-of-two grading beyond 2⁴⁵⁹) of
// census plants (OLZ753): zero-refusal plants are nse-rot/190 gradR and
// lit/nse-rot/355 grad, refused on legacy eigenvalues as a plant zero at
// the integrator, though the exact numerator has N(0) ≠ 0; feedthrough,
// unstable-loop and axis-mode plants are nse-rot/908 grad, fz/10347 gradR
// and axis-kept/291-unobs gradR, where every legacy design failed;
// pidGradedNoDesign is nse-rot/59 gradR, refused the same way with no
// design on either realization.
var (
	pidGradedZeroRefusal3 = pidGradedPlant{"zero-refusal-order3", 3,
		[]float64{-0x1.369964b4632f6p+47, -0x1.963790527d6e5p+438, 0x1.1953e101940a2p-530, -0x1.963790527d6f1p-346, -0x1.09a2aa48abdacp+46, 0x1.6fef2c6ae51d8p-923, 0x1.1953e101940a5p+626, 0x1.6fef2c6ae51f5p+1017, -0x1.fda12397e9ce6p+48},
		[]float64{0x1.5f8a1aa22ba85p+96, 0x1.cbc2c1edc5db2p-297, -0x1.3e68dd5dc7f07p+675},
		[]float64{-0x1.285fa648b2a6bp-52, -0x1.e692bab734716p+337, 0x1.817e45aba8c93p-627},
		[]float64{0x1.745aa9f9a102cp+00}}
)

var pidGradedNoDesign = pidGradedPlant{"no-design-order3", 3,
	[]float64{-0x1.87dca4e247bf4p+49, -0x1.20343436e5346p+882, -0x1.cb00ba16537efp+207, -0x1.20343436e533cp-784, -0x1.a7eeb9faccfbcp+48, -0x1.5195940fbc23ap-626, -0x1.cb00ba16537ebp-113, -0x1.5195940fbc26p+720, -0x1.0cd2e4ad8a506p+46},
	[]float64{0x1.5fc17e279d67p+364, 0x1.02b4fd4140c05p-469, 0x1.9c066b5ebfc31p+202},
	[]float64{-0x1.336e7f6beca1cp-318, -0x1.0115346f7450fp+519, -0x1.a3c8b29f37154p-154},
	[]float64{0x1.a44da4cc6cb7dp+00}}

// Where neither realization has a design, Pidtune does not keep the
// stored attempt's refusal for a zero at the integrator the plant lacks:
// its error is the balanced attempt's.
func TestPidtuneBalancedRealizationNoFalseIntegratorZero(t *testing.T) {
	sys := pidGradedNoDesign.system(t)
	_, err := Pidtune(sys, PidtunePI, 0, nil)
	if err == nil {
		t.Fatal("Pidtune: design found, want the balanced attempt's error")
	}
	if errors.As(err, new(pidtuneIntegratorZeroError)) || strings.Contains(err.Error(), "zero at the integrator") {
		t.Fatalf("Pidtune: %v, want the balanced attempt's error", err)
	}
}
