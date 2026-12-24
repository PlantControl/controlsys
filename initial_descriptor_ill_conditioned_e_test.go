package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// freeOracle returns y_i(t) = C·e^{E⁻¹A·t}·x0 of the pencil for t > 0 at
// stepOraclePrec bits: the residues of C(sE − A)⁻¹E, applied to x0.
func freeOracle(t *testing.T, sys *System, modes stepOracleModes, x0 *mat.VecDense) func(i int, tt float64) float64 {
	t.Helper()
	n, _, p := sys.Dims()
	fm := sys.Copy()
	fm.B = mat.DenseCopyOf(sys.E)
	fm.D = mat.NewDense(p, n, nil)
	fm.InputName = nil
	fe, ok := newStepOracleModes(fm, modes.poles)
	if !ok {
		t.Fatal("free oracle did not resolve the poles")
	}
	var y0 mat.VecDense
	y0.MulVec(sys.C, x0)
	for i := range p {
		var s complex128
		for q := range fe.poles {
			for j := range n {
				s += fe.residues[q][i][j] * complex(x0.AtVec(j), 0)
			}
		}
		if d := cmplx.Abs(s - complex(y0.AtVec(i), 0)); d > 1e-9*math.Max(1, math.Abs(y0.AtVec(i))) {
			t.Fatalf("free oracle: Σ residues·x0 = %v, C·x0 = %v", s, y0.AtVec(i))
		}
	}
	return func(i int, tt float64) float64 {
		var y complex128
		for q, l := range fe.poles {
			if real(l)*tt < -700 {
				continue
			}
			var r complex128
			for j := range n {
				r += fe.residues[q][i][j] * complex(x0.AtVec(j), 0)
			}
			y += r * cmplx.Exp(l*complex(tt, 0))
		}
		return real(y)
	}
}

func onesVec(n int) *mat.VecDense {
	x := mat.NewVecDense(n, nil)
	for i := range n {
		x.SetVec(i, 1)
	}
	return x
}

// The pencil route keeps the argument checks: a wrong x0 length is
// ErrDimensionMismatch, a wrong u shape the Lsim shape error.
func TestInitialStateFullRankIllConditionedEArgumentErrors(t *testing.T) {
	_, systems, _ := stiffDescriptorModels(t)
	sys := systems[0]
	n, m, _ := sys.Dims()
	if _, err := Initial(sys, onesVec(n+1), 5); !errors.Is(err, ErrDimensionMismatch) {
		t.Errorf("Initial x0 length: err = %v, want ErrDimensionMismatch", err)
	}
	tt := []float64{0, 0.1, 0.2}
	if _, err := Lsim(sys, mat.NewDense(3, m, nil), tt, onesVec(n+1)); !errors.Is(err, ErrDimensionMismatch) {
		t.Errorf("Lsim x0 length: err = %v, want ErrDimensionMismatch", err)
	}
	if _, err := Lsim(sys, mat.NewDense(2, m, nil), tt, onesVec(n)); !errors.Is(err, ErrDimensionMismatch) {
		t.Errorf("Lsim u shape: err = %v, want ErrDimensionMismatch", err)
	}
}
