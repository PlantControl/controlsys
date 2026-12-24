package controlsys

import (
	"errors"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestEKFRejectsInvalidCovariance(t *testing.T) {
	model := func(r float64) *EKFModel {
		return &EKFModel{
			F:    func(x, _ *mat.VecDense) *mat.VecDense { return x },
			H:    func(x *mat.VecDense) *mat.VecDense { return mat.NewVecDense(1, []float64{x.AtVec(0)}) },
			FJac: func(_, _ *mat.VecDense) *mat.Dense { return mat.NewDense(2, 2, []float64{1, 0, 0, 1}) },
			HJac: func(*mat.VecDense) *mat.Dense { return mat.NewDense(1, 2, []float64{1, 0}) },
			Q:    mat.NewDense(2, 2, nil),
			R:    mat.NewDense(1, 1, []float64{r}),
		}
	}
	x0 := mat.NewVecDense(2, nil)
	indefinite, asymmetric := mat.NewDense(2, 2, []float64{1, 5, 5, 1}), mat.NewDense(2, 2, []float64{1, 0.5, 0, 1})
	if _, err := NewEKF(model(1), x0, indefinite); !errors.Is(err, ErrNotPSD) {
		t.Errorf("indefinite P0: %v, want ErrNotPSD", err)
	}
	if _, err := NewEKF(model(1), x0, asymmetric); !errors.Is(err, ErrNotSymmetric) {
		t.Errorf("asymmetric P0: %v, want ErrNotSymmetric", err)
	}
	if _, err := NewEKF(model(-1), x0, mat.NewDense(2, 2, nil)); !errors.Is(err, ErrNotPSD) {
		t.Errorf("negative R: %v, want ErrNotPSD", err)
	}
	e, err := NewEKF(model(0), x0, mat.NewDense(2, 2, nil))
	if err != nil {
		t.Fatal(err)
	}
	if err := e.SetStateCovariance(indefinite); !errors.Is(err, ErrNotPSD) {
		t.Errorf("SetStateCovariance: %v, want ErrNotPSD", err)
	}
	if err := e.Update(mat.NewVecDense(1, []float64{1})); !errors.Is(err, ErrSingularEquation) {
		t.Errorf("zero innovation covariance: %v, want ErrSingularEquation", err)
	}
}
