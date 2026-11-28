package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// EVZZQ5: each case trips one guard; the filter must report the sentinel and
// keep its state and covariance bit for bit.

func ekfNonFiniteModel() *EKFModel {
	return &EKFModel{
		F:    func(x, u *mat.VecDense) *mat.VecDense { return mat.VecDenseCopyOf(x) },
		H:    func(x *mat.VecDense) *mat.VecDense { return mat.NewVecDense(1, []float64{x.AtVec(0)}) },
		FJac: func(x, u *mat.VecDense) *mat.Dense { return mat.NewDense(2, 2, []float64{1, 0.1, 0, 1}) },
		HJac: func(x *mat.VecDense) *mat.Dense { return mat.NewDense(1, 2, []float64{1, 0}) },
		Q:    mat.NewDense(2, 2, []float64{0.1, 0, 0, 0.1}),
		R:    mat.NewDense(1, 1, []float64{0.1}),
	}
}

func ekfStateBits(e *EKF) []uint64 {
	var b []uint64
	for _, v := range e.State().RawVector().Data {
		b = append(b, math.Float64bits(v))
	}
	for _, v := range e.StateCovariance().RawMatrix().Data {
		b = append(b, math.Float64bits(v))
	}
	return b
}

func TestEKFNonFiniteGuards(t *testing.T) {
	nan, inf := math.NaN(), math.Inf(1)
	z1 := mat.NewVecDense(1, []float64{1})
	tests := []struct {
		name   string
		model  func(m *EKFModel)
		x0, P0 []float64
		call   func(e *EKF) error
		want   error
	}{
		{
			name: "Predict F NaN",
			model: func(m *EKFModel) {
				m.F = func(x, u *mat.VecDense) *mat.VecDense { return mat.NewVecDense(2, []float64{nan, 0}) }
			},
			call: func(e *EKF) error { return e.Predict(nil) },
			want: ErrInvalidArgument,
		},
		{
			name: "Predict FJac Inf",
			model: func(m *EKFModel) {
				m.FJac = func(x, u *mat.VecDense) *mat.Dense { return mat.NewDense(2, 2, []float64{inf, 0, 0, 1}) }
			},
			call: func(e *EKF) error { return e.Predict(nil) },
			want: ErrInvalidArgument,
		},
		{
			name: "Predict P overflow",
			model: func(m *EKFModel) {
				m.FJac = func(x, u *mat.VecDense) *mat.Dense { return mat.NewDense(2, 2, []float64{1e200, 0, 0, 1}) }
			},
			call: func(e *EKF) error { return e.Predict(nil) },
			want: ErrOverflow,
		},
		{
			name: "Update z Inf",
			call: func(e *EKF) error { return e.Update(mat.NewVecDense(1, []float64{inf})) },
			want: ErrInvalidArgument,
		},
		{
			name: "Update z NaN",
			call: func(e *EKF) error { return e.Update(mat.NewVecDense(1, []float64{nan})) },
			want: ErrInvalidArgument,
		},
		{
			name: "Step z NaN",
			call: func(e *EKF) error { return e.Step(nil, mat.NewVecDense(1, []float64{nan})) },
			want: ErrInvalidArgument,
		},
		{
			name: "Update H NaN",
			model: func(m *EKFModel) {
				calls := 0
				m.H = func(x *mat.VecDense) *mat.VecDense {
					calls++
					if calls > 1 {
						return mat.NewVecDense(1, []float64{nan})
					}
					return mat.NewVecDense(1, []float64{x.AtVec(0)})
				}
			},
			call: func(e *EKF) error { return e.Update(z1) },
			want: ErrInvalidArgument,
		},
		{
			name: "Update HJac NaN",
			model: func(m *EKFModel) {
				m.HJac = func(x *mat.VecDense) *mat.Dense { return mat.NewDense(1, 2, []float64{nan, 0}) }
			},
			call: func(e *EKF) error { return e.Update(z1) },
			want: ErrInvalidArgument,
		},
		{
			name: "Update S overflow",
			model: func(m *EKFModel) {
				m.HJac = func(x *mat.VecDense) *mat.Dense { return mat.NewDense(1, 2, []float64{1e200, 0}) }
			},
			P0:   []float64{1e200, 0, 0, 1},
			call: func(e *EKF) error { return e.Update(z1) },
			want: ErrOverflow,
		},
		{
			name: "Update x overflow",
			x0:   []float64{1.5e308, 0},
			call: func(e *EKF) error { return e.Update(mat.NewVecDense(1, []float64{-1.5e308})) },
			want: ErrOverflow,
		},
		{
			name: "Update P overflow",
			model: func(m *EKFModel) {
				m.H = func(x *mat.VecDense) *mat.VecDense { return mat.NewVecDense(1, []float64{0}) }
				m.HJac = func(x *mat.VecDense) *mat.Dense { return mat.NewDense(1, 2, []float64{1, 1e-150}) }
				m.R = mat.NewDense(1, 1, []float64{1})
			},
			x0:   []float64{0, 0},
			P0:   []float64{1, 1e200, 1e200, 1e100},
			call: func(e *EKF) error { return e.Update(mat.NewVecDense(1, []float64{0})) },
			want: ErrOverflow,
		},
		{
			name: "Step Update failure after Predict",
			model: func(m *EKFModel) {
				m.HJac = func(x *mat.VecDense) *mat.Dense { return mat.NewDense(1, 2, []float64{nan, 0}) }
			},
			call: func(e *EKF) error { return e.Step(nil, z1) },
			want: ErrInvalidArgument,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			m := ekfNonFiniteModel()
			if tc.model != nil {
				tc.model(m)
			}
			x0, P0 := tc.x0, tc.P0
			if x0 == nil {
				x0 = []float64{1, 2}
			}
			if P0 == nil {
				P0 = []float64{1, 0, 0, 1}
			}
			e, err := NewEKF(m, mat.NewVecDense(2, x0), mat.NewDense(2, 2, P0))
			if err != nil {
				t.Fatal(err)
			}
			before := ekfStateBits(e)
			err = tc.call(e)
			if !errors.Is(err, tc.want) {
				t.Fatalf("err = %v, want %v", err, tc.want)
			}
			after := ekfStateBits(e)
			for i := range before {
				if before[i] != after[i] {
					t.Fatalf("state changed on error: entry %d %v -> %v", i,
						math.Float64frombits(before[i]), math.Float64frombits(after[i]))
				}
			}
		})
	}
}

func TestNewEKFNonFiniteR(t *testing.T) {
	m := ekfNonFiniteModel()
	m.R = mat.NewDense(1, 1, []float64{math.Inf(1)})
	if _, err := NewEKF(m, mat.NewVecDense(2, []float64{1, 2}), mat.NewDense(2, 2, []float64{1, 0, 0, 1})); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("err = %v, want ErrInvalidArgument", err)
	}
}

func TestEKFStepMatchesPredictUpdateBits(t *testing.T) {
	m := ekfNonFiniteModel()
	m.F = func(x, u *mat.VecDense) *mat.VecDense {
		return mat.NewVecDense(2, []float64{0.9*x.AtVec(0) + 0.2*x.AtVec(1), -0.1*x.AtVec(0) + 0.8*x.AtVec(1)})
	}
	m.FJac = func(x, u *mat.VecDense) *mat.Dense { return mat.NewDense(2, 2, []float64{0.9, 0.2, -0.1, 0.8}) }
	m.HJac = func(x *mat.VecDense) *mat.Dense { return mat.NewDense(1, 2, []float64{1, 0}) }
	x0 := mat.NewVecDense(2, []float64{1, -1})
	P0 := mat.NewDense(2, 2, []float64{1, 0.2, 0.2, 2})
	a, _ := NewEKF(m, x0, P0)
	b, _ := NewEKF(m, x0, P0)
	for k, zk := range []float64{0.7, -0.3, 1.1, 0.05} {
		z := mat.NewVecDense(1, []float64{zk})
		if err := a.Predict(nil); err != nil {
			t.Fatal(err)
		}
		if err := a.Update(z); err != nil {
			t.Fatal(err)
		}
		if err := b.Step(nil, z); err != nil {
			t.Fatal(err)
		}
		ab, bb := ekfStateBits(a), ekfStateBits(b)
		for i := range ab {
			if ab[i] != bb[i] {
				t.Fatalf("step %d entry %d: Predict+Update %v, Step %v", k, i,
					math.Float64frombits(ab[i]), math.Float64frombits(bb[i]))
			}
		}
	}
}
