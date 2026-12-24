package controlsys

import (
	"fmt"
	"math"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/mat"
)

type covarianceRole string

const (
	covarianceInputNoise       covarianceRole = "input noise covariance"
	covarianceProcessNoise     covarianceRole = "process noise covariance"
	covarianceMeasurementNoise covarianceRole = "measurement noise covariance"
	covarianceStateEstimate    covarianceRole = "state estimate covariance"
)

func validateCovarianceRole(context string, role covarianceRole, cov *mat.Dense, dim int) error {
	if cov == nil {
		return fmt.Errorf("%s: nil %s: %w", context, role, ErrInvalidArgument)
	}
	r, c := cov.Dims()
	if r != dim || c != dim {
		return fmt.Errorf("%s: %s is %dx%d, want %dx%d: %w", context, role, r, c, dim, dim, ErrDimensionMismatch)
	}
	return requireFiniteDense(context, string(role), cov)
}

func requirePSDCovariance(context string, role covarianceRole, cov *mat.Dense, dim int) error {
	if err := validateCovarianceRole(context, role, cov, dim); err != nil {
		return err
	}
	norm := denseNorm(cov)
	if !isSymmetric(cov, 1e-10*norm) {
		return fmt.Errorf("%s: %s: %w", context, role, ErrNotSymmetric)
	}
	if norm != 0 && !isPSD(cov) {
		return fmt.Errorf("%s: %s: %w", context, role, ErrNotPSD)
	}
	return nil
}

func requireStandardCovarianceSystem(sys *System, context string) error {
	return newDescriptorPolicy(sys).requireStandard(context)
}

func inputNoiseIntensity(B, W *mat.Dense, n, m int) *mat.Dense {
	if m == 0 {
		return mat.NewDense(n, n, nil)
	}
	bRaw := B.RawMatrix()
	wRaw := W.RawMatrix()

	bwData := make([]float64, n*m)
	blas64.Gemm(blas.NoTrans, blas.NoTrans,
		1, blas64.General{Rows: n, Cols: m, Data: bRaw.Data, Stride: bRaw.Stride},
		blas64.General{Rows: m, Cols: m, Data: wRaw.Data, Stride: wRaw.Stride},
		0, blas64.General{Rows: n, Cols: m, Data: bwData, Stride: m})

	qData := make([]float64, n*n)
	blas64.Gemm(blas.NoTrans, blas.Trans,
		1, blas64.General{Rows: n, Cols: m, Data: bwData, Stride: m},
		blas64.General{Rows: n, Cols: m, Data: bRaw.Data, Stride: bRaw.Stride},
		0, blas64.General{Rows: n, Cols: n, Data: qData, Stride: n})

	return mat.NewDense(n, n, qData)
}

// sampledIntensity returns Φ = e^(A·dt) and W = ∫₀^dt e^(As)·Q·e^(Aᵀs) ds for
// symmetric Q: Van Loan's method over dt/2^k, then k doublings. A single step
// over a long dt loses W, because it also forms e^(−A·dt).
func sampledIntensity(op string, A, Q *mat.Dense, dt float64) (Phi, W *mat.Dense, err error) {
	n, _ := A.Dims()
	size := mat.Norm(A, 1) * dt
	if !isFinite(size) {
		return nil, nil, fmt.Errorf("%s: discretization at sample time %g: %w", op, dt, ErrOverflow)
	}
	_, k := math.Frexp(size)
	k = max(k, 0)
	h := math.Ldexp(dt, -k)
	aug := mat.NewDense(2*n, 2*n, nil)
	for i := range n {
		for j := range n {
			aug.Set(i, j, -A.At(i, j)*h)
			aug.Set(i, n+j, Q.At(i, j)*h)
			aug.Set(n+i, n+j, A.At(j, i)*h)
		}
	}
	var e, step, t mat.Dense
	expGuarded(&e, aug)
	Phi, W = mat.DenseCopyOf(e.Slice(n, 2*n, n, 2*n).T()), mat.NewDense(n, n, nil)
	W.Mul(Phi, e.Slice(0, n, n, 2*n))
	for range k {
		t.Mul(Phi, W)
		step.Mul(&t, Phi.T())
		W.Add(W, &step)
		t.Mul(Phi, Phi)
		Phi.Copy(&t)
	}
	raw := W.RawMatrix()
	symmetrize(raw.Data, n, raw.Stride)
	if finiteDense(op, "Φ", Phi, ErrOverflow) != nil || finiteDense(op, "W", W, ErrOverflow) != nil {
		return nil, nil, fmt.Errorf("%s: discretization at sample time %g: %w", op, dt, ErrOverflow)
	}
	return Phi, W, nil
}
