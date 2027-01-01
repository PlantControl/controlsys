package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"slices"

	"plantcontrol.org/v1/gonum/mat"
)

// poleResponse is the response entry at one of its poles. Like MATLAB's 1/0
// it is real +Inf; multiplying by a unit-modulus delay factor keeps
// cmplx.IsInf true.
var poleResponse = complex(math.Inf(1), 0)

const (
	poleStepFraction = 1e-5
	// poleResidueTol and poleResidueFloor are the residue test of poleLimit.
	poleResidueTol   = 1e-6
	poleResidueFloor = 1e-10
	poleRelativeTol  = 1e-3
	poleClusterTol   = 1e-6
	// poleClusterSpread allows for the conditioning of a multiple pole's
	// eigenvectors in its eps^{1/k} spread.
	poleClusterSpread = 10
)

// evalWithPoleLimit sets dst to eval(pt), or where eval fails to the
// double-double response. Where that is singular too pt is a pole and dst the
// pole limit (poleLimit), with samples eval cannot solve taken in
// double-double, stepping past a pole cluster at pt where the first step
// fails (poleSpacing's wide).
func evalWithPoleLimit(eval func(frequencyPoint, []complex128) error, sys *System, pt frequencyPoint, dst []complex128) error {
	err := eval(pt, dst)
	if err == nil || errors.Is(err, errNonFinitePencil) {
		return err
	}
	s := pt.value()
	sp, perr := poleSpacing(sys, s)
	if perr != nil {
		return perr
	}
	if (!sp.near || sys.internalDelayCount() == 0) && ddResponseInto(sys, pt, dst) {
		return nil
	}
	sample := func(pt frequencyPoint, dst []complex128) error {
		if err := eval(pt, dst); err == nil || !ddResponseInto(sys, pt, dst) {
			return err
		}
		return nil
	}
	if lerr := poleLimit(sample, sys, s, sp.rho, dst, err); lerr == nil || sp.wide <= sp.rho {
		return lerr
	}
	return poleLimit(sample, sys, s, sp.wide, dst, err)
}

// poleLimit sets dst to the limit of the response at s, a pole of the
// model where eval fails: each entry is the quadratic extrapolation to s of eval
// at s+kδ, k = 1, 2, 3, δ = poleStepFraction·rho, unless kδ·G(s+kδ)
// extrapolates to a nonzero residue, in which case the entry is
// poleResponse. A residue below poleResidueFloor times the largest one is
// rounding from the solve's large state and marks a channel the pole does
// not reach. Finite entries carry an extrapolation error of order (δ/rho)³
// plus rounding of order eps·(rho/δ)^q from a pole of order q; for q > 1
// they are instead quartic extrapolations from five points with
// δ = rho·eps^{1/(q+5)}, which balances the two. When eval also fails off s
// the model is singular everywhere and singularErr is returned.
func poleLimit(eval func(frequencyPoint, []complex128) error, sys *System, s complex128, rho float64, dst []complex128, singularErr error) error {
	k := len(dst)
	g := make([]complex128, 5*k)
	sample := func(points int, delta float64) error {
		for i := range points {
			if err := eval(pointAt(s+complex(float64(i+1)*delta, 0)), g[i*k:(i+1)*k]); err != nil {
				return singularErr
			}
		}
		return nil
	}
	delta := poleStepFraction * rho
	if err := sample(3, delta); err != nil {
		return err
	}
	d := complex(delta, 0)
	residue := make([]float64, k)
	maxResidue := 0.0
	for j := range dst {
		residue[j] = cmplx.Abs(3 * d * (g[j] - 2*g[k+j] + g[2*k+j]))
		maxResidue = max(maxResidue, residue[j])
	}
	pole := make([]bool, k)
	order := 1
	for j := range dst {
		scale := max(cmplx.Abs(d*g[j]), cmplx.Abs(2*d*g[k+j]), cmplx.Abs(3*d*g[2*k+j]))
		if residue[j] > poleResidueTol*scale && residue[j] > poleResidueFloor*maxResidue {
			pole[j] = true
			order = max(order, int(math.Round(math.Log2(cmplx.Abs(g[j])/cmplx.Abs(g[k+j])))))
		}
	}
	weights := []complex128{3, -3, 1}
	if order > 1 {
		weights = []complex128{5, -10, 10, -5, 1}
		if err := sample(len(weights), rho*math.Pow(eps(), 1/float64(order+5))); err != nil {
			return err
		}
	}
	for j := range dst {
		if pole[j] {
			dst[j] = poleResponse
			continue
		}
		var v complex128
		for i, w := range weights {
			v += w * g[i*k+j]
		}
		dst[j] = v
	}
	return nil
}

func dcPoint(sys *System) complex128 {
	if sys.IsContinuous() {
		return 0
	}
	return 1
}

// poleGeometry locates s among the poles of the delay-free plant (A, E).
// rho is the distance from s to the nearest pole that is distinct from s,
// bounded by the overall spectral scale and, for internal delays, by 1/τ
// (continuous) or |z|/τ (discrete), over which e^{-sτ} or z^{-τ} varies.
// wide is rho with the k nearest poles also taken as s when all lie within
// poleClusterSpread·eps^{1/k} of the scale, the spread of a computed k-fold
// pole. near reports a computed pole near s as evalWithPoleLimit uses it.
type poleGeometry struct {
	rho, wide float64
	near      bool
}

func poleSpacing(sys *System, s complex128) (poleGeometry, error) {
	n, _, _ := sys.Dims()
	var poles []complex128
	if n > 0 {
		var err error
		if poles, err = newDescriptorPolicy(sys).polesEigen("pole limit", sys.A, n, polesStoredPencil); err != nil {
			return poleGeometry{}, err
		}
	}
	poles = slices.DeleteFunc(poles, func(p complex128) bool { return cmplx.IsInf(p) || cmplx.IsNaN(p) })
	scale := cmplx.Abs(s)
	for _, p := range poles {
		scale = max(scale, cmplx.Abs(p))
	}
	if scale == 0 {
		scale = 1
	}
	rho, near, relative := scale, false, false
	dist := make([]float64, len(poles))
	for i, p := range poles {
		d := cmplx.Abs(p - s)
		dist[i] = d
		if d > poleClusterTol*scale {
			rho = min(rho, d)
		} else if s == 0 {
			near = true
		}
		relative = relative || d <= poleRelativeTol*max(cmplx.Abs(s), cmplx.Abs(p))
	}
	slices.Sort(dist)
	cluster := 0
	for k, d := range dist {
		if d <= poleClusterSpread*math.Pow(eps(), 1/float64(k+1))*scale {
			cluster = k + 1
		}
	}
	wide := scale
	if cluster < len(dist) {
		wide = max(rho, dist[cluster])
	}
	if sys.LFT != nil {
		for _, tau := range sys.LFT.Tau {
			r := 1 / tau
			if !sys.IsContinuous() {
				r *= cmplx.Abs(s)
			}
			if r > 0 {
				rho, wide = min(rho, r), min(wide, r)
			}
		}
	}
	near = near || relative && dist[0] <= poleStepFraction*rho
	return poleGeometry{rho: rho, wide: wide, near: near}, nil
}

// eigenvalueRoundingTerms returns the eigenvalues of the n×n A with, for
// each nonzero one, |y|ᵀ|A||x| and |yᴴx| for its right and left
// eigenvectors x, y: ε times the first ratio over the second bounds, to
// first order, how far componentwise rounding of A moves it. ok is false
// where the factorization fails.
func eigenvalueRoundingTerms(A *mat.Dense, n int) (poles []complex128, yax, yx []float64, ok bool) {
	pe, ok := newPoleEigen(A)
	if !ok {
		return nil, nil, nil, false
	}
	yax, yx = pe.roundingTerms(A)
	for k, p := range pe.poles {
		if p == 0 {
			yax[k], yx[k] = 0, 0
		}
	}
	return pe.poles, yax, yx, true
}

// poleEigen holds the eigenvalues of A with right and left eigenvectors.
type poleEigen struct {
	poles []complex128
	x, y  mat.CDense
}

func newPoleEigen(A *mat.Dense) (*poleEigen, bool) {
	var eig storedEigen
	if !eig.Factorize(A, mat.EigenBoth) {
		return nil, false
	}
	pe := &poleEigen{poles: eig.Values(nil)}
	eig.VectorsTo(&pe.x)
	eig.LeftVectorsTo(&pe.y)
	return pe, true
}

// roundingTerms returns |y_k|ᵀ|A||x_k| and |y_kᴴx_k| for every eigenvalue.
func (pe *poleEigen) roundingTerms(A *mat.Dense) (yax, yx []float64) {
	n := len(pe.poles)
	yax, yx = make([]float64, n), make([]float64, n)
	x, y := pe.x.RawCMatrix(), pe.y.RawCMatrix()
	absA, absX := mat.NewDense(n, n, nil), mat.NewDense(n, n, nil)
	absA.Apply(func(_, _ int, v float64) float64 { return math.Abs(v) }, A)
	absX.Apply(func(i, k int, _ float64) float64 { return cabs(x.Data[i*x.Stride+k]) }, absX)
	var ax mat.Dense
	ax.Mul(absA, absX)
	dot := make([]complex128, n)
	for i := range n {
		xi, yi, axi := x.Data[i*x.Stride:][:n], y.Data[i*y.Stride:][:n], ax.RawRowView(i)
		for k, v := range yi {
			yax[k] += cabs(v) * axi[k]
			dot[k] += cmplx.Conj(v) * xi[k]
		}
	}
	for k, v := range dot {
		yx[k] = cabs(v)
	}
	return yax, yx
}

// coupling returns |y_j|ᵀ|A||x_k| and y_jᴴx_k.
func (pe *poleEigen) coupling(A *mat.Dense, j, k int) (yax float64, yx complex128) {
	raw := A.RawMatrix()
	n := raw.Rows
	for i := range n {
		yx += cmplx.Conj(pe.y.At(i, j)) * pe.x.At(i, k)
		ax := 0.0
		for l, v := range raw.Data[i*raw.Stride : i*raw.Stride+n] {
			ax += math.Abs(v) * cmplx.Abs(pe.x.At(l, k))
		}
		yax += cmplx.Abs(pe.y.At(i, j)) * ax
	}
	return yax, yx
}

const (
	unitRoundoff   = 0x1p-53
	ddUnitRoundoff = 0x1p-104
)

// l2 accumulates a Euclidean norm without overflow or underflow, as LAPACK
// dlassq.
type l2 struct{ scale, ssq float64 }

func (a *l2) add(v float64) {
	v = math.Abs(v)
	if v == 0 {
		return
	}
	if a.scale < v {
		a.ssq = 1 + a.ssq*(a.scale/v)*(a.scale/v)
		a.scale = v
	} else {
		a.ssq += (v / a.scale) * (v / a.scale)
	}
}

func (a *l2) addC(v complex128) {
	a.add(real(v))
	a.add(imag(v))
}

func (a l2) norm() float64 { return a.scale * math.Sqrt(a.ssq) }
