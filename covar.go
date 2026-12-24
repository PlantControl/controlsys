package controlsys

import (
	"cmp"
	"fmt"
	"math"

	"plantcontrol.org/v1/gonum/mat"
)

// Covar computes the steady-state output covariance P = E[y yᵀ] of sys driven
// by white noise with intensity W, as MATLAB covar(sys,W). For continuous
// models, entries fed by white noise through D are infinite.
//
// Delays are honoured exactly. Discrete delays (input, output, I/O and
// internal) are absorbed as poles at z=0 before the Lyapunov solve. For
// continuous models, input, output and I/O delays shift each path's impulse
// response, so P_ij = Σ_kl W_kl ∫ g_ik(t) g_jl(t) dt with
// g_ik(t) = D_ik δ(t-τ_ik) + c_i e^{A(t-τ_ik)} b_k for t > τ_ik; a D-path entry
// is infinite only when two feedthrough paths share the same total delay.
// Continuous internal delays have no finite-order form and return
// ErrContinuousInternalDelay. A model with no outputs has no covariance and
// returns ErrDimensionMismatch; with no inputs P is the p×p zero matrix.
// An entry beyond float64 range returns ErrOverflow and an unstable model
// ErrUnstable. When the state covariance is too sensitive to the rounding of A
// for 1e-6 accuracy, P is returned with ErrAccuracyUnverified.
//
// Only the symmetric part of W counts. Its positive and negative parts are
// propagated through the factors of their state covariances, so an entry of
// P is accurate to rounding relative to those terms.
func Covar(sys *System, W *mat.Dense) (*mat.Dense, error) {
	if err := requireFiniteSystem("Covar", sys); err != nil {
		return nil, err
	}
	if err := requireStandardCovarianceSystem(sys, "Covar"); err != nil {
		return nil, err
	}
	_, m, _ := sys.Dims()
	if err := validateCovarianceRole("Covar", covarianceInputNoise, W, m); err != nil {
		return nil, err
	}
	var err error
	if sys.IsDiscrete() && sys.HasDelay() {
		sys, err = sys.absorbDelay()
	} else {
		sys, err = finiteDimensionalModel(sys, "Covar")
	}
	if err != nil {
		return nil, err
	}
	n, m, p := sys.Dims()
	stable, err := sys.isStable(polesStoredPencil)
	if err != nil {
		return nil, err
	}
	if !stable {
		return nil, fmt.Errorf("Covar: system is unstable: %w", ErrUnstable)
	}
	if p == 0 {
		return nil, fmt.Errorf("Covar: model has no outputs: %w", ErrDimensionMismatch)
	}
	P := mat.NewDense(p, p, nil)
	if m == 0 {
		return P, nil
	}
	noise, err := newNoiseFactors(W, m)
	if err != nil {
		return nil, err
	}
	if sys.IsContinuous() && sys.HasDelay() {
		return covarContinuousDelayed(sys, noise)
	}
	var unverified error
	if n > 0 {
		unverified, err = noise.stateCovariance(sys.A, sys.B, sys.IsDiscrete(), func(sign float64, g *gramian) {
			c, eC := pow2Scaled(sys.C)
			addOuter(P, sign, g.times(c, true), eC+g.e)
		})
		if err != nil {
			return nil, err
		}
	}
	feedthrough := func(i, j int) float64 {
		return noise.product(sys.D.RawRowView(i), sys.D.RawRowView(j), nil)
	}
	for i := range p {
		for j := range p {
			d := feedthrough(i, j)
			if sys.IsDiscrete() {
				P.Set(i, j, P.At(i, j)+d)
				d = 0
			}
			if err := finishCovarEntry(P, i, j, d); err != nil {
				return nil, err
			}
		}
	}
	return P, unverified
}

// noiseFactors is the symmetric part of a noise intensity W as G₊·G₊ᵀ −
// G₋·G₋ᵀ; G₋ is nil for a covariance, that is a semidefinite W.
type noiseFactors struct {
	w      *mat.Dense
	gp, gm *mat.Dense
}

func newNoiseFactors(W *mat.Dense, m int) (*noiseFactors, error) {
	f := &noiseFactors{w: mat.NewDense(m, m, nil)}
	sym := mat.NewSymDense(m, nil)
	for i := range m {
		for j := range m {
			f.w.Set(i, j, 0.5*W.At(i, j)+0.5*W.At(j, i))
			sym.SetSym(i, j, f.w.At(i, j))
		}
	}
	var eig mat.EigenSym
	if !eig.Factorize(sym, true) {
		return nil, fmt.Errorf("Covar: eigenvalues of W did not converge: %w", ErrSchurFailed)
	}
	vals := eig.Values(nil)
	var v mat.Dense
	eig.VectorsTo(&v)
	tol := 0.0
	for _, l := range vals {
		tol = math.Max(tol, float64(m)*eps()*math.Abs(l))
	}
	side := func(sign float64) *mat.Dense {
		g := mat.NewDense(m, m, nil)
		any := false
		for j, l := range vals {
			if sign*l > tol || sign > 0 && l > 0 {
				any = true
				for i := range m {
					g.Set(i, j, v.At(i, j)*math.Sqrt(math.Abs(l)))
				}
			}
		}
		if !any && sign < 0 {
			return nil
		}
		return g
	}
	f.gp, f.gm = side(1), side(-1)
	return f, nil
}

// stateCovariance calls add with the sign and the gramian of each part of the
// state covariance of ẋ = Ax + Bw (x⁺ = Ax + Bw), w of intensity W.
func (f *noiseFactors) stateCovariance(A, B *mat.Dense, discrete bool, add func(sign float64, g *gramian)) (unverified, err error) {
	for i, g := range [2]*mat.Dense{f.gp, f.gm} {
		if g == nil {
			continue
		}
		var bg mat.Dense
		b, e := pow2Scaled(B)
		bg.Mul(b, g)
		x, err := newGramian("Covar", A, &bg, discrete)
		if x == nil {
			return nil, err
		}
		x.e += e
		unverified = cmp.Or(unverified, err)
		add(1-2*float64(i), x)
	}
	return unverified, nil
}

// product returns Σ d1ₖ·Wₖₗ·d2ₗ over the pairs with use(k, l), or 0 when that
// is the rounding of its terms.
func (f *noiseFactors) product(d1, d2 []float64, use func(k, l int) bool) float64 {
	sum, size := 0.0, 0.0
	for k, x := range d1 {
		for l, y := range d2 {
			if use == nil || use(k, l) {
				t := x * f.w.At(k, l) * y
				sum += t
				size += math.Abs(t)
			}
		}
	}
	if isFinite(size) && math.Abs(sum) <= float64(len(d1)*len(d2))*eps()*size {
		return 0
	}
	return sum
}

// addOuter adds sign·MᵀM·4ᵉ to P.
func addOuter(P *mat.Dense, sign float64, M *mat.Dense, e int) {
	var t mat.Dense
	t.Mul(M.T(), M)
	ldexpDense(&t, 2*e)
	t.Scale(sign, &t)
	P.Add(P, &t)
}

// covarContinuousDelayed evaluates P_ij = Σ_kl W_kl ∫ g_ik g_jl for a
// continuous model with external delays τ_ik. Inputs sharing a delay column
// share one copy of the state, so the state cross-covariances
// Y_GH = Σ_{k∈G,l∈H} W_kl ∫ e^{At} b_k b_lᵀ e^{Aᵀt} dt come from a single
// Lyapunov solve on blkdiag(A,…,A).
func covarContinuousDelayed(sys *System, noise *noiseFactors) (*mat.Dense, error) {
	n, m, p := sys.Dims()
	tau := effectiveIODelayData(sys, p, m, true)

	group := make([]int, m)
	var reps []int
	for k := range m {
		group[k] = -1
		for g, r := range reps {
			same := true
			for i := range p {
				if !sameDelay(tau[i*m+k], tau[i*m+r]) {
					same = false
					break
				}
			}
			if same {
				group[k] = g
				break
			}
		}
		if group[k] < 0 {
			group[k] = len(reps)
			reps = append(reps, k)
		}
	}
	ng := len(reps)

	expCache := map[float64]*mat.Dense{}
	expA := func(t float64) *mat.Dense {
		if e, ok := expCache[t]; ok {
			return e
		}
		var at, e mat.Dense
		at.Scale(t, sys.A)
		expGuarded(&e, &at)
		expCache[t] = &e
		return &e
	}

	P := mat.NewDense(p, p, nil)
	var unverified error
	if n > 0 {
		N := n * ng
		aAug := mat.NewDense(N, N, nil)
		bAug := mat.NewDense(N, m, nil)
		for g := range ng {
			aAug.Slice(g*n, (g+1)*n, g*n, (g+1)*n).(*mat.Dense).Copy(sys.A)
		}
		for k := range m {
			for r := range n {
				bAug.Set(group[k]*n+r, k, sys.B.At(r, k))
			}
		}
		Y := mat.NewDense(N, N, nil)
		var err error
		unverified, err = noise.stateCovariance(aAug, bAug, false, func(sign float64, g *gramian) {
			addOuter(Y, sign, mat.NewDense(N, N, g.r), g.e)
		})
		if err != nil {
			return nil, err
		}

		ci := mat.NewDense(1, n, nil)
		cj := mat.NewDense(1, n, nil)
		var tmp, row, v mat.Dense
		for i := range p {
			ci.Copy(sys.C.Slice(i, i+1, 0, n))
			for j := range p {
				cj.Copy(sys.C.Slice(j, j+1, 0, n))
				sum := 0.0
				for g, kg := range reps {
					for h, lh := range reps {
						ygh := Y.Slice(g*n, (g+1)*n, h*n, (h+1)*n)
						delta := tau[i*m+kg] - tau[j*m+lh]
						if sameDelay(tau[i*m+kg], tau[j*m+lh]) {
							delta = 0
						}
						if delta >= 0 {
							tmp.Mul(ci, ygh)
							row.Mul(&tmp, expA(delta).T())
						} else {
							tmp.Mul(ci, expA(-delta))
							row.Mul(&tmp, ygh)
						}
						v.Mul(&row, cj.T())
						sum += v.At(0, 0)
					}
				}
				for k := range m {
					for l := range m {
						wkl := noise.w.At(k, l)
						if wkl == 0 {
							continue
						}
						delta := tau[i*m+k] - tau[j*m+l]
						switch {
						case sameDelay(tau[i*m+k], tau[j*m+l]):
						case delta > 0 && sys.D.At(i, k) != 0:
							row.Mul(cj, expA(delta))
							sum += sys.D.At(i, k) * wkl * dotCol(&row, sys.B, l)
						case delta < 0 && sys.D.At(j, l) != 0:
							row.Mul(ci, expA(-delta))
							sum += sys.D.At(j, l) * wkl * dotCol(&row, sys.B, k)
						}
					}
				}
				P.Set(i, j, sum)
			}
		}
	}

	for i := range p {
		for j := range p {
			impulse := noise.product(sys.D.RawRowView(i), sys.D.RawRowView(j), func(k, l int) bool {
				return sameDelay(tau[i*m+k], tau[j*m+l])
			})
			if err := finishCovarEntry(P, i, j, impulse); err != nil {
				return nil, err
			}
		}
	}
	return P, unverified
}

// finishCovarEntry makes P[i,j] infinite when feedthrough noise reaches it, and
// otherwise rejects a non-finite state part.
func finishCovarEntry(P *mat.Dense, i, j int, feedthrough float64) error {
	if feedthrough != 0 {
		P.Set(i, j, math.Inf(int(math.Copysign(1, feedthrough))))
		return nil
	}
	if v := P.At(i, j); !isFinite(v) {
		return fmt.Errorf("Covar: P[%d,%d] is %g: %w", i, j, v, ErrOverflow)
	}
	return nil
}

func dotCol(row, B *mat.Dense, col int) float64 {
	_, n := row.Dims()
	s := 0.0
	for r := range n {
		s += row.At(0, r) * B.At(r, col)
	}
	return s
}

// sameDelay treats delays assembled from different input/output/IO sums as
// equal when they differ only by rounding.
func sameDelay(a, b float64) bool {
	return math.Abs(a-b) <= 1e-12*math.Max(1, math.Max(math.Abs(a), math.Abs(b)))
}
