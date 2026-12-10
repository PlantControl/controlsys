package controlsys

import (
	"fmt"
	"math"
	"math/cmplx"
	"slices"

	"plantcontrol.org/v1/gonum/mat"
)

// tfNormalizeMinExp is the least binary exponent at which
// pow2NormalizedTF moves a model: one within 2^±64 of unit scale is judged
// as stored only.
const tfNormalizeMinExp = 64

// tfStiffMinExp is the least binary exponent by which the slow time scale
// of pow2NormalizedTF must lie below the largest entry of Â: a closer one
// moves the windows of tf's roots only at their edges.
const tfStiffMinExp = 32

// pow2NormalizedTF carries the explicit model sys and its transfer function
// tf exactly to coordinates of unit scale for the certificate: a
// power-of-two diagonal similarity Â = T⁻¹AT balancing A
// (pow2BalanceRealization, with B and C as weights when weighted), for a
// continuous model the time scaling A′ = 2⁻ᵃÂ, 2ᵃ about the largest
// entry of Â or, when slow, the least |λ| of Â beyond its componentwise
// rounding bound (eigenRoundingBounds), when 2^tfStiffMinExp below the
// largest entry, and the input and output
// scalings B′ = 2⁻ᵝT⁻¹B, C′ = 2⁻ᵞCT, D′ = 2⁻ᵏD, κ = β + γ − a, so that
// G′(s) = 2⁻ᵏG(2ᵃs), and tf's coefficients alike. Every value is
// multiplied by a power of two and must round-trip, so the response, its
// componentwise terms and the rounding of the stored data map exactly and
// tf is within terms of sys exactly when the image is within terms of the
// image model: the certificate's floors, determinacy, ladders and windows,
// which are not invariant under these scalings, then read the model at
// unit scale. False when sys is within 2^±tfNormalizeMinExp of unit scale
// (balancing spread, a, β and γ) or a value does not round-trip.
func pow2NormalizedTF(sys *System, tf *TransferFunc, weighted, slow bool) (*System, *TransferFunc, bool) {
	n, m, p := sys.Dims()
	if n == 0 || m == 0 || p == 0 || sys.E != nil {
		return nil, nil, false
	}
	maxExp := func(v []float64) int {
		mx := 0.0
		for _, x := range v {
			mx = math.Max(mx, math.Abs(x))
		}
		if mx == 0 || !isFinite(mx) {
			return 0
		}
		_, e := math.Frexp(mx)
		return e
	}
	far := func(e int) bool { return e <= -tfNormalizeMinExp || e >= tfNormalizeMinExp }
	bal := make([]float64, n*n)
	ar, br, cr := sys.A.RawMatrix(), sys.B.RawMatrix(), sys.C.RawMatrix()
	copyStrided(bal, n, ar.Data, ar.Stride, n, n)
	bh, ch := make([]float64, n*m), make([]float64, p*n)
	copyStrided(bh, m, br.Data, br.Stride, n, m)
	copyStrided(ch, n, cr.Data, cr.Stride, p, n)
	b0, c0 := maxExp(bh), maxExp(ch)
	for i := range bh {
		bh[i] = math.Ldexp(bh[i], -b0)
	}
	for i := range ch {
		ch[i] = math.Ldexp(ch[i], -c0)
	}
	exp := make([]int, n)
	if weighted {
		pow2BalanceRealization(bal, bh, ch, n, m, p, exp)
	} else {
		pow2BalanceRealization(bal, nil, nil, n, 0, 0, exp)
	}
	lo, hi := 0, 0
	for _, e := range exp {
		lo, hi = min(lo, e), max(hi, e)
	}
	ta := 0
	if sys.Dt == 0 {
		ta = maxExp(bal)
	}
	for i := range n {
		for j := range m {
			bh[i*m+j] = math.Ldexp(br.Data[i*br.Stride+j], -exp[i])
		}
	}
	for i := range p {
		for j := range n {
			ch[i*n+j] = math.Ldexp(cr.Data[i*cr.Stride+j], exp[j])
		}
	}
	beta, gamma := maxExp(bh), maxExp(ch)
	if hi-lo < tfNormalizeMinExp && !far(ta) && !far(beta) && !far(gamma) {
		return nil, nil, false
	}
	if slow && sys.Dt == 0 {
		evals, beta, ok := eigenRoundingBounds(mat.NewDense(n, n, slices.Clone(bal)))
		if !ok {
			return nil, nil, false
		}
		least := math.Inf(1)
		for k, v := range evals {
			if a := cmplx.Abs(v); a > beta[k] {
				least = math.Min(least, a)
			}
		}
		if !isFinite(least) {
			return nil, nil, false
		}
		_, slowExp := math.Frexp(least)
		if ta-slowExp < tfStiffMinExp {
			return nil, nil, false
		}
		ta = slowExp
	}
	kappa := beta + gamma - ta
	ok := true
	ld := func(v float64, e int) float64 {
		y := math.Ldexp(v, e)
		if v != 0 && (!isFinite(y) || math.Ldexp(y, -e) != v) {
			ok = false
		}
		return y
	}
	an := make([]float64, n*n)
	for i, v := range bal {
		an[i] = ld(v, -ta)
	}
	bn := make([]float64, n*m)
	for i := range n {
		for j := range m {
			bn[i*m+j] = ld(br.Data[i*br.Stride+j], -exp[i]-beta)
		}
	}
	cn := make([]float64, p*n)
	for i := range p {
		for j := range n {
			cn[i*n+j] = ld(cr.Data[i*cr.Stride+j], exp[j]-gamma)
		}
	}
	dn := make([]float64, p*m)
	if sys.D != nil {
		dr := sys.D.RawMatrix()
		for i := range p {
			for j := range m {
				dn[i*m+j] = ld(dr.Data[i*dr.Stride+j], -kappa)
			}
		}
	}
	out := &TransferFunc{Dt: tf.Dt, Num: make([][][]float64, len(tf.Num)), Den: make([][]float64, len(tf.Den))}
	for i, den := range tf.Den {
		ld0 := len(den) - 1
		out.Den[i] = make([]float64, len(den))
		for k, c := range den {
			out.Den[i][k] = ld(c, -ta*k)
		}
		out.Num[i] = make([][]float64, len(tf.Num[i]))
		for j, num := range tf.Num[i] {
			ln := len(num) - 1
			out.Num[i][j] = make([]float64, len(num))
			for k, c := range num {
				out.Num[i][j][k] = ld(c, ta*(ln-k-ld0)-kappa)
			}
		}
	}
	if !ok {
		return nil, nil, false
	}
	ns, err := New(mat.NewDense(n, n, an), mat.NewDense(n, m, bn), mat.NewDense(p, n, cn), mat.NewDense(p, m, dn), sys.Dt)
	if err != nil {
		return nil, nil, false
	}
	return ns, out, true
}

// pow2BalanceRealization is pow2Balance on the realization (a, b, c), the
// off-diagonal row and column sums of state i taking in row i of b and
// column i of c, so that a state coupled to the others one way only is
// still held by its input and output, and adds to exp the exponent of each
// d_i; a and its scalings stay exact, while b and c, weights only, are
// scaled along unchecked. The sweeps are capped, the weights' rounding
// aside.
func pow2BalanceRealization(a, b, c []float64, n, m, p int, exp []int) {
	normal := func(v float64) bool { return v == 0 || math.Abs(v) >= 0x1p-1022 && !math.IsInf(v, 0) }
	for changed, it := true, 0; changed && it < 100; it++ {
		changed = false
		for i := range n {
			var cs, rs float64
			for j := range n {
				if j != i {
					cs += math.Abs(a[j*n+i])
					rs += math.Abs(a[i*n+j])
				}
			}
			for k := range p {
				cs += math.Abs(c[k*n+i])
			}
			for k := range m {
				rs += math.Abs(b[i*m+k])
			}
			if cs == 0 || rs == 0 || !isFinite(cs+rs) {
				continue
			}
			_, ec := math.Frexp(cs)
			_, er := math.Frexp(rs)
			k := (er - ec) / 2
			if k == 0 || !(math.Ldexp(cs, k)+math.Ldexp(rs, -k) < cs+rs) {
				continue
			}
			ok := true
			for j := range n {
				if j != i {
					ok = ok && normal(math.Ldexp(a[j*n+i], k)) && normal(math.Ldexp(a[i*n+j], -k))
				}
			}
			if !ok {
				continue
			}
			for j := range n {
				if j != i {
					a[j*n+i] = math.Ldexp(a[j*n+i], k)
					a[i*n+j] = math.Ldexp(a[i*n+j], -k)
				}
			}
			for q := range p {
				c[q*n+i] = math.Ldexp(c[q*n+i], k)
			}
			for q := range m {
				b[i*m+q] = math.Ldexp(b[i*m+q], -k)
			}
			exp[i] += k
			changed = true
		}
	}
}

// eigenAxisRefutes judges tf of the explicit model sys at the axis probes
// of the eigenvalues of A (eigenAxisProbes) with the pencil judge,
// returning the refuted entries and why at the first point that refutes,
// "" where none does: the schedule probes the roots of tf, which a wrong
// tf misplaces, while the modes of A are where the response it misses
// lives.
func eigenAxisRefutes(sys *System, tf *TransferFunc) ([]int, string) {
	var e storedEigen
	if !e.Factorize(sys.A, mat.EigenNone) {
		return nil, ""
	}
	pts := eigenAxisProbes(e.Values(nil), sys.Dt != 0)
	if len(pts) == 0 {
		return nil, ""
	}
	_, poles, _, _, ok := tfShape(tf)
	if !ok {
		return nil, ""
	}
	pencil := identityPencil(sys)
	judge := pencilPointJudge(pencil, tf, newTFRows(tf), nil)(poles)
	for k, jp := range judge(pts, true) {
		if jp.refuted {
			return jp.refutedEntries, fmt.Sprintf("refuted at eigenvalue probe %.4g (%.3g× the threshold), entries %v", pts[k], jp.worst, jp.refutedEntries)
		}
	}
	return nil, ""
}
