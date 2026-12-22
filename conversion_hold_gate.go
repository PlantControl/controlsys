package controlsys

import (
	"errors"
	"fmt"
	"math"
	"math/big"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/lapack"
	"plantcontrol.org/v1/gonum/mat"
)

// errHoldUnverified comes with the ZOH, FOH or Tustin model of a
// descriptor whose DC gain is not verified against DCGain of the caller's
// model (holdGate); C2D and C2DMap return it as ErrAccuracyUnverified.
var errHoldUnverified = errors.New("discretized model not verified")

func holdUnverified(format string, args ...any) error {
	return fmt.Errorf(format+": %w", append(args, errHoldUnverified)...)
}

// holdGated reports a C2D of sys by method that holdGate judges: a
// continuous model, explicit or descriptor (I/O and internal delays
// allowed), by ZOH, FOH or Tustin.
func holdGated(sys *System, method C2DMethod) bool {
	switch method {
	case "", C2DMethodZOH, C2DMethodFOH, C2DMethodTustin:
	default:
		return false
	}
	return sys.IsContinuous()
}

func explicitHoldCheck(sys, out *System) error {
	return newC2DGate(sys).check(out)
}

// newC2DGate enables the finite-channel check for public conversions.
// Time-response checks have their own error bounds and use newHoldGate.
func newC2DGate(sys *System) *holdGate {
	gate := newHoldGate(sys)
	if gate.besidePole != nil && sys.IsContinuous() {
		if !sys.HasInternalDelay() {
			gate.err = nil
		} else if !sys.IsDescriptor() {
			return &holdGate{}
		}
	}
	return gate
}

// holdGate is the DC gate of ZOH, FOH and Tustin C2D of a descriptor: the
// model is nil only where, entry by entry, its DC gain ĥ, exact for its
// stored entries, lies within the descriptor bar (dcBar) of g0 = DCGain of
// the caller's delay-free model, plus the rounding ε·S of the result's own
// entries,
//
//	S = |D| + Σ|C||X| + |C(I − Φ)⁻¹|·(|Φ||X| + |Γ|),  X = (I − Φ)⁻¹Γ,
//
// the first-order change of ĥ under ε-relative changes of (Φ, Γ, C, D).
// That allowance counts only where ε·S ≤ √ε·max(|g0|, T0), T0 the caller's
// terms, and I − Φ is not near singular: a poor realization inflates its
// own S. The test is |ĥ − g0| + err(ĥ) + err(g0) ≤ bar, err(g0) = ε·T0 +
// ½ulp by the DCGain contract and err(ĥ) DCGain's bound on the result. An
// entry of g0 that is ±Inf (a pole at DC) is not gated. Finite entries
// beside it use checkMixed on public conversions without internal delays.
// refused marks a
// fold taken for a stiff split that was not certified: always unverified.
//
// With internal delays, g0 is the DC gain of the closed DC pencil
// (lftClosedAtDC), certified by its own solve or else DCGain of the
// pencil, unverified where that pencil is exactly singular (its stand-in
// limit is not the model's), T0 its terms, and the bar is that pencil's with each delay
// channel kept as its own block (channelBar); where C2, D21 and D22 are
// zero they are the delay-free core's. The result is read with its delays
// closed (delaysClosedAtDC) and its delay states balanced by powers of two
// (balanceDelayStates), which leaves ĥ and S exactly as they are; where its
// C2, D21 and D22 are zero, as its delay-free core.
type holdGate struct {
	g0      *mat.Dense
	err     error
	bar     dcBar
	gated   bool
	refused error
	// besidePole holds the source when g0 has both ±Inf and finite entries.
	besidePole *System
}

func newHoldGate(sys *System) *holdGate {
	ref, barRef, channels := lftClosedAtDC(ioDelayFree(sys))
	n, m, p := ref.Dims()
	if m == 0 || p == 0 {
		return &holdGate{}
	}
	x0, e := 0.0, (*mat.Dense)(nil)
	if ref.IsDiscrete() {
		x0, e = 1, ref.E
	}
	var solved []dd
	var g0 *mat.Dense
	var lu []float64
	var ipiv []int
	if n > 0 {
		if r := solveDCRegular(e, ref.A, ref.B, ref.C, ref.D, x0, n > exactDetMaxOrder); r.solveErr == nil && !r.overflow && r.certified {
			g0, solved, lu, ipiv = r.g, r.x, r.lu, r.ipiv
		}
	}
	if g0 == nil {
		if channels > 0 && descriptorDCPencilSingular(ref) {
			return &holdGate{err: holdUnverified("closed DC pencil exactly singular")}
		}
		var err error
		if g0, err = ref.DCGain(); err != nil {
			return &holdGate{err: holdUnverified("DCGain of the model: %v", err)}
		}
	}
	gate := &holdGate{g0: g0}
	for _, v := range g0.RawMatrix().Data {
		if !math.IsInf(v, 0) {
			gate.gated = true
		} else if gate.err == nil {
			gate.err = holdUnverified("DCGain of the model has a pole at DC")
		}
	}
	if !gate.gated {
		gate.err = nil
		return gate
	}
	if gate.err != nil {
		gate.besidePole = ref
		return gate
	}
	if channels == 0 {
		gate.bar = newDCBarSolved(barRef, solved, lu, ipiv)
	} else {
		gate.bar = newDCBarSolved(barRef, solved, nil, nil)
	}
	if channels > 0 && gate.bar.reason == "" {
		gate.bar = channelBar(ref, barRef, channels, gate.bar, lu, ipiv)
	}
	if gate.bar.reason != "" {
		gate.err = holdUnverified("%s", gate.bar.reason)
	}
	return gate
}

// check returns nil where out passes the gate, else errHoldUnverified.
func (g *holdGate) check(out *System) error {
	if g.refused != nil {
		return holdUnverified("%v", g.refused)
	}
	if g.err != nil {
		return g.err
	}
	if !g.gated {
		return nil
	}
	if err := finiteSystemMatrices("result", out, ErrOverflow); err != nil {
		return holdUnverified("%v", err)
	}
	if g.besidePole != nil {
		return g.checkMixed(out)
	}
	if L := out.LFT; L != nil && allZeroDense(L.C2) && allZeroDense(L.D21) && allZeroDense(L.D22) {
		core := *out
		core.LFT = nil
		out = &core
	} else if L != nil {
		n, _, _ := out.Dims()
		out = balanceDelayStates(delaysClosedAtDC(out), n)
	}
	h, herr, allow, ok := holdDC(out)
	if !ok {
		return holdUnverified("DC gain of the result is not resolved")
	}
	m := g.bar.m
	p, _ := g.g0.Dims()
	for k := range p * m {
		ref, gk := g.g0.At(k/m, k%m), h.At(k/m, k%m)
		need := mddAbs(mddSub(gk, ref)) + herr[k] + 0x1p-52*g.bar.terms[k] + halfUlp(ref)
		a := 0.0
		if allow != nil && allow[k] <= math.Sqrt(0x1p-52)*math.Max(math.Abs(ref), g.bar.terms[k]) {
			a = allow[k]
		}
		if !(need <= math.MaxFloat64) || !g.bar.within(k, need, a) {
			return holdUnverified("DC gain %v of the result (entry %d,%d) is not within the descriptor bar of DCGain %v", gk, k/m, k%m, ref)
		}
	}
	return nil
}

// checkMixed checks finite entries against the singular-pencil floor
// u·(2|g0 − D| + |D|). At a common pole, even a tiny residual in a
// cancelled channel can give an infinite limit. Compare the exact limits
// of the stored pencils and require the same bound against DCGain.
func (g *holdGate) checkMixed(out *System) error {
	ref := g.besidePole
	n, m, p := ref.Dims()
	if _, mo, po := out.Dims(); mo != m || po != p || out.HasInternalDelay() {
		return holdUnverified("cannot check finite DC entries beside a pole")
	}
	u := new(big.Rat).SetFloat64(4 * float64(n+5) * 0x1p-52)
	for i := range p {
		for j, observed := range g.g0.RawRowView(i) {
			if math.IsInf(observed, 0) {
				continue
			}
			src := finiteDCEntry(ref, i, j)
			dst := finiteDCEntry(out, i, j)
			reported := new(big.Rat).SetFloat64(observed)
			if src == nil || dst == nil || reported == nil {
				return holdUnverified("finite DC limit not resolved at entry (%d,%d)", i, j)
			}
			d := new(big.Rat).SetFloat64(ref.D.At(i, j))
			if !withinDCFloor(src, dst, d, u) || !withinDCFloor(reported, dst, d, u) {
				return holdUnverified("DC gain of the result at entry (%d,%d) is outside the finite-entry bound beside a pole", i, j)
			}
		}
	}
	return nil
}

func withinDCFloor(g, h, d, u *big.Rat) bool {
	var b, r big.Rat
	b.Sub(g, d)
	b.Abs(&b)
	b.Add(&b, &b)
	b.Add(&b, r.Abs(d))
	b.Mul(&b, u)
	r.Sub(h, g)
	return r.Abs(&r).Cmp(&b) <= 0
}

// finiteDCEntry returns nil for a pole or an unresolved pencil.
func finiteDCEntry(s *System, i, j int) *big.Rat {
	n, _, _ := s.Dims()
	if n == 0 {
		return new(big.Rat).SetFloat64(s.D.At(i, j))
	}
	x0 := 0.
	if s.IsDiscrete() {
		x0 = 1
	}
	b := s.B.Slice(0, n, j, j+1).(*mat.Dense)
	c := s.C.Slice(i, i+1, 0, n).(*mat.Dense)
	d := s.D.Slice(i, i+1, j, j+1).(*mat.Dense)
	z, p, lead, shift := pencilLeadingRatio(s.E, s.A, b, c, d, x0)
	switch {
	case lead == nil:
		return nil
	case z < 0 || z > p:
		return new(big.Rat)
	case z < p:
		return nil
	}
	den := new(big.Int).Lsh(lead.Denom(), uint(shift))
	return new(big.Rat).SetFrac(lead.Num(), den)
}

// lftClosedAtDC returns the DC pencil of the delay-free sys or of sys with
// its internal delays closed, the identity at s = 0: the delayed signals w
// become algebraic states of 0 = A·x + B2·w + B·u,
// 0 = C2·x + (D22 − I)·w + D21·u, output C·x + D12·w + D·u. pencil holds it
// as the discrete descriptor E′ − A′ at z = 1, A′ = [A B2; C2 D22] and
// E′ = blkdiag(0, I), or blkdiag(E, I) for a discrete sys (E = I where
// nil), whose entries are stored ones, so its DC solve takes I − D22
// without rounding; bar holds it, for a continuous sys, as the continuous
// descriptor A′ − E′, E = blkdiag(E, 0), for its bar (channelBar), with
// channels the N delay channels, its last N states. Where C2, D21 and D22
// are zero, w ≡ 0 and both are the delay-free core, with no channels.
func lftClosedAtDC(sys *System) (pencil, bar *System, channels int) {
	pencil, channels = lftClosedPencil(sys)
	if channels == 0 {
		return pencil, pencil, 0
	}
	n := pencil.A.RawMatrix().Rows - channels
	Ac := denseCopy(pencil.A)
	for i := range channels {
		Ac.Set(n+i, n+i, Ac.At(n+i, n+i)-1)
	}
	Ec := newDense(n+channels, n+channels)
	if n > 0 {
		setBlock(Ec, 0, 0, sys.E)
	}
	return pencil, &System{A: Ac, B: pencil.B, C: pencil.C, D: sys.D, E: Ec}, channels
}

// lftClosedPencil is the pencil and channels of lftClosedAtDC, without its
// bar model.
func lftClosedPencil(sys *System) (pencil *System, channels int) {
	L := sys.LFT
	if L == nil {
		return sys, 0
	}
	if allZeroDense(L.C2) && allZeroDense(L.D21) && allZeroDense(L.D22) {
		core := *sys
		core.LFT = nil
		return &core, 0
	}
	n, m, p := sys.Dims()
	N := sys.internalDelayCount()
	A, B, C, E := newDense(n+N, n+N), newDense(n+N, m), newDense(p, n+N), newDense(n+N, n+N)
	if n > 0 {
		setBlock(A, 0, 0, sys.A)
		setBlock(A, 0, n, L.B2)
		setBlock(A, n, 0, L.C2)
		setBlock(B, 0, 0, sys.B)
		setBlock(C, 0, 0, sys.C)
	}
	setBlock(A, n, n, L.D22)
	setBlock(B, n, 0, L.D21)
	setBlock(C, 0, n, L.D12)
	if sys.IsDiscrete() {
		setBlockOrIdentity(E, 0, sys.E, n)
	}
	for i := range N {
		E.Set(n+i, n+i, 1)
	}
	return &System{A: A, B: B, C: C, D: sys.D, E: E, Dt: 1}, N
}

// channelBar is b, newDCBar of the continuous closed DC pencil bar of
// lftClosedAtDC, with the bar of each entry (i, j) taken with each of the
// last N states (delay channels) as its own block: dcBar's
// u·(ĉ·m̂·â·m̂·b̂ + ĉ·m̂·b̂ + |D_ij|) with the (1+N)-vectors ĉ = [‖C_i‖,
// |D12_ik|], b̂ = [‖B_j‖; |D21_kj|] and the matrices â = [‖A‖, ‖B2_·k‖;
// ‖C2_k·‖, |D22_kl|], the stored blocks of pencil's A′ (the identity, the
// delay at DC, is exact and not data), m̂ the same block norms of
// M = (−Ã)⁻¹, Ã bar's A, Frobenius norms. lu and ipiv, where not nil, are
// the LU factors of −Ã (the double E′ − A′ of the certified g0 solve). Rescaling a delay channel (w_k → α·w_k) or the state
// equation, both exact equivalences of the model, acts on them as a
// diagonal similarity that cancels; one pencil norm would not. With N = 0
// it is dcBar's.
func channelBar(pencil, bar *System, N int, b dcBar, lu []float64, ipiv []int) dcBar {
	q, m, p := bar.Dims()
	n := q - N
	ar := bar.A.RawMatrix()
	if lu == nil {
		lu = make([]float64, q*q)
		for i := range q {
			for j := range q {
				lu[i*q+j] = -ar.Data[i*ar.Stride+j]
			}
		}
		ipiv = make([]int, q)
		if !impl.Dgetrf(q, q, lu, q, ipiv) {
			b.reason = "DC pencil not invertible"
			return b
		}
	}
	inv := make([]float64, q*q)
	for i := range q {
		inv[i*q+i] = 1
	}
	impl.Dgetrs(blas.NoTrans, q, q, lu, q, ipiv, inv, q)
	K := 1 + N
	var scaled []dcMagnitude
	if channelInverseRisk(bar.A, lu, inv) {
		scaled = wideDCInverse(pencil)
		if scaled == nil {
			b.reason = "DC channel inverse outside working range"
			return b
		}
	}
	blockNorms := func(data []float64, stride int, wide []dcMagnitude) []dcMagnitude {
		out := make([]dcMagnitude, K*K)
		for i := range q {
			bi := 0
			if i >= n {
				bi = 1 + i - n
			}
			for j := range q {
				bj := 0
				if j >= n {
					bj = 1 + j - n
				}
				v := dcScale(math.Abs(data[i*stride+j]))
				if wide != nil {
					v = wide[i*stride+j]
				}
				out[bi*K+bj] = out[bi*K+bj].hypotScaled(v)
			}
		}
		return out
	}
	pr := pencil.A.RawMatrix()
	ah, mh := blockNorms(pr.Data, pr.Stride, nil), blockNorms(inv, q, scaled)
	br, cr := bar.B.RawMatrix(), bar.C.RawMatrix()
	ch, bh := make([]dcMagnitude, K), make([]dcMagnitude, K)
	r, x := make([]dcMagnitude, K), make([]dcMagnitude, K)
	b.bar, b.lu = make([]float64, p*m), nil
	for i := range p {
		for j := range m {
			clear(ch)
			clear(bh)
			for l := range q {
				bl := 0
				if l >= n {
					bl = 1 + l - n
				}
				ch[bl] = ch[bl].hypot(cr.Data[i*cr.Stride+l])
				bh[bl] = bh[bl].hypot(br.Data[l*br.Stride+j])
			}
			clear(r)
			clear(x)
			for c := range K {
				for l := range K {
					r[c] = r[c].add(ch[l].mul(mh[l*K+c]))
					x[c] = x[c].add(mh[c*K+l].mul(bh[l]))
				}
			}
			t := dcScale(b.absD[i*m+j])
			for c := range K {
				t = t.add(r[c].mul(bh[c]))
				for l := range K {
					t = t.add(r[c].mul(ah[c*K+l]).mul(x[l]))
				}
			}
			v := t.mul(dcScale(b.u)).value()
			if math.IsNaN(v) || math.IsInf(v, 0) {
				b.reason = "DC bar not finite"
			}
			b.bar[i*m+j] = v
		}
	}
	return b
}

// A small entry of the inverse can be multiplied by a large delay
// channel gain. Check the range of the pencil too, since a multiplier
// in the LU factors may have rounded all the way to zero.
func channelInverseRisk(a *mat.Dense, lu, inv []float64) bool {
	lo, hi := math.Inf(1), 0.0
	ar := a.RawMatrix()
	for i := range ar.Rows {
		for _, v := range ar.Data[i*ar.Stride : i*ar.Stride+ar.Cols] {
			if v != 0 {
				lo = min(lo, math.Abs(v))
				hi = max(hi, math.Abs(v))
			}
		}
	}
	if hi*0x1p-1022 > lo {
		return true
	}
	if n := ar.Rows; n <= exactDetMaxOrder {
		// A product in the inverse can cross the subnormal range even
		// when all individual multipliers remain normal.
		if (n-1)*(math.Ilogb(hi)-math.Ilogb(lo)+1) > 970 {
			return true
		}
		for i := range n {
			if math.Abs(lu[i*n+i]) <= hi*0x1p-26 {
				return true
			}
		}
	}
	for i, v := range inv {
		if !isFinite(v) || v != 0 && math.Abs(v) < 0x1p-1022 || lu[i] != 0 && math.Abs(lu[i]) < 0x1p-1022 {
			return true
		}
	}
	return false
}

// Keep the inverse at its own exponent. In particular, close the
// delay channels as E-A at one, without rounding D22-I first.
func wideDCInverse(sys *System) []dcMagnitude {
	n := sys.n()
	if n > exactDetMaxOrder || n > 0 && (!allFiniteDense(sys.A) || sys.IsDiscrete() && sys.E != nil && !allFiniteDense(sys.E)) {
		return nil
	}
	// Scale each row of [xE-A | I] independently. Form xE-A only
	// after scaling, so a rounded subtraction cannot change its rank.
	discrete := sys.IsDiscrete()
	work := make([]*big.Int, 2*n*n)
	y := make([]*big.Int, n*n)
	slab := make([]big.Int, 2*n*n)
	for i := range n {
		a := sys.A.RawRowView(i)
		var e []float64
		if discrete && sys.E != nil {
			e = sys.E.RawRowView(i)
		}
		k := floatScale(a, e)
		row := work[2*i*n:][:2*n]
		for j, v := range a {
			x := scaledInt(-v, k)
			if e != nil && e[j] != 0 {
				x.Add(x, scaledInt(e[j], k))
			}
			row[j] = x
			row[n+j] = &slab[i*n+j]
			y[i*n+j] = &slab[n*n+i*n+j]
		}
		row[n+i].SetBit(row[n+i], k, 1)
		if discrete && e == nil {
			row[i].Add(row[i], row[n+i])
		}
	}
	det, ok := bareissSolve(work, y, n, n, new(big.Int))
	if !ok {
		return nil
	}
	out := make([]dcMagnitude, len(y))
	var num, den, v, f big.Float
	den.SetInt(det)
	v.SetPrec(64)
	for i, x := range y {
		// SetInt chooses an exact precision only on a zero-precision receiver.
		num.SetPrec(0).SetInt(x)
		e := v.Quo(&num, &den).MantExp(&f)
		m, _ := f.Float64()
		out[i] = dcMagnitude{math.Abs(m), e}
	}
	return out
}

// delaysClosedAtDC returns the discrete out with its internal delays, the
// identity at z = 1, closed without rounding: the delayed signals w become
// states of x⁺ = A·x + B2·w + B·u, w⁺ = C2·x + D22·w + D21·u, output
// C·x + D12·w + D·u, whose DC gain, exact for the stored entries, is out's.
func delaysClosedAtDC(out *System) *System {
	n, m, p := out.Dims()
	L := out.LFT
	N := out.internalDelayCount()
	A, B, C := newDense(n+N, n+N), newDense(n+N, m), newDense(p, n+N)
	set := func(dst *mat.Dense, r0, c0 int, src *mat.Dense) {
		if src == nil {
			return
		}
		rows, cols := src.Dims()
		for i := range rows {
			for j := range cols {
				dst.Set(r0+i, c0+j, src.At(i, j))
			}
		}
	}
	set(A, 0, 0, out.A)
	set(A, 0, n, L.B2)
	set(A, n, 0, L.C2)
	set(A, n, n, L.D22)
	set(B, 0, 0, out.B)
	set(B, n, 0, L.D21)
	set(C, 0, 0, out.C)
	set(C, 0, n, L.D12)
	return &System{A: A, B: B, C: C, D: out.D, Dt: out.Dt}
}

// balanceDelayStates returns the closed result cl of delaysClosedAtDC with
// its delay states, those after the first n, rescaled by powers of two:
// D·A·D⁻¹, D·B, C·D⁻¹, D = diag(I_n, 2^e_k), e_k the rounded half log2 of
// the ratio of the off-diagonal column norm (with C's column) to the
// off-diagonal row norm (with B's row) of delay state k, swept until no
// exponent changes. A scaling that would leave the normal range is
// skipped, so the DC gain and the allowance S of the result are exactly
// those of cl, while the condition of I − A, which the allowance's guard
// reads, no longer grows with the scale of a delay channel (an exact
// equivalence of the model). The state rows and columns are not touched.
func balanceDelayStates(cl *System, n int) *System {
	q, m, p := cl.Dims()
	if q == n {
		return cl
	}
	A, B, C := denseCopy(cl.A), denseCopy(cl.B), denseCopy(cl.C)
	a, b, c := A.RawMatrix(), B.RawMatrix(), C.RawMatrix()
	exact := func(v, f float64) bool {
		w := math.Abs(v * f)
		return v == 0 || (w >= 0x1p-1022 && !math.IsInf(w, 0))
	}
	for range 2*(q-n) + 2 {
		changed := false
		for k := n; k < q; k++ {
			var rn, cn float64
			for j := range q {
				if j != k {
					rn = math.Hypot(rn, a.Data[k*a.Stride+j])
					cn = math.Hypot(cn, a.Data[j*a.Stride+k])
				}
			}
			for j := range m {
				rn = math.Hypot(rn, b.Data[k*b.Stride+j])
			}
			for i := range p {
				cn = math.Hypot(cn, c.Data[i*c.Stride+k])
			}
			if rn == 0 || cn == 0 {
				continue
			}
			e := int(math.Round(0.5 * math.Log2(cn/rn)))
			if e == 0 {
				continue
			}
			f, fi := math.Ldexp(1, e), math.Ldexp(1, -e)
			ok := true
			for j := range q {
				if j != k {
					ok = ok && exact(a.Data[k*a.Stride+j], f) && exact(a.Data[j*a.Stride+k], fi)
				}
			}
			for j := range m {
				ok = ok && exact(b.Data[k*b.Stride+j], f)
			}
			for i := range p {
				ok = ok && exact(c.Data[i*c.Stride+k], fi)
			}
			if !ok {
				continue
			}
			for j := range q {
				if j != k {
					a.Data[k*a.Stride+j] *= f
					a.Data[j*a.Stride+k] *= fi
				}
			}
			for j := range m {
				b.Data[k*b.Stride+j] *= f
			}
			for i := range p {
				c.Data[i*c.Stride+k] *= fi
			}
			changed = true
		}
		if !changed {
			break
		}
	}
	return &System{A: A, B: B, C: C, D: cl.D, Dt: cl.Dt}
}

func halfUlp(v float64) float64 {
	a := math.Abs(v)
	return (math.Nextafter(a, math.Inf(1)) - a) / 2
}

// holdDC is the DC gain of the discrete explicit out, by DCGain's
// machinery, with a bound on each entry's error against the gain exact for
// its stored entries, and the allowance ε·S of each entry (holdAllowance);
// ok is false where neither the certified solve nor the exact solve (order
// up to exactDetMaxOrder) decides.
func holdDC(out *System) (h *mat.Dense, herr, allow []float64, ok bool) {
	n, m, p := out.Dims()
	if n == 0 {
		allow = make([]float64, p*m)
		for i := range p {
			for j := range m {
				allow[i*m+j] = 0x1p-52 * math.Abs(out.D.At(i, j))
			}
		}
		return out.D, make([]float64, p*m), allow, true
	}
	r := solveDCRegular(nil, out.A, out.B, out.C, out.D, 1, n > exactDetMaxOrder)
	if r.solveErr == nil && !r.overflow && r.certified {
		buf := make([]float64, p*m+n*m)
		herr = buf[: p*m : p*m]
		gr := r.g.RawMatrix()
		for k := range p * m {
			herr[k] = r.tau[k] + halfUlp(gr.Data[(k/m)*gr.Stride+k%m])
		}
		x := buf[p*m:]
		for k, v := range r.x {
			x[k] = v.hi
		}
		return r.g, herr, holdAllowanceFrom(out, x, r.lu, r.ipiv, r.cond), true
	}
	if n > exactDetMaxOrder {
		return nil, nil, nil, false
	}
	g, overflow, ok := exactDCGainAtNonsingular(nil, out.A, out.B, out.C, out.D, 1)
	if !ok || overflow {
		return nil, nil, nil, false
	}
	herr = make([]float64, p*m)
	for k := range p * m {
		herr[k] = halfUlp(g.At(k/m, k%m))
	}
	return g, herr, holdAllowance(out), true
}

// holdAllowance is ε·S of each entry of the discrete explicit out (S of
// holdGate), nil where I − Φ is near singular.
func holdAllowance(out *System) []float64 {
	n, m, _ := out.Dims()
	lu := make([]float64, n*n)
	ar := out.A.RawMatrix()
	for i := range n {
		for j := range n {
			lu[i*n+j] = -ar.Data[i*ar.Stride+j]
		}
		lu[i*n+i]++
	}
	ipiv := make([]int, n)
	work := make([]float64, 4*n)
	anorm := impl.Dlange(lapack.MaxColumnSum, n, n, lu, n, work)
	if !impl.Dgetrf(n, n, lu, n, ipiv) {
		return nil
	}
	cond := 1 / impl.Dgecon(lapack.MaxColumnSum, n, lu, n, anorm, work, make([]int, n))
	x := make([]float64, n*m)
	br := out.B.RawMatrix()
	for i := range n {
		copy(x[i*m:i*m+m], br.Data[i*br.Stride:i*br.Stride+m])
	}
	impl.Dgetrs(blas.NoTrans, n, m, lu, n, ipiv, x, max(m, 1))
	return holdAllowanceFrom(out, x, lu, ipiv, cond)
}

// holdAllowanceFrom is holdAllowance from X = (I − Φ)⁻¹Γ (row-major) and
// the LU factors of I − Φ with its condition estimate cond.
func holdAllowanceFrom(out *System, x, lu []float64, ipiv []int, cond float64) []float64 {
	if nearSingularCondition(cond) || !finiteSlice(x) {
		return nil
	}
	n, m, p := out.Dims()
	buf := make([]float64, n*p+n+p*m)
	y := buf[: n*p : n*p]
	cr := out.C.RawMatrix()
	for i := range p {
		for l := range n {
			y[l*p+i] = cr.Data[i*cr.Stride+l]
		}
	}
	impl.Dgetrs(blas.Trans, n, p, lu, n, ipiv, y, max(p, 1))
	ar, br := out.A.RawMatrix(), out.B.RawMatrix()
	w := buf[n*p : n*p+n : n*p+n]
	allow := buf[n*p+n:]
	dr := out.D.RawMatrix()
	for j := range m {
		for l := range n {
			s := math.Abs(br.Data[l*br.Stride+j])
			for k := range n {
				s += math.Abs(ar.Data[l*ar.Stride+k] * x[k*m+j])
			}
			w[l] = s
		}
		for i := range p {
			s := math.Abs(dr.Data[i*dr.Stride+j])
			for l := range n {
				s += math.Abs(cr.Data[i*cr.Stride+l]*x[l*m+j]) + math.Abs(y[l*p+i])*w[l]
			}
			allow[i*m+j] = 0x1p-52 * s
		}
	}
	return allow
}
