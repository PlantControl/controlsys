package controlsys

import (
	"math"
	"math/cmplx"
)

// zpkDDDisk is what one double-double point s of M = sI − Â certifies
// about the exact eigenvalues of Â, a similarity of ref's A: some lies
// within r of s (ok), none lies within excl of s.
type zpkDDDisk struct {
	s       complex128
	r, excl float64
	ok      bool
}

// zpkDDShare holds the double-double points of one candidate pole.
type zpkDDShare struct {
	lr     complex128
	disks  []zpkDDDisk
	s, tr  complex128
	newton bool
}

// shares reports whether an exact eigenvalue of ref's A lies within radius
// of lr and has computed eigenvalue k as its nearest. It is decided, in
// order, by the anchors alone (zpkGeometricMiss), by at most two
// double-double points of the candidate pole (ddCentre, ddNewton), and only where
// those leave it open by the exact polynomial (zpkExactRoots.shares), with
// its caps and denial.
func (c *zpkRowCheck) shares(k int, lr complex128, radius float64) bool {
	if zpkGeometricMiss(c.evals, k, lr, radius) {
		return false
	}
	if zpkDDShareOff {
		return c.exact.shares(c.ref.A, c.scale, c.evals, k, lr, radius)
	}
	x := c.ddCentre(lr)
	v := zpkDDDecide(c.evals, x.disks, k, lr, radius)
	if v == 0 && !x.newton {
		c.ddNewton(x)
		v = zpkDDDecide(c.evals, x.disks, k, lr, radius)
	}
	switch v {
	case 1:
		if zpkDDGrantHook != nil {
			zpkDDGrantHook(c, k, lr, radius)
		}
		return true
	case -1:
		return false
	}
	return c.exact.shares(c.ref.A, c.scale, c.evals, k, lr, radius)
}

// zpkDDGrantHook is a test-only seam, nil outside tests: it sees every
// share the double-double tier grants.
var zpkDDGrantHook func(c *zpkRowCheck, k int, lr complex128, radius float64)

// zpkGeometricMiss reports that every point within radius of lr is nearer
// another anchor than evals[k], so no eigenvalue there has k as its
// nearest.
func zpkGeometricMiss(evals []complex128, k int, lr complex128, radius float64) bool {
	dk := cmplx.Abs(lr-evals[k])*(1-4*eps()) - radius*(1+4*eps())
	for j, e := range evals {
		if j != k && (cmplx.Abs(lr-e)+radius)*(1+4*eps()) < dk {
			return true
		}
	}
	return false
}

// zpkDDDecide is 1 when a disk proves an eigenvalue within radius of lr
// with evals[k] the nearest anchor of every point of the disk: (|lr − s| +
// r) ≤ radius and |s − a_k| + r ≤ |s − a_j| − r for every other anchor;
// −1 when a disk's exclusion holds the whole of lr's radius; 0 otherwise.
func zpkDDDecide(evals []complex128, disks []zpkDDDisk, k int, lr complex128, radius float64) int {
	slack := 1 + 8*eps()
	for _, d := range disks {
		if d.excl > 0 && (cmplx.Abs(lr-d.s)+radius)*slack < d.excl {
			return -1
		}
	}
	for _, d := range disks {
		if !d.ok || (cmplx.Abs(lr-d.s)+d.r)*slack+4*math.SmallestNonzeroFloat64 > radius {
			continue
		}
		dk := (cmplx.Abs(d.s-evals[k]) + d.r) * slack
		near := true
		for j, e := range evals {
			if j != k && dk > cmplx.Abs(d.s-e)*(1-8*eps())-d.r*slack {
				near = false
				break
			}
		}
		if near {
			return 1
		}
	}
	return 0
}

// ddCentre returns the double-double points of candidate pole lr, formed
// once per row check: at lr, or, where the factorization meets an exactly
// zero pivot there, at shifted(lr) (any centre is valid, the bounds being
// a posteriori). ddNewton adds, only when those leave a share open, the
// Newton iterate s − 1/t̂, shifted the same way where it meets a zero
// pivot. None where c.br is not an exact similarity of ref's A.
func (c *zpkRowCheck) ddCentre(lr complex128) *zpkDDShare {
	for i := range c.ddShare {
		if c.ddShare[i].lr == lr {
			return &c.ddShare[i]
		}
	}
	x := zpkDDShare{lr: lr, newton: true}
	if c.brExact() {
		s := lr
		d, tr, zero := c.ddDisk(s)
		if zero {
			s = c.shifted(lr)
			if s != lr {
				d, tr, zero = c.ddDisk(s)
			}
		}
		if !zero {
			x.disks = append(x.disks, d)
			x.s, x.tr, x.newton = s, tr, !d.ok || tr == 0
		}
	}
	c.ddShare = append(c.ddShare, x)
	return &c.ddShare[len(c.ddShare)-1]
}

func (c *zpkRowCheck) ddNewton(x *zpkDDShare) {
	x.newton = true
	s := x.s
	s1 := s - 1/x.tr
	if s1 == s || cmplx.IsNaN(s1) || cmplx.IsInf(s1) {
		return
	}
	d1, _, z1 := c.ddDisk(s1)
	if z1 {
		if s2 := c.shifted(s1); s2 != s1 && s2 != s {
			d1, _, z1 = c.ddDisk(s2)
		}
	}
	if !z1 {
		x.disks = append(x.disks, d1)
	}
}

// shift is δ = 2^−20·min_k(β_k + ρ_k)/(n + 1) over the positive radii: a
// centre δ from an exact eigenvalue has r ≤ n·δ to first order, a share of
// the smallest window radius that leaves the distance to decide.
func (c *zpkRowCheck) shift() float64 {
	m := math.Inf(1)
	for k := range c.mp.beta {
		if r := c.mp.beta[k] + c.mp.rho[k]; r > 0 {
			m = math.Min(m, r)
		}
	}
	if math.IsInf(m, 0) {
		return 0
	}
	return m * 0x1p-20 / float64(c.n+1)
}

// shifted is s moved off a zero pivot by shift() along the imaginary
// axis, or by the next representable imaginary part where that is lost to
// rounding.
func (c *zpkRowCheck) shifted(s complex128) complex128 {
	t := s + complex(0, c.shift())
	if t == s {
		t = complex(real(s), math.Nextafter(imag(s), math.Inf(1)))
	}
	return t
}

// brExact reports whether c.br's Â is D⁻¹AD for ref's A exactly, D the
// power-of-two scale in c.dinv.
func (c *zpkRowCheck) brExact() bool {
	if c.brChecked {
		return c.brIsExact
	}
	c.brChecked, c.brIsExact = true, true
	n := c.n
	raw := c.ref.A.RawMatrix()
	for i := range n {
		for j := range n {
			if c.br.a[i*n+j]*c.dinv[j]/c.dinv[i] != raw.Data[i*raw.Stride+j] {
				c.brIsExact = false
				return false
			}
		}
	}
	return true
}

// ddDisk is the double-double point s: with M̂⁻¹ the computed inverse of M
// = sI − Â and M·M̂⁻¹ = I − W, ‖W‖_∞ ≤ η (zpkDDBound), the eigenvalues
// 1/(s − λ_i) of M⁻¹ = M̂⁻¹(I − W)⁻¹ give |s − λ_i| ≥ (1 − η)/‖M̂⁻¹‖_∞, and
// tr M⁻¹ = Σ 1/(s − λ_i), |tr M⁻¹ − tr M̂⁻¹| ≤ n·‖M̂⁻¹‖_∞·η/(1 − η) +
// γ_n·Σ|M̂⁻¹_jj|, puts some λ_i within n/(|tr M̂⁻¹| − err) of s. zero
// reports an exactly zero pivot, which certifies nothing.
func (c *zpkRowCheck) ddDisk(s complex128) (d zpkDDDisk, tr complex128, zero bool) {
	d.s = s
	n, m := c.br.n, c.br.m
	w := &c.shw
	if zero, ok := zpkDDSolve(&c.br, s, w); !ok {
		return d, 0, zero
	}
	if !zpkDDBound(n, m, w) {
		return d, 0, false
	}
	g := zpkGEPPConstant(n, ddOpErr)
	nInv, nLU := 0.0, 0.0
	for i := range n {
		ri, rl := 0.0, 0.0
		for j := range n {
			ri += w.inv[i*n+j].abs()
			rl += w.absLU[i*n+j]
		}
		nInv, nLU = math.Max(nInv, ri), math.Max(nLU, rl)
	}
	nf := float64(n)
	nInv *= 1 + (nf+4)*eps()
	eta := g * nInv * nLU * (1 + (nf+4)*eps())
	if !(eta < 1) || math.IsInf(nInv, 0) || nInv == 0 {
		return d, 0, false
	}
	d.excl = zpkExclusion(nInv, eta)
	var ts ddComplex
	sumAbs := 0.0
	for j := range n {
		ts = ts.add(w.inv[j*n+j])
		sumAbs += w.inv[j*n+j].abs()
	}
	tr = ts.complex128()
	d.r, d.ok = zpkTraceRadius(n, nInv, eta, sumAbs, tr)
	return d, tr, false
}

// zpkTraceRadius is n/(|t̂| − err), err = n·‖M̂⁻¹‖_∞·η/(1 − η) +
// γ_n·Σ|M̂⁻¹_jj| the bound on |tr M⁻¹ − t̂| for the computed trace t̂ of
// the inverse; false when |t̂| does not exceed err.
func zpkTraceRadius(n int, nInv, eta, sumAbs float64, tr complex128) (float64, bool) {
	nf := float64(n)
	errT := (nf*nInv*eta/(1-eta) + gammaDD(n)*sumAbs) * (1 + 8*eps())
	lo := cmplx.Abs(tr)*(1-4*eps()) - errT
	if !(lo > 0) || math.IsInf(lo, 0) {
		return 0, false
	}
	return nf / lo * (1 + 4*eps()), true
}

// zpkExclusion is (1 − η)/‖M̂⁻¹‖_∞, rounded down: ‖M⁻¹‖_∞ ≤ ‖M̂⁻¹‖_∞/(1 − η)
// bounds every 1/|s − λ_i|.
func zpkExclusion(nInv, eta float64) float64 {
	return (1 - eta) / nInv * (1 - 8*eps())
}
