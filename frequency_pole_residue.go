package controlsys

import (
	"math"
	"math/cmplx"
	"slices"
	"sync"

	"plantcontrol.org/v1/gonum/mat"
)

const (
	unitRoundoff   = 0x1p-53
	ddUnitRoundoff = 0x1p-104
)

// poleSchurData is the explicit delay-free realization (A, B, C, D) of sys
// with A in real Schur form A = Z·T·Zᵀ, row-major.
type poleSchurData struct {
	mu            sync.Mutex
	cluster       *poleCluster
	clusterOK     bool
	clusterSet    bool
	exactOnce     sync.Once
	exactGain     *mat.Dense
	exactOverflow bool
	exactSingular bool
	n, m, p       int
	a, t, z       []float64
	b, c, d       []float64
	normA         float64
	rowC, colB    []float64

	// exactAt memoizes exactResponseAt per frequency point.
	exactAt map[frequencyPoint]exactPointResponse
}

type poleSchurEntry struct {
	key  []float64
	dims [4]int
	data *poleSchurData
	ok   bool
}

// poleSchurCacheSize is how many models poleSchurCache keeps, most recent
// first: a margin search alternates between its loop and the
// frequency-scaled copy belowFloorCrossing builds, which a single entry
// would refactor, with its memoized exact responses, on every switch. It
// bounds memory only; values do not depend on it.
const poleSchurCacheSize = 8

var poleSchurCache struct {
	mu      sync.Mutex
	entries []poleSchurEntry
}

// cachedPoleSchur returns poleSchurData of sys, factorized once per model:
// a model whose A, E, B, C, D and Dt match one of the poleSchurCacheSize
// most recent reuses its Schur form. ok is false for an internal-delay or
// descriptor model, or where the factorization fails.
func cachedPoleSchur(sys *System) (*poleSchurData, bool) {
	if sys == nil || sys.internalDelayCount() > 0 {
		return nil, false
	}
	n, m, p := sys.Dims()
	if n == 0 {
		return nil, false
	}
	if newDescriptorPolicy(sys).isDescriptor() {
		return nil, false
	}
	const side = exactDetMaxOrder + 2
	var buf [side*side + 1]float64
	var saved []float64
	key := buf[:0]
	if size := (n+p)*(n+m) + 1; size > cap(key) {
		saved = make([]float64, size)
		key = saved[:0]
	}
	add := func(d *mat.Dense) {
		if d == nil {
			key = append(key, math.NaN())
			return
		}
		raw := d.RawMatrix()
		for i := range raw.Rows {
			key = append(key, raw.Data[i*raw.Stride:i*raw.Stride+raw.Cols]...)
		}
	}
	add(sys.A)
	add(sys.B)
	add(sys.C)
	add(sys.D)
	key = append(key, sys.Dt)
	dims := [4]int{n, m, p, 0}
	c := &poleSchurCache
	c.mu.Lock()
	defer c.mu.Unlock()
	for i, e := range c.entries {
		if e.dims == dims && slices.EqualFunc(e.key, key, func(a, b float64) bool { return a == b || math.IsNaN(a) && math.IsNaN(b) }) {
			copy(c.entries[1:i+1], c.entries[:i])
			c.entries[0] = e
			return e.data, e.ok
		}
	}
	if saved == nil {
		saved = slices.Clone(key)
	}
	e := poleSchurEntry{key: saved[:len(key)], dims: dims}
	e.data, e.ok = newPoleSchurData(sys, n, m, p)
	if len(c.entries) < poleSchurCacheSize {
		c.entries = append(c.entries, poleSchurEntry{})
	}
	copy(c.entries[1:], c.entries[:len(c.entries)-1])
	c.entries[0] = e
	return e.data, e.ok
}

func newPoleSchurData(sys *System, n, m, p int) (*poleSchurData, bool) {
	ps := &poleSchurData{n: n, m: m, p: p}
	a, b := sys.A, sys.B
	ps.a = make([]float64, n*n)
	copyStrided(ps.a, n, a.RawMatrix().Data, a.RawMatrix().Stride, n, n)
	ps.b = make([]float64, n*m)
	copyStrided(ps.b, m, b.RawMatrix().Data, b.RawMatrix().Stride, n, m)
	ps.c = make([]float64, p*n)
	copyStrided(ps.c, n, sys.C.RawMatrix().Data, sys.C.RawMatrix().Stride, p, n)
	ps.d = make([]float64, p*m)
	copyStrided(ps.d, m, sys.D.RawMatrix().Data, sys.D.RawMatrix().Stride, p, m)
	var ok bool
	if ps.t, ps.z, ok = realSchur(mat.NewDense(n, n, slices.Clone(ps.a))); !ok {
		return nil, false
	}
	var na l2
	for _, v := range ps.a {
		na.add(v)
	}
	ps.normA = na.norm()
	ps.rowC = make([]float64, p)
	for i := range p {
		var nc l2
		for l := range n {
			nc.add(ps.c[i*n+l])
		}
		ps.rowC[i] = nc.norm()
	}
	ps.colB = make([]float64, m)
	for j := range m {
		var nb l2
		for l := range n {
			nb.add(ps.b[l*m+j])
		}
		ps.colB[j] = nb.norm()
	}
	return ps, true
}

// poleCluster is the cluster at DC of poleSchurData (A2OX65): the Schur
// form reordered as [core, grown, regular], the core the q0 eigenvalues
// at DC as growCluster selects them, the grown
// members added until the cluster's Sylvester separation from the
// regular part, T_cl·X − X·T_reg = −T₁₂, has ‖X‖_F = normZ ≤ 1, and W
// the Sylvester separation of the core from the rest, grown and regular,
// with ‖W‖_F = normW. rho0 is the distance from DC to the nearest
// eigenvalue outside the core, the scale of the residue at DC, and disk
// the largest finite rounding move of a core eigenvalue: the test
// samples at δ = poleStepFraction·rho0, so the grown members enter, with
// the regular part, as the absolute terms of the rest decoupled by W.
type poleCluster struct {
	t, z, w []float64
	q0, q   int
	normZ   float64
	normW   float64
	rho0    float64
	disk    float64
}

// exactPoleAtDC reports whether dc·I − A is exactly singular, the stored
// model having an eigenvalue exactly at dc; decided is false above
// exactDetMaxOrder.
func (ps *poleSchurData) exactPoleAtDC(dc complex128) (exact, decided bool) {
	if ps.n > exactDetMaxOrder {
		return false, false
	}
	_, _, singular := ps.exactDC(dc)
	return singular, true
}

// exactDC is the stored model's exact response D + C(dc·I − A)⁻¹B by one
// fraction-free solve (exactDCGainAtNonsingular), n ≤ exactDetMaxOrder,
// computed once per model; singular reports dc·I − A exactly singular.
func (ps *poleSchurData) exactDC(dc complex128) (gain *mat.Dense, overflow, singular bool) {
	ps.exactOnce.Do(func() {
		a := mat.NewDense(ps.n, ps.n, ps.a)
		b := mat.NewDense(ps.n, ps.m, ps.b)
		c := mat.NewDense(ps.p, ps.n, ps.c)
		d := mat.NewDense(ps.p, ps.m, ps.d)
		var ok bool
		ps.exactGain, ps.exactOverflow, ok = exactDCGainAtNonsingular(nil, a, b, c, d, real(dc))
		ps.exactSingular = !ok
	})
	return ps.exactGain, ps.exactOverflow, ps.exactSingular
}

// resolvableFromDC reports whether an eigenvalue at distance d from dc can
// be told from dc by samples at dc + kδ, δ = poleStepFraction·d: δ is
// normal and moves dc by more than 64 ulps.
func resolvableFromDC(d float64, dc complex128) bool {
	step := poleStepFraction * d
	return step > 0x1p-1000 && step > 64*eps()*cmplx.Abs(dc)
}

// growCluster forms the cluster at dc, ok false where no eigenvalue lies
// within its own rounding move of dc. The core is the in-disk eigenvalues,
// except, where some can be told from dc by samples (resolvableFromDC)
// and dc·I − A is exactly nonsingular (exactPoleAtDC), only those that
// cannot: the residue AT dc is the stored model's, and its resolvable
// poles beside dc are analytic there, so its exact residue at dc is not
// claimed nonzero from their sum (the shear realizations, ±8.8e-9 inside
// a 1.1e-8 disk, exact G(0) = 447.6997). A computed multiple pole spread
// by rounding about an exact one at dc stays whole. Above exactDetMaxOrder
// such a split is undecided and ok is false. Then, in order of distance
// from dc the nearest regular eigenvalue while the actual Sylvester
// solution has ‖X‖_F > 1, up to the whole spectrum. A core that is the
// whole spectrum takes rho0 = max(|dc|, |λ|) (1 if that is 0), the
// spectral scale poleSpacing takes for rho there. ok is false where the
// reordering or a Sylvester separation fails.
func growCluster(ps *poleSchurData, dc complex128) (*poleCluster, bool) {
	n := ps.n
	pe, ok := newLegacyPoleEigen(mat.NewDense(n, n, slices.Clone(ps.a)))
	if !ok {
		return nil, false
	}
	schur := schurEigenvaluesRaw(ps.t, n)
	dist := make([]float64, n)
	for i, l := range schur {
		dist[i] = cmplx.Abs(l - dc)
	}
	radius, disk, core, resolvable := -1.0, 0.0, -1.0, false
	a := mat.NewDense(n, n, ps.a)
	for k, p := range pe.poles {
		yax, yx := pe.coupling(a, k, k)
		if move := eps() * yax / cmplx.Abs(yx); cmplx.Abs(p-dc) <= move {
			if !math.IsInf(move, 0) {
				disk = max(disk, move)
			}
			near := 0
			for i, l := range schur {
				if cmplx.Abs(l-p) < cmplx.Abs(schur[near]-p) {
					near = i
				}
			}
			radius = max(radius, dist[near])
			if resolvableFromDC(dist[near], dc) {
				resolvable = true
			} else {
				core = max(core, dist[near])
			}
		}
	}
	slices.Sort(dist)
	if radius < 0 {
		return nil, false
	}
	if resolvable {
		switch exact, decided := ps.exactPoleAtDC(dc); {
		case !decided:
			return nil, false
		case exact:
			core = radius
		}
	}
	nextAfter := func(cut float64) float64 {
		for _, d := range dist {
			if d > cut {
				return d
			}
		}
		return math.Inf(1)
	}
	within := func(cut float64) func(complex128) bool {
		return func(l complex128) bool { return cmplx.Abs(l-dc) <= cut || cmplx.Abs(cmplx.Conj(l)-dc) <= cut }
	}
	radius = core
	rho0 := nextAfter(core)
	if math.IsInf(rho0, 1) {
		rho0 = cmplx.Abs(dc)
		for _, l := range schur {
			rho0 = max(rho0, cmplx.Abs(l))
		}
		if rho0 == 0 {
			rho0 = 1
		}
	}
	for {
		t, z := slices.Clone(ps.t), slices.Clone(ps.z)
		q, err := orderSchurGroupFirst(t, z, n, within(radius))
		if err != nil {
			return nil, false
		}
		x, ok := clusterSylvester(t, n, q)
		var nz l2
		for _, v := range x {
			nz.add(v)
		}
		if q == n || ok && nz.norm() <= 1 {
			q0, err := orderSchurGroupFirst(t, z, n, within(core))
			if err != nil {
				return nil, false
			}
			w, ok := clusterSylvester(t, n, q0)
			if !ok {
				return nil, false
			}
			var nw l2
			for _, v := range w {
				nw.add(v)
			}
			return &poleCluster{t: t, z: z, w: w, q0: q0, q: q, normZ: nz.norm(), normW: nw.norm(), rho0: rho0, disk: disk}, true
		}
		next := nextAfter(radius)
		if math.IsInf(next, 1) {
			return nil, false
		}
		radius = next
	}
}

// dcCluster is growCluster at dc, formed once per model.
func (ps *poleSchurData) dcCluster(dc complex128) (*poleCluster, bool) {
	ps.mu.Lock()
	defer ps.mu.Unlock()
	if !ps.clusterSet {
		ps.cluster, ps.clusterOK = growCluster(ps, dc)
		ps.clusterSet = true
	}
	return ps.cluster, ps.clusterOK
}

// clusterSylvester solves T_cl·X − X·T_reg = −T12 for the q×(n−q) X of the
// quasi-triangular t partitioned at q, by back-substitution over the
// diagonal blocks of T_reg, each a small Kronecker solve; ok is false
// where a block is singular to working precision.
func clusterSylvester(t []float64, n, q int) ([]float64, bool) {
	r := n - q
	x := make([]float64, q*r)
	if q == 0 || r == 0 {
		return x, true
	}
	for j0 := 0; j0 < r; {
		bs := 1
		if j0+1 < r && t[(q+j0+1)*n+q+j0] != 0 {
			bs = 2
		}
		rhs := make([]float64, q*bs)
		for i := range q {
			for c := range bs {
				v := -t[i*n+q+j0+c]
				for l := range j0 {
					v += x[i*r+l] * t[(q+l)*n+q+j0+c]
				}
				rhs[i*bs+c] = v
			}
		}
		dim := q * bs
		kr := mat.NewDense(dim, dim, nil)
		for i := range q {
			for c := range bs {
				row := i*bs + c
				for l := range q {
					kr.Set(row, l*bs+c, kr.At(row, l*bs+c)+t[i*n+l])
				}
				for c2 := range bs {
					kr.Set(row, i*bs+c2, kr.At(row, i*bs+c2)-t[(q+j0+c2)*n+q+j0+c])
				}
			}
		}
		var lu mat.LU
		lu.Factorize(kr)
		if !(lu.Cond()*eps() < 1e-2) {
			return nil, false
		}
		sol := mat.NewVecDense(dim, nil)
		if lu.SolveVecTo(sol, false, mat.NewVecDense(dim, rhs)) != nil {
			return nil, false
		}
		for i := range q {
			for c := range bs {
				x[i*r+j0+c] = sol.AtVec(i*bs + c)
			}
		}
		j0 += bs
	}
	for _, v := range x {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, false
		}
	}
	return x, true
}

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
