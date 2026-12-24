package controlsys

import (
	"errors"
	"math"
	"math/big"
	"math/cmplx"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// Discretization fuzz targets (task 4UAU4O). Oracles are independent of the
// library's conversion code: fzDiscExpm (Taylor scaling-squaring in
// big.Float) for ZOH, FOH, impulse and fractional input delays; the bilinear
// map evaluated on the exact continuous response for Tustin; the closed-form
// Thiran coefficients in big.Rat; exact rational matrix powers for D2D; exact
// Schur–Cohn counts for stability preservation.

func fzDiscSeeds() []fzSeed {
	seeds := fzConvSeeds()
	off := fzSeed{In: fzNoDelay, Out: fzNoDelay, IO: fzNoDelay, Tau: fzNoDelay, Shear: -10, Rot: 0.37, DScal: 1, Gain: 6}
	with := func(f func(*fzSeed)) fzSeed {
		s := off
		f(&s)
		return s
	}
	return append(seeds,
		with(func(s *fzSeed) { s.N, s.M, s.P, s.Damp[0], s.In, s.Out, s.Tau = 2, 1, 1, 2.5, -0.7, -0.4, 1.5 }),
		with(func(s *fzSeed) {
			s.N, s.M, s.P, s.Mag, s.Damp, s.In, s.Out, s.LogDt, s.Tau = 3, 2, 2, [3]float64{0.3, -0.2, 0}, [3]float64{1.7, 0, 0}, -0.9, -1.3, -1, -2.5
		}),
		with(func(s *fzSeed) {
			s.N, s.M, s.P, s.Mag, s.Damp, s.LogDt, s.IO = 1, 1, 1, [3]float64{0.5, 0, 0}, [3]float64{-2, 0, 0}, -0.5, 0.8
		}),
		with(func(s *fzSeed) {
			s.N, s.M, s.P, s.Mag, s.Damp, s.DScal, s.LogDt = 3, 1, 1, [3]float64{0, 0.4, 0}, [3]float64{1.6, 0, 0}, 0, -0.5
		}),
		with(func(s *fzSeed) {
			s.N, s.M, s.P, s.Mag, s.Damp, s.DScal, s.Rot = 2, 1, 1, [3]float64{0.2, 0, 0}, [3]float64{2.4, 0, 0}, 0, 1.1
		}),
		with(func(s *fzSeed) {
			s.N, s.M, s.P, s.Damp, s.LogDt, s.Tau, s.In, s.Phase = 2, 1, 1, [3]float64{1.8, 0, 0}, -1, -0.35, -0.62, 2
		}),
		with(func(s *fzSeed) {
			s.N, s.M, s.P, s.Mag, s.Damp, s.LogDt, s.Tau, s.In, s.Out, s.IO = 3, 2, 2, [3]float64{0.1, -0.3, 0}, [3]float64{1.5, 0, 0}, -1, -0.83, -0.95, -0.77, 2.1
		}),
		with(func(s *fzSeed) {
			s.Discrete, s.N, s.M, s.P, s.LogDt, s.Mag, s.Damp, s.In, s.Out = true, 2, 1, 1, -1, [3]float64{0.3, 0, 0}, [3]float64{1.4, 0, 0}, 0.2, -0.3
		}),
		with(func(s *fzSeed) {
			s.Discrete, s.N, s.M, s.P, s.LogDt, s.Mag, s.Damp, s.In, s.Out = true, 3, 1, 2, -2, [3]float64{1, 0.2, 0}, [3]float64{2, 1, 0}, -0.5, 1
		}),
	)
}

// fzDiscZPts maps the continuous evaluation points of s into the z plane
// for sample time dt (|s·dt| capped at 3).
func fzDiscZPts(s *fzSpec, dt float64) []complex128 {
	var out []complex128
	for _, x := range fzConvPoints(s) {
		xd := x * complex(dt, 0)
		if a := cmplx.Abs(xd); a > 3 {
			xd *= complex(3/a, 0)
		}
		out = append(out, cmplx.Exp(xd))
	}
	return out
}

// fzDiscDelayedResp is the exact response of a delay-free-dynamics discrete
// model at z including its sample-count external delays; ok is false for
// internal delays, descriptor models or a singular zI − A.
func fzDiscDelayedResp(sys *System, z complex128) ([]complex128, bool) {
	if sys.HasInternalDelay() || sys.IsDescriptor() {
		return nil, false
	}
	q := fzMatsOf(sys)
	h, ok := q.resp(z)
	if !ok {
		return nil, false
	}
	for i := range q.p {
		for j := range q.m {
			k := 0.0
			if sys.InputDelay != nil {
				k += sys.InputDelay[j]
			}
			if sys.OutputDelay != nil {
				k += sys.OutputDelay[i]
			}
			if sys.Delay != nil {
				k += sys.Delay.At(i, j)
			}
			h[i*q.m+j] *= cmplx.Pow(z, complex(-k, 0))
		}
	}
	return h, true
}

// fzDiscVerdict fails unless the discrete model sd has exactly want poles
// outside the unit circle (exact Schur–Cohn on its float64 A).
func fzDiscVerdict(t *testing.T, s *fzSpec, op string, sd *System, want int) {
	t.Helper()
	n, _, _ := sd.Dims()
	if n == 0 {
		if want != 0 {
			t.Fatalf("%s: static result, want %d unstable poles\n%s", op, want, s)
		}
		return
	}
	k, ok := fzSchurCohnOutside(fzCharPolyExact(mat.DenseCopyOf(sd.A).RawMatrix().Data, n), 1)
	if !ok || k != want {
		t.Fatalf("%s: %d poles outside |z|=1 (table ok %v), want %d\n%s", op, k, ok, want, s)
	}
}

// fzDiscRatEval evaluates the exact rational descending polynomial c at z.
func fzDiscRatEval(c []*big.Rat, z complex128) complex128 {
	zr := &fzCRat{}
	zr.re.Set(fzRat(real(z)))
	zr.im.Set(fzRat(imag(z)))
	acc := &fzCRat{}
	for _, v := range c {
		acc = fzCMul(acc, zr)
		acc.re.Add(&acc.re, v)
	}
	re, _ := acc.re.Float64()
	im, _ := acc.im.Float64()
	return complex(re, im)
}

func fzDiscRatDeriv(c []*big.Rat) []*big.Rat {
	n := len(c) - 1
	out := make([]*big.Rat, n)
	for k := range n {
		out[k] = new(big.Rat).Mul(c[k], big.NewRat(int64(n-k), 1))
	}
	return out
}

// fzDiscRoots returns the roots of the exact polynomial c (companion
// eigenvalues, Newton-polished on the exact coefficients); ok is false when
// a polished root is not resolved to 1e-11 relative.
func fzDiscRoots(c []*big.Rat) ([]complex128, bool) {
	n := len(c) - 1
	if n <= 0 {
		return nil, true
	}
	lead, _ := c[0].Float64()
	comp := mat.NewDense(n, n, nil)
	for k := 1; k <= n; k++ {
		v, _ := c[k].Float64()
		comp.Set(0, k-1, -v/lead)
	}
	for i := 1; i < n; i++ {
		comp.Set(i, i-1, 1)
	}
	var eig mat.Eigen
	if !eig.Factorize(comp, mat.EigenNone) {
		return nil, false
	}
	roots := eig.Values(nil)
	dc := fzDiscRatDeriv(c)
	for i, r := range roots {
		step := complex(0, 0)
		for range 8 {
			d := fzDiscRatEval(dc, r)
			if d == 0 {
				return nil, false
			}
			step = fzDiscRatEval(c, r) / d
			r -= step
		}
		if cmplx.IsNaN(r) || cmplx.Abs(step) > 1e-11*math.Max(cmplx.Abs(r), 1e-300) {
			return nil, false
		}
		roots[i] = r
	}
	return roots, true
}

// FuzzC2DMatched checks SISO matched pole-zero mapping: Hd(z) =
// K·Π(z−e^{zᵢTs})(z+1)^r / Π(z−e^{pᵢTs}) with r = max(np−nz−1, 0) and K
// from Hd(1) = Hc(0), zeros from the exact Rosenbrock determinant, plus
// stability verdict preservation. Gated to well-separated roots clear of DC
// (the library roots polynomials, which is ill-conditioned for clusters).
func FuzzC2DMatched(f *testing.F) {
	for _, s := range fzDiscSeeds() {
		fzAddSeed(f, s)
	}
	fzFuzz(f, func(t *testing.T, s *fzSpec) {
		if s.Discrete {
			fzSkip(t, "discrete spec")
		}
		dt := math.Pow(10, fzClamp(s.Vals[8], -4, 2))
		n := s.N
		sys := s.System(t, fzSysOpts{})
		if s.M != 1 || s.P != 1 {
			_, err := sys.C2D(dt, C2DOptions{Method: C2DMethodMatched})
			if !errors.Is(err, ErrNotSISO) {
				t.Fatalf("C2D(matched) MIMO: err %v, want ErrNotSISO\n%s", err, s)
			}
			return
		}
		if n == 0 || n > 4 || s.CondT > 100 {
			fzSkip(t, "matched: outside well-conditioned regime")
		}
		num := fzTrimRat(fzPencilDetRat(n, 1, s.A, s.B, s.C, s.D))
		if len(num) == 0 {
			fzSkip(t, "matched: zero transfer function")
		}
		zc, ok := fzDiscRoots(num)
		if !ok {
			fzSkip(t, "matched: unresolved zero")
		}
		roots := slices.Concat(zc, s.S)
		for i, a := range roots {
			if cmplx.Abs(a)*dt < 1e-6 || math.Abs(real(a))*dt > 50 || cmplx.Abs(a)*dt > 1e3 {
				fzSkip(t, "matched: root at DC or out of range")
			}
			for _, b := range roots[i+1:] {
				if cmplx.Abs(a-b) < 1e-3*cmplx.Abs(a) {
					fzSkip(t, "matched: clustered roots")
				}
			}
		}
		sd, err := sys.C2D(dt, C2DOptions{Method: C2DMethodMatched})
		fzContract(t, s, "C2D(matched)", sd != nil, err)
		if errors.Is(err, ErrAccuracyUnverified) {
			if nd, md, pd := sd.Dims(); nd > n || md != 1 || pd != 1 || sd.Dt != dt {
				t.Fatalf("C2D(matched) unverified model is %d×%d of order %d at dt %g\n%s", pd, md, nd, sd.Dt, s)
			}
			if ferr := finiteSystemMatrices("result", sd, ErrOverflow); ferr != nil {
				t.Fatalf("C2D(matched) unverified model not finite: %v\n%s", ferr, s)
			}
			fzSkip(t, "matched: unverified")
		}
		fzErr(t, s, "C2D(matched)", err)
		hc0, ok := fzMats{n, 1, 1, s.A, s.B, s.C, s.D}.resp(0)
		if !ok {
			fzSkip(t, "matched: singular A")
		}
		r := max(n-len(zc)-1, 0)
		dz := make([]complex128, len(zc))
		dp := make([]complex128, n)
		for i, z := range zc {
			dz[i] = cmplx.Exp(z * complex(dt, 0))
		}
		for i, e := range s.S {
			dp[i] = cmplx.Exp(e * complex(dt, 0))
		}
		const eps = 0x1p-52
		ke := 64 * float64((n+1)*(n+1)) * eps
		numRoots := slices.Clone(dz)
		for range r {
			numRoots = append(numRoots, -1)
		}
		// Wilkinson root condition of a polynomial realization: the library
		// realizes the discrete ZPK through monic polynomials.
		wilk := func(set []complex128, i int) float64 {
			c := ke * 2 * cmplx.Abs(set[i])
			for j, b := range set {
				if j != i {
					c *= (cmplx.Abs(set[i]) + cmplx.Abs(b)) / cmplx.Abs(set[i]-b)
				}
			}
			return c
		}
		rat := func(x complex128) (complex128, float64) {
			v, rel, mag, pmag := complex(1, 0), 0.0, 1.0, 1.0
			for i, z := range dz {
				v *= x - z
				mag *= cmplx.Abs(x) + cmplx.Abs(z)
				rel += ((1e-8*cmplx.Abs(zc[i])+1e-12/dt)*dt*cmplx.Abs(z) + wilk(numRoots, i)) / cmplx.Abs(x-z)
			}
			for k := range r {
				v *= x + 1
				mag *= cmplx.Abs(x) + 1
				if cmplx.Abs(x+1) > 0 {
					rel += wilk(numRoots, len(dz)+k) / cmplx.Abs(x+1)
				}
			}
			for i, p := range dp {
				v /= x - p
				mag /= cmplx.Abs(x - p)
				pmag *= (cmplx.Abs(x) + cmplx.Abs(p)) / cmplx.Abs(x-p)
				rel += ((1e-8*cmplx.Abs(s.S[i])+s.EigErr())*dt*cmplx.Abs(p) + wilk(dp, i)) / cmplx.Abs(x-p)
			}
			return v, rel + ke*(mag+pmag)/cmplx.Abs(v)
		}
		v1, rel1 := rat(1)
		K := hc0[0] / v1
		got := fzMatsOf(sd)
		for _, z := range fzDiscZPts(s, dt) {
			vz, relz := rat(z)
			if relz+rel1 > 0.01 {
				continue
			}
			hg, ok := got.resp(z)
			if !ok {
				continue
			}
			want := K * vz
			tol := (relz + rel1 + ke) * cmplx.Abs(want) * 8
			fzCompare(t, s, "C2D(matched) vs pole-zero map", z, hg, []complex128{want}, tol, "")
		}
		clear := s.Decidable()
		for i, p := range dp {
			if !(math.Abs(cmplx.Abs(p)-1) > 1e-6+8*wilk(dp, i)) {
				clear = false
			}
		}
		if clear {
			fzDiscVerdict(t, s, "C2D(matched)", sd, s.Unstable())
		}
	})
}

// fzDiscThiran returns the exact closed-form Thiran coefficients
// a_k = (−1)^k C(N,k) Π_{i=0}^{N} (D−N+i)/(D−N+k+i).
func fzDiscThiran(D *big.Rat, N int) []*big.Rat {
	a := make([]*big.Rat, N+1)
	binom := big.NewRat(1, 1)
	for k := 0; k <= N; k++ {
		if k > 0 {
			binom = new(big.Rat).Mul(binom, big.NewRat(int64(N-k+1), int64(k)))
		}
		prod := new(big.Rat).Set(binom)
		if k%2 == 1 {
			prod.Neg(prod)
		}
		for i := 0; i <= N; i++ {
			num := new(big.Rat).Add(D, big.NewRat(int64(i-N), 1))
			den := new(big.Rat).Add(D, big.NewRat(int64(k+i-N), 1))
			prod.Mul(prod, num)
			prod.Quo(prod, den)
		}
		a[k] = prod
	}
	return a
}

// fzDiscThiranResp evaluates the order-N Thiran allpass for D samples,
// Σa_k z^k / Σa_k z^{N−k}, and a relative error allowance for a float64
// realization of it.
func fzDiscThiranResp(D *big.Rat, N int, z complex128) (complex128, float64) {
	const eps = 0x1p-52
	a := fzDiscThiran(D, N)
	rev := slices.Clone(a)
	slices.Reverse(rev)
	num, den := fzDiscRatEval(rev, z), fzDiscRatEval(a, z)
	sum := 0.0
	for _, v := range a {
		f, _ := v.Float64()
		sum += math.Abs(f)
	}
	sum *= math.Pow(math.Max(1, cmplx.Abs(z)), float64(N))
	return num / den, 64 * float64((N+1)*(N+1)) * eps * sum / math.Min(cmplx.Abs(num), cmplx.Abs(den))
}

// fzDiscThiranSplit mirrors MATLAB's fractional-delay split for a delay of
// x samples and maximum order nmax: order N = min(ceil x, nmax) for the last
// x − whole samples, whole = ceil x − N pure samples; frac false for an
// integer delay.
func fzDiscThiranSplit(x float64, nmax int) (D *big.Rat, N, whole int, frac bool) {
	c := math.Ceil(x)
	if math.Abs(x-math.Round(x)) <= 1e-9*math.Max(1, x) {
		return nil, 0, int(math.Round(x)), false
	}
	N = min(int(c), nmax)
	whole = int(c) - N
	return new(big.Rat).Sub(fzRat(x), big.NewRat(int64(whole), 1)), N, whole, true
}

// FuzzThiran checks ThiranDelay against the closed-form coefficients
// (allpass, exact delay for integer D, stable for D > N−1), and C2D(tustin)
// with ThiranOrder and state delay modeling against Hc(bilinear) times the
// per-input and per-output Thiran factors.
func FuzzThiran(f *testing.F) {
	for _, s := range fzDiscSeeds() {
		fzAddSeed(f, s)
	}
	fzFuzz(f, func(t *testing.T, s *fzSpec) {
		if s.Discrete {
			fzSkip(t, "discrete spec")
		}
		const eps = 0x1p-52
		dt := math.Pow(10, fzClamp(s.Vals[8], -4, 2))
		tau := fzDelay(s.Vals[15], false)
		if tau/dt > 40 {
			fzSkip(t, "thiran: delay above 40 samples")
		}
		th, err := ThiranDelay(tau, dt)
		fzContract(t, s, "ThiranDelay", th != nil, err)
		fzErr(t, s, "ThiranDelay", err)
		D, N, whole, frac := fzDiscThiranSplit(tau/dt, math.MaxInt)
		for _, z := range append(fzDiscZPts(s, dt), cmplx.Exp(complex(0, 0.3)), cmplx.Exp(complex(0, 2.9))) {
			hg, ok := fzDiscDelayedResp(th, z)
			if !ok {
				continue
			}
			want, rel := cmplx.Pow(z, complex(-float64(whole), 0)), 0.0
			if frac {
				var h complex128
				h, rel = fzDiscThiranResp(D, N, z)
				want *= h
			}
			fzCompare(t, s, "ThiranDelay vs closed form", z, hg, []complex128{want}, rel*cmplx.Abs(want)+64*eps*cmplx.Abs(want), "")
		}
		if frac {
			dd, _ := D.Float64()
			if dd-float64(N-1) > 1e-3 {
				fzRequireStable(t, s, "ThiranDelay", th)
			}
		}

		if s.In == nil && s.Out == nil {
			return
		}
		nmax := 1 + int(math.Abs(s.Vals[14]))%4
		sys := s.System(t, fzSysOpts{Delays: true})
		sys.Delay = nil
		td, err := sys.C2D(dt, C2DOptions{Method: C2DMethodTustin, ThiranOrder: nmax, DelayModeling: C2DDelayModelingState})
		fzContract(t, s, "C2D(tustin, thiran)", td != nil, err)
		fzErr(t, s, "C2D(tustin, thiran)", err)
		n := s.N
		orig := fzMats{n, s.M, s.P, s.A, s.B, s.C, s.D}
		nA, nB, nC, nD := fzFrob(s.A), fzFrob(s.B), fzFrob(s.C), fzFrob(s.D)
		kk := 256 * float64((n+1)*(n+1))
		kT := 1.0
		if n > 0 {
			kT = fzCond(s.A, n, -dt/2)
		}
		if !(kT < 1e8) {
			fzSkip(t, "thiran: I − A·Ts/2 ill-conditioned")
		}
		factor := func(delays []float64, k int, z complex128) (complex128, float64, bool) {
			if delays == nil {
				return 1, 0, true
			}
			x := delays[k] / dt
			if x > 40 {
				return 0, 0, false
			}
			D, N, whole, frac := fzDiscThiranSplit(x, nmax)
			h, rel := cmplx.Pow(z, complex(-float64(whole), 0)), 0.0
			if frac {
				var g complex128
				g, rel = fzDiscThiranResp(D, N, z)
				h *= g
			}
			return h, rel, true
		}
		for _, x := range fzConvPoints(s) {
			den := 1 - x*complex(dt/2, 0)
			if cmplx.Abs(den) < 1e-8 {
				continue
			}
			z := (1 + x*complex(dt/2, 0)) / den
			x2 := complex(2/dt, 0) * (z - 1) / (z + 1)
			dx := cmplx.Abs(x2) * eps * (3 + (cmplx.Abs(z)+1)*(1/cmplx.Abs(z-1)+1/cmplx.Abs(z+1)))
			hc, ok1 := orig.resp(x2)
			hg, ok2 := fzDiscDelayedResp(td, z)
			if !ok1 || !ok2 {
				continue
			}
			dA := kk*eps*kT*(nA+2/dt) + 4*dx
			tolc := orig.pert(x2, dA, kk*eps*kT*nB, kk*eps*kT*nC, kk*eps*kT*(nD+nC*nB*dt*kT))
			want := make([]complex128, s.P*s.M)
			tol := 0.0
			for i := range s.P {
				fo, ro, ok := factor(s.Out, i, z)
				if !ok {
					fzSkip(t, "thiran: output delay above 40 samples")
				}
				for j := range s.M {
					fi, ri, ok := factor(s.In, j, z)
					if !ok {
						fzSkip(t, "thiran: input delay above 40 samples")
					}
					k := i*s.M + j
					want[k] = fo * hc[k] * fi
					g := cmplx.Abs(fo * fi)
					tol = math.Max(tol, 4*(g*tolc+cmplx.Abs(want[k])*(ro+ri))*(1+kk*eps*kT))
				}
			}
			if math.IsInf(tol, 1) {
				continue
			}
			fzCompare(t, s, "C2D(tustin, thiran) vs Hc(bilinear)·Thiran", z, hg, want, tol+kk*eps*nD, "")
		}
	})
}

// fzDiscRatPow returns Ad^r and Σ_{k<r} Ad^k·Bd exactly.
func fzDiscRatPow(n, m int, a, b []float64, r int) (pw, sum []float64) {
	A := fzRatPoly(a)
	P := make([]*big.Rat, n*n)
	for i := range P {
		P[i] = new(big.Rat)
	}
	for i := range n {
		P[i*n+i].SetInt64(1)
	}
	S := make([]*big.Rat, n*m)
	for i := range S {
		S[i] = new(big.Rat)
	}
	Bv := fzRatPoly(b)
	mul := func(x, y []*big.Rat, cols int) []*big.Rat {
		out := make([]*big.Rat, n*cols)
		var t big.Rat
		for i := range n {
			for j := range cols {
				v := new(big.Rat)
				for l := range n {
					v.Add(v, t.Mul(x[i*n+l], y[l*cols+j]))
				}
				out[i*cols+j] = v
			}
		}
		return out
	}
	for range r {
		pb := mul(P, Bv, m)
		for i := range S {
			S[i].Add(S[i], pb[i])
		}
		P = mul(P, A, n)
	}
	pw = make([]float64, n*n)
	sum = make([]float64, n*m)
	for i, v := range P {
		pw[i], _ = v.Float64()
	}
	for i, v := range S {
		sum[i], _ = v.Float64()
	}
	return pw, sum
}

// FuzzD2D checks resampling by integer ratios against exact identities.
// ZOH downsampling to r·Ts gives Ad^r, Σ_{k<r}Ad^k·Bd with C, D unchanged
// (branch independent); upsampling to Ts/r gives A₂ with A₂^r = Ad,
// Σ A₂^k·B₂ = Bd and principal-branch poles e^{λTs/r}. Tustin resampling
// satisfies H₂(z₂) = H₁(z₁) with s = β₂(z₂−1)/(z₂+1), z₁ = (β₁+s)/(β₁−s).
func FuzzD2D(f *testing.F) {
	for _, s := range fzDiscSeeds() {
		fzAddSeed(f, s)
	}
	fzFuzz(f, func(t *testing.T, s *fzSpec) {
		if !s.Discrete {
			fzSkip(t, "continuous spec")
		}
		const eps = 0x1p-52
		n, m, p, dt := s.N, s.M, s.P, s.Dt
		sys := s.System(t, fzSysOpts{})
		r := []int{2, 3, 5}[int(math.Abs(s.Vals[12]))%3]
		up := s.Vals[13] < 0
		dt2 := float64(r) * dt
		if up {
			dt2 = dt / float64(r)
		}
		same, err := sys.D2D(dt, D2DOptions{})
		fzContract(t, s, "D2D(same dt)", same != nil, err)
		fzErr(t, s, "D2D(same dt)", err)
		a0, b0, c0, d0 := fzRaw(same)
		if !slices.Equal(a0, s.A) || !slices.Equal(b0, s.B) || !slices.Equal(c0, s.C) || !slices.Equal(d0, s.D) || same.Dt != dt {
			t.Fatalf("D2D(same dt) is not a copy\n%s", s)
		}
		minZ, maxS, negReal := math.Inf(1), 0.0, false
		for k, e := range s.Eig {
			minZ = math.Min(minZ, cmplx.Abs(e))
			maxS = math.Max(maxS, cmplx.Abs(s.S[k]))
			if math.Pi-math.Abs(cmplx.Phase(e)) < 1e-3 {
				negReal = true
			}
		}
		orig := fzMats{n, m, p, s.A, s.B, s.C, s.D}
		kk := 256 * float64((n+1)*(n+1))
		nA := fzFrob(s.A)
		inv := 1 / math.Max(fzUnitGap(orig), 1e-8)
		if n == 0 || (minZ >= 1e-3 && s.CondT <= 1e4 && maxS*dt <= 1 && !negReal) {
			fzD2DZOH(t, s, sys, r, up, dt2, kk, inv)
		}

		if n > 0 {
			for _, e := range s.Eig {
				if cmplx.Abs(e+1) < 1e-3 {
					fzSkip(t, "d2d tustin: pole near z = −1")
				}
			}
		}
		kT1 := 1.0
		if n > 0 {
			kT1 = fzCond(s.A, n, 1)
		}
		b1, b2 := 2/dt, 2/dt2
		kT2 := s.CondT
		for _, e := range s.Eig {
			lc := complex(b1, 0) * (e - 1) / (e + 1)
			kT2 = math.Max(kT2, s.CondT*(1+cmplx.Abs(lc)/b2)/cmplx.Abs(1-lc/complex(b2, 0)))
		}
		if !(kT1 < 1e6 && kT2 < 1e6) {
			fzSkip(t, "d2d tustin: ill-conditioned bilinear maps")
		}
		td, err := sys.D2D(dt2, D2DOptions{Method: C2DMethodTustin})
		fzContract(t, s, "D2D(tustin)", td != nil, err)
		fzErr(t, s, "D2D(tustin)", err)
		got := fzMatsOf(td)
		nB, nC, nD := fzFrob(s.B), fzFrob(s.C), fzFrob(s.D)
		for _, z2 := range fzDiscZPts(s, dt2) {
			x := complex(b2, 0) * (z2 - 1) / (z2 + 1)
			den := complex(b1, 0) - x
			if cmplx.Abs(den) < 1e-6*b1 || cmplx.Abs(z2+1) < 1e-6 {
				continue
			}
			z1 := (complex(b1, 0) + x) / den
			h1, ok1 := orig.resp(z1)
			h2, ok2 := got.resp(z2)
			if !ok1 || !ok2 {
				continue
			}
			k2 := kk * kT1 * kT1 * kT2 * kT2
			dz := 16 * eps * cmplx.Abs(z1) * (1 + cmplx.Abs(z2)/cmplx.Abs(z2+1) + cmplx.Abs(x)/cmplx.Abs(den)) * (1 + cmplx.Abs(z2)/cmplx.Abs(z2-1))
			tol := orig.pert(z1, k2*eps*math.Max(1, nA)+dz, k2*eps*nB, k2*eps*nC, k2*eps*(nD+nB*nC))
			fzCompare(t, s, "D2D(tustin) vs H₁(z₁)", z2, h2, h1, tol, "")
		}
	})
}

func fzD2DZOH(t *testing.T, s *fzSpec, sys *System, r int, up bool, dt2, kk, inv float64) {
	const eps = 0x1p-52
	n, m := s.N, s.M
	zd, err := sys.D2D(dt2, D2DOptions{})
	fzContract(t, s, "D2D(zoh)", zd != nil, err)
	fzErr(t, s, "D2D(zoh)", err)
	if zd.Dt != dt2 {
		t.Fatalf("D2D(zoh) dt %g, want %g\n%s", zd.Dt, dt2, s)
	}
	q := fzMatsOf(zd)
	if q.n != n || !slices.Equal(q.c, s.C) || !slices.Equal(q.d, s.D) {
		t.Fatalf("D2D(zoh): n=%d C=%v D=%v, want %d %v %v\n%s", q.n, q.c, q.d, n, s.C, s.D, s)
	}
	if n == 0 {
		return
	}
	nA := fzFrob(s.A)
	ke := kk * s.CondT * s.CondT * float64(r) * (1 + inv)
	cmp := func(op string, got, want []float64, tol float64) {
		for i := range got {
			if d := math.Abs(got[i] - want[i]); !(d <= tol) {
				t.Fatalf("%s[%d] = %v, want %v (|Δ| %g, tol %g)\n%s", op, i, got[i], want[i], d, tol, s)
			}
		}
	}
	if !up {
		pw, sum := fzDiscRatPow(n, m, s.A, s.B, r)
		g := math.Pow(math.Max(1, nA), float64(r))
		cmp("D2D(zoh) A vs Ad^r", q.a, pw, ke*eps*g*math.Max(1, nA))
		cmp("D2D(zoh) B vs ΣAd^k·Bd", q.b, sum, ke*eps*g*float64(r)*math.Max(1, fzFrob(s.B))*math.Max(1, nA))
		return
	}
	pw, sum := fzDiscRatPow(n, m, q.a, q.b, r)
	g := math.Pow(math.Max(1, fzFrob(q.a)), float64(r))
	cmp("D2D(zoh, up)^r A vs Ad", pw, s.A, ke*eps*g*math.Max(1, nA))
	cmp("D2D(zoh, up) ΣA₂^k·B₂ vs Bd", sum, s.B, ke*eps*g*float64(r)*math.Max(1, fzFrob(q.b))*math.Max(1, nA))
	var eig mat.Eigen
	if eig.Factorize(mat.NewDense(n, n, slices.Clone(q.a)), mat.EigenNone) {
		want := make([]complex128, n)
		for k, e := range s.S {
			want[k] = cmplx.Exp(e * complex(s.Dt/float64(r), 0))
		}
		rad := 1e3 * float64(n) * eps * s.CondT * s.CondT * (1 + inv) * math.Max(1, nA)
		if _, _, msg := fzMatchEig(eig.Values(nil), want, rad); msg != "" {
			t.Fatalf("D2D(zoh, up) poles vs e^{λTs/r} (r=%g): %s\n%s", rad, msg, s)
		}
	}
}
