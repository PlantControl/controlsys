package controlsys

import (
	"errors"
	"fmt"
	"math"
	"math/big"
	"math/cmplx"
	"math/rand/v2"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

const refPrec = 400

type refMatrix [][]*big.Float

func refNew(r, c int) refMatrix {
	m := make(refMatrix, r)
	for i := range m {
		m[i] = make([]*big.Float, c)
		for j := range m[i] {
			m[i][j] = refFloat(0)
		}
	}
	return m
}

func refFloat(x float64) *big.Float { return new(big.Float).SetPrec(refPrec).SetFloat64(x) }

func refAddMul(dst, a, b *big.Float) {
	t := refFloat(0)
	dst.Add(dst, t.Mul(a, b))
}

// refMul returns A·Bᵀ.
func refMul(a, b refMatrix) refMatrix {
	out := refNew(len(a), len(b))
	for i := range a {
		for j := range b {
			for k := range a[i] {
				refAddMul(out[i][j], a[i][k], b[j][k])
			}
		}
	}
	return out
}

func refOf(m mat.Matrix) refMatrix {
	r, c := m.Dims()
	out := refNew(r, c)
	for i := range r {
		for j := range c {
			out[i][j].SetFloat64(m.At(i, j))
		}
	}
	return out
}

// refLyapunov solves the Lyapunov (Stein) equation of A and Q by Gaussian
// elimination on its linear system.
func refLyapunov(A mat.Matrix, q refMatrix, discrete bool) refMatrix {
	n := len(q)
	a := refOf(A)
	index := func(i, j int) int { return min(i, j)*n + max(i, j) }
	pos := map[int]int{}
	for i := range n {
		for j := i; j < n; j++ {
			pos[index(i, j)] = len(pos)
		}
	}
	size := len(pos)
	m := refNew(size, size+1)
	for i := range n {
		for j := i; j < n; j++ {
			row := m[pos[index(i, j)]]
			row[size].Neg(q[i][j])
			for k := range n {
				if discrete {
					for l := range n {
						refAddMul(row[pos[index(k, l)]], a[i][k], a[j][l])
					}
					continue
				}
				c := row[pos[index(k, j)]]
				c.Add(c, a[i][k])
				c = row[pos[index(i, k)]]
				c.Add(c, a[j][k])
			}
			if discrete {
				c := row[pos[index(i, j)]]
				c.Sub(c, refFloat(1))
			}
		}
	}
	for c := range size {
		p := c
		for i := c; i < size; i++ {
			if new(big.Float).Abs(m[i][c]).Cmp(new(big.Float).Abs(m[p][c])) > 0 {
				p = i
			}
		}
		m[c], m[p] = m[p], m[c]
		for i := range size {
			if i == c || m[i][c].Sign() == 0 {
				continue
			}
			f := refFloat(0).Quo(m[i][c], m[c][c])
			f.Neg(f)
			for j := c; j <= size; j++ {
				refAddMul(m[i][j], f, m[c][j])
			}
		}
	}
	x := refNew(n, n)
	for i := range n {
		for j := range n {
			k := pos[index(i, j)]
			x[i][j].Quo(m[k][size], m[k][k])
		}
	}
	return x
}

// refFactor returns the lower Cholesky factor of x, with zero columns at
// pivots lost to the rounding of refPrec.
func refFactor(x refMatrix) refMatrix {
	n := len(x)
	l := refNew(n, n)
	for j := range n {
		s := refFloat(0).Set(x[j][j])
		for k := range j {
			refAddMul(s, refFloat(0).Neg(l[j][k]), l[j][k])
		}
		floor := refFloat(0).SetMantExp(x[j][j], -refPrec/2)
		if s.Cmp(floor) <= 0 {
			continue
		}
		l[j][j].Sqrt(s)
		for i := j + 1; i < n; i++ {
			t := refFloat(0).Set(x[i][j])
			for k := range j {
				refAddMul(t, refFloat(0).Neg(l[i][k]), l[j][k])
			}
			l[i][j].Quo(t, l[j][j])
		}
	}
	return l
}

func refTranspose(m refMatrix) refMatrix {
	out := refNew(len(m[0]), len(m))
	for i := range m {
		for j := range m[i] {
			out[j][i].Set(m[i][j])
		}
	}
	return out
}

// refSingularValues returns the singular values of m by one-sided Jacobi.
func refSingularValues(m refMatrix) []float64 {
	dot := func(x, y []*big.Float) *big.Float {
		s := refFloat(0)
		for k := range x {
			refAddMul(s, x[k], y[k])
		}
		return s
	}
	for range 40 {
		for p := range m {
			for q := p + 1; q < len(m); q++ {
				a, b, c := dot(m[p], m[p]), dot(m[q], m[q]), dot(m[p], m[q])
				if c.Sign() == 0 {
					continue
				}
				z := refFloat(0).Sub(b, a)
				z.Quo(z, refFloat(0).Add(c, c))
				t := refFloat(1)
				t.Add(t, refFloat(0).Mul(z, z)).Sqrt(t)
				t.Add(t, refFloat(0).Abs(z))
				t.Quo(refFloat(1), t)
				if z.Sign() < 0 {
					t.Neg(t)
				}
				cs := refFloat(1)
				cs.Add(cs, refFloat(0).Mul(t, t)).Sqrt(cs)
				cs.Quo(refFloat(1), cs)
				sn := refFloat(0).Mul(cs, t)
				for k := range m[p] {
					x, y := m[p][k], m[q][k]
					nx, ny := refFloat(0).Mul(cs, x), refFloat(0).Mul(cs, y)
					refAddMul(nx, refFloat(0).Neg(sn), y)
					refAddMul(ny, sn, x)
					m[p][k], m[q][k] = nx, ny
				}
			}
		}
	}
	s := make([]float64, len(m))
	for i, row := range m {
		d := dot(row, row)
		s[i], _ = d.Sqrt(d).Float64()
	}
	slices.Sort(s)
	slices.Reverse(s)
	return s
}

func refNorm(m refMatrix) float64 {
	s := refFloat(0)
	for _, row := range m {
		for _, v := range row {
			refAddMul(s, v, v)
		}
	}
	f, _ := s.Sqrt(s).Float64()
	return f
}

// gramianCase draws a stable plant of one of the kinds below.
func gramianCase(rng *rand.Rand, kind string, discrete bool) *System {
	n, m, p := 1+rng.IntN(5), 1+rng.IntN(2), 1+rng.IntN(2)
	random := func(r, c int) *mat.Dense {
		out := mat.NewDense(r, c, nil)
		for i := range r {
			for j := range c {
				out.Set(i, j, rng.NormFloat64())
			}
		}
		return out
	}
	J := mat.NewDense(n, n, nil)
	for i := 0; i < n; i++ {
		rate := math.Pow(10, rng.Float64()*2-1)
		switch kind {
		case "stiff":
			rate = math.Pow(10, rng.Float64()*8-5)
		case "slow":
			rate = math.Pow(10, -rng.Float64()*8)
		}
		re, im := -rate, 0.0
		if i+1 < n && rng.IntN(2) == 0 {
			im = 10 * rate * rng.Float64()
			if kind == "lightly damped" {
				re, im = -rate*1e-5, rate
			}
		}
		if discrete {
			z := math.Exp(re * 0.1)
			re, im = z*math.Cos(im*0.1), z*math.Sin(im*0.1)
		}
		J.Set(i, i, re)
		if im != 0 {
			J.Set(i+1, i+1, re)
			J.Set(i, i+1, im)
			J.Set(i+1, i, -im)
			i++
		}
	}
	T := random(n, n)
	for i := range n {
		T.Set(i, i, T.At(i, i)+3)
	}
	B, C := random(n, m), random(p, n)
	if kind == "weak" {
		for i := range n {
			for j := range m {
				B.Set(i, j, B.At(i, j)*math.Pow(10, -4*float64(i)))
			}
		}
	}
	if kind == "graded" {
		for i := range n {
			d := math.Pow(10, float64(rng.IntN(9)-4))
			for j := range n {
				T.Set(i, j, T.At(i, j)*d)
			}
		}
	}
	var ti, a, b, c mat.Dense
	if err := ti.Inverse(T); err != nil {
		panic(err)
	}
	a.Mul(T, J)
	a.Mul(&a, &ti)
	b.Mul(T, B)
	c.Mul(C, &ti)
	dt := 0.0
	if discrete {
		dt = 0.1
	}
	sys, err := New(&a, &b, &c, mat.NewDense(p, m, nil), dt)
	if err != nil {
		panic(err)
	}
	return sys
}

var gramianKinds = []string{"plain", "stiff", "slow", "lightly damped", "weak", "graded"}

// TestGramiansMatchExact compares the Lyapunov-based results on random plants
// with solutions in 400-bit arithmetic: a nil error promises accuracy.
func TestGramiansMatchExact(t *testing.T) {
	const perKind = 40
	rng := rand.New(rand.NewPCG(5, 7))
	verified := 0
	total := 0
	check := func(name string, err error, off, limit float64) {
		t.Helper()
		total++
		switch {
		case err == nil:
			verified++
			if !(off <= limit) {
				t.Errorf("%s: error %.3g above %.3g with a nil error", name, off, limit)
			}
		case !errors.Is(err, ErrAccuracyUnverified) && !errors.Is(err, ErrSingularEquation):
			t.Errorf("%s: %v", name, err)
		}
	}
	for _, kind := range gramianKinds {
		for trial := range perKind {
			sys := gramianCase(rng, kind, trial%2 == 1)
			if stable, err := sys.IsStable(); err != nil || !stable {
				continue
			}
			n, m, _ := sys.Dims()
			name := fmt.Sprintf("%s %d", kind, trial)
			b := refOf(sys.B)
			wc := refLyapunov(sys.A, refMul(b, b), sys.IsDiscrete())
			ct := refTranspose(refOf(sys.C))
			wo := refLyapunov(sys.A.T(), refMul(ct, ct), sys.IsDiscrete())
			nc, no := refNorm(wc), refNorm(wo)

			X, err := Gram(sys, GramControllability)
			off := math.Inf(1)
			if X != nil {
				off = refDistance(X, wc) / nc
			}
			check(name+" Gram", err, off, 1e-9)

			q := mat.NewDense(n, n, nil)
			q.Mul(sys.B, sys.B.T())
			solve := Lyap
			if sys.IsDiscrete() {
				solve = DLyap
			}
			X, err = solve(sys.A, q, nil)
			if X != nil {
				off = refDistance(X, refLyapunov(sys.A, refOf(q), sys.IsDiscrete())) / nc
			}
			check(name+" Lyap", err, off, 1e-9)

			lo := refTranspose(refFactor(wo))
			h := refNorm(refMul(lo, refTranspose(b)))
			h2, err := H2Norm(sys)
			check(name+" H2Norm", err, math.Abs(h2-h), 1e-5*h+1e-13*math.Sqrt(no)*mat.Norm(sys.B, 2))

			want := refSingularValues(refMul(lo, refTranspose(refFactor(wc))))
			scale := math.Sqrt(nc) * math.Sqrt(no)
			hsv, err := HSV(sys)
			off = 0
			for i, v := range hsv {
				off = max(off, math.Abs(v-want[i])/(1e-5*want[i]+1e-13*scale))
			}
			check(name+" HSV", err, off, 1)

			w := mat.NewDense(m, m, nil)
			for i := range m {
				w.Set(i, i, 1)
			}
			cx := refMul(refTranspose(ct), wc)
			exact := refMul(cx, refTranspose(ct))
			P, err := Covar(sys, w)
			off = math.Inf(1)
			if P != nil {
				off = refDistance(P, exact)
			}
			cn := mat.Norm(sys.C, 2)
			check(name+" Covar", err, off, 1e-5*refNorm(exact)+1e-13*cn*cn*nc)
		}
	}
	if verified < total*99/100 {
		t.Errorf("only %d of %d results verified", verified, total)
	}
	t.Logf("%d of %d results verified", verified, total)
}

func refDistance(x mat.Matrix, want refMatrix) float64 {
	d := refOf(x)
	for i := range d {
		for j := range d[i] {
			d[i][j].Sub(d[i][j], want[i][j])
		}
	}
	return refNorm(d)
}

// TestBalancingMatchesExact checks Balreal and Balred on random plants: the
// transformation is a similarity, both gramians of the balanced model are
// diag(HSV), and a reduced model obeys the error bound of balanced truncation.
func TestBalancingMatchesExact(t *testing.T) {
	rng := rand.New(rand.NewPCG(11, 3))
	tested := 0
	for trial := range 120 {
		sys := gramianCase(rng, gramianKinds[trial%len(gramianKinds)], trial%4 == 1)
		n, _, _ := sys.Dims()
		br, err := Balreal(sys)
		if errors.Is(err, ErrNotMinimal) || errors.Is(err, ErrUnstable) || errors.Is(err, ErrAccuracyUnverified) {
			continue
		}
		if err != nil {
			t.Fatalf("trial %d: %v", trial, err)
		}
		spread := br.HSV[0] / br.HSV[n-1]
		var pairing mat.Dense
		pairing.Mul(br.TL, br.TR)
		size := mat.Norm(br.TL, 2) * mat.Norm(br.TR, 2)
		if d := maxDiff(&pairing, eyeDense(n)); d > 1e-14*size {
			t.Errorf("trial %d: TL·TR − I = %g", trial, d)
		}
		if spread > 1e6 {
			continue
		}
		tested++
		sigma := mat.NewDense(n, n, nil)
		for i, s := range br.HSV {
			sigma.Set(i, i, s)
		}
		for _, typ := range []GramType{GramControllability, GramObservability} {
			W, err := Gram(br.Sys, typ)
			if err != nil {
				t.Fatalf("trial %d: Gram of the balanced model: %v", trial, err)
			}
			if d := maxDiff(W, sigma); d > 1e-6*br.HSV[0] {
				t.Errorf("trial %d: gramian %d differs from diag(HSV) by %g of σ₁", trial, typ, d/br.HSV[0])
			}
		}
		for order := range n {
			for _, projection := range []StateProjection{MatchDC, Truncate} {
				red, hsv, err := Balred(sys, order, BalredOptions{StateProjection: projection})
				if err != nil {
					t.Fatalf("trial %d: Balred order %d: %v", trial, order, err)
				}
				bound := 1e-6 * hsv[0]
				for _, s := range hsv[order:] {
					bound += 2 * s
				}
				e, err := Parallel(sys, scaledModel(t, red, -1))
				if err != nil {
					t.Fatal(err)
				}
				if peak, _, err := HinfNorm(e); err == nil && peak > bound*(1+1e-6) {
					t.Errorf("trial %d: order %d error %g above the bound %g", trial, order, peak, bound)
				}
			}
		}
	}
	if tested < 50 {
		t.Errorf("only %d models tested", tested)
	}
}

func scaledModel(t *testing.T, sys *System, k float64) *System {
	t.Helper()
	out := sys.Copy()
	out.D.Scale(k, out.D)
	if n, _, _ := out.Dims(); n > 0 {
		out.C.Scale(k, out.C)
	}
	return out
}

func maxDiff(a, b mat.Matrix) float64 {
	var d mat.Dense
	d.Sub(a, b)
	return mat.Norm(&d, math.Inf(1))
}

// TestBalrealTinyHankelValues: Hankel singular values far below rounding of
// the largest still give a realization of the same response.
func TestBalrealTinyHankelValues(t *testing.T) {
	sys := benchSys(t, 20, 2, 3)
	br, err := Balreal(sys)
	if err != nil {
		t.Fatal(err)
	}
	if spread := br.HSV[19] / br.HSV[0]; spread > 1e-20 {
		t.Fatalf("σ₂₀/σ₁ = %g, too large for this test", spread)
	}
	for _, w := range []float64{0, 1, 30} {
		want, err := sys.EvalFr(complex(0, w))
		if err != nil {
			t.Fatal(err)
		}
		got, err := br.Sys.EvalFr(complex(0, w))
		if err != nil {
			t.Fatal(err)
		}
		for i := range want {
			for j := range want[i] {
				if cmplx.Abs(got[i][j]-want[i][j]) > 1e-12 {
					t.Errorf("response at %g: %v, want %v", w, got[i][j], want[i][j])
				}
			}
		}
	}
}

// TestBalancingNonMinimal: an uncontrollable mode leaves a zero Hankel
// singular value, which Balreal cannot balance and Balred drops.
func TestBalancingNonMinimal(t *testing.T) {
	sys, err := New(
		mat.NewDense(3, 3, []float64{-1, 0.5, 0.25, 0, -2, 0.5, 0, 0, -3}),
		mat.NewDense(3, 1, []float64{1, 1, 0}),
		mat.NewDense(1, 3, []float64{1, 2, 1}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Balreal(sys); !errors.Is(err, ErrNotMinimal) {
		t.Errorf("Balreal: %v, want ErrNotMinimal", err)
	}
	if _, _, err := Balred(sys, 3, BalredOptions{}); !errors.Is(err, ErrNotMinimal) {
		t.Errorf("Balred(3): %v, want ErrNotMinimal", err)
	}
	red, _, err := Balred(sys, 2, BalredOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for _, w := range []float64{0, 1, 10} {
		want, err := sys.EvalFr(complex(0, w))
		if err != nil {
			t.Fatal(err)
		}
		got, err := red.EvalFr(complex(0, w))
		if err != nil {
			t.Fatal(err)
		}
		if cmplx.Abs(got[0][0]-want[0][0]) > 1e-12 {
			t.Errorf("response at %g: %v, want %v", w, got[0][0], want[0][0])
		}
	}
}

// TestBalredEqualPairMatchDC: the pole pair −1 ± 2i has two equal Hankel
// singular values, so any rotation of its states is balanced and rounding
// decides which of the two diagonal entries of A, −2 and 0, comes first.
func TestBalredEqualPairMatchDC(t *testing.T) {
	sys, err := New(
		mat.NewDense(2, 2, []float64{-1, -2, 2, -1}),
		mat.NewDense(2, 1, []float64{1, 0.5}),
		mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	pole := func(s *System, want float64) {
		t.Helper()
		if a := s.A.At(0, 0); math.Abs(a-want) > 1e-12 {
			t.Errorf("pole %v, want %v", a, want)
		}
	}
	match, _, merr := Balred(sys, 1, BalredOptions{})
	cut, _, terr := Balred(sys, 1, BalredOptions{StateProjection: Truncate})
	if errors.Is(terr, ErrAccuracyUnverified) {
		pole(cut, 0)
		if merr != nil {
			t.Fatalf("MatchDC: %v", merr)
		}
		pole(match, -2.5)
		return
	}
	if terr != nil {
		t.Fatal(terr)
	}
	pole(cut, -2)
	if !errors.Is(merr, ErrSingularA22) {
		t.Errorf("MatchDC: %v, want ErrSingularA22", merr)
	}
}

// TestCovarNoiseIntensities covers intensities that are not plain covariances.
func TestCovarNoiseIntensities(t *testing.T) {
	sys := func(d []float64) *System {
		s, err := New(
			mat.NewDense(2, 2, []float64{-1, 0.5, 0, -2}),
			mat.NewDense(2, 2, []float64{1, 0.3, -0.4, 1}),
			mat.NewDense(2, 2, []float64{1, 0, 1, 1}), mat.NewDense(2, 2, d), 0)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	for name, w := range map[string][]float64{
		"nonsymmetric": {1, 0.8, 0.2, 1},
		"indefinite":   {1, 2, 2, 1},
		"singular":     {1, 1, 1, 1},
		"zero":         {0, 0, 0, 0},
	} {
		s := sys(make([]float64, 4))
		P, err := Covar(s, mat.NewDense(2, 2, w))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		half := (w[1] + w[2]) / 2
		b := refOf(s.B)
		bw := refMul(b, refOf(mat.NewDense(2, 2, []float64{w[0], half, half, w[3]})))
		c := refOf(s.C)
		want := refMul(refMul(c, refLyapunov(s.A, refMul(bw, b), false)), c)
		if d := refDistance(P, want); d > 1e-14 {
			t.Errorf("%s: P off by %g", name, d)
		}
	}
	// Noise through D reaches y1 only: its two paths to y2 cancel.
	P, err := Covar(sys([]float64{0.1, 0.2, 0.3, -0.15}), eyeDense(2))
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsInf(P.At(0, 0), 1) || !math.IsInf(P.At(1, 1), 1) || !isFinite(P.At(0, 1)) {
		t.Errorf("P = %v, want infinite diagonal only", mat.Formatted(P))
	}
}
