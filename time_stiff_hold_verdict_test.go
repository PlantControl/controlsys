package controlsys

import (
	"errors"
	"math"
	"math/big"
	"strings"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// parlettExp is e^{t·dt} of an upper-triangular t with distinct diagonal
// by the Parlett recurrence in 512-bit arithmetic from float64 e^{tᵢᵢ·dt}.
func parlettExp(t *mat.Dense, dt float64) *mat.Dense {
	n, _ := t.Dims()
	const prec = 512
	nf := func(v float64) *big.Float { return new(big.Float).SetPrec(prec).SetFloat64(v) }
	T := make([][]*big.Float, n)
	F := make([][]*big.Float, n)
	for i := range n {
		T[i], F[i] = make([]*big.Float, n), make([]*big.Float, n)
		for j := range n {
			T[i][j] = nf(t.At(i, j))
			T[i][j].Mul(T[i][j], nf(dt))
			F[i][j] = nf(0)
		}
		F[i][i] = nf(math.Exp(t.At(i, i) * dt))
	}
	for p := 1; p < n; p++ {
		for i := 0; i+p < n; i++ {
			j := i + p
			s := nf(0).Sub(F[j][j], F[i][i])
			s.Mul(s, T[i][j])
			for k := i + 1; k < j; k++ {
				s.Add(s, nf(0).Mul(F[i][k], T[k][j]))
				s.Sub(s, nf(0).Mul(T[i][k], F[k][j]))
			}
			F[i][j] = s.Quo(s, nf(0).Sub(T[j][j], T[i][i]))
		}
	}
	out := mat.NewDense(n, n, nil)
	for i := range n {
		for j := range n {
			v, _ := F[i][j].Float64()
			out.Set(i, j, v)
		}
	}
	return out
}

// YPXWFD: a spectrally stiff Schur form (poles -1000, -0.011, -12 at
// dt = 100) whose huge couplings stiffModalHold does not split is held by
// one exponential, 3e5 of ‖e^{t·dt}‖ off the exact exponential; the
// verdict refuses it.
func TestStiffTimeVerdictUnsplitSchurRefused(t *testing.T) {
	const dt = 100
	tt := mat.NewDense(3, 3, []float64{
		-0x1.f4p+09, 0x1.a95379f1d43e7p+37, -0x1.1b8eee10c692p+38,
		0, -0x1.6872b020c49bbp-07, -0x1.7bb8204e727dbp+57,
		0, 0, -0x1.8p+03,
	})
	if !spectrallyStiff(tt, dt) {
		t.Fatal("fixture not spectrally stiff")
	}
	if _, split := stiffExp(tt, dt); split {
		t.Fatal("fixture split by stiffModalHold")
	}
	ad, _ := zohHoldOf(tt, newDense(3, 0), dt)
	want := parlettExp(tt, dt)
	var d mat.Dense
	d.Sub(ad, want)
	if rel := mat.Norm(&d, math.Inf(1)) / mat.Norm(want, math.Inf(1)); !(rel > 1) {
		t.Fatalf("unsplit hold %.3g of the exact exponential; fixture no longer wrong", rel)
	}
	z := mat.NewDense(3, 3, []float64{1, 0, 0, 0, 1, 0, 0, 0, 1})
	f := stiffTimeForm{s: []int{0, 0, 0}, at: tt, t: tt, z: z}
	if err := f.verdict(dt, 1000); err == nil || !strings.Contains(err.Error(), "not split") {
		t.Errorf("verdict %v; want the unsplit Schur form refused", err)
	}
}

// YPXWFD: the upper-triangular A of the unsplit fixture is spectrally
// stiff at dt = 100 and not split; Lsim from x0 on that grid was 9e5 of
// its peak off C·e^{A·k·dt}·x0 with nil, and now returns that response
// with ErrAccuracyUnverified.
func TestLsimUnsplitTriangularUnverified(t *testing.T) {
	const dt = 100
	A := mat.NewDense(3, 3, []float64{
		-0x1.f4p+09, 0x1.a95379f1d43e7p+37, -0x1.1b8eee10c692p+38,
		0, -0x1.6872b020c49bbp-07, -0x1.7bb8204e727dbp+57,
		0, 0, -0x1.8p+03,
	})
	sys, err := New(A, mat.NewDense(3, 1, []float64{1, 1, 1}), mat.NewDense(1, 3, []float64{1, 1, 1}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	ts := []float64{0, dt, 2 * dt, 3 * dt}
	x0 := mat.NewVecDense(3, []float64{1, 1, 1})
	resp, err := Lsim(sys, mat.NewDense(len(ts), 1, nil), ts, x0)
	if resp == nil || !errors.Is(err, ErrAccuracyUnverified) || !strings.Contains(err.Error(), "Schur-shaped A not split") {
		t.Fatalf("Lsim: response %t, err %v; want unverified, unsplit Schur-shaped A", resp != nil, err)
	}
	F := parlettExp(A, dt)
	x := mat.VecDenseCopyOf(x0)
	worst, peak := 0.0, 0.0
	for k := 1; k < len(ts); k++ {
		var nx mat.VecDense
		nx.MulVec(F, x)
		x = &nx
		y := mat.Sum(x)
		peak = math.Max(peak, math.Abs(y))
		worst = math.Max(worst, math.Abs(y-resp.Y.At(0, k)))
	}
	if !(worst > 1e-7*peak) {
		t.Errorf("response %.3g of its peak off the exact one; fixture no longer wrong", worst/peak)
	}
}

// rotatedTriangular is (Q·t·Qᵀ, Q·b, c·Qᵀ, 0) for the rotation Q of angle
// atan(4/3): a dense A whose real Schur vectors mix every mode.
func rotatedTriangular(t *testing.T, tt, b, c *mat.Dense) *System {
	t.Helper()
	Q := mat.NewDense(2, 2, []float64{0.6, -0.8, 0.8, 0.6})
	var tmp, A, B, C mat.Dense
	tmp.Mul(Q, tt)
	A.Mul(&tmp, Q.T())
	B.Mul(Q, b)
	C.Mul(c, Q.T())
	_, m := b.Dims()
	p, _ := c.Dims()
	sys, err := New(&A, &B, &C, mat.NewDense(p, m, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// stiffLsimGrid is a grid of step dt with steps+1 points and an input
// that switches every step.
func stiffLsimGrid(dt float64, steps int) ([]float64, *mat.Dense) {
	ts := make([]float64, steps+1)
	u := mat.NewDense(len(ts), 1, nil)
	for k := range ts {
		ts[k] = dt * float64(k)
		u.Set(k, 0, float64(k%5)-2)
	}
	return ts, u
}

// YPXWFD: the mixed Schur form of TestLsimStiffDenseMixedWithinBound moves
// the response by η = 4(n+5)ε·‖A‖₂·κ·tEnd, which grows with the horizon:
// within the quarter line over 10 time units, beyond it over 100, where
// Lsim returns its response with ErrAccuracyUnverified.
func TestLsimStiffDenseMixedHorizonUnverified(t *testing.T) {
	sys := rotatedTriangular(t,
		mat.NewDense(2, 2, []float64{-1, 0.5, 0, -1e5}),
		mat.NewDense(2, 1, []float64{1, 2e5}),
		mat.NewDense(1, 2, []float64{1, 1}))
	for _, k := range []struct {
		steps int
		nil   bool
	}{{100, true}, {1000, false}} {
		ts, u := stiffLsimGrid(0.1, k.steps)
		resp, err := Lsim(sys, u, ts, nil)
		if k.nil {
			if err != nil {
				t.Errorf("Lsim to %g: %v; want nil", ts[k.steps], err)
			}
			continue
		}
		if resp == nil || !errors.Is(err, ErrAccuracyUnverified) || !strings.Contains(err.Error(), "Schur form mixes modes") {
			t.Errorf("Lsim to %g: response %t, err %v; want unverified, mixed Schur form", ts[k.steps], resp != nil, err)
		}
	}
}

// YPXWFD: a non-normal dense A (poles -1 and -1e5, coupling 1e7) has
// eigenvalue condition number κ ≈ 100. Over 0.3 time units its mixed Schur
// form is within the quarter line by 4(n+5)ε·‖A‖₂·tEnd alone, but not with
// κ; Lsim returns its response with ErrAccuracyUnverified.
func TestLsimStiffDenseNonNormalUnverified(t *testing.T) {
	sys := rotatedTriangular(t,
		mat.NewDense(2, 2, []float64{-1, 1e7, 0, -1e5}),
		mat.NewDense(2, 1, []float64{1, 2e5}),
		mat.NewDense(1, 2, []float64{1, 1}))
	ts, u := stiffLsimGrid(0.02, 15)
	dt, tEnd := ts[1], ts[len(ts)-1]
	if !stiffTimeRouted(sys, dt) {
		t.Fatal("model not routed")
	}
	f, ok := newStiffTimeForm(sys.A, dt)
	if !ok || f.z == nil {
		t.Fatal("no Schur form")
	}
	kappa, ok := maxEigenCondition(f.at)
	u0 := 4 * 7 * 0x1p-52 * mat.Norm(f.at, 2) * tEnd
	if !ok || !(u0 <= 0.25e-7) || !(u0*kappa > 0.25e-7) {
		t.Fatalf("η without κ %.3g, κ %.3g; want the line crossed by κ only", u0, kappa)
	}
	resp, err := Lsim(sys, u, ts, nil)
	if resp == nil || !errors.Is(err, ErrAccuracyUnverified) || !strings.Contains(err.Error(), "Schur form mixes modes") {
		t.Errorf("Lsim: response %t, err %v; want unverified, mixed Schur form", resp != nil, err)
	}
}
