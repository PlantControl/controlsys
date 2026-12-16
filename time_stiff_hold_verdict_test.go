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
