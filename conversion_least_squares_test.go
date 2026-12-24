package controlsys

import (
	"math"
	"math/big"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// lsqModalSource is a dense realization T·blkdiag(J, complex pairs, real
// poles)·T⁻¹ of a model whose response has the closed form
// D + Σ C_b (sI - A_b)⁻¹ B_b, with J an integrator Jordan chain.
type lsqModalSource struct {
	sys      *System
	blocks   [][2]float64
	sizes    []int
	b0, c0   *mat.Dense
	d        *mat.Dense
	chain    int
	residues *mat.Dense
}

func newLSQModalSource(t *testing.T, rng *rand.Rand, chain, pairs, reals, m, p int, spread float64, uncontrollable bool) *lsqModalSource {
	t.Helper()
	n := chain + 2*pairs + reals
	if uncontrollable {
		n++
	}
	a0 := mat.NewDense(n, n, nil)
	src := &lsqModalSource{chain: chain, b0: mat.NewDense(n, m, nil), c0: mat.NewDense(p, n, nil), d: mat.NewDense(p, m, nil)}
	for i := range chain - 1 {
		a0.Set(i, i+1, 1)
	}
	at := chain
	for range pairs {
		sigma, omega := -.5-4.5*rng.Float64(), 10*rng.Float64()
		a0.Set(at, at, sigma)
		a0.Set(at+1, at+1, sigma)
		a0.Set(at, at+1, omega)
		a0.Set(at+1, at, -omega)
		src.blocks = append(src.blocks, [2]float64{sigma, omega})
		src.sizes = append(src.sizes, 2)
		at += 2
	}
	for range reals {
		pole := -.5 - 4.5*rng.Float64()
		a0.Set(at, at, pole)
		src.blocks = append(src.blocks, [2]float64{pole, 0})
		src.sizes = append(src.sizes, 1)
		at++
	}
	for i := range n {
		for j := range m {
			src.b0.Set(i, j, rng.NormFloat64())
		}
		for j := range p {
			src.c0.Set(j, i, rng.NormFloat64())
		}
	}
	if uncontrollable {
		for j := range m {
			src.b0.Set(n-1, j, 0)
		}
	}
	for i := range p {
		for j := range m {
			src.d.Set(i, j, rng.NormFloat64())
		}
	}
	src.residues = mat.NewDense(p, m, nil)
	if chain > 0 {
		for i := range p {
			for j := range m {
				src.residues.Set(i, j, src.c0.At(i, 0)*src.b0.At(chain-1, j))
			}
		}
	}
	g := mat.NewDense(n, n, nil)
	for i := range n {
		for j := range n {
			g.Set(i, j, rng.NormFloat64())
		}
	}
	var qr mat.QR
	qr.Factorize(g)
	var q mat.Dense
	qr.QTo(&q)
	tm, tinv := mat.NewDense(n, n, nil), mat.NewDense(n, n, nil)
	for j := range n {
		s := math.Pow(10, spread*(2*rng.Float64()-1))
		for i := range n {
			tm.Set(i, j, q.At(i, j)*s)
			tinv.Set(j, i, q.At(i, j)/s)
		}
	}
	var a, tmp, b, c mat.Dense
	tmp.Mul(tm, a0)
	a.Mul(&tmp, tinv)
	b.Mul(tm, src.b0)
	c.Mul(src.c0, tinv)
	sys, err := New(&a, &b, &c, mat.DenseCopyOf(src.d), 0)
	if err != nil {
		t.Fatal(err)
	}
	src.sys = sys
	return src
}

type lsqBigComplex struct{ re, im *big.Float }

func bigReal(x float64) *big.Float { return new(big.Float).SetPrec(400).SetFloat64(x) }
func bigMul(a, b lsqBigComplex) lsqBigComplex {
	r1 := new(big.Float).SetPrec(400).Mul(a.re, b.re)
	r2 := new(big.Float).SetPrec(400).Mul(a.im, b.im)
	i1 := new(big.Float).SetPrec(400).Mul(a.re, b.im)
	i2 := new(big.Float).SetPrec(400).Mul(a.im, b.re)
	return lsqBigComplex{r1.Sub(r1, r2), i1.Add(i1, i2)}
}
func bigSub(a, b lsqBigComplex) lsqBigComplex {
	return lsqBigComplex{new(big.Float).SetPrec(400).Sub(a.re, b.re), new(big.Float).SetPrec(400).Sub(a.im, b.im)}
}
func bigDiv(a, b lsqBigComplex) lsqBigComplex {
	d := new(big.Float).SetPrec(400).Mul(b.re, b.re)
	d.Add(d, new(big.Float).SetPrec(400).Mul(b.im, b.im))
	conj := lsqBigComplex{b.re, new(big.Float).SetPrec(400).Neg(b.im)}
	n := bigMul(a, conj)
	return lsqBigComplex{n.re.Quo(n.re, d), n.im.Quo(n.im, d)}
}

// bigSISOResponse evaluates C(zI-A)⁻¹B+D exactly enough by 400-bit Gaussian
// elimination, for frequencies where float64 solves of the fitted
// realization lose accuracy next to its poles at z = 1.
func bigSISOResponse(sys *System, z complex128) complex128 {
	n, _, _ := sys.Dims()
	M := make([][]lsqBigComplex, n)
	x := make([]lsqBigComplex, n)
	for i := range n {
		M[i] = make([]lsqBigComplex, n)
		for j := range n {
			M[i][j] = lsqBigComplex{bigReal(-sys.A.At(i, j)), bigReal(0)}
		}
		M[i][i] = lsqBigComplex{new(big.Float).SetPrec(400).Add(M[i][i].re, bigReal(real(z))), bigReal(imag(z))}
		x[i] = lsqBigComplex{bigReal(sys.B.At(i, 0)), bigReal(0)}
	}
	for k := range n {
		p := k
		for i := k; i < n; i++ {
			if M[i][k].re.Sign() != 0 || M[i][k].im.Sign() != 0 {
				p = i
				break
			}
		}
		M[k], M[p] = M[p], M[k]
		x[k], x[p] = x[p], x[k]
		for i := k + 1; i < n; i++ {
			f := bigDiv(M[i][k], M[k][k])
			for j := k; j < n; j++ {
				M[i][j] = bigSub(M[i][j], bigMul(f, M[k][j]))
			}
			x[i] = bigSub(x[i], bigMul(f, x[k]))
		}
	}
	for k := n - 1; k >= 0; k-- {
		for j := k + 1; j < n; j++ {
			x[k] = bigSub(x[k], bigMul(M[k][j], x[j]))
		}
		x[k] = bigDiv(x[k], M[k][k])
	}
	re, im := bigReal(sys.D.At(0, 0)), bigReal(0)
	for k := range n {
		t := bigMul(lsqBigComplex{bigReal(sys.C.At(0, k)), bigReal(0)}, x[k])
		re.Add(re, t.re)
		im.Add(im, t.im)
	}
	r, _ := re.Float64()
	i, _ := im.Float64()
	return complex(r, i)
}

func TestLeastSquaresDenseSweepSourceN100(t *testing.T) {
	skipSlowUnderRace(t)
	rng := rand.New(rand.NewPCG(100, uint64(sweepDense)))
	source, _ := randomSweepRealization(rng, sweepDense, 0, false, 100, 1, 1)
	_, result, err := source.C2DFit(.05, C2DOptions{Method: C2DMethodLeastSquares, FitOrder: 8})
	if err != nil {
		t.Fatal(err)
	}
	if math.IsNaN(result.RMSRelativeError) || math.IsInf(result.RMSRelativeError, 0) || result.RMSRelativeError > .05 {
		t.Fatalf("rms=%g", result.RMSRelativeError)
	}
}
