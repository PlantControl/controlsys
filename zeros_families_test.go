package controlsys

import (
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func worstZeroError(got, want []complex128) float64 {
	if len(got) != len(want) {
		return math.Inf(1)
	}
	used := make([]bool, len(got))
	worst := 0.0
	for _, w := range want {
		b, bi := math.Inf(1), -1
		for i, g := range got {
			if !used[i] {
				if d := cmplx.Abs(g-w) / math.Max(1e-300, cmplx.Abs(w)); d < b {
					b, bi = d, i
				}
			}
		}
		if bi < 0 {
			return math.Inf(1)
		}
		used[bi] = true
		worst = math.Max(worst, b)
	}
	return worst
}

// Random models built around known invariant zeros: an invertible D (also a
// small one), relative degree 1, badly scaled states, zeros over six decades,
// a linearly dependent output, companion-free SISO and a tall system, which
// has no zeros. Every zero must be found and none added.
func TestZerosRecoverKnownZeros(t *testing.T) {
	for _, kind := range []string{"D", "smallD", "reldeg1", "scaled", "wide", "dependent", "siso", "sisoTF", "generic-tall"} {
		for _, n := range []int{3, 6, 10} {
			rng := rand.New(rand.NewPCG(uint64(n), 11))
			rd := func(r, c int) *mat.Dense {
				d := make([]float64, r*c)
				for i := range d {
					d[i] = rng.NormFloat64()
				}
				return mat.NewDense(r, c, d)
			}
			for k := range 60 {
				m := 1 + rng.IntN(2)
				if kind == "siso" || kind == "sisoTF" {
					m = 1
				}
				nz := n
				if kind != "D" && kind != "smallD" {
					nz = n - m
				}
				z := make([]complex128, 0, nz)
				Z := mat.NewDense(nz, nz, nil)
				for i := 0; i < nz; {
					mag := math.Pow(10, 2*rng.Float64()-1)
					if kind == "wide" {
						mag = math.Pow(10, 6*rng.Float64()-3)
					}
					if i+1 < nz && rng.IntN(2) == 0 {
						th := math.Pi * rng.Float64()
						a, b := mag*math.Cos(th), mag*math.Sin(th)
						Z.Set(i, i, a)
						Z.Set(i+1, i+1, a)
						Z.Set(i, i+1, b)
						Z.Set(i+1, i, -b)
						z = append(z, complex(a, b), complex(a, -b))
						i += 2
						continue
					}
					if rng.IntN(2) == 0 {
						mag = -mag
					}
					Z.Set(i, i, mag)
					z = append(z, complex(mag, 0))
					i++
				}
				var A, B, C, D *mat.Dense
				if nz == n {
					B, C, D = rd(n, m), rd(m, n), rd(m, m)
					if kind == "smallD" {
						D.Scale(1e-3, D)
					}
					var x mat.Dense
					if x.Solve(D, C) != nil {
						continue
					}
					A = new(mat.Dense)
					A.Mul(B, &x)
					A.Add(A, Z)
				} else {
					A, B, C, D = mat.NewDense(n, n, nil), mat.NewDense(n, m, nil), mat.NewDense(m, n, nil), mat.NewDense(m, m, nil)
					for i := range n {
						for j := range n {
							if i < nz && j < nz {
								A.Set(i, j, Z.At(i, j))
							} else {
								A.Set(i, j, rng.NormFloat64())
							}
						}
					}
					gain := rd(m, m)
					for i := range m {
						for j := range m {
							B.Set(nz+i, j, gain.At(i, j))
						}
						C.Set(i, nz+i, 1)
					}
				}
				if kind != "sisoTF" {
					T := rd(n, n)
					if kind == "scaled" {
						for i := range n {
							f := math.Pow(10, 8*rng.Float64()-4)
							for j := range n {
								T.Set(i, j, 0)
							}
							T.Set(i, i, f)
						}
					}
					var ti, a, b, c mat.Dense
					if ti.Inverse(T) != nil {
						continue
					}
					a.Mul(T, A)
					a.Mul(&a, &ti)
					b.Mul(T, B)
					c.Mul(C, &ti)
					A, B, C = &a, &b, &c
				}
				if kind == "dependent" || kind == "generic-tall" {
					mix := rd(m+1, m)
					var c, d mat.Dense
					c.Mul(mix, C)
					d.Mul(mix, D)
					if kind == "generic-tall" {
						for j := range n {
							c.Set(m, j, rng.NormFloat64())
						}
						z = nil
					}
					C, D = &c, &d
				}
				sys, err := New(A, B, C, D, 0)
				if err != nil {
					t.Fatal(err)
				}
				got, err := sys.Zeros()
				if err != nil {
					t.Fatalf("%s n=%d: %v", kind, n, err)
				}
				if e := worstZeroError(got, z); !(e <= 1e-3) {
					t.Errorf("%s n=%d model %d: zeros %v, want %v", kind, n, k, got, z)
				}
			}
		}
	}
}
