package controlsys

import (
	"fmt"
	"math"
)

// cLUFactor overwrites the row-major n×n x with its GEPP factors, unit L
// below the diagonal, and records the row interchanges in piv. It reports
// false at a zero or non-finite pivot.
func cLUFactor(x []complex128, piv []int, n int) bool {
	for k := range n {
		p, best := k, cabs1(x[k*n+k])
		for i := k + 1; i < n; i++ {
			if v := cabs1(x[i*n+k]); v > best {
				p, best = i, v
			}
		}
		if !(best > 0) || math.IsInf(best, 0) {
			return false
		}
		piv[k] = p
		if p != k {
			rk, rp := x[k*n:(k+1)*n], x[p*n:(p+1)*n]
			for j := range rk {
				rk[j], rp[j] = rp[j], rk[j]
			}
		}
		ik := crecip(x[k*n+k])
		rk := x[k*n+k+1 : (k+1)*n]
		for i := k + 1; i < n; i++ {
			f := x[i*n+k] * ik
			if f == 0 {
				continue
			}
			x[i*n+k] = f
			ri := x[i*n+k+1 : (i+1)*n]
			for j, v := range rk {
				ri[j] -= f * v
			}
		}
	}
	return true
}

// cLUSolve overwrites the row-major n×r y with the solution of x·X = y for
// cLUFactor's factors.
func cLUSolve(x []complex128, piv []int, y []complex128, n, r int) {
	for k := range n {
		if p := piv[k]; p != k {
			yk, yp := y[k*r:(k+1)*r], y[p*r:(p+1)*r]
			for j := range yk {
				yk[j], yp[j] = yp[j], yk[j]
			}
		}
	}
	for k := range n {
		yk := y[k*r : (k+1)*r]
		for i := k + 1; i < n; i++ {
			if f := x[i*n+k]; f != 0 {
				yi := y[i*r : (i+1)*r]
				for j, v := range yk {
					yi[j] -= f * v
				}
			}
		}
	}
	for i := n - 1; i >= 0; i-- {
		yi := y[i*r : (i+1)*r]
		for l := i + 1; l < n; l++ {
			if f := x[i*n+l]; f != 0 {
				yl := y[l*r : (l+1)*r]
				for j, v := range yl {
					yi[j] -= f * v
				}
			}
		}
		ii := crecip(x[i*n+i])
		for j := range yi {
			yi[j] *= ii
		}
	}
}

// cLUSolveT is cLUSolve of the transposed system.
func cLUSolveT(x []complex128, piv []int, y []complex128, n, r int) {
	for i := range n {
		yi := y[i*r : (i+1)*r]
		for l := range i {
			if f := x[l*n+i]; f != 0 {
				yl := y[l*r : (l+1)*r]
				for j, v := range yl {
					yi[j] -= f * v
				}
			}
		}
		ii := crecip(x[i*n+i])
		for j := range yi {
			yi[j] *= ii
		}
	}
	for i := n - 1; i >= 0; i-- {
		yi := y[i*r : (i+1)*r]
		for l := i + 1; l < n; l++ {
			if f := x[l*n+i]; f != 0 {
				yl := y[l*r : (l+1)*r]
				for j, v := range yl {
					yi[j] -= f * v
				}
			}
		}
	}
	for k := n - 1; k >= 0; k-- {
		if p := piv[k]; p != k {
			yk, yp := y[k*r:(k+1)*r], y[p*r:(p+1)*r]
			for j := range yk {
				yk[j], yp[j] = yp[j], yk[j]
			}
		}
	}
}

// cSolveInPlace overwrites the n×nrhs b with a⁻¹b, destroying a. A pivot
// below nε of the largest entry of a counts as singular.
func cSolveInPlace(a, b []complex128, n, nrhs int) error {
	maxAbs := 0.0
	for _, v := range a[:n*n] {
		maxAbs = max(maxAbs, cabs1(v))
	}
	piv := make([]int, n)
	ok := cLUFactor(a, piv, n)
	for k := 0; ok && k < n; k++ {
		ok = cabs1(a[k*n+k]) >= float64(n)*eps()*maxAbs
	}
	if !ok {
		return fmt.Errorf("singular complex matrix: %w", ErrSingularTransform)
	}
	cLUSolve(a, piv, b, n, nrhs)
	return nil
}

// cInvertInto sets dst to src⁻¹ using the n×n work.
func cInvertInto(dst, work, src []complex128, n int) error {
	copy(work, src[:n*n])
	clear(dst[:n*n])
	for i := range n {
		dst[i*n+i] = 1
	}
	return cSolveInPlace(work, dst, n, n)
}
