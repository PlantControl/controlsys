package controlsys

import (
	"fmt"
	"math"

	"plantcontrol.org/v1/gonum/blas"
)

// luKernelMin is the order from which gonum's packed kernels factor and solve
// dense complex systems faster than the plain loops.
const luKernelMin = 32

// cLUFactor overwrites the row-major n×n x with its GEPP factors, unit L
// below the diagonal, and records the row interchanges in piv. It reports
// false at a zero or non-finite pivot. The loops skip zeros, so a sparse or
// Hessenberg x stays with them until fill-in makes the rest dense, and gonum
// factors that.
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
		updated := 0
		for i := k + 1; i < n; i++ {
			f := x[i*n+k] * ik
			if f == 0 {
				continue
			}
			updated++
			x[i*n+k] = f
			ri := x[i*n+k+1 : (i+1)*n]
			for j, v := range rk {
				ri[j] -= f * v
			}
		}
		if rest := n - k - 1; rest >= luKernelMin && 4*updated > rest {
			return cLUFactorDense(x, piv, n, k+1)
		}
	}
	return true
}

// cLUFactorDense completes cLUFactor from column k on.
func cLUFactorDense(x []complex128, piv []int, n, k int) bool {
	impl.Zgetrf(n-k, n-k, x[k*n+k:], n, piv[k:n])
	for i := k; i < n; i++ {
		if v := cabs1(x[i*n+i]); !(v > 0) || math.IsInf(v, 0) {
			return false
		}
		piv[i] += k
		if p := piv[i]; p != i {
			ri, rp := x[i*n:i*n+k], x[p*n:p*n+k]
			for j := range ri {
				ri[j], rp[j] = rp[j], ri[j]
			}
		}
	}
	return true
}

// luKernelsPay reports whether gonum solves for r right-hand sides with the
// n×n factors x faster than loops that skip their zeros, judging the zeros by
// every fourth row.
func luKernelsPay(x []complex128, n, r int) bool {
	if n < luKernelMin || n*r < 4*luKernelMin {
		return false
	}
	nonzero, seen := 0, 0
	for i := 0; i < n; i += 4 {
		for _, v := range x[i*n : (i+1)*n] {
			if v != 0 {
				nonzero++
			}
		}
		seen += n
	}
	return 4*nonzero > seen
}

// cLUSolve overwrites the row-major n×r y with the solution of x·X = y for
// cLUFactor's factors.
func cLUSolve(x []complex128, piv []int, y []complex128, n, r int) {
	if luKernelsPay(x, n, r) {
		impl.Zgetrs(blas.NoTrans, n, r, x, n, piv[:n], y, r)
		return
	}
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
	if luKernelsPay(x, n, r) {
		impl.Zgetrs(blas.Trans, n, r, x, n, piv[:n], y, r)
		return
	}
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
