package controlsys

import (
	"fmt"
	"math"
	"slices"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/mat"
)

// staircaseResult is the orthogonal staircase form behind CtrbF and ObsvF:
// A = T·A₀·Tᵀ, B = T·B₀, C = C₀·Tᵀ with the NCont controllable states first,
// in blocks of sizes BlockSizes.
type staircaseResult struct {
	A *mat.Dense
	B *mat.Dense
	C *mat.Dense
	// T is the orthogonal similarity transformation.
	T          *mat.Dense
	NCont      int
	BlockSizes []int
	// MinCoupling is the least singular value counted as rank in the
	// steps after the first (A's subdiagonal blocks); +Inf when none.
	MinCoupling float64
	// Amplification bounds, to first order, the growth of rounding on its
	// way to the uncontrollable rows: a step's rotation errs by its block's
	// error over σ_rank, and the next block inherits that times ‖A‖. It is
	// σ₁(B)/σ_rank(B) times ‖A‖_F/σ_rank over the later steps.
	Amplification float64
}

// controllabilityStaircase reduces (A, B, C) to controllability staircase
// form by orthogonal transformations. C may be nil when the transformed C is
// not needed. A singular value of a step counts as rank above
// max(tol·σ₁(step), tol·‖A‖_F), as SLICOT MB03OY with SVLMAX = ‖A‖: the
// absolute term keeps rounding noise in a block small against ‖A‖ from
// counting as rank. tol = 0 selects n²·eps. wantT accumulates the
// transformation into the result's T.
func controllabilityStaircase(A, B, C *mat.Dense, tol float64, wantT bool) (*staircaseResult, error) {
	return controllabilityStaircaseFloor(A, B, C, tol, -1, wantT)
}

// staircaseFloor is the absolute rank floor tol·‖A‖_F, tol = 0 selecting
// n²·eps.
func staircaseFloor(A *mat.Dense, tol float64) float64 {
	n, _ := A.Dims()
	if tol == 0 {
		tol = float64(n*n) * eps()
	}
	return tol * frobNorm(A)
}

// frobNorm is the Frobenius norm, finite when the plain sum of squares
// overflows (‖A‖ ≈ 1e155).
func frobNorm(m *mat.Dense) float64 {
	f := denseNorm(m)
	if !math.IsInf(f, 1) {
		return f
	}
	raw := m.RawMatrix()
	mx := 0.0
	for i := range raw.Rows {
		for _, v := range raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols] {
			mx = math.Max(mx, math.Abs(v))
		}
	}
	if math.IsInf(mx, 0) || math.IsNaN(mx) {
		return f
	}
	sum := 0.0
	for i := range raw.Rows {
		for _, v := range raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols] {
			sum += (v / mx) * (v / mx)
		}
	}
	return mx * math.Sqrt(sum)
}

// ctrbfFloor is staircaseFloor raised to at least MATLAB ctrbf/obsvf's
// default absolute tolerance 10·n·‖A‖₁·eps when tol = 0.
func ctrbfFloor(A *mat.Dense, tol float64) float64 {
	f := staircaseFloor(A, tol)
	if tol != 0 {
		return f
	}
	raw := A.RawMatrix()
	norm1 := 0.0
	for j := range raw.Cols {
		s := 0.0
		for i := range raw.Rows {
			s += math.Abs(raw.Data[i*raw.Stride+j])
		}
		norm1 = math.Max(norm1, s)
	}
	return math.Max(f, 10*float64(raw.Rows)*eps()*norm1)
}

// controllabilityStaircaseFloor is controllabilityStaircase with the
// absolute floor given; floor < 0 selects staircaseFloor(A, tol). A reduced
// subsystem passes the floor of the model it came from, whose rotations
// left the rounding noise.
func controllabilityStaircaseFloor(A, B, C *mat.Dense, tol, floor float64, wantT bool) (*staircaseResult, error) {
	if A == nil || B == nil {
		return nil, fmt.Errorf("A or B is nil: %w", ErrInvalidArgument)
	}
	n, nc := A.Dims()
	br, m := B.Dims()
	if n != nc {
		return nil, fmt.Errorf("A is %d×%d, want square: %w", n, nc, ErrDimensionMismatch)
	}
	if !B.IsEmpty() && br != n {
		return nil, fmt.Errorf("B has %d rows, want %d: %w", br, n, ErrDimensionMismatch)
	}
	if C != nil && !C.IsEmpty() {
		if _, cc := C.Dims(); cc != n {
			return nil, fmt.Errorf("C has %d columns, want %d: %w", cc, n, ErrDimensionMismatch)
		}
	}
	if tol < 0 || math.IsNaN(tol) || math.IsInf(tol, 0) {
		return nil, fmt.Errorf("tol is %g: %w", tol, ErrInvalidArgument)
	}

	var tWork *mat.Dense
	if wantT && n > 0 {
		tWork = eyeDense(n)
	}

	if n == 0 || m == 0 {
		return &staircaseResult{
			A:             denseCopy(A),
			B:             denseCopy(B),
			C:             denseCopy(C),
			T:             tWork,
			NCont:         0,
			BlockSizes:    nil,
			MinCoupling:   math.Inf(1),
			Amplification: 1,
		}, nil
	}

	absFloor := floor
	if absFloor < 0 {
		absFloor = staircaseFloor(A, tol)
	}
	if tol == 0 {
		tol = float64(n*n) * eps()
	}

	aWork := mat.DenseCopyOf(A)
	bWork := mat.DenseCopyOf(B)
	var cWork *mat.Dense
	if C != nil {
		cWork = mat.DenseCopyOf(C)
	}

	var p int
	if cWork != nil {
		p, _ = cWork.Dims()
	}

	ncont := 0
	var blockSizes []int
	minCoupling := math.Inf(1)
	amp := 1.0
	an := frobNorm(A)

	bufSize := n * n
	if nm := n * m; nm > bufSize {
		bufSize = nm
	}
	if pn := p * n; pn > bufSize {
		bufSize = pn
	}
	blockBuf := make([]float64, bufSize)

	bRawInit := bWork.RawMatrix()
	copyBlock(blockBuf, m, 0, 0, bRawInit.Data, bRawInit.Stride, 0, 0, n, m)
	block := mat.NewDense(n, m, blockBuf[:n*m])

	var rot blockRotation

	for {
		bRows, bCols := block.Dims()
		if bRows == 0 || bCols == 0 {
			break
		}

		if frobNorm(block) <= absFloor {
			break
		}
		if !rot.factorize(block) {
			return nil, fmt.Errorf("SVD of staircase block %d did not converge: %w", len(blockSizes)+1, ErrSchurFailed)
		}
		vals := rot.svd.Values(nil)
		threshold := math.Max(tol*vals[0], absFloor)

		rank := 0
		for _, v := range vals {
			if v > threshold {
				rank++
			}
		}
		if rank == 0 {
			break
		}

		if len(blockSizes) > 0 {
			minCoupling = math.Min(minCoupling, vals[rank-1])
			amp *= an / vals[rank-1]
		} else {
			amp *= vals[0] / vals[rank-1]
		}
		blockSizes = append(blockSizes, rank)

		// Q is the identity with the block's rotation U at ncont. A becomes
		// QᵀAQ, B becomes QᵀB, C becomes CQ and T becomes QᵀT.
		aRaw, bRaw := aWork.RawMatrix(), bWork.RawMatrix()
		rot.right(n, aRaw.Data[ncont:], aRaw.Stride)
		rot.leftTrans(n, aRaw.Data[ncont*aRaw.Stride:], aRaw.Stride)
		rot.leftTrans(m, bRaw.Data[ncont*bRaw.Stride:], bRaw.Stride)
		if cWork != nil {
			cRaw := cWork.RawMatrix()
			rot.right(p, cRaw.Data[ncont:], cRaw.Stride)
		}
		if tWork != nil {
			tRaw := tWork.RawMatrix()
			rot.leftTrans(n, tRaw.Data[ncont*tRaw.Stride:], tRaw.Stride)
		}

		ncont += rank

		remaining := n - ncont
		if remaining <= 0 {
			break
		}

		block = mat.NewDense(remaining, rank, blockBuf[:remaining*rank])
		blkRaw := block.RawMatrix()
		copyBlock(blkRaw.Data, blkRaw.Stride, 0, 0, aRaw.Data, aRaw.Stride, ncont, ncont-rank, remaining, rank)
	}

	return &staircaseResult{
		A:             aWork,
		B:             bWork,
		C:             cWork,
		T:             tWork,
		NCont:         ncont,
		BlockSizes:    blockSizes,
		MinCoupling:   minCoupling,
		Amplification: amp,
	}, nil
}

// blockRotation is the full left singular basis U of a staircase block. A
// block with more rows than columns is first reduced by QR, U = H·diag(W, I)
// with H its reflectors and W the left singular vectors of R, so that applying
// U costs O(rows·cols) per vector instead of O(rows²).
type blockRotation struct {
	svd        mat.SVD
	w          mat.Dense
	rows, cols int       // cols reflectors of length rows; 0 when U = W
	h          []float64 // rows×cols reflectors
	tau        []float64
	work, tmp  []float64
}

// factorize destroys block, whose stride must be its column count.
func (q *blockRotation) factorize(block *mat.Dense) bool {
	raw := block.RawMatrix()
	q.rows, q.cols = raw.Rows, 0
	small := block
	if raw.Rows > raw.Cols {
		q.cols, q.h = raw.Cols, raw.Data
		q.tau = slices.Grow(q.tau[:0], q.cols)[:q.cols]
		q.reserve(q.cols)
		impl.Dgeqrf(q.rows, q.cols, q.h, q.cols, q.tau, q.work, len(q.work))
		small = mat.NewDense(q.cols, q.cols, nil)
		for i := range q.cols {
			copy(small.RawRowView(i)[i:], q.h[i*q.cols+i:(i+1)*q.cols])
		}
	}
	if !q.svd.Factorize(small, mat.SVDFull) {
		return false
	}
	q.w.Reset()
	q.svd.UTo(&q.w)
	return true
}

func (q *blockRotation) reserve(k int) {
	if len(q.work) < k {
		q.work = make([]float64, k)
	}
}

// right overwrites the k×rows matrix a with a·U.
func (q *blockRotation) right(k int, a []float64, lda int) {
	if k == 0 {
		return
	}
	if q.cols > 0 {
		q.reserve(k)
		impl.Dormqr(blas.Right, blas.NoTrans, k, q.rows, q.cols, q.h, q.cols, q.tau, a, lda, q.work, len(q.work))
	}
	w := q.w.RawMatrix()
	q.multiply(blas.NoTrans, blas.NoTrans, blas64.General{Rows: k, Cols: w.Rows, Stride: lda, Data: a}, w, k, w.Cols, a, lda)
}

// leftTrans overwrites the rows×k matrix a with Uᵀ·a.
func (q *blockRotation) leftTrans(k int, a []float64, lda int) {
	if k == 0 {
		return
	}
	if q.cols > 0 {
		q.reserve(k)
		impl.Dormqr(blas.Left, blas.Trans, q.rows, k, q.cols, q.h, q.cols, q.tau, a, lda, q.work, len(q.work))
	}
	w := q.w.RawMatrix()
	q.multiply(blas.Trans, blas.NoTrans, w, blas64.General{Rows: w.Rows, Cols: k, Stride: lda, Data: a}, w.Cols, k, a, lda)
}

// multiply sets the r×c matrix dst to op(x)·op(y), which may overlap it.
func (q *blockRotation) multiply(tx, ty blas.Transpose, x, y blas64.General, r, c int, dst []float64, ld int) {
	q.tmp = slices.Grow(q.tmp[:0], r*c)[:r*c]
	blas64.Gemm(tx, ty, 1, x, y, 0, blas64.General{Rows: r, Cols: c, Stride: c, Data: q.tmp})
	copyStrided(dst, ld, q.tmp, c, r, c)
}
