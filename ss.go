package controlsys

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"plantcontrol.org/v1/gonum/mat"
)

// LFTDelay holds the internal delay representation using a linear
// fractional transformation (LFT) structure.
//
// With N internal delays, w(t) = z(t-Tau) closes the loop
//
//	dx/dt = A x + B u + B2 w
//	y     = C x + D u + D12 w
//	z     = C2 x + D21 u + D22 w
type LFTDelay struct {
	// Tau holds the N positive internal delays (whole samples when discrete).
	Tau []float64
	// B2 is n×N, C2 is N×n, D12 is p×N, D21 is N×m and D22 is N×N.
	B2, C2, D12, D21, D22 *mat.Dense
}

// System represents a linear time-invariant (LTI) state-space model:
//
//	Continuous: dx/dt = Ax + Bu,  y = Cx + Du
//	Discrete:   x[k+1] = Ax[k] + Bu[k],  y[k] = Cx[k] + Du[k]
//
// As in MATLAB, a model may have no inputs (an autonomous model for Initial)
// or no outputs. gonum cannot hold n×0 matrices, so empty B, C and D blocks
// are stored as empty matrices and Dims derives m and p from the non-empty
// ones. Dt is 0 for continuous models or a finite positive sample time.
type System struct {
	A           *mat.Dense
	B           *mat.Dense
	C           *mat.Dense
	D           *mat.Dense
	E           *mat.Dense // descriptor matrix; nil = identity (standard state-space)
	Delay       *mat.Dense // p×m IODelay; nil = no delay
	InputDelay  []float64  // length m; nil = zeros
	OutputDelay []float64  // length p; nil = zeros
	LFT         *LFTDelay  // internal delays; nil = none

	Dt float64

	InputName  []string
	OutputName []string
	StateName  []string
	Notes      string
}

// IsDescriptor reports whether sys has a descriptor matrix E other than the
// identity.
func (sys *System) IsDescriptor() bool { return newDescriptorPolicy(sys).isDescriptor() }

func (sys *System) internalDelayCount() int {
	if sys.LFT == nil {
		return 0
	}
	return len(sys.LFT.Tau)
}

// Dims returns the number of states n, inputs m and outputs p.
func (sys *System) Dims() (n, m, p int) {
	if sys.A != nil {
		n, _ = sys.A.Dims()
	}
	if n > 0 {
		if sys.B != nil {
			_, m = sys.B.Dims()
		}
		if sys.C != nil {
			p, _ = sys.C.Dims()
		}
	} else if sys.D != nil {
		p, m = sys.D.Dims()
	}
	return
}

// IsContinuous reports whether sys is a continuous-time model (Dt = 0).
func (sys *System) IsContinuous() bool { return newTimeDomain(sys.Dt).isContinuous() }

// IsDiscrete reports whether sys is a discrete-time model (Dt > 0).
func (sys *System) IsDiscrete() bool { return newTimeDomain(sys.Dt).isDiscrete() }

// Validate checks that the matrices, sample time, descriptor E, delays,
// internal-delay blocks and signal names of sys are mutually consistent. A
// nil sys returns ErrInvalidArgument; a non-nil InputName, OutputName or
// StateName must have length m, p or n (ErrDimensionMismatch). A nil or empty
// A, B, C or D whose block is not empty returns ErrDimensionMismatch: unlike
// New, which fills a missing matrix with zeros, a struct literal must set it.
// A NaN or ±Inf entry in A, B, C, D, E or the internal-delay blocks B2, C2,
// D12, D21, D22 returns ErrInvalidArgument naming the matrix and entry.
// MATLAB ss accepts non-finite data; rejecting it is a deliberate departure,
// so that a model carrying invalid data is not reported valid. The
// constructors, analysis entry points and model-building operations apply
// the same check to the models they are given; a model-building operation
// whose finite inputs give a NaN/Inf entry returns ErrOverflow.
func (sys *System) Validate() error {
	err := sys.validate()
	if err == nil {
		err = systemMatricesFinite(sys, ErrInvalidArgument)
	}
	if err != nil {
		return fmt.Errorf("Validate: %w", err)
	}
	return nil
}

func (sys *System) validate() error {
	if sys == nil {
		return fmt.Errorf("system is nil: %w", ErrInvalidArgument)
	}
	n, m, p, err := validateDims(sys.A, sys.B, sys.C, sys.D, sys.Dt)
	if err != nil {
		return err
	}
	if err := requirePresentMatrices(sys, n, m, p); err != nil {
		return err
	}
	for _, nm := range []struct {
		field string
		names []string
		want  int
	}{{"InputName", sys.InputName, m}, {"OutputName", sys.OutputName, p}, {"StateName", sys.StateName, n}} {
		if nm.names != nil && len(nm.names) != nm.want {
			return fmt.Errorf("%s has %d names, want %d: %w", nm.field, len(nm.names), nm.want, ErrDimensionMismatch)
		}
	}
	if err := newDescriptorPolicy(sys).validate(n); err != nil {
		return err
	}
	if err := validateDelay(sys.Delay, p, m, sys.Dt); err != nil {
		return err
	}
	if err := validateSliceDelay(sys.InputDelay, m, sys.Dt); err != nil {
		return err
	}
	if err := validateSliceDelay(sys.OutputDelay, p, sys.Dt); err != nil {
		return err
	}
	if sys.LFT != nil {
		N := len(sys.LFT.Tau)
		if err := validateSliceDelay(sys.LFT.Tau, N, sys.Dt); err != nil {
			return err
		}
		if slices.Contains(sys.LFT.Tau, 0) {
			return fmt.Errorf("internal delay Tau contains 0: %w", ErrZeroInternalDelay)
		}
		if err := validateLFTDims(n, m, p, N, sys.LFT.B2, sys.LFT.C2, sys.LFT.D12, sys.LFT.D21, sys.LFT.D22); err != nil {
			return err
		}
	}
	return nil
}

// withZeroIOPadding runs op on a delay-free sys whose missing inputs or
// outputs are replaced by one zero channel, then drops that channel from the
// result. gonum cannot store n×0 blocks, and zero channels leave the state
// dynamics unchanged.
func withZeroIOPadding(context string, sys *System, op func(*System) (*System, error)) (*System, error) {
	n, m, p := sys.Dims()
	pad := sys.Copy()
	pad.B = denseCopySafe(sys.B, n, max(m, 1))
	pad.C = denseCopySafe(sys.C, max(p, 1), n)
	pad.D = denseCopySafe(sys.D, max(p, 1), max(m, 1))
	res, err := op(pad)
	if err != nil {
		return nil, err
	}
	if rn, _, _ := res.Dims(); rn == 0 {
		if err := storableStaticGain(context, p, m); err != nil {
			return nil, err
		}
	}
	if m == 0 {
		res.B = &mat.Dense{}
		res.InputName = nil
	}
	if p == 0 {
		res.C = &mat.Dense{}
		res.OutputName = nil
	}
	res.D = &mat.Dense{}
	return res, nil
}

// storableStaticGain rejects a p×m static gain with no inputs or no outputs
// but not both: a model without states takes its dimensions from D, and an
// empty D carries none.
func storableStaticGain(context string, p, m int) error {
	if (p == 0) != (m == 0) {
		return fmt.Errorf("%s: %dx%d static gain cannot be stored: %w", context, p, m, ErrDimensionMismatch)
	}
	return nil
}

// requirePresentMatrices rejects a nil or empty A, B, C or D whose block is
// not empty in an n-state, m-input, p-output model. validateDims treats such
// a matrix as absent so New can fill it with zeros; a struct literal skips
// that step, and the analysis routines index every non-empty block.
func requirePresentMatrices(sys *System, n, m, p int) error {
	for _, blk := range []struct {
		name       string
		mat        *mat.Dense
		rows, cols int
	}{{"A", sys.A, n, n}, {"B", sys.B, n, m}, {"C", sys.C, p, n}, {"D", sys.D, p, m}} {
		if blk.rows > 0 && blk.cols > 0 && nonEmptyDense(blk.mat) == nil {
			return fmt.Errorf("%s is nil or empty, want %d×%d (New fills a missing matrix with zeros): %w", blk.name, blk.rows, blk.cols, ErrDimensionMismatch)
		}
	}
	return nil
}

func nonEmptyDense(m *mat.Dense) *mat.Dense {
	if m == nil {
		return nil
	}
	r, c := m.Dims()
	if r == 0 || c == 0 {
		return nil
	}
	return m
}

// Poles returns the eigenvalues of A, or the generalized eigenvalues of (A, E)
// for descriptor models. As in MATLAB pole, internal delays, continuous or
// discrete, are set to zero (zero-order Padé) so the model has finitely many
// poles. An ill-posed zero-delay loop returns ErrAlgebraicLoop even for a
// static gain. Discrete delay poles at z = 0 appear only after AbsorbDelay.
// Input/output delays add no poles. A nil system or a NaN or Inf entry
// returns ErrInvalidArgument.
// For a dynamic model, a missing or nonsquare A or a mismatched E
// returns ErrDimensionMismatch.
//
// When E is rank deficient by MATLAB's rank tolerance, in the stored and in the
// balanced scaling below, the eigenvalues from its null space are infinite
// and not reported, as in MATLAB pole, even where a perturbed pencil would
// place them at a large finite value; unlike MATLAB, a stored E within the
// tolerance whose balanced copy is not keeps them. With E of full
// MATLAB rank every eigenvalue is a pole: a stiff one that QZ returns with
// β = 0 is reported at its value in the explicit model of ToExplicit. See
// https://www.mathworks.com/help/control/ref/dynamicsystem.pole.html.
//
// When an explicit A still spans more than the eigensolver's range after
// balancing, Poles estimates the poles block by block, falling back to A
// as stored if necessary. These estimates and poles of an uncertain
// zero-delay approximation come with ErrAccuracyUnverified.
// For either model a failed iteration returns ErrSchurFailed and a pole
// outside float64 range returns ErrOverflow, both without a result.
//
// A descriptor pencil is also classified after DGGBAL balancing with
// power-of-two factors (an exact equivalence), the rank of E measured
// there and a pole whose QZ block of T is within 4(n+5)ε·‖Ê‖F of zero,
// cumulated, taken as infinite. The stored set is kept when it has at least
// as many poles as the balanced one, else the balanced set is returned, so a
// pencil graded over many decades keeps O(1) poles its stored rank floor
// would drop. A nil error means one real pencil within 64(n+5)ε·‖·‖F of the
// balanced (Â, Ê) has exactly the returned finite poles, the dropped ones
// charged to that bar; it rests on the backward stability of QZ and of each
// returned pole in the stored and the balanced coordinates. Otherwise the
// poles come with ErrAccuracyUnverified.
// See also PolesDetail, which returns ErrAccuracyUnverified when the number
// of poles is not certified.
func (sys *System) Poles() ([]complex128, error) {
	return sys.polesFrom(polesBalanced)
}

// storedPencilPoles is Poles with a descriptor pencil's QZ poles taken in
// the stored scaling (see generalizedPoles). Consumers with a stored
// model contract use this path.
func (sys *System) storedPencilPoles() ([]complex128, error) {
	return sys.polesFrom(polesStoredPencil)
}

func (sys *System) polesFrom(src poleSource) ([]complex128, error) {
	sys, n, warning := sys.poleModel("Poles")
	if sys == nil || n == 0 {
		return nil, warning
	}
	poles, err := newDescriptorPolicy(sys).polesEigen("Poles", sys.A, n, src)
	if err != nil || src != polesBalanced {
		return poles, err
	}
	return poles, warning
}

// A pole-only model may omit its I/O matrices. Closing an internal loop
// requires the complete model and is checked by zeroDelayModel.
func (sys *System) poleModel(op string) (*System, int, error) {
	if sys == nil {
		return nil, 0, fmt.Errorf("%s: system is nil: %w", op, ErrInvalidArgument)
	}
	n := 0
	if sys.A != nil {
		r, c := sys.A.Dims()
		if r != c {
			return nil, 0, fmt.Errorf("%s: matrix A must be square (%d×%d): %w", op, r, c, ErrDimensionMismatch)
		}
		n = r
	}
	if n == 0 && (nonEmptyDense(sys.B) != nil || nonEmptyDense(sys.C) != nil) {
		return nil, 0, fmt.Errorf("%s: missing matrix A for dynamic model: %w", op, ErrDimensionMismatch)
	}
	if err := newDescriptorPolicy(sys).validate(n); err != nil {
		return nil, 0, fmt.Errorf("%s: %w", op, err)
	}
	if err := finiteSystemMatrices(op, sys, ErrInvalidArgument); err != nil {
		return nil, 0, err
	}
	if sys.LFT != nil && (n > 0 || sys.internalDelayCount() > 0) {
		zd, err := sys.zeroDelayModel(true)
		if err != nil {
			return zd, n, fmt.Errorf("%s: %w", op, err)
		}
		sys = zd
	}
	return sys, n, nil
}

// Check the whole loop before dropping channels outside the requested
// paths. Forming the gain can overflow even when the loop is well posed.
func checkZeroDelayLoop(op string, d22 *mat.Dense) error {
	a := d22.RawMatrix()
	for _, b := range tarjanBlocks(a, a.Rows) {
		singular, known := staticPoleBlock(d22, b)
		condition := math.Inf(1)
		if !known {
			k := len(b)
			loop := eyeDense(k)
			data := loop.RawMatrix().Data
			for i, row := range b {
				for j, col := range b {
					data[i*k+j] -= a.Data[row*a.Stride+col]
				}
			}
			var lu mat.LU
			lu.Factorize(loop)
			condition = lu.Cond()
			if nearSingularCondition(condition) && !staticLoopFullRank(d22, b, modPPrime) && !staticLoopFullRank(d22, b, krylovPrime(0)) {
				// A nonzero determinant may be divisible by both primes.
				if k+1 > zeroDelayExactEntries/k {
					return fmt.Errorf("%s: delay loop rank unresolved: %w", op, ErrNotConverged)
				}
				for i, row := range b {
					for j, col := range b {
						data[i*k+j] = a.Data[row*a.Stride+col]
					}
				}
				_, _, zero, ok := exactSolveAtSpend(loop, mat.NewDense(k, 1, nil), 1, newZerosBudget().spend)
				if !ok && !zero {
					return fmt.Errorf("%s: delay loop rank unresolved: %w", op, ErrNotConverged)
				}
				singular = zero
			}
		}
		if singular {
			loop := eyeDense(a.Rows)
			loop.Sub(loop, d22)
			return directFeedthroughSolveError(op, "is singular", ErrAlgebraicLoop, loop, d22, condition)
		}
	}
	return nil
}

func staticPoleBlock(d22 *mat.Dense, b []int) (singular, known bool) {
	a := d22.RawMatrix()
	if len(b) == 1 {
		return a.Data[b[0]*a.Stride+b[0]] == 1, true
	}
	if len(b) <= exactDetMaxOrder {
		return exactBlockSingularAt(a, b, 1), true
	}
	// A strongly connected block with one off-diagonal per row is a
	// single cycle. Its determinant is the difference of two products.
	one := newDyadic(1)
	diag, edges := one, one
	for _, i := range b {
		edge := 0.0
		for _, j := range b {
			v := a.Data[i*a.Stride+j]
			if v == 0 {
				continue
			}
			switch {
			case i == j:
				diag = diag.mul(one.sub(newDyadic(v)))
			case edge != 0:
				return false, false
			default:
				edge = v
			}
		}
		if edge != 1 {
			edges = edges.mul(newDyadic(edge))
		}
	}
	return diag.sub(edges).m.Sign() == 0, true
}

// Full rank modulo p proves invertibility even if forming I−D22 rounded
// away the deciding entry. Scale each row by 2^(1074+53) before reduction.
func staticLoopFullRank(d22 *mat.Dense, b []int, p uint64) bool {
	a := d22.RawMatrix()
	n := len(b)
	w := krylovModP{n: n, v: make([]uint64, n), basis: make([]uint64, n*n)}
	one := powModP(2, 1074+53, p)
	for i, row := range b {
		for j, col := range b {
			f, e := math.Frexp(a.Data[row*a.Stride+col])
			m := int64(math.Ldexp(f, 53)) % int64(p)
			w.v[j] = uint64(int64(p)-m) % p * powModP(2, uint64(e+1074), p) % p
		}
		w.v[i] = (w.v[i] + one) % p
		if !w.insert(p) {
			return false
		}
	}
	return true
}

// timeResponsePoles is Poles with the eigenvalues of an explicit A taken
// from mat.Eigen, and those of a pencil from QZ, as stored, not balanced
// first as Poles does for a graded A or pencil. Time responses size their
// explicit-model horizon and grid from it,
// and TunePID's DC and integrator signs and Pidtune's zero-at-integrator test
// and integrating-plant crossover read it, so their results do not depend
// on the balance-first path.
func (sys *System) timeResponsePoles() ([]complex128, error) {
	return sys.polesFrom(polesLegacy)
}

// IsStable reports whether every pole lies in the open left half-plane
// (continuous) or the open unit disk (discrete), clear of a boundary band: a
// pole p is stable only if Re p < −tol (continuous) or |p| < 1 − tol
// (discrete), with tol = 1e-10·max(1, |p|), so a pole on or within tol of the
// boundary is not stable. This band is a deliberate departure from MATLAB
// isstable (https://www.mathworks.com/help/control/ref/dynamicsystem.isstable.html),
// whose test is strict (Re p < 0, |p| < 1).
//
// The poles are float64 eigenvalues, so the verdict holds within rounding,
// not exactly, and it is not a certificate. For an explicit delay-free
// model it is the band verdict of the exact poles of some matrix within
// K·ε·‖A‖_F of A, K = 4(n+5), in the stored scaling or in its diagonally
// balanced form (the eigensolver balances first). A model whose exact
// poles lie within that rounding of the band edge may get either answer:
// a slow pole below ε·‖A‖_F beside a fast one, a lightly damped pole with a
// large eigenvalue condition number, or a cluster of k nearly defective
// poles, which moves by about (K·ε)^(1/k)·‖A‖_F. Beyond that rounding the
// verdict is exact. IsStabilizable, IsDetectable and Stabsep use the same
// band and rounding. For explicit and descriptor models where Poles
// returns estimates with ErrAccuracyUnverified, IsStable returns its
// verdict on those poles with the same warning. Eigenvalues from
// the null space of an E rank deficient by MATLAB's
// rank tolerance are infinite and do not count. Input, output and I/O delays do not
// affect stability. Discrete internal delays are absorbed exactly into
// shift-register states before the pole test. A continuous model with
// internal delays has the infinitely many roots of
// χ(s) = det(sI−A)·det(I − H22(s)·diag(e^{−sτ})) as poles; they are counted
// exactly by the Nyquist test of HinfNorm, where MATLAB pole sets the
// internal delays to zero
// (https://www.mathworks.com/help/control/ref/dynamicsystem.pole.html). A
// difference operator I − D22·Δ(s) with a root in Re s > 0 makes the model
// unstable. Other neutral-type models whose
// difference operator is not provably stable, and loops the test cannot
// resolve, return ErrDelayUnsupported; descriptor ones
// ErrDescriptorUnsupported.
func (sys *System) IsStable() (bool, error) {
	return sys.isStable(polesBalanced)
}

// isStable is IsStable on the poles src selects. TunePID's DC sign and
// Pidtune's zero-at-integrator test use polesLegacy (see timeResponsePoles),
// the other internal callers polesStoredPencil (see storedPencilPoles).
func (sys *System) isStable(src poleSource) (bool, error) {
	if err := requireFiniteSystem("IsStable", sys); err != nil {
		return false, err
	}
	if sys.IsContinuous() && sys.HasInternalDelay() {
		if err := newDescriptorPolicy(sys).requireStandard("IsStable"); err != nil {
			return false, err
		}
		stable, err := internalDelayStable(sys)
		if err != nil {
			return false, fmt.Errorf("IsStable: %w", err)
		}
		return stable, nil
	}
	sys, err := finiteDimensionalModel(sys, "IsStable")
	if err != nil {
		return false, err
	}
	poles, err := sys.polesFrom(src)
	if err != nil && !(errors.Is(err, ErrAccuracyUnverified) && poles != nil) {
		return false, err
	}
	for _, p := range poles {
		if poleOnOrOutsideStabilityBoundary(p, sys.IsContinuous(), poleStabilityTolerance(p)) {
			return false, err
		}
	}
	return true, err
}

// nonStablePoleCount is the number of poles that IsStable classifies as not
// stable, within IsStable's rounding; IsStable is true exactly when it is 0. A continuous model with
// internal delays, whose roots IsStable does not count, returns
// ErrContinuousInternalDelay.
func (sys *System) nonStablePoleCount() (int, error) {
	if err := requireSystem("IsStable", sys); err != nil {
		return 0, err
	}
	sys, err := finiteDimensionalModel(sys, "IsStable")
	if err != nil {
		return 0, err
	}
	poles, err := sys.storedPencilPoles()
	if err != nil {
		return 0, err
	}
	count := 0
	for _, p := range poles {
		if poleOnOrOutsideStabilityBoundary(p, sys.IsContinuous(), poleStabilityTolerance(p)) {
			count++
		}
	}
	return count, nil
}

func validateDims(A, B, C, D *mat.Dense, dt float64) (n, m, p int, err error) {
	A, B, C, D = nonEmptyDense(A), nonEmptyDense(B), nonEmptyDense(C), nonEmptyDense(D)
	if err := newTimeDomain(dt).validateSampleTime(); err != nil {
		return 0, 0, 0, err
	}
	if A != nil {
		r, c := A.Dims()
		if r != c {
			return 0, 0, 0, fmt.Errorf("matrix A must be square (%d×%d): %w", r, c, ErrDimensionMismatch)
		}
		n = r
	}
	if B != nil {
		br, bc := B.Dims()
		if A != nil && br != n {
			return 0, 0, 0, fmt.Errorf("rows of B (%d) != rows of A (%d): %w", br, n, ErrDimensionMismatch)
		}
		if A == nil {
			n = br
		}
		m = bc
	}
	if C != nil {
		cr, cc := C.Dims()
		p = cr
		if A != nil && cc != n {
			return 0, 0, 0, fmt.Errorf("columns of C (%d) != columns of A (%d): %w", cc, n, ErrDimensionMismatch)
		}
		if A == nil && cc != n {
			return 0, 0, 0, fmt.Errorf("columns of C (%d) != state dimension %d: %w", cc, n, ErrDimensionMismatch)
		}
	}
	if D != nil {
		dr, dc := D.Dims()
		if C != nil && dr != p {
			return 0, 0, 0, fmt.Errorf("rows of D (%d) != rows of C (%d): %w", dr, p, ErrDimensionMismatch)
		}
		if B != nil && dc != m {
			return 0, 0, 0, fmt.Errorf("columns of D (%d) != columns of B (%d): %w", dc, m, ErrDimensionMismatch)
		}
		if C == nil {
			p = dr
		}
		if B == nil {
			m = dc
		}
	}
	return n, m, p, nil
}

// New validates dimension compatibility and returns a System, as MATLAB
// ss(A, B, C, D, Ts) with dt = Ts (0 for continuous). Matrices are copied to
// prevent aliasing bugs. A NaN or ±Inf entry returns ErrInvalidArgument
// naming the matrix and entry; MATLAB ss accepts non-finite data, and
// rejecting it is a deliberate departure (see Validate).
func New(A, B, C, D *mat.Dense, dt float64) (*System, error) {
	sys, err := newCopy(A, B, C, D, dt)
	if err == nil {
		err = systemMatricesFinite(sys, ErrInvalidArgument)
	}
	if err != nil {
		return nil, fmt.Errorf("New: %w", err)
	}
	return sys, nil
}

func newCopy(A, B, C, D *mat.Dense, dt float64) (*System, error) {
	n, m, p, err := validateDims(A, B, C, D, dt)
	if err != nil {
		return nil, err
	}
	return &System{
		A:  denseCopySafe(A, n, n),
		B:  denseCopySafe(B, n, m),
		C:  denseCopySafe(C, p, n),
		D:  denseCopySafe(D, p, m),
		Dt: dt,
	}, nil
}

func newNoCopy(A, B, C, D *mat.Dense, dt float64) (*System, error) {
	n, m, p, err := validateDims(A, B, C, D, dt)
	if err != nil {
		return nil, err
	}
	if nonEmptyDense(A) == nil {
		A = newDense(n, n)
	}
	if nonEmptyDense(B) == nil {
		B = newDense(n, m)
	}
	if nonEmptyDense(C) == nil {
		C = newDense(p, n)
	}
	if nonEmptyDense(D) == nil {
		D = newDense(p, m)
	}
	return &System{A: A, B: B, C: C, D: D, Dt: dt}, nil
}

// NewGain returns the static gain y = D·u with no states, as MATLAB ss(D, Ts).
// A nil D, or a NaN or ±Inf entry of D, returns ErrInvalidArgument; MATLAB ss
// accepts non-finite data, and rejecting it is a deliberate departure (see
// Validate).
func NewGain(D *mat.Dense, dt float64) (*System, error) {
	sys, err := newGain(D, dt)
	if err == nil {
		err = denseFinite("D", sys.D, ErrInvalidArgument)
	}
	if err != nil {
		return nil, fmt.Errorf("NewGain: %w", err)
	}
	return sys, nil
}

func newGain(D *mat.Dense, dt float64) (*System, error) {
	if err := newTimeDomain(dt).validateSampleTime(); err != nil {
		return nil, err
	}
	if D == nil {
		return nil, fmt.Errorf("D is nil: %w", ErrInvalidArgument)
	}
	p, m := D.Dims()
	return &System{
		A:  &mat.Dense{},
		B:  &mat.Dense{},
		C:  &mat.Dense{},
		D:  denseCopySafe(D, p, m),
		Dt: dt,
	}, nil
}

// NewFromSlices builds an n-state, m-input, p-output model from row-major
// slices a (n×n), b (n×m), c (p×n) and d (p×m); a nil d means D = 0. The
// slices are copied. Negative dimensions return ErrInvalidArgument and slice
// lengths that disagree with them ErrDimensionMismatch. A NaN or ±Inf entry
// returns ErrInvalidArgument, a deliberate departure from MATLAB ss (see
// Validate).
func NewFromSlices(n, m, p int, a, b, c, d []float64, dt float64) (*System, error) {
	sys, err := newFromSlices(n, m, p, a, b, c, d, dt)
	if err == nil {
		err = systemMatricesFinite(sys, ErrInvalidArgument)
	}
	if err != nil {
		return nil, fmt.Errorf("NewFromSlices: %w", err)
	}
	return sys, nil
}

func newFromSlices(n, m, p int, a, b, c, d []float64, dt float64) (*System, error) {
	if n < 0 || m < 0 || p < 0 {
		return nil, fmt.Errorf("negative dimension n=%d, m=%d, p=%d: %w", n, m, p, ErrInvalidArgument)
	}
	var A, B, C, D *mat.Dense
	if n > 0 {
		if len(a) != n*n {
			return nil, fmt.Errorf("a length %d != n²=%d: %w", len(a), n*n, ErrDimensionMismatch)
		}
		A = mat.NewDense(n, n, append([]float64(nil), a...))
	}
	if n > 0 && m > 0 {
		if len(b) != n*m {
			return nil, fmt.Errorf("b length %d != n*m=%d: %w", len(b), n*m, ErrDimensionMismatch)
		}
		B = mat.NewDense(n, m, append([]float64(nil), b...))
	}
	if p > 0 && n > 0 {
		if len(c) != p*n {
			return nil, fmt.Errorf("c length %d != p*n=%d: %w", len(c), p*n, ErrDimensionMismatch)
		}
		C = mat.NewDense(p, n, append([]float64(nil), c...))
	}
	if p > 0 && m > 0 {
		if d != nil {
			if len(d) != p*m {
				return nil, fmt.Errorf("d length %d != p*m=%d: %w", len(d), p*m, ErrDimensionMismatch)
			}
			D = mat.NewDense(p, m, append([]float64(nil), d...))
		}
	}

	if n == 0 {
		if (m == 0) != (p == 0) {
			return nil, fmt.Errorf("static gain with %d outputs and %d inputs has an empty D and cannot be represented: %w", p, m, ErrDimensionMismatch)
		}
		var Dm *mat.Dense
		if p > 0 && m > 0 {
			if d != nil {
				Dm = mat.NewDense(p, m, append([]float64(nil), d...))
			} else {
				Dm = mat.NewDense(p, m, nil)
			}
		} else {
			Dm = &mat.Dense{}
		}
		return newGain(Dm, dt)
	}

	return newNoCopy(A, B, C, D, dt)
}

// Copy returns a deep copy of sys.
func (sys *System) Copy() *System {
	cp := &System{
		A:     denseCopy(sys.A),
		B:     denseCopy(sys.B),
		C:     denseCopy(sys.C),
		D:     denseCopy(sys.D),
		E:     copyDescriptorE(sys.E),
		Delay: copyDelayOrNil(sys.Delay),
		Dt:    sys.Dt,
	}
	if sys.InputDelay != nil {
		cp.InputDelay = make([]float64, len(sys.InputDelay))
		copy(cp.InputDelay, sys.InputDelay)
	}
	if sys.OutputDelay != nil {
		cp.OutputDelay = make([]float64, len(sys.OutputDelay))
		copy(cp.OutputDelay, sys.OutputDelay)
	}
	if sys.LFT != nil {
		cp.LFT = &LFTDelay{
			Tau: append([]float64(nil), sys.LFT.Tau...),
			B2:  denseCopy(sys.LFT.B2),
			C2:  denseCopy(sys.LFT.C2),
			D12: denseCopy(sys.LFT.D12),
			D21: denseCopy(sys.LFT.D21),
			D22: denseCopy(sys.LFT.D22),
		}
	}
	cp.InputName = copyStringSlice(sys.InputName)
	cp.OutputName = copyStringSlice(sys.OutputName)
	cp.StateName = copyStringSlice(sys.StateName)
	cp.Notes = sys.Notes
	return cp
}
