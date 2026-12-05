package controlsys

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"strings"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func (r descriptorSkippedRow) system(t *testing.T) *System {
	t.Helper()
	sys, err := NewDescriptor(mat.NewDense(r.n, r.n, append([]float64(nil), r.a...)), mat.NewDense(r.n, r.m, append([]float64(nil), r.b...)),
		mat.NewDense(r.p, r.n, append([]float64(nil), r.c...)), mat.NewDense(r.p, r.m, append([]float64(nil), r.d...)),
		mat.NewDense(r.n, r.n, append([]float64(nil), r.e...)), r.dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func (r descriptorSkippedRow) baseTF() *TransferFunc {
	tf := &TransferFunc{Num: make([][][]float64, r.p), Den: make([][]float64, r.p), Dt: r.dt}
	for i := range r.p {
		tf.Den[i] = r.den[i]
		tf.Num[i] = r.num[i]
	}
	return tf
}

// exactPencilInverse returns R = (sE − A)⁻¹ of sys exactly, rounded; nil
// when the pencil is singular.
func exactPencilInverse(sys *System, s complex128) []complex128 {
	n, _, _ := sys.Dims()
	eye := mat.NewDense(n, n, nil)
	for i := range n {
		eye.Set(i, i, 1)
	}
	rr, ri := exactPencilAt(&System{A: sys.A, E: sys.E, B: eye, C: sys.C, D: sys.D, Dt: sys.Dt}, s)
	if rr == nil {
		return nil
	}
	r := make([]complex128, n*n)
	for i := range n {
		for j := range n {
			a, _ := rr[i][j].Float64()
			b, _ := ri[i][j].Float64()
			r[i*n+j] = complex(a, b)
		}
	}
	return r
}

// exactContractWorst judges vals, a model's p×m values at s, against the
// exact response G of the stored sys by the rounding-aware descriptor
// contract: η_d = ε·max_i Σ_l |R_il|·m_l, m the row sums of |s||E| + |A|,
// and, where η_d < 1, the largest (|v − G| − 4ε(|G| + |v| + T))/(√ε·
// max(scale, T) + δ_data/(1 − η_d)) over the entries outside win, δ_data =
// ε(Λ(|s||E| + |A|)|U| + |C||U| + Λ|B| + |D|), Λ = |C·R|. Above 1 the data
// refute vals at s.
func exactContractWorst(sys *System, s complex128, vals [][]complex128, win tfWindows) (etaD, worst float64) {
	n, m, p := sys.Dims()
	R := exactPencilInverse(sys, s)
	if R == nil {
		return math.Inf(1), 0
	}
	ur, ui := exactPencilAt(sys, s)
	as := cmplx.Abs(s)
	pd := func(i, j int) float64 { return as*math.Abs(sys.E.At(i, j)) + math.Abs(sys.A.At(i, j)) }
	for i := range n {
		v := 0.0
		for l := range n {
			w := 0.0
			for j := range n {
				w += pd(l, j)
			}
			v += cmplx.Abs(R[i*n+l]) * w
		}
		etaD = math.Max(etaD, v)
	}
	etaD *= eps()
	if vals == nil || etaD >= 1 {
		return etaD, 0
	}
	U := make([]float64, n*m)
	for l := range n {
		for j := range m {
			a, _ := ur[l][j].Float64()
			b, _ := ui[l][j].Float64()
			U[l*m+j] = cmplx.Abs(complex(a, b))
		}
	}
	tol := math.Sqrt(eps())
	for i := range p {
		lam := make([]float64, n)
		for l := range n {
			var acc complex128
			for q := range n {
				acc += complex(sys.C.At(i, q), 0) * R[q*n+l]
			}
			lam[l] = cmplx.Abs(acc)
		}
		g, T := make([]complex128, m), make([]float64, m)
		scale := 0.0
		for j := range m {
			g[j], T[j] = exactEntry(sys, ur, ui, i, j)
			scale = math.Max(scale, math.Max(cmplx.Abs(g[j]), cmplx.Abs(vals[i][j])))
		}
		for j := range m {
			if win.guards(s, i, j) {
				continue
			}
			data := math.Abs(sys.D.At(i, j))
			for l := range n {
				w := math.Abs(sys.B.At(l, j))
				for q := range n {
					w += pd(l, q) * U[q*m+j]
				}
				data += lam[l]*w + math.Abs(sys.C.At(i, l))*U[l*m+j]
			}
			diff := cmplx.Abs(g[j]-vals[i][j]) - 4*eps()*(cmplx.Abs(g[j])+cmplx.Abs(vals[i][j])+T[j])
			worst = math.Max(worst, diff/(tol*math.Max(scale, T[j])+eps()*data/(1-etaD)))
		}
	}
	return etaD, worst
}

// skippedPoints returns the points of tf's schedule (descriptorTFPoints)
// the float bounds of the certificate skip: a zero pivot or η ≥ 1.
func skippedPoints(t *testing.T, sys *System, tf *TransferFunc) []complex128 {
	t.Helper()
	roots, _, _, _, ok := tfShape(tf)
	if !ok {
		t.Fatal("tfShape failed")
	}
	pts := descriptorTFPoints(sys, roots)
	full := newPencilBoundedResponse(sys, pts)
	var out []complex128
	for k, s := range pts {
		if !full.ok[k] || !(full.eta[k] < 1) {
			out = append(out, s)
		}
	}
	return out
}

func tfWindowsOf(t *testing.T, tf *TransferFunc) tfWindows {
	t.Helper()
	_, poles, _, _, ok := tfShape(tf)
	if !ok {
		t.Fatal("tfShape failed")
	}
	return tfPoleWindows(tf, poles, math.Sqrt(eps()))
}

// worstAtSkipped is the largest exactContractWorst of eval over the skipped
// points of sched's schedule on sys, with win.
func worstAtSkipped(t *testing.T, sys *System, sched *TransferFunc, eval func(complex128) ([][]complex128, error), win tfWindows) (float64, complex128) {
	t.Helper()
	worst, at := 0.0, complex128(0)
	for _, s := range skippedPoints(t, sys, sched) {
		v, err := eval(s)
		if err != nil {
			continue
		}
		if _, w := exactContractWorst(sys, s, v, win); w > worst {
			worst, at = w, s
		}
	}
	return worst, at
}

// TestTransferFunctionDescriptorSkippedPointRefutes: on fzd/1254 and
// fzd/1238 the nil TF the float certificate returned is refuted by the
// stored data at points its bounds skipped (η_fact ≥ 1, η_d < 1), A3FH3W.
// TransferFunction now returns the value with ErrAccuracyUnverified or a
// TF inside the contract at every skipped point of the old TF's schedule
// and of its own; ZPKModel likewise.
func TestTransferFunctionDescriptorSkippedPointRefutes(t *testing.T) {
	for _, id := range []int{1254, 1238} {
		row := descriptorSkippedRows[id]
		sys := row.system(t)
		base := row.baseTF()
		bw, at := worstAtSkipped(t, sys, base, base.Eval, tfWindowsOf(t, base))
		if !(bw > 1) {
			t.Fatalf("fzd/%d: old TF within the contract at its skipped points (worst %.3g)", id, bw)
		}
		t.Logf("fzd/%d: old TF refuted at %v, %.3g× the threshold", id, at, bw)

		res, err := sys.TransferFunction(nil)
		if res == nil {
			t.Fatalf("fzd/%d: TransferFunction returned no value: %v", id, err)
		}
		tf := res.TF
		win := tfWindowsOf(t, tf)
		if err != nil {
			if !errors.Is(err, ErrAccuracyUnverified) {
				t.Fatalf("fzd/%d: TransferFunction error %v", id, err)
			}
		} else {
			for _, sched := range []*TransferFunc{base, tf} {
				if w, at := worstAtSkipped(t, sys, sched, tf.Eval, win); w > 1 {
					t.Errorf("fzd/%d: nil TF refuted at %v, %.3g× the threshold", id, at, w)
				}
			}
		}

		zr, zerr := sys.ZPKModel(nil)
		if zr == nil {
			t.Fatalf("fzd/%d: ZPKModel returned no value: %v", id, zerr)
		}
		if zerr != nil {
			if !errors.Is(zerr, ErrAccuracyUnverified) {
				t.Fatalf("fzd/%d: ZPKModel error %v", id, zerr)
			}
			continue
		}
		if err != nil {
			t.Fatalf("fzd/%d: ZPKModel nil where TransferFunction is unverified", id)
		}
		for _, sched := range []*TransferFunc{base, tf} {
			if w, at := worstAtSkipped(t, sys, sched, zr.ZPK.Eval, win); w > 1 {
				t.Errorf("fzd/%d: nil ZPK refuted at %v, %.3g× the threshold", id, at, w)
			}
		}
	}
}

// TestPencilTier2KindFollowsEta: at every skipped point of the frozen
// rows' old TFs the double-double tier decides exactly by its interval:
// undetermined iff η_lo ≥ 1, judged iff η_hi < 1, and the exact η_d lies
// in the interval.
func TestPencilTier2KindFollowsEta(t *testing.T) {
	for _, id := range []int{1012, 1238, 1254} {
		row := descriptorSkippedRows[id]
		sys := row.system(t)
		x := newTier2Data(sys)
		kinds := map[tier2Kind]int{}
		for _, s := range skippedPoints(t, sys, row.baseTF()) {
			pt, ok := pencilTier2DD(x, s)
			decided := pt.etaLo >= 1 || pt.etaHi < 1
			if ok != decided || ok && (pt.kind == tier2Undetermined) != (pt.etaLo >= 1) || ok && (pt.kind == tier2Judged) != (pt.etaHi < 1) {
				t.Errorf("fzd/%d s = %v: ok %v kind %v η ∈ [%.6g, %.6g]", id, s, ok, pt.kind, pt.etaLo, pt.etaHi)
			}
			if etaD, _ := exactContractWorst(sys, s, nil, tfWindows{}); isFinite(etaD) && (etaD < pt.etaLo || etaD > pt.etaHi) {
				t.Errorf("fzd/%d s = %v: exact η_d %.6g outside [%.6g, %.6g]", id, s, etaD, pt.etaLo, pt.etaHi)
			}
			kinds[pt.kind]++
		}
		t.Logf("fzd/%d: %v", id, kinds)
	}
}

// TestPencilTier2ScaledData: data out of the double-double range (A and
// E by 2⁶⁰⁰, B and C by 2³⁰⁰, the response unchanged) run on their
// power-of-two scaling: the same η interval, kind and response at every
// skipped point of fzd/1254's and fzd/1012's old TFs.
func TestPencilTier2ScaledData(t *testing.T) {
	for _, id := range []int{1254, 1012} {
		row := descriptorSkippedRows[id]
		sys := row.system(t)
		big := row
		sc := func(v []float64, k int) []float64 {
			out := make([]float64, len(v))
			for i, x := range v {
				out[i] = math.Ldexp(x, k)
			}
			return out
		}
		big.a, big.e, big.b, big.c = sc(row.a, 600), sc(row.e, 600), sc(row.b, 300), sc(row.c, 300)
		bsys := big.system(t)
		x, bx := newTier2Data(sys), newTier2Data(bsys)
		for _, s := range skippedPoints(t, sys, row.baseTF()) {
			pt, ok := pencilTier2DD(x, s)
			if _, _, in := pencilTier2DDOn(bx, s); in {
				t.Fatalf("fzd/%d s = %v: scaled data in range", id, s)
			}
			bp, bok := pencilTier2DD(bx, s)
			if ok != bok || pt.kind != bp.kind || pt.etaLo != bp.etaLo || pt.etaHi != bp.etaHi {
				t.Fatalf("fzd/%d s = %v: stored ok %v kind %v [%g, %g], scaled ok %v kind %v [%g, %g]", id, s, ok, pt.kind, pt.etaLo, pt.etaHi, bok, bp.kind, bp.etaLo, bp.etaHi)
			}
			for e := range pt.g {
				if ok && pt.kind == tier2Judged && cmplx.Abs(pt.g[e]-bp.g[e]) > pt.delta0[e]+bp.delta0[e] {
					t.Fatalf("fzd/%d s = %v: response %v vs scaled %v", id, s, pt.g[e], bp.g[e])
				}
			}
		}
	}
}

// TestTransferFunctionDescriptorBreakdownPointsUndetermined: fzd/1012's
// float GEPP breaks down at points where the pencil is exactly nonsingular
// (A3FH3W); the second tier finds every skipped point undetermined in
// double-double, so the TF, ZPKModel, IsProper and Step keep their
// results.
func TestTransferFunctionDescriptorBreakdownPointsUndetermined(t *testing.T) {
	row := descriptorSkippedRows[1012]
	sys := row.system(t)
	res, err := sys.TransferFunction(nil)
	if err != nil || res == nil {
		t.Fatalf("TransferFunction: %v", err)
	}
	pts := skippedPoints(t, sys, res.TF)
	brk := 0
	x := newTier2Data(sys)
	full := newPencilBoundedResponse(sys, pts)
	for k, s := range pts {
		if !full.ok[k] {
			brk++
		}
		pt, ok := pencilTier2DD(x, s)
		if !ok || pt.kind != tier2Undetermined || !(pt.etaLo >= 1) {
			t.Errorf("s = %v: double-double tier ok %v kind %v η ∈ [%.4g, %.4g], want undetermined", s, ok, pt.kind, pt.etaLo, pt.etaHi)
		}
		etaD, _ := exactContractWorst(sys, s, nil, tfWindows{})
		if etaD < pt.etaLo || etaD > pt.etaHi {
			t.Errorf("s = %v: exact η_d %.6g outside [%.6g, %.6g]", s, etaD, pt.etaLo, pt.etaHi)
		}
	}
	if brk == 0 {
		t.Fatal("no GEPP breakdown among the skipped points")
	}
	if _, err := sys.ZPKModel(nil); err != nil {
		t.Errorf("ZPKModel: %v", err)
	}
	if proper, err := sys.IsProper(); err != nil || proper {
		t.Errorf("IsProper = %v, %v; want false, nil", proper, err)
	}
	if _, err := Step(sys, 1); err == nil || errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("Step error %v; want its refusal", err)
	}
}

// TestPencilTier2EtaInterval: on non-symmetric pencils with a singular E
// the double-double interval [η_lo, η_hi] holds the exact η_d, and a
// judged point's response is within its bound of the exact G.
func TestPencilTier2EtaInterval(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 17))
	judged := 0
	for trial := range 40 {
		n := 2 + trial%5
		a, e := mat.NewDense(n, n, nil), mat.NewDense(n, n, nil)
		for i := range n {
			for j := range n {
				a.Set(i, j, rng.NormFloat64()*math.Pow(10, float64(rng.IntN(7)-3)))
				if i < n-1 {
					e.Set(i, j, rng.NormFloat64())
				}
			}
		}
		b, c, d := mat.NewDense(n, 2, nil), mat.NewDense(1, n, nil), mat.NewDense(1, 2, nil)
		for i := range n {
			b.Set(i, 0, rng.NormFloat64())
			b.Set(i, 1, rng.NormFloat64())
			c.Set(0, i, rng.NormFloat64())
		}
		d.Set(0, 1, 0.5)
		sys, err := NewDescriptor(a, b, c, d, e, 0)
		if err != nil {
			t.Fatal(err)
		}
		x := newTier2Data(sys)
		for _, w := range []float64{1e-3, 1, 1e3, 1e8} {
			s := complex(0, w)
			pt, ok := pencilTier2DD(x, s)
			etaD, _ := exactContractWorst(sys, s, nil, tfWindows{})
			if !ok {
				continue
			}
			if etaD < pt.etaLo || etaD > pt.etaHi || !(pt.etaHi <= pt.etaLo*(1+1e-10)) {
				t.Fatalf("trial %d s = %v: exact η_d %.17g, interval [%.17g, %.17g]", trial, s, etaD, pt.etaLo, pt.etaHi)
			}
			if pt.kind != tier2Judged {
				continue
			}
			judged++
			ur, ui := exactPencilAt(sys, s)
			for j := range 2 {
				g, T := exactEntry(sys, ur, ui, 0, j)
				if diff := cmplx.Abs(g - pt.g[j]); diff > pt.delta0[j] {
					t.Fatalf("trial %d s = %v entry %d: |G − Ĝ| = %.3g > δ %.3g", trial, s, j, diff, pt.delta0[j])
				}
				if math.Abs(T-pt.terms[j]) > pt.dTer[j]+4*eps()*T {
					t.Fatalf("trial %d s = %v entry %d: |T − T̂| = %.3g > δ_T %.3g", trial, s, j, math.Abs(T-pt.terms[j]), pt.dTer[j])
				}
			}
		}
	}
	if judged == 0 {
		t.Fatal("no point judged")
	}
}

// TestPencilTier2StraddleDecidedExactly: where the double-double interval
// straddles 1 (forced by the tier2Widen seam) the exact pencil decides by
// the same formulas: fzd/1254's refuted points still refute, so its TF is
// unverified; a judged point never verifies nor counts.
func TestPencilTier2StraddleDecidedExactly(t *testing.T) {
	tier2Widen = func(lo, hi float64) (float64, float64) { return math.Min(lo/4, 0.5), math.Max(hi*4, 1.5) }
	defer func() { tier2Widen = nil }()
	sys := descriptorSkippedRows[1254].system(t)
	x := newTier2Data(sys)
	base := descriptorSkippedRows[1254].baseTF()
	win := tfWindowsOf(t, base)
	r, mag := make([]complex128, 1), make([]float64, 1)
	refuted := 0
	for _, s := range skippedPoints(t, sys, base) {
		if _, ok := pencilTier2DD(x, s); ok {
			t.Fatalf("s = %v: double-double tier decided a straddling interval", s)
		}
		pt := pencilTier2At(sys, x, s)
		if pt.kind == tier2Judged && !pt.exact {
			t.Fatalf("s = %v: judged without the exact pencil", s)
		}
		jp := judgeTier2(newTFRows(base), s, pt, win, 3, 1, r, mag)
		if jp.verified || jp.determined {
			t.Fatalf("s = %v: second-tier point verified %v determined %v", s, jp.verified, jp.determined)
		}
		if jp.refuted {
			refuted++
		}
	}
	if refuted == 0 {
		t.Fatal("exact stage refuted no point of the old TF")
	}
	if _, err := sys.TransferFunction(nil); !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("TransferFunction error %v, want ErrAccuracyUnverified", err)
	}
}

// TestPencilTier2BlocksAboveExactOrder: an undecided second-tier point of
// an order above tier2ExactMaxOrder blocks the certificate: fzd/1012's TF,
// verified by the pencil judge otherwise, is not.
func TestPencilTier2BlocksAboveExactOrder(t *testing.T) {
	sys := descriptorSkippedRows[1012].system(t)
	tf := descriptorSkippedRows[1012].baseTF()
	if v, _, why := descriptorTFJudgeWhy(sys, tf, nil); !v {
		t.Fatalf("pencil judge does not verify fzd/1012's TF: %s", why)
	}
	tier2Widen = func(lo, hi float64) (float64, float64) { return math.Min(lo/4, 0.5), math.Max(hi*4, 1.5) }
	tier2ExactMaxOrder = 1
	defer func() { tier2Widen, tier2ExactMaxOrder = nil, exactDetMaxOrder }()
	v, ref, why := descriptorTFJudgeWhy(sys, tf, nil)
	if v || len(ref) != 0 || !strings.Contains(why, "blocked") {
		t.Fatalf("blocked TF: verified %v, refuted %v, %q", v, ref, why)
	}
}

// TestTransferFunctionDescriptorOutOfRangePointsUndetermined: the n = 18
// improper realization's skipped points at |s| ≥ 1e15 have inverse
// entries below the double-double range; the residual η_lo still proves
// them undetermined (exact η_d ≥ 6e28), so the TF stays nil instead of
// blocking above the exact order (A3FH3W).
func TestTransferFunctionDescriptorOutOfRangePointsUndetermined(t *testing.T) {
	sys := descriptorImproperBlockRow.system(t)
	if _, err := sys.TransferFunction(nil); err != nil {
		t.Fatal(err)
	}
	x := newTier2Data(sys)
	for _, s := range []complex128{1e15i, 1e17i, 3.16227766016838e19i} {
		pt := pencilTier2At(sys, x, s)
		etaD, _ := exactContractWorst(sys, s, nil, tfWindows{})
		if pt.kind != tier2Undetermined || !(pt.etaLo >= 1) || pt.etaLo > etaD || !math.IsInf(pt.etaHi, 1) {
			t.Errorf("s = %v: kind %v η ∈ [%.6g, %.6g], exact η_d %.6g", s, pt.kind, pt.etaLo, pt.etaHi, etaD)
		}
	}
}

// TestPencilTier2ResidualLoBelowEta: the residual bound is a lower bound
// on the exact η_d for any vector, here each column of the exact inverse
// rounded and the same columns perturbed, at the skipped points of the
// listed rows and the improper realization.
func TestPencilTier2ResidualLoBelowEta(t *testing.T) {
	type model struct {
		name string
		sys  *System
		tf   *TransferFunc
	}
	var ms []model
	for _, id := range []int{1012, 1238, 1254} {
		ms = append(ms, model{fmt.Sprintf("fzd/%d", id), descriptorSkippedRows[id].system(t), descriptorSkippedRows[id].baseTF()})
	}
	isys := descriptorImproperBlockRow.system(t)
	res, err := isys.TransferFunction(nil)
	if err != nil {
		t.Fatal(err)
	}
	ms = append(ms, model{"improper", isys, res.TF})
	rng := rand.New(rand.NewPCG(7, 11))
	for _, md := range ms {
		x := newTier2Data(md.sys)
		n := x.n
		pts := skippedPoints(t, md.sys, md.tf)
		decided := 0
		for k, s := range pts {
			if k%3 != 0 {
				continue
			}
			R := exactPencilInverse(md.sys, s)
			if R == nil {
				continue
			}
			etaD, _ := exactContractWorst(md.sys, s, nil, tfWindows{})
			inv := make([]ddComplex, n*n)
			for i, z := range R {
				inv[i] = ddComplex{re: dd{real(z), 0}, im: dd{imag(z), 0}}
			}
			for l := range n {
				v, w := make([]ddComplex, n), make([]ddComplex, n)
				for i := range n {
					v[i] = inv[i*n+l]
					z := R[i*n+l] * complex(1+1e-3*rng.NormFloat64(), 1e-3*rng.NormFloat64())
					w[i] = ddComplex{re: dd{real(z), 0}, im: dd{imag(z), 0}}
				}
				for _, u := range [][]ddComplex{v, w} {
					if !allInRangeC(u) {
						continue
					}
					if lo := tier2ResidualLo(x, s, u); lo > etaD {
						t.Fatalf("%s s = %v column %d: residual η_lo %.6g > exact η_d %.6g", md.name, s, l, lo, etaD)
					}
				}
			}
			if etaD >= 1e20 {
				md2 := make([]float64, n)
				for i := range n {
					for j := range n {
						md2[i] += cmplx.Abs(s)*math.Abs(x.e[i*n+j]) + math.Abs(x.a[i*n+j])
					}
				}
				if v := tier2PickColumn(inv, md2, n); v == nil || !(tier2ResidualLo(x, s, v) >= 1) {
					t.Errorf("%s s = %v: exact η_d %.6g, residual of the picked column below 1", md.name, s, etaD)
				}
				decided++
			}
		}
		t.Logf("%s: %d points, %d with η_d ≥ 1e20", md.name, len(pts), decided)
	}
}

// TestPencilTier2ResidualLoRoundingTerm: an exact null vector of M has a
// computed residual of zero, so the residual η_lo is its rounding term
// alone, ε/(c·rnd³) with c = u + γ_dd(2n+8)(1 + u): finite, not +Inf.
func TestPencilTier2ResidualLoRoundingTerm(t *testing.T) {
	x := &tier2Data{n: 2, m: 1, p: 1,
		a: []float64{1, 1, 1, 1}, e: []float64{0, 0, 0, 0},
		b: []float64{1, 0}, c: []float64{1, 0}, d: []float64{0}}
	v := []ddComplex{{re: dd{1, 0}}, {re: dd{-1, 0}}}
	lo := tier2ResidualLo(x, complex(0, 1), v)
	c := ddOpErr + gammaDD(2*2+8)*(1+ddOpErr)
	rnd := tier2Round(2)
	want := eps() / (c * rnd * rnd * rnd)
	if math.IsInf(lo, 0) || math.Abs(lo-want) > 4*eps()*want {
		t.Fatalf("residual η_lo = %g, want %g", lo, want)
	}
}

// TestPencilTier2ForwardSolveRange: a forward result of 2⁻⁶⁰⁰ with every
// factor and solution component in range; the double-double stage must
// not answer, since an underflow in the forward solve lies outside its
// backward error.
func TestPencilTier2ForwardSolveRange(t *testing.T) {
	q := 0x1p-300
	m := []float64{1, 0, 0, q, 1, 0, 0, q, q}
	a := make([]float64, 9)
	for i, v := range m {
		a[i] = -v
	}
	x := &tier2Data{n: 3, m: 1, p: 1, a: a, e: make([]float64, 9),
		b: []float64{0, 1, 0}, c: []float64{0, 1, 0}, d: []float64{0}}
	if pt, ok, _ := pencilTier2DDOn(x, complex(0, 1)); ok {
		t.Fatalf("double-double stage answered: kind %v η ∈ [%g, %g]", pt.kind, pt.etaLo, pt.etaHi)
	}
}
