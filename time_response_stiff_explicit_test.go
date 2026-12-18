package controlsys

import (
	"errors"
	"math"
	"strings"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// stiffExplicitCase is a census plant frozen as hex literals.
type stiffExplicitCase struct {
	name       string
	a, b, c, d *mat.Dense
}

func (k stiffExplicitCase) sys(t *testing.T) *System {
	t.Helper()
	s, err := New(k.a, k.b, k.c, k.d, 0)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

var (
	// planted/27: a permuted, power-of-two scaled triangular A with poles
	// -1.4e10 and -4.7e14 beside -0.7..-1.8.
	stiffPlanted27 = stiffExplicitCase{
		name: "planted/27",
		a: mat.NewDense(6, 6, []float64{
			-0x1.150fe7691a306p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00,
			0x1.704e923bf851ap+03, -0x1.a9aa07841e4fcp+48, 0x0p+00, 0x0p+00, 0x0p+00, 0x1.140ad7fb5e743p+04,
			0x1.3af8a58101aabp+05, -0x1.3a31cb0570ffcp-01, -0x1.064bc582f9e88p+00, 0x0p+00, 0x0p+00, 0x1.301ae8656a416p+03,
			0x1.44a1c7a018ee4p-05, -0x1.0ab721ccefdddp-07, -0x1.76a78dab19244p-10, -0x1.949afbd3ba9c8p+33, 0x0p+00, -0x1.6aaf1777b91d8p-08,
			0x1.5112db27aafp-03, 0x1.67f471cc05c1p-09, 0x1.9aef2ff41c50bp-06, 0x1.158efd47234c9p+03, -0x1.6c46eb6a9d42p-01, 0x1.d37b355fb911cp-04,
			0x1.607498f48d878p+02, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, -0x1.ccc9d40c0edd7p+00,
		}),
		b: mat.NewDense(6, 2, []float64{
			0x0p+00, 0x0p+00,
			-0x1.0079c9b459f11p+48, -0x1.edb9b65a9fb31p+51,
			-0x1.ac5ad73589656p+04, 0x1.c943ab6f27712p+01,
			-0x1.21a55a5f81d7ep+27, 0x1.7d6762d4af8b9p+29,
			-0x1.5962b3647d8fcp-02, -0x1.43efd7d62507ap-02,
			0x1.9d0188e59a0fcp-01, 0x1.07faccafa904bp+01,
		}),
		c: mat.NewDense(2, 6, []float64{
			-0x1.b9777bb58341p+01, 0x1.10cd9256b6279p-06, -0x1.c80b02b9cb8c4p-04, -0x1.b438ba1ed93a7p+04, 0x0p+00, 0x1.5a64bf847d018p-03,
			-0x1.1c98ba90812fcp+01, -0x1.3e8a28661ca78p-04, 0x1.276b6e216874ep-04, -0x1.4158c05f31e88p+04, 0x0p+00, 0x1.56d5a308dc383p-01,
		}),
		d: mat.NewDense(2, 2, []float64{
			0x0p+00, 0x0p+00,
			0x0p+00, 0x0p+00,
		}),
	}
	// kalman-d8/28/4.2.2: A graded to 2^44 below the eigensolver's
	// threshold, balanced norm 3.7, poles within 0.6..6.
	stiffKalman28 = stiffExplicitCase{
		name: "kalman-d8/28/4.2.2",
		a: mat.NewDense(8, 8, []float64{
			-0x1.237a365847882p-03, -0x1.7597cd16d6529p-26, 0x1.801716da4b359p-14, 0x1.698fb98ed0651p-01, 0x1.37f69978b6e68p-12, -0x1.958fc0f0cf4efp+00, 0x1.846a76914e972p-25, 0x1.723f971d29642p+18,
			-0x1.0f2a89a3c96bfp+22, -0x1.1c1cc3a58911cp-03, -0x1.54b72e6f21ffp+09, 0x1.cb909cdc44959p+20, 0x1.aaad6a30bdf93p+09, -0x1.876d61e69e549p+24, -0x1.27db65c0cd821p-02, 0x1.7009ddcb67f7bp+41,
			0x1.f675fbbb5cc58p+10, -0x1.2b7b4f3965987p-10, -0x1.be9679b070b95p-02, -0x1.7c85dd83c521fp+10, 0x1.65be72a530091p-01, -0x1.e3dadcd307e7bp+15, 0x1.ce0fe25b77c1bp-12, -0x1.ab613950ba9ap+31,
			0x1.607689a542ecap+01, 0x1.82b9034e12fbep-22, -0x1.3e1c2b1165965p-12, -0x1.5291a5c690b13p+00, -0x1.7934c641c8bbcp-14, -0x1.ad00cca863d1dp+03, 0x1.66a610bcb6314p-23, -0x1.ea8ff58dba3e2p+20,
			0x1.cc3d75cd78e9fp+12, 0x1.0b16433573211p-10, 0x1.aaba4791e60bdp+00, -0x1.9aa3042dc28ep+06, -0x1.dc86964a6e717p+01, -0x1.03743e0775effp+16, -0x1.cb98d2641e0bp-11, 0x1.14bf89dc2c903p+30,
			0x1.e97fd97528ea5p-04, 0x1.76f733c09a2dbp-29, -0x1.2b595fbc43f4ep-15, -0x1.1bf3ffd146953p-07, -0x1.6a86880e56b8ap-16, -0x1.d52c36f5c4f5ep-01, -0x1.7667a64ed658ep-31, -0x1.c01ee3997012bp+16,
			-0x1.ca7f47810f7a4p+22, -0x1.1d6d3f1f157f5p-02, 0x1.873ed58244b57p+11, 0x1.40f9ce7698202p+22, -0x1.f3866a1448fdp+11, -0x1.033cb934633a1p+24, -0x1.12850c171c089p+01, -0x1.0675dd00e6aeep+44,
			0x1.cf6eafb37e9d8p-21, -0x1.5a8c59a3032b7p-42, -0x1.e7404a29eaf45p-34, -0x1.c11460d76b782p-21, 0x1.60fab7e3992c6p-32, -0x1.aaef299edf951p-17, -0x1.40347fb5012b2p-42, -0x1.9585e0c050b28p+00,
		}),
		b: mat.NewDense(8, 1, []float64{
			0x1.cb81974332b69p-13,
			0x1.432ad7e59de73p+13,
			0x1.33f0dfe86a248p+03,
			0x1.3d722e532dd1fp-10,
			-0x1.e2c88c02f0a65p+03,
			0x1.a31932dcc581fp-13,
			-0x1.5af609fcf91e5p+16,
			-0x1.e658f92683563p-28,
		}),
		c: mat.NewDense(1, 8, []float64{
			-0x1.b9f8d2879db8ep-29, -0x1.91fd025194465p-51, -0x1.004ac35db04cep-42, 0x1.950c19eaf0d1dp-29, 0x1.1bda4edef5093p-40, 0x1.4d5e42da06106p-25, 0x1.49de4c42d87bp-52, 0x1.34fcc45b36d1fp-08,
		}),
		d: mat.NewDense(1, 1, []float64{
			0x0p+00,
		}),
	}
	// kalman-d8/142/2.0.1: graded A whose balanced B is 2^17 above it.
	stiffKalman142 = stiffExplicitCase{
		name: "kalman-d8/142/2.0.1",
		a: mat.NewDense(3, 3, []float64{
			-0x1.147aeea915756p-01, -0x1.dd0800fa3e566p+38, -0x1.176e9c3aaddaep+05,
			0x1.d191224315a8bp-42, -0x1.08c43f87a1881p+01, 0x1.e58796d22dc8ap-39,
			-0x1.888fbac6c91f6p-06, -0x1.0a06a7c44b146p+35, -0x1.072c4030a234cp-01,
		}),
		b: mat.NewDense(3, 1, []float64{
			0x1.09249e3f5ea86p+52,
			0x1.65616e477568ap+10,
			0x1.047cad562e862p+47,
		}),
		c: mat.NewDense(1, 3, []float64{
			0x1.4febb76b69e4cp-54, -0x1.b3e4988258e1ep-14, -0x1.67a27eeb7cc49p-49,
		}),
		d: mat.NewDense(1, 1, []float64{
			0x0p+00,
		}),
	}
	// nse-rot/109: a dense A, poles -8.4e13, -0.1, -0.024, entries O(1e13).
	stiffNseRot109 = stiffExplicitCase{
		name: "nse-rot/109",
		a: mat.NewDense(3, 3, []float64{
			-0x1.4a0acbd8e3d62p+42, 0x1.7726beae1419ap+43, -0x1.e4dbff3474a69p+43,
			0x1.7726beae14105p+43, -0x1.aa6d0849c5925p+44, 0x1.1390723addb2dp+45,
			-0x1.e4dbff3474912p+43, 0x1.1390723addbc9p+45, -0x1.64263ae8d4f18p+45,
		}),
		b: mat.NewDense(3, 1, []float64{
			0x1.f62f808eac74p+46,
			-0x1.1d69508b9786p+48,
			0x1.70e04afdcbed9p+48,
		}),
		c: mat.NewDense(1, 3, []float64{
			0x1.4f3c0e24729e8p+00, 0x1.a878add6725e7p-03, 0x1.8c53db2be82cbp-04,
		}),
		d: mat.NewDense(1, 1, []float64{
			-0x1.3e4005b148b4dp-01,
		}),
	}
	// nse-twin/46: upper triangular A, poles 0.26, -1.35, -0.73, -2.4e15.
	stiffNseTwin46 = stiffExplicitCase{
		name: "nse-twin/46",
		a: mat.NewDense(4, 4, []float64{
			0x1.0c662b9b6fcebp-02, 0x1.485b843543a17p-01, 0x1.7eef1924c6977p-02, -0x1.69d29e4ace45fp+00,
			0x0p+00, -0x1.59b3aa91a6145p+00, 0x1.9d6461e3576fbp-01, 0x1.483ae9c6b4abep-02,
			0x0p+00, 0x0p+00, -0x1.747581947cf28p-01, 0x1.50d3005f8e12ep+00,
			0x0p+00, 0x0p+00, 0x0p+00, -0x1.105f8ab52f6a9p+51,
		}),
		b: mat.NewDense(4, 1, []float64{
			0x1.e1e17e998ffbcp-03,
			-0x1.36e6a86060bf7p+01,
			-0x1.2ce611dda7cf4p+01,
			-0x1.21440e367367cp+49,
		}),
		c: mat.NewDense(1, 4, []float64{
			-0x1.a13445d3625d3p-01, 0x1.3237fefe10284p+00, 0x1.3c4574b2a0cc4p+00, 0x1.0c24c76545e3p+01,
		}),
		d: mat.NewDense(1, 1, []float64{
			0x1.cb6c8e8efd0b4p-02,
		}),
	}
)

type stiffRun struct {
	resp *TimeResponse
	err  error
}

// stiffAPIs runs Step, Impulse and Initial from x0 on sys to the final
// times tf (0 or absent: automatic), and Lsim without and with x0 on 201
// samples over the Step horizon.
func stiffAPIs(sys *System, x0 *mat.VecDense, tf map[string]float64) map[string]stiffRun {
	_, m, _ := sys.Dims()
	out := map[string]stiffRun{}
	s, err := Step(sys, tf["Step"])
	out["Step"] = stiffRun{s, err}
	h := tf["Step"]
	if h == 0 && s != nil {
		h = s.T[len(s.T)-1]
	}
	i, err := Impulse(sys, tf["Impulse"])
	out["Impulse"] = stiffRun{i, err}
	in, err := Initial(sys, x0, tf["Initial"])
	out["Initial"] = stiffRun{in, err}
	const N = 201
	ts := make([]float64, N)
	u := mat.NewDense(N, m, nil)
	for k := range N {
		ts[k] = h * float64(k) / (N - 1)
		for j := range m {
			u.Set(k, j, float64((k+j)%5)-2)
		}
	}
	l, err := Lsim(sys, u, ts, nil)
	out["Lsim"] = stiffRun{l, err}
	lx, err := Lsim(sys, u, ts, x0)
	out["LsimX0"] = stiffRun{lx, err}
	return out
}

// stiffHorizons is the final time of each response of runs.
func stiffHorizons(runs map[string]stiffRun) map[string]float64 {
	tf := map[string]float64{}
	for k, r := range runs {
		if r.resp != nil && len(r.resp.T) > 0 {
			tf[k] = r.resp.T[len(r.resp.T)-1]
		}
	}
	return tf
}

// checkStiffAgainst fails unless every API run in got returns nil within
// tol·peak of want, a reference run on the same grids, scaled by 2^scale.
func checkStiffAgainst(t *testing.T, name string, got, want map[string]stiffRun, scale int, tol float64) {
	t.Helper()
	for _, api := range []string{"Step", "Impulse", "Initial", "Lsim", "LsimX0"} {
		g, w := got[api], want[api]
		if _, run := got[api]; !run {
			continue
		}
		if g.err != nil || g.resp == nil {
			t.Errorf("%s %s: err %v; want nil", name, api, g.err)
			continue
		}
		if w.err != nil || w.resp == nil {
			t.Fatalf("%s %s: reference err %v", name, api, w.err)
		}
		ref := &TimeResponse{T: w.resp.T, Y: mat.DenseCopyOf(w.resp.Y)}
		if !ldexpInPlace(ref.Y, scale) {
			t.Fatalf("%s %s: reference out of range", name, api)
		}
		gap, ok := timeResponseGap(ref, g.resp)
		if !ok || !(gap <= tol) {
			t.Errorf("%s %s: off the reference by %.3g of its peak (grid ok %v)", name, api, gap, ok)
		}
	}
}

// upperTriangularOrder returns a permutation p with a[p[i]][p[j]] = 0 for
// i > j, by search.
func upperTriangularOrder(t *testing.T, a *mat.Dense) []int {
	t.Helper()
	n, _ := a.Dims()
	p := make([]int, 0, n)
	used := make([]bool, n)
	var try func() bool
	try = func() bool {
		if len(p) == n {
			return true
		}
		for c := range n {
			if used[c] {
				continue
			}
			ok := true
			for _, r := range p {
				if a.At(c, r) != 0 {
					ok = false
					break
				}
			}
			if !ok {
				continue
			}
			used[c] = true
			p = append(p, c)
			if try() {
				return true
			}
			p = p[:len(p)-1]
			used[c] = false
		}
		return false
	}
	if !try() {
		t.Fatal("A is not a permuted triangular matrix")
	}
	return p
}

// permutedModel is sys with its states ordered by p, exactly.
func permutedModel(t *testing.T, sys *System, p []int) *System {
	t.Helper()
	n, m, q := sys.Dims()
	A, B, C := mat.NewDense(n, n, nil), mat.NewDense(n, m, nil), mat.NewDense(q, n, nil)
	for i, pi := range p {
		for j, pj := range p {
			A.Set(i, j, sys.A.At(pi, pj))
		}
		for j := range m {
			B.Set(i, j, sys.B.At(pi, j))
		}
		for k := range q {
			C.Set(k, i, sys.C.At(k, pi))
		}
	}
	out, err := New(A, B, C, mat.DenseCopyOf(sys.D), 0)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// YPXWFD: planted/27 (A a permuted triangular matrix, poles to -4.7e14)
// took one exponential of the stiff A, Step 4.1e-2 off the exact response
// with nil. Every time response now matches, within 1e-9 of its peak, the
// same model with its states permuted to triangular A, whose hold splits
// the stiff modes off.
func TestTimeResponseStiffPermutedTriangular(t *testing.T) {
	sys := stiffPlanted27.sys(t)
	n, _, _ := sys.Dims()
	got := stiffAPIs(sys, onesVec(n), nil)
	tri := permutedModel(t, sys, upperTriangularOrder(t, sys.A))
	if !upperQuasiTriangular(tri.A) {
		t.Fatal("permuted A not triangular")
	}
	want := stiffAPIs(tri, onesVec(n), stiffHorizons(got))
	checkStiffAgainst(t, stiffPlanted27.name, got, want, 0, 1e-9)
}

// balancedModel is sys in the coordinates T = diag(2^sᵢ) balancing A,
// with B and D scaled down by 2^β to the size of the balanced A, so that
// its responses are those of sys times 2^-β; exact.
func balancedModel(t *testing.T, sys *System) (*System, int) {
	t.Helper()
	s := balanceExponents(sys.A)
	g := gradedForm{sys: sys, graded: true}.at(s, 0)
	if g.unverified {
		t.Fatal(g.why)
	}
	beta := max(0, ilogbOf(g.sys.B.RawMatrix().Data)-ilogbOf(g.sys.A.RawMatrix().Data))
	g = gradedForm{sys: sys, graded: true}.at(s, beta)
	if g.unverified {
		t.Fatal(g.why)
	}
	return g.sys, beta
}

// YPXWFD: kalman-d8/28 (A graded to 2^44, balanced norm 3.7) and
// kalman-d8/142 (balanced B 2^17 above the balanced A) are below the
// eigensolver's grading threshold, so no graded route applied: one
// exponential of the graded A·dt, Step 1.5e-2 and 2.7e-3 off exact with
// nil. Every time response now matches, within 1e-9 of its peak, the
// model balanced by powers of two with B scaled to the balanced A.
func TestTimeResponseStiffGradedBelowThreshold(t *testing.T) {
	for _, k := range []stiffExplicitCase{stiffKalman28, stiffKalman142} {
		sys := k.sys(t)
		n, _, _ := sys.Dims()
		if maxAbsEntry(sys.A) > geevBignum {
			t.Fatalf("%s: graded beyond the threshold", k.name)
		}
		got := stiffAPIs(sys, onesVec(n), nil)
		bal, beta := balancedModel(t, sys)
		x0 := onesVec(n)
		s := balanceExponents(sys.A)
		for i := range n {
			x0.SetVec(i, math.Ldexp(1, s[i]-beta))
		}
		if !(mat.Norm(bal.A, 1)*got["Step"].resp.T[1]*qzLargeRatio < 1) {
			t.Fatalf("%s: balanced A still stiff", k.name)
		}
		want := stiffAPIs(bal, x0, stiffHorizons(got))
		checkStiffAgainst(t, k.name, got, want, beta, 1e-9)
	}
}

// YPXWFD: nse-rot/109 has a dense A whose slow modes the Schur form mixes
// with the stiff one (-8.4e13), so they are held only to ε·‖A‖; Step was
// 419 of its peak off the exact response with nil. Step, Initial and Lsim
// with and without x0 now return their response with ErrAccuracyUnverified,
// naming the mixed Schur form.
func TestTimeResponseStiffDenseMixedUnverified(t *testing.T) {
	sys := stiffNseRot109.sys(t)
	n, _, _ := sys.Dims()
	got := stiffAPIs(sys, onesVec(n), nil)
	for _, api := range []string{"Step", "Initial", "Lsim", "LsimX0"} {
		r := got[api]
		if r.resp == nil || !errors.Is(r.err, ErrAccuracyUnverified) || !strings.Contains(r.err.Error(), "Schur form mixes modes") {
			t.Errorf("%s: response %t, err %v; want unverified, mixed Schur form", api, r.resp != nil, r.err)
		}
	}
}

// 3YL2XH: nse-twin/46 (upper triangular A, a pole at -2.4e15) took one
// exponential of A·dt for Initial, 0.59 of its peak off the exact free
// response with nil, while Lsim from x0 split the hold. Initial now takes
// that hold too and agrees with Lsim from x0 within 1e-12 of its peak.
func TestInitialStiffTriangularAgreesWithLsim(t *testing.T) {
	sys := stiffNseTwin46.sys(t)
	n, m, _ := sys.Dims()
	x0 := onesVec(n)
	in, err := Initial(sys, x0, 0)
	if err != nil {
		t.Fatalf("Initial: %v", err)
	}
	ls, err := Lsim(sys, mat.NewDense(len(in.T), m, nil), in.T, x0)
	if err != nil {
		t.Fatalf("Lsim: %v", err)
	}
	if gap, ok := timeResponseGap(ls, in); !ok || !(gap <= 1e-12) {
		t.Errorf("Initial off Lsim from x0 by %.3g of its peak", gap)
	}
}

// YPXWFD: a forced response of a stiff explicit model with I/O delays
// still discretizes it by one exponential (the delayed ZOH plan); Step and
// Lsim of planted/27 with an input delay return their response with
// ErrAccuracyUnverified.
func TestTimeResponseStiffInputDelayUnverified(t *testing.T) {
	sys := stiffPlanted27.sys(t)
	_, m, _ := sys.Dims()
	sys.InputDelay = make([]float64, m)
	sys.InputDelay[0] = 0.25
	s, err := Step(sys, 0)
	if s == nil || !errors.Is(err, ErrAccuracyUnverified) || !strings.Contains(err.Error(), "I/O delays") {
		t.Errorf("Step: response %t, err %v; want unverified for I/O delays", s != nil, err)
	}
	ts := make([]float64, 101)
	for k := range ts {
		ts[k] = 0.1 * float64(k)
	}
	l, err := Lsim(sys, mat.NewDense(len(ts), m, nil), ts, nil)
	if l == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("Lsim: response %t, err %v; want unverified", l != nil, err)
	}
}

// YPXWFD: a dense A whose Schur form mixes a pole at -1e5 with one at -1
// is stiff on Lsim's grid of step 0.1 (‖A‖·dt ≈ 1e4), but over 10 time
// units the mixing moves the response by at most η ≈ 6e-9 of it, within
// the quarter line: Lsim returns nil, within 1e-7 of the same model in
// triangular coordinates.
func TestLsimStiffDenseMixedWithinBound(t *testing.T) {
	T := mat.NewDense(2, 2, []float64{-1, 0.5, 0, -1e5})
	b := mat.NewDense(2, 1, []float64{1, 2e5})
	c := mat.NewDense(1, 2, []float64{1, 1})
	Q := mat.NewDense(2, 2, []float64{0.6, -0.8, 0.8, 0.6})
	var tmp, A, B, C mat.Dense
	tmp.Mul(Q, T)
	A.Mul(&tmp, Q.T())
	B.Mul(Q, b)
	C.Mul(c, Q.T())
	rot, err := New(&A, &B, &C, mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	tri, err := New(T, b, c, mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	ts := make([]float64, 101)
	u := mat.NewDense(len(ts), 1, nil)
	for k := range ts {
		ts[k] = 0.1 * float64(k)
		u.Set(k, 0, float64(k%5)-2)
	}
	if !stiffTimeRouted(rot, ts[1]) {
		t.Fatal("rotated model not routed")
	}
	got, err := Lsim(rot, u, ts, nil)
	if err != nil {
		t.Fatalf("Lsim: %v", err)
	}
	want, err := Lsim(tri, u, ts, nil)
	if err != nil {
		t.Fatal(err)
	}
	if gap, ok := timeResponseGap(want, got); !ok || !(gap <= 1e-7) {
		t.Errorf("Lsim off the triangular model by %.3g of its peak", gap)
	}
}

// YPXWFD: fz/41 is stiff in norm on Lsim's census grid (‖A‖₁·dt ≈ 3.5e3)
// but not in its spectrum (ρ·dt ≈ 35): its Schur form is not split, and
// the hold is the single exponential of the non-stiff route. Its η bound
// (2.5e-5) is beyond the quarter line, so Lsim returns that hold's
// response with ErrAccuracyUnverified.
func TestLsimNonNormalNormStiffUnverified(t *testing.T) {
	k := stiffExplicitCase{
		name: "fz/41",
		a: mat.NewDense(5, 5, []float64{
			0x1.1231351a6a62ap+06, 0x1.a360e47e3b201p+06, -0x1.f82c59df41cacp+04, 0x1.05200adf8f58ep+06, -0x1.06a4ab8ccfb72p+06,
			-0x1.3711dc0a22938p+05, -0x1.dac60ad858b02p+05, 0x1.1eb8243e5e1f2p+04, -0x1.27ea53cbcc5a3p+05, 0x1.29a159b738daap+05,
			0x1.43b35136a5054p+04, 0x1.f3a0220a4b062p+04, -0x1.2655dc5fb6f8dp+03, 0x1.35c214fc0436cp+04, -0x1.378fb89d6677ep+04,
			-0x1.6af0a6ef2922bp-12, -0x1.039e7abfe7b62p-11, 0x1.cf8327c7fe499p-13, -0x1.9729bb3111bf3p-13, 0x1.665d8baeae117p-11,
			0x1.3d6ed99eff5f9p-12, 0x1.c6223c5c8bc07p-12, -0x1.95652465620c4p-13, 0x1.43108c8b43b0ep-13, -0x1.5f72a3de04d84p-11,
		}),
		b: mat.NewDense(5, 1, []float64{
			-0x1.f2c506a32f112p-01, -0x1.5fe4fecf5b945p-05, 0x1.e700d27437b4dp-01, 0x1.1a89fadddfe6fp-01, -0x1.4fd873c79f903p-01,
		}),
		c: mat.NewDense(3, 5, []float64{
			-0x1.c5359ff652f8p-16, -0x1.0362667c8e114p-17, 0x1.0c8869ff0fap-15, -0x1.b3206a15f0eb9p-17, -0x1.8c64d29c12552p-16,
			-0x1.0b55d9f57ff31p-15, 0x1.dbc44981c90dcp-17, 0x1.7cdc3be040c5dp-16, -0x1.e423c2a5583f6p-16, -0x1.0f4d7bec490f8p-18,
			-0x1.6caaffbd8aa1cp-16, 0x1.ed94238a153dbp-16, 0x1.6c3e0cb41a7c5p-19, -0x1.058240f83215dp-15, 0x1.24a4586951dbcp-16,
		}),
		d: mat.NewDense(3, 1, []float64{0x1.742d5fc28b9e2p+02, -0x1.74d025a4e753p+02, 0x1.5fcb67f33ecadp+02}),
	}
	sys := k.sys(t)
	s, err := Step(sys, 0)
	if err != nil {
		t.Fatal(err)
	}
	const N = 201
	dt := s.T[len(s.T)-1] / (N - 1)
	ts := make([]float64, N)
	u := mat.NewDense(N, 1, nil)
	for i := range N {
		ts[i] = float64(i) * dt
		u.Set(i, 0, float64(i%5)-2)
	}
	if !stiffTimeRouted(sys, dt) {
		t.Fatal("fz/41 not routed on the census grid")
	}
	got, err := Lsim(sys, u, ts, nil)
	if got == nil || !errors.Is(err, ErrAccuracyUnverified) || !strings.Contains(err.Error(), "stiff in norm only") {
		t.Fatalf("Lsim: response %t, err %v; want unverified, stiff in norm only", got != nil, err)
	}
	dsys, err := sys.c2dUnguarded(dt, C2DOptions{})
	if err != nil {
		t.Fatal(err)
	}
	want, err := Lsim(dsys, u, ts, nil)
	if err != nil {
		t.Fatal(err)
	}
	if gap, ok := timeResponseGap(want, got); !ok || !(gap <= 1e-12) {
		t.Errorf("Lsim off the non-stiff hold by %.3g of its peak", gap)
	}
}

// YPXWFD: Initial of kalman-d8/28 with output delays 2.5 steps long
// advances x0 by a lag of half a step before the grid; that lag takes the
// balanced hold too, so the response matches, within 1e-9 of its peak, the
// pow2-balanced model with the same delays.
func TestInitialStiffOutputDelayLag(t *testing.T) {
	sys := stiffKalman28.sys(t)
	n, _, p := sys.Dims()
	x0 := onesVec(n)
	in, err := Initial(sys, x0, 0)
	if err != nil {
		t.Fatal(err)
	}
	dt, tf := in.T[1]-in.T[0], in.T[len(in.T)-1]
	bal, beta := balancedModel(t, sys)
	bx0 := onesVec(n)
	s := balanceExponents(sys.A)
	for i := range n {
		bx0.SetVec(i, math.Ldexp(1, s[i]-beta))
	}
	delays := make([]float64, p)
	for i := range delays {
		delays[i] = 2.5 * dt
	}
	sys.OutputDelay, bal.OutputDelay = delays, delays
	if !stiffTimeHold(sys.A, dt/2) {
		t.Fatal("lag not stiff")
	}
	got, err := Initial(sys, x0, tf)
	want, werr := Initial(bal, bx0, tf)
	checkStiffAgainst(t, stiffKalman28.name,
		map[string]stiffRun{"Initial": {got, err}},
		map[string]stiffRun{"Initial": {want, werr}}, beta, 1e-9)
}

// YPXWFD: fz/11's balanced A is stiff in norm (‖Ã‖₁·dt ≈ 1.5e4) but not
// in its spectrum, so its Step is one exponential of Ã·dt, 3.8e-7 to 1.1e-6
// of the peak off the exact response; its η bound is 0.015. Step returns
// the response with ErrAccuracyUnverified, as do Impulse and Initial.
func TestTimeResponseStiffNormOnlyUnverified(t *testing.T) {
	k := stiffExplicitCase{
		name: "fz/11",
		a: mat.NewDense(6, 6, []float64{
			0x1.36454c426c51ep+12, -0x1.23026623da53p+14, -0x1.066786e0f3d7ap+15, 0x1.30d9fac0a1038p+15, 0x1.4f0e405d131cep+15, 0x1.6739307ead9f1p+13,
			0x1.4218cb27f027ep+13, -0x1.2e19f331b344cp+15, -0x1.1067f6371f48ep+16, 0x1.3c7c6493d2feep+16, 0x1.5bd9059f43d42p+16, 0x1.74ed9c1a4c212p+14,
			0x1.37e924620c02dp+07, -0x1.248c2cd84d545p+09, -0x1.07ca97d4964d1p+10, 0x1.3391dd1fccc44p+10, 0x1.5269319c0fbap+10, 0x1.6a12f27fa0253p+08,
			0x1.7d1fec7a9705fp+12, -0x1.6576fe9a04ae9p+14, -0x1.4253db5510d18p+15, 0x1.768999e2fd7a7p+15, 0x1.9bab8562bb121p+15, 0x1.b951c100f1229p+13,
			-0x1.fd467fc4899c4p+10, 0x1.dda8f79461be5p+12, 0x1.aeb545eec1974p+13, -0x1.f48142639c532p+13, -0x1.1311d2207b366p+14, -0x1.26df82b1b04e3p+12,
			-0x1.60d7bf57d6c5cp-05, 0x1.4af0482932475p-03, 0x1.2a68a45a14b13p-02, -0x1.5ac42bdefc4b9p-02, -0x1.1d72c4ff5d546p-02, -0x1.7eae5d121d364p-05,
		}),
		b: mat.NewDense(6, 1, []float64{
			-0x1.c050ef72a3e32p-01, -0x1.6635efee70bbcp-01, 0x1.00ac9d1f498e9p-01, 0x1.ef87e44370513p-01, 0x1.0ddfb6f6dad56p-06, -0x1.eb04d623abd9fp-01,
		}),
		c: mat.NewDense(3, 6, []float64{
			0x1.4781f80d55cfep-19, 0x1.011bf0bc4022p-17, -0x1.f03c95a3eff7p-18, -0x1.82b95a183bbeep-19, 0x1.36a15827e7d31p-17, -0x1.a0aa040f7c58fp-19,
			0x1.ff5a65cc7a5f4p-18, 0x1.514955fa669bfp-19, -0x1.363278d10c401p-17, 0x1.d0fb47e09746ep-19, 0x1.d612145b4718dp-18, -0x1.0c36dda4e2388p-17,
			0x1.353a3e46fef4bp-17, -0x1.003f5340f727dp-18, -0x1.c4c554e89a51ap-18, 0x1.127ff0b3665bbp-17, 0x1.87325d5fe8c98p-20, -0x1.321e024b0df9fp-17,
		}),
		d: mat.NewDense(3, 1, []float64{0x1.9c6e69a02f80fp+00, -0x1.4c5a98603285p+00, 0x1.d1f1bca90e7e7p-01}),
	}
	sys := k.sys(t)
	n, _, _ := sys.Dims()
	got := stiffAPIs(sys, onesVec(n), nil)
	dt := got["Step"].resp.T[1]
	f, ok := newStiffTimeForm(sys.A, dt)
	if !stiffTimeRouted(sys, dt) || !ok || f.z != nil || !(mat.Norm(f.at, 1)*dt*qzLargeRatio >= 1) {
		t.Fatal("fz/11 not held by one exponential of a balanced A stiff in norm")
	}
	for _, api := range []string{"Step", "Impulse", "Initial"} {
		r := got[api]
		if r.resp == nil || !errors.Is(r.err, ErrAccuracyUnverified) || !strings.Contains(r.err.Error(), "stiff in norm only") {
			t.Errorf("%s: response %t, err %v; want unverified, stiff in norm only", api, r.resp != nil, r.err)
		}
	}
}

// kalman-d8/25/4.1.0 unf (YPXWFD): B scaled by 2^-557 and C by 2^-457, so
// the step output peaks near 2^-1053, deep in the subnormal range.
var stiffKalman25Unf = stiffExplicitCase{
	name: "kalman-d8/25/4.1.0 unf",
	a: mat.NewDense(5, 5, []float64{
		-0x1.6819535fc0303p+01, -0x1.2b73f5110e38ap+05, 0x1.85568198169ap-34, 0x1.04b96a9acb2fcp-11, 0x0p+00,
		-0x1.44930f19711acp-04, -0x1.9899473e8b433p+01, -0x1.824f0c44e19e1p-38, -0x1.57f6a1f070fd3p-15, 0x0p+00,
		0x1.a1562eadc6d81p+32, -0x1.342bd9abe23abp+38, -0x1.9053ec2599edcp+01, -0x1.8581e6d5dd37ap+21, 0x0p+00,
		0x1.5067c41d1235bp+09, -0x1.021c4c5799906p+14, -0x1.d654d1bc301b3p-24, -0x1.2f6747acb1a16p+02, 0x0p+00,
		-0x1.953b183a48d03p+27, -0x1.5ca8cbc086db8p+32, 0x1.5477c86fc982bp-06, 0x1.9d14e037a528bp+18, 0x1.ccece92f23c8ep+00,
	}),
	b: mat.NewDense(5, 2, []float64{
		0x1.64795b9d8ddffp-595, -0x1.dd744ae30ffe4p-596,
		-0x1.00739cdb1c649p-601, -0x1.5edf40d4a8fd1p-602,
		0x1.3385964b3e00dp-561, 0x1.bfb0ed4a3b138p-564,
		0x1.3ab971b989e3fp-586, -0x1.025eda9d2d945p-588,
		-0x1.6ed10b5a52195p-567, 0x1.68fd41d6d2733p-569,
	}),
	c: mat.NewDense(1, 5, []float64{
		-0x1.917d3f1fc9ca3p-462, -0x1.8f0e4293031a3p-457, 0x1.7f231b4cd54b5p-493, -0x1.6ac5dbe9d499fp-469, 0x0p+00,
	}),
	d: mat.NewDense(1, 2, []float64{
		0x0p+00, 0x0p+00,
	}),
}

func TestTimeResponseStiffSubnormalOutputUnverified(t *testing.T) {
	sys := stiffKalman25Unf.sys(t)
	for _, api := range []string{"Step", "Impulse"} {
		run := Step
		if api == "Impulse" {
			run = Impulse
		}
		resp, err := run(sys, 0)
		if resp == nil || !errors.Is(err, ErrAccuracyUnverified) || !strings.Contains(err.Error(), "subnormal") {
			t.Fatalf("%s: err = %v, want subnormal-output ErrAccuracyUnverified", api, err)
		}
		dt := resp.T[1] - resp.T[0]
		if !stiffTimeRouted(sys, dt) {
			t.Fatalf("%s: not routed at dt %g", api, dt)
		}
	}
	b, ok := ldexpDenseExact(sys.B, 23)
	if !ok {
		t.Fatal("B not liftable exactly")
	}
	lifted, err := New(sys.A, b, sys.C, sys.D, 0)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := Step(lifted, 0)
	if resp == nil || maxAbsDense(resp.Y) >= 0x1p-1022 {
		t.Fatalf("lifted peak not subnormal: %v", err)
	}
	if err != nil && strings.Contains(err.Error(), "subnormal") {
		t.Fatalf("subnormal peak %g held well within the line refused: %v", maxAbsDense(resp.Y), err)
	}
}

func TestTimeResponseStiffZeroOutputNil(t *testing.T) {
	sys := stiffKalman25Unf.sys(t)
	n, m, _ := sys.Dims()
	zc, err := New(sys.A, sys.B, mat.NewDense(1, n, nil), sys.D, 0)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := Step(zc, 0)
	if err != nil || resp == nil || maxAbsDense(resp.Y) != 0 {
		t.Fatalf("Step with C = 0: err = %v", err)
	}
	if !stiffTimeRouted(zc, resp.T[1]-resp.T[0]) {
		t.Fatal("Step with C = 0 not routed")
	}
	const N = 201
	ts := make([]float64, N)
	for k := range ts {
		ts[k] = float64(k) * (resp.T[1] - resp.T[0])
	}
	ls, err := Lsim(sys, mat.NewDense(N, m, nil), ts, nil)
	if err != nil || ls == nil || maxAbsDense(ls.Y) != 0 {
		t.Fatalf("Lsim with u = 0: err = %v", err)
	}
	zb, err := New(sys.A, mat.NewDense(n, m, nil), sys.C, sys.D, 0)
	if err != nil {
		t.Fatal(err)
	}
	if r, err := Impulse(zb, 0); err != nil || r == nil || maxAbsDense(r.Y) != 0 {
		t.Fatalf("Impulse with B = 0: err = %v", err)
	}
	if r, err := Initial(sys, mat.NewVecDense(n, nil), 0); err != nil || r == nil || maxAbsDense(r.Y) != 0 {
		t.Fatalf("Initial from x0 = 0: err = %v", err)
	}
	c2 := mat.NewDense(2, n, nil)
	lifted, ok := ldexpDenseExact(sys.C, 600)
	if !ok {
		t.Fatal("C not liftable exactly")
	}
	c2.SetRow(1, mat.Row(nil, 0, lifted))
	two, err := New(sys.A, sys.B, c2, mat.NewDense(2, m, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Step(two, 0); err != nil && strings.Contains(err.Error(), "subnormal") {
		t.Fatalf("zero channel beside a normal one refused: %v", err)
	}
}

func TestTimeResponseStiffUnderflowedOutputUnverified(t *testing.T) {
	sys := stiffKalman25Unf.sys(t)
	c := mat.DenseCopyOf(sys.C)
	raw := c.RawMatrix()
	for j := range raw.Cols {
		raw.Data[j] = math.Ldexp(raw.Data[j], -60)
	}
	under, err := New(sys.A, sys.B, c, sys.D, 0)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := Step(under, 0)
	if resp == nil || maxAbsDense(resp.Y) != 0 {
		t.Fatalf("output did not underflow whole: %v", err)
	}
	if !errors.Is(err, ErrAccuracyUnverified) || !strings.Contains(err.Error(), "subnormal") {
		t.Fatalf("Step whose output underflowed whole: err = %v, want subnormal-output ErrAccuracyUnverified", err)
	}
}

// TestTimeResponseStiffSubnormalBoundary pins the refusal constant 2.5e-8 between
// two exact pow2 scalings of C on the routed kalman-d8/25 unf plant.
func TestTimeResponseStiffSubnormalBoundary(t *testing.T) {
	sys := stiffKalman25Unf.sys(t)
	n, _, _ := sys.Dims()
	run := func(e int) (*TimeResponse, float64, error) {
		t.Helper()
		c, ok := ldexpDenseExact(sys.C, e)
		if !ok {
			t.Fatalf("C not scalable by 2^%d exactly", e)
		}
		s, err := New(sys.A, sys.B, c, sys.D, 0)
		if err != nil {
			t.Fatal(err)
		}
		resp, err := Step(s, 0)
		if resp == nil {
			t.Fatalf("2^%d: no response: %v", e, err)
		}
		return resp, float64(n+5) * 0x1p-1074 / maxAbsDense(resp.Y), err
	}
	ref, _, err := run(500)
	if err != nil {
		t.Fatalf("normal-range reference: %v", err)
	}
	refPeak := maxAbsDense(ref.Y)

	_, ratio, err := run(6)
	if !(ratio > 0.25e-7 && ratio < 1e-7) {
		t.Fatalf("2^6: ratio %g not just above 2.5e-8", ratio)
	}
	if !errors.Is(err, ErrAccuracyUnverified) || !strings.Contains(err.Error(), "subnormal") {
		t.Fatalf("2^6 (ratio %g): err = %v, want subnormal-output ErrAccuracyUnverified", ratio, err)
	}

	resp, ratio, err := run(9)
	if !(ratio > 0.25e-8 && ratio < 0.25e-7) {
		t.Fatalf("2^9: ratio %g not between 2.5e-9 and 2.5e-8", ratio)
	}
	if err != nil {
		t.Fatalf("2^9 (ratio %g): err = %v, want nil", ratio, err)
	}
	if len(resp.T) != len(ref.T) {
		t.Fatalf("grids differ: %d vs %d", len(resp.T), len(ref.T))
	}
	d := 0.0
	for i, y := range resp.Y.RawMatrix().Data {
		d = math.Max(d, math.Abs(math.Ldexp(y, 491)-ref.Y.RawMatrix().Data[i]))
	}
	t.Logf("2^9: ratio %g, off %g of peak", ratio, d/refPeak)
	if d > 1e-7*refPeak {
		t.Fatalf("2^9 nil off by %g of peak", d/refPeak)
	}
}
