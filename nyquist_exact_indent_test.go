package controlsys

import (
	"errors"
	"math"
	"math/big"
	"testing"
)

func TestNyquistExactIndentStable(t *testing.T) {
	for _, s := range []*System{
		nyquistLoop(t, []float64{-1724215311950098, -345390979226191.2, -345390979226193.2, -69187953328118.35}, []float64{244894744671593.56, 49056770974736.914}, []float64{0.40071584399280485, -0.16388176804713592}, -0.9355786882181483, 0),
		nyquistLoop(t, []float64{0.07386299359471866, -0.11070723211993712, -0.3766532565806671, -0.09096127960735932, 0.35442633452338906, 0.303618926611658, 0.7465511192620506, 0.03821390674893851, 1.3310002210630065}, []float64{-3.660570410301448e-151, -4.866447147440507e-151, 2.9607045732768864e-151}, []float64{-9.536294852569073e-148, 6.686375357083895e-148, -8.750530255823782e-148}, 0, .1),
	} {
		r, err := s.Nyquist([]float64{.25}, 0)
		if err != nil || r == nil || r.RHPPoles != 0 || r.RHPZerosCL != 0 || r.Encirclements != 0 {
			t.Errorf("dt=%g: %v, %v", s.Dt, r, err)
		}
	}
}

func TestNyquistExactIndentKeepsBand(t *testing.T) {
	for _, s := range []*System{
		nyquistLoop(t, []float64{1.9094222003816408, -1.7035580907761484e45, 7.654908327240636e49, 0, .35988531525225864, -341787.5667279031, 0, 0, 2606151158115066.5}, []float64{-3.6955071750455336e-50, -1.0255182392106858e-94, 1.254696812602112e-85}, []float64{-.002489278302309564, -1.1980872582627552e43, 1.0234384907885306e48}, -1.754235526320518e-52, 0),
		nyquistLoop(t, []float64{150012586682258.16, 225531985592101.06, 400163916597557.3, 225531985592098.7, 339069391776114.94, 601614602271453.1, 400163916597557.5, 601614602271454.1, 1067451496492569.8}, []float64{1.2642585689596037e-85, 1.9007121446630424e-85, 3.372454750203522e-85}, []float64{-1.3762745856389431e-204, -1.850993506098823e-204, 2.9379887561308983e-204}, -9.612224499133585e-305, 0),
	} {
		r, err := s.Nyquist([]float64{.25}, 0)
		if !errors.Is(err, ErrAccuracyUnverified) || r == nil || r.RHPPoles != 1 || r.RHPZerosCL != 3 || r.Encirclements != 2 {
			t.Errorf("band poles 1, strict zeros 3: %v, %v", r, err)
		}
	}
}

func TestNyquistExactIndentDisplacement(t *testing.T) {
	for _, tc := range []struct {
		disc      bool
		pole, den int64
		shift     int
		want      bool
	}{
		{false, 3, 8, -2, true}, {false, 1, 4, -2, false}, {false, 1, 8, -2, false},
		{false, 3, 1, 1, true}, {false, 2, 1, 1, false}, {false, 1, 1, 1, false},
		{true, 11, 8, -2, true}, {true, 5, 4, -2, false}, {true, 9, 8, -2, false},
		{true, -11, 8, -2, true}, {true, -5, 4, -2, false}, {true, -9, 8, -2, false},
		{true, 4, 1, 1, true}, {true, 3, 1, 1, false}, {true, 2, 1, 1, false},
	} {
		p := ipoly{big.NewInt(-tc.pole), big.NewInt(tc.den)}
		if got := nyquistBeyond(p, tc.disc, tc.shift, 1); got != tc.want {
			t.Errorf("%+v: %t", tc, got)
		}
	}
}

func TestNyquistExactIndentLimits(t *testing.T) {
	for _, dt := range []float64{0, 1} {
		s := nyquistLoop(t, []float64{-2}, []float64{1}, []float64{1}, -1, dt)
		if _, got, clear, ok := nyquistExplicitProof(s, nil, nyquistBoundary{}, 0, 1, true); !ok || got != 0 || clear {
			t.Errorf("degree loss dt %g: %d %v %v", dt, got, clear, ok)
		}
		s.InputDelay = []float64{1}
		if _, _, _, ok := nyquistExplicitProof(s, nil, nyquistBoundary{}, 0, 0, true); ok {
			t.Errorf("delay dt=%g accepted", dt)
		}
		s.InputDelay = nil
		s.D.Set(0, 0, 0)
		if dt == 0 {
			s.A.Set(0, 0, 1)
		} else {
			s.A.Set(0, 0, 0)
		}
		if _, _, _, ok := nyquistExplicitProof(s, nil, nyquistBoundary{}, 0, 0, true); ok {
			t.Errorf("boundary root dt=%g accepted", dt)
		}
	}
	a := math.Ldexp(1, -25)
	for _, tc := range []struct {
		b             float64
		verify, allow bool
	}{{a, true, false}, {1, true, true}, {1, false, false}} {
		s := nyquistLoop(t, []float64{-1}, []float64{1}, []float64{-1 - tc.b}, 0, 0)
		bd := nyquistBoundary{continuous: true, clusters: []boundaryCluster{{}}}
		_, z, clear, ok := nyquistExplicitProof(s, nil, bd, 0, 1, tc.verify)
		if !ok || z != 1 || clear != tc.allow {
			t.Errorf("%+v: got %d %v %v", tc, z, clear, ok)
		}
	}
}

func checkNyquistRawIndent(t *testing.T, sys *System, rhp int) {
	t.Helper()
	poles, issue, err := nyquistPoles(sys)
	if err != nil || issue != nil {
		t.Fatalf("poles: %v, %v", issue, err)
	}
	bd := classifyNyquistBoundary(poles, func() []float64 { return nyquistPoleErrors(sys, poles) }, true, 0)
	enc, enclosed, _, issue, err := nyquistCount(sys, poles, bd, rhp)
	if err != nil || !errors.Is(issue, ErrAccuracyUnverified) || enc+enclosed+rhp != 1 {
		t.Fatalf("raw contour: N=%d, P=%d, enclosed=%d, issue=%v, err=%v", enc, rhp, enclosed, issue, err)
	}
}

func TestNyquistRetryPoleBand(t *testing.T) {
	for _, tc := range []struct {
		pole  float64
		wantP int
	}{{1.5, 1}, {1 + 0x1p-36, 0}} {
		sys := nyquistLoop(t, []float64{tc.pole}, []float64{1}, []float64{1}, 0, 1)
		p, z, clear, ok := nyquistExplicitProof(sys, nil, nyquistBoundary{}, 0, 0, true)
		if !ok || clear || p != tc.wantP || z != 0 {
			t.Errorf("pole=%g: P=%d Z=%d clear=%t ok=%t", tc.pole, p, z, clear, ok)
		}
	}
}

func TestNyquistDiscreteRecountWinding(t *testing.T) {
	sys := bandLiterals["matched-hid/144-unobs-true"].system(t)
	// Exact open and closed polynomials each have one exterior root.
	// A hidden mode can shift both estimates without changing Z-P.
	for _, tc := range []struct {
		p, z  int
		clear bool
	}{{1, 1, true}, {2, 2, true}, {2, 1, false}, {1, 2, false}} {
		p, z, clear, ok := nyquistExplicitProof(sys, nil, nyquistBoundary{}, tc.p, tc.z, true)
		if !ok || p != 1 || z != 1 || clear != tc.clear {
			t.Errorf("estimate P=%d Z=%d: P=%d Z=%d clear=%t ok=%t", tc.p, tc.z, p, z, clear, ok)
		}
	}
	v, err := sys.Nyquist([]float64{.01, .1, 1, 10}, 0)
	if err != nil || v == nil || v.RHPPoles != 1 || v.RHPZerosCL != 1 || v.Encirclements != 0 {
		t.Fatalf("want P=Z=1 N=0, got %+v, %v", v, err)
	}
}

func TestNyquistContinuousOriginRetry(t *testing.T) {
	check := func(key string, s *System, p, z int, warning bool) {
		t.Helper()
		v, err := s.Nyquist([]float64{.01, .1, 1, 10}, 0)
		if v == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) || (err != nil) != warning ||
			v.RHPPoles != p || v.RHPZerosCL != z || !warning && v.Encirclements != z-p {
			t.Errorf("%s: %v, %v, want P=%d Z=%d warning=%t", key, v, err, p, z, warning)
		}
	}
	{
		// fz/7201|edge. Exact Routh signs for the stored matrices are +--- and +-++.
		s := nyquistLoop(t, []float64{
			276.85800623195223, -2464.9687121590027, -10902.149679591443,
			313.5373373702516, -2791.3352575936738, -12345.25426814842,
			-164.45654341410614, 1464.0653374468209, 6475.057686502648,
		}, []float64{-5.0051381167140826e+176, -5.886989476709685e+175, 4.69018555888506e+176}, []float64{6.234211114291086e+127, 2.4293143037365735e+127, -7.804955052351707e+127}, -2.850948896121186e+304, 0)
		check("fz/7201|edge", s, 1, 2, false)
	}
	{
		// fz/1366|time. Exact Routh signs for the stored matrices are +-+-+++ and +-+-+--.
		s := nyquistLoop(t, []float64{
			5.431836436594889e+180, 3.9835948301682385e+181, 5.137115500912622e+180, -2.020844071268451e+179, -8.012071540073076e+179, -3.0577265582183995e+179,
			-3.962510435484888e+181, 6.226584676129043e+180, 9.990824707511331e+179, 1.7123249082267603e+179, 6.788882071147545e+179, 2.5909094343655606e+179,
			-5.60192964923891e+180, 1.293888039828933e+180, 1.9485534603757157e+179, 2.239218289452005e+178, 8.877823916971109e+178, 3.3881300420334284e+178,
			9.582950078680721e+170, 1.3458961498629086e+172, -9.42724177590192e+172, 3.687588035379517e+172, -1.3145033491463426e+173, -3.5627247289859975e+173,
			6.059871194506601e+170, 8.510904515193307e+171, -5.961407542811916e+172, -1.3514947665608315e+173, 4.968761601008962e+173, 1.392911041674807e+174,
			8.258642142828908e+170, 1.1599011339793208e+172, -8.124451821397701e+172, -3.790244689848902e+173, 1.3270068277874339e+174, 3.7249221621803844e+174,
		}, []float64{-7.738304004484251e+152, 6.209424501907852e+153, 4.095857961834742e+153, -4.018150087900881e+153, -6.2455588453372826e+153, 6.767907374335821e+152}, []float64{1.7413225343652563e+17, -1.8289614725730707e+17, -5.5875420980889016e+16, 2.1902402855176205e+17, -8.574094566550864e+16, -1.635857221784233e+17}, -0.00015070470373336925, 0)
		check("fz/1366|time", s, 4, 5, false)
	}
	{
		// nse-rot/1861|none. Exact Routh signs for the stored matrices are +++-++ and +++--+.
		s := nyquistLoop(t, []float64{
			-235135240147786.8, 195268444887096.47, -59259464933707.58, 428382943707607.9, -224179181634995.38,
			195268444887097.1, -162160999536520.38, 49212119609010.766, -355751316482235.06, 186169968169867.8,
			-59259464933707.87, 49212119609010.79, -14934742159544.314, 107962311454818.27, -56498287303155.1,
			428382943707609.3, -355751316482236.0, 107962311454818.42, -780452757078251.2, 408422564335329.9,
			-224179181634996.97, 186169968169868.25, -56498287303154.69, 408422564335331.5, -213733617500081.72,
		}, []float64{886253426254992.8, -735990607838722.1, 223356157939261.44, -1614627613332002.8, 844958704166089.1}, []float64{1.7044545103450282, 1.5673747222416046, -0.2896586708494927, -1.9946510431303648, 0.02825496251114368}, 0.921672186179334, 0)
		check("nse-rot/1861|none", s, 0, 2, true)
	}
}

func TestNyquistJointIndentCounts(t *testing.T) {
	s := nyquistLoop(t, []float64{1}, []float64{2}, []float64{1}, 0, 0)
	// Feedback moves +1 to -1. At D=1 the closed pole is zero,
	// and at D=-1 the closed polynomial loses its leading term.
	for _, tc := range []struct {
		d    float64
		p, z int
		want bool
	}{
		{0, 1, 0, true}, {0, 0, 0, false}, {0, 1, 1, false},
		{1, 1, 0, false}, {-1, 1, 0, false},
	} {
		s.D.Set(0, 0, tc.d)
		if nyquistStrictMatch(s, tc.p, tc.z) != tc.want {
			t.Errorf("D=%g P=%d Z=%d: want match=%t", tc.d, tc.p, tc.z, tc.want)
		}
	}
	s.A.Set(0, 0, 0)
	s.D.Set(0, 0, 0)
	if nyquistStrictMatch(s, 0, 0) {
		t.Error("strict count accepted an open pole at zero")
	}
}

func TestNyquistJointIndentKeepsBand(t *testing.T) {
	poles := []complex128{.5i, -.5i, 1.25i, -1.25i, 1e10, 0}
	local := classifyNyquistBoundary(poles, func() []float64 { return nil }, true, 0)
	trial := local.originIndent(poles)
	if len(local.clusters) != 3 || len(trial.clusters) != 1 || trial.clusters[0].w0 != 0 || trial.clusters[0].spread != 1.25 {
		t.Fatalf("local %v trial %v", local.clusters, trial.clusters)
	}
	for i, want := range []int{1, 1, 2, 2, -1, 0} {
		if local.cluster[i] != want || trial.cluster[i] != min(want, 0) {
			t.Fatalf("local %v trial %v", local.cluster, trial.cluster)
		}
	}
}
