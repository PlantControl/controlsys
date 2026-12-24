package controlsys

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"testing"
)

// On these high-pass plants the loop phase at a crossover is positive, so
// the signed margin 180° + ∠L is negative however far L stays from −1. The
// back-off gate read it signed: PD, PID and PIDF on T0/T2 errored at every
// step (FPLHR5), and the PDF least-lead design, crossing at wc itself with
// signed margin ≈ −120°…−160°, was rejected there for every family, so PDF
// errored with "needs phase lag". On a pole-certified loop the gate counts
// 180° − |∠L|. Oracle: closed-loop roots from num/den, and the classical
// margin at every crossover and |S| of the directly evaluated loop.
func TestPidtuneGateClassicalMargin(t *testing.T) {
	t0 := [2]Poly{{-0.04189665061210819, 0.07677735137479592, -0.03510307300396654}, {1, 0.9371514351204928, 0.13383773145948022}}
	t2 := [2]Poly{{0.02168291613348848, -0.040003288616014994, 0.018372574831365913}, {1, 1.0961478669592766, 0.30038125589712455}}
	all := []PidtuneType{PidtunePD, PidtunePDF, PidtunePID, PidtunePIDF}
	for _, c := range []struct {
		num, den Poly
		dt       float64
		fams     []PidtuneType
	}{
		{t0[0], t0[1], 0.0757765515708101, all},
		{t2[0], t2[1], 0.06586027470121651, all},
		{Poly{0.9147921246960318, -0.39502144372826553}, Poly{1, -0.5431690613836653, -0.1892877676898109}, 0.31622446378773106, []PidtuneType{PidtunePDF}},
		{Poly{0.799289620228443, 0}, Poly{1, 1.6124129207235272, 0.6499446539813588}, 0, []PidtuneType{PidtunePDF}},
		{Poly{0.3109408305381509, 0}, Poly{1, 4.675160826318902, 5.1106958875365285}, 0, []PidtuneType{PidtunePDF}},
	} {
		p := pidtuneBackoffPlant(t, c.num, c.den, c.dt, 0)
		wMax := 1e4
		if c.dt > 0 {
			wMax = math.Pi / c.dt
		}
		for _, f := range c.fams {
			name := fmt.Sprintf("%s %v/%v dt=%g", f, c.num, c.den, c.dt)
			pid, err := Pidtune(p, f, 0, nil)
			if err != nil {
				t.Errorf("%s: %v", name, err)
				continue
			}
			if stable, ok := pidtuneOracleStable(t, pid, c.num, c.den, c.dt, 0); !ok || !stable {
				t.Errorf("%s: %+v unstable", name, pid)
				continue
			}
			pms, ms := pidtuneSignedMargins(pidtuneOracleLoop(pid, c.num, c.den, c.dt, 0), 1e-9, wMax)
			if len(pms) == 0 || ms > pidTuningMaxSensitivity {
				t.Errorf("%s: %+v crossovers %v, |S| peak %.3g", name, pid, pms, ms)
			}
			for _, m := range pms {
				if math.Abs(m) < 58.5 {
					t.Errorf("%s: %+v phase margin %.3g° at a crossover", name, pid, m)
				}
			}
		}
	}
}

// pidtuneCheckRobust checks pid on num/den by the independent oracle:
// closed-loop roots, a crossover with every signed margin at least 58.5°,
// and |S| at most msMax on the directly evaluated loop.
func pidtuneCheckRobust(t *testing.T, name string, pid *PID, num, den Poly, dt, msMax float64) {
	t.Helper()
	if stable, ok := pidtuneOracleStable(t, pid, num, den, dt, 0); !ok || !stable {
		t.Errorf("%s: %+v unstable", name, pid)
	}
	hi := 1e6
	if dt > 0 {
		hi = math.Pi / dt
	}
	pms, ms := pidtuneSignedMargins(pidtuneOracleLoop(pid, num, den, dt, 0), 1e-6, hi)
	if len(pms) == 0 || ms > msMax {
		t.Errorf("%s: %+v crossovers %v, |S| %.3g", name, pid, pms, ms)
	}
	for _, m := range pms {
		if math.Abs(m) < 58.5 {
			t.Errorf("%s: %+v margin %.3g°", name, pid, m)
		}
	}
}

// A plant zero strictly inside the stability region, however close to the
// integrator, leaves the closed-loop pole an integral term pairs with it
// strictly stable, and MATLAB pidtune designs there. The reject for a zero
// at the integrator took 1e-6·wc as its radius and caught zeros at −1e-3
// (wc 8669), −1e-7, −1e-5, −1e-8 and z = 1−1e-8 (TFE7I2 review).
func TestPidtuneZeroNearIntegratorDesigns(t *testing.T) {
	all := []PidtuneType{PidtuneI, PidtunePI, PidtunePID, PidtunePIDF}
	for _, c := range []struct {
		num, den Poly
		dt, wc   float64
		fams     []PidtuneType
	}{
		{Poly{0.69687559053705495}.Mul(Poly{1, 1e-3}), Poly{1, 4.403080400780377, 1.6256391362894465}, 0, 0, []PidtuneType{PidtunePI}},
		{Poly{0.11030945862927788}.Mul(Poly{1, 1e-7}), Poly{1, 1.3644905835382877}, 0, 0, []PidtuneType{PidtuneI}},
		{Poly{-0.53434948917407166}.Mul(Poly{1, 1e-5}), Poly{1, 2.5122667807172974, 0.82341538655475466, 0.069695621091596771}, 0, 0, []PidtuneType{PidtunePI}},
		{Poly{2.0875}.Mul(Poly{1, 1e-8}).Mul(Poly{1, 3}), Poly{1, 1}.Mul(Poly{1, 2}).Mul(Poly{1, 0.5}), 0, 0.7335, all},
		{Poly{0.5}.Mul(Poly{1, -(1 - 1e-8)}).Mul(Poly{1, -0.3}), Poly{1, -0.6}.Mul(Poly{1, -0.4}).Mul(Poly{1, 0.2}), 0.1, 0, all},
	} {
		p := pidtuneBackoffPlant(t, c.num, c.den, c.dt, 0)
		for _, f := range c.fams {
			name := fmt.Sprintf("%s %v/%v dt=%g", f, c.num, c.den, c.dt)
			pid, err := Pidtune(p, f, c.wc, nil)
			if err != nil {
				t.Errorf("%s: %v", name, err)
				continue
			}
			pidtuneCheckRobust(t, name, pid, c.num, c.den, c.dt, 4.5)
		}
	}
}

// A PD design clamped short of |L(wc)| = 1 crossed nowhere; the gate, which
// drops wc then, checked no crossover and accepted a loop with |L| ≤ 0.18
// everywhere where the design at the automatic crossover keeps a 60° margin
// (TFE7I2 review). The second plant's placed design (PBXZCH) keeps 60° with
// |S| 3.43, within the gate's pidTuningMaxSensitivity.
func TestPidtunePDBackoffNeedsCrossover(t *testing.T) {
	for _, c := range []struct {
		num, den Poly
		dt       float64
	}{
		{Poly{-0.94546289712921561}, Poly{1, -1.4539218418093962, 0.51962244899907128}, 0.3697375861344023},
		{Poly{0.79755174815541685}, Poly{1, -1.0025664143562638, -0.069075795306954832, 0.16754669270864272, 0.012844162343441125}, 0.2798273375686335},
	} {
		p := pidtuneBackoffPlant(t, c.num, c.den, c.dt, 0)
		name := fmt.Sprintf("%v/%v dt=%g", c.num, c.den, c.dt)
		pid, err := Pidtune(p, PidtunePD, 0, nil)
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		pidtuneCheckRobust(t, name, pid, c.num, c.den, c.dt, pidTuningMaxSensitivity)
	}
}

// A discrete plant with |G| < 1 everywhere and gain rising with frequency
// has no gain crossover and an infinite bandwidth, so the crossover is half
// the slowest pole's natural frequency |ln z|/Dt, capped a decade below
// Nyquist; it scales with 1/Dt. Pidtune's designs there are stable by the
// independent oracle.
func TestPlantCrossoverFreqDiscretePoleFallback(t *testing.T) {
	for _, c := range []struct {
		num, den Poly
		pole     complex128
	}{
		{Poly{0.1, -0.095}, Poly{1, -0.8}, 0.8},
		{Poly{0.1, -0.09}, Poly{1, 0.5}, -0.5},
	} {
		for _, dt := range []float64{0.1, 0.01} {
			p := pidtuneBackoffPlant(t, c.num, c.den, dt, 0)
			want := math.Min(0.5*cmplx.Abs(cmplx.Log(c.pole))/dt, 0.1*math.Pi/dt)
			wc, err := plantCrossoverFreq(p)
			if err != nil || math.Abs(wc-want) > 1e-9*want {
				t.Fatalf("%v/%v dt=%g: crossover %g, %v; want %g", c.num, c.den, dt, wc, err, want)
			}
			for _, f := range []PidtuneType{PidtuneP, PidtuneI, PidtunePI, PidtunePID, PidtunePIDF} {
				pid, err := Pidtune(p, f, 0, nil)
				if err != nil {
					if !errors.Is(err, ErrPIDTuningTargetUnattainable) {
						t.Errorf("%v/%v dt=%g %s: %v", c.num, c.den, dt, f, err)
					}
					continue
				}
				if stable, ok := pidtuneOracleStable(t, pid, c.num, c.den, dt, 0); ok && !stable {
					t.Errorf("%v/%v dt=%g %s: %+v unstable", c.num, c.den, dt, f, pid)
				}
			}
		}
	}
}
