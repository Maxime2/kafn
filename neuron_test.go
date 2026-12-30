package kafn

import (
	"math"
	"testing"

	tabulatedfunction "github.com/Maxime2/tabulated-function"
	"github.com/stretchr/testify/assert"
)

func Test_Synapse_Fire(t *testing.T) {
	s := &SynapseAnalytic{
		Weights: []float64{277.9848903746018,
			-46.494014333557395,
			-52.90141723171177,
			-53.09001803405063,
			-53.10138885017573,
			-53.10279737262996,
			-53.10308684399308,
			-53.10317433993435},
		In:  7.9556310898783e-14,
		Out: 0,
		Tag: "test",
	}
	s.Fire(7.9556310898783e-14)
	assert.InEpsilon(t, 277.984890374598, s.Out, 0.0000001)
}

func Test_SynapseAnalytic_Full(t *testing.T) {
	parentNeuron := NewNeuron()
	syn := NewSynapseAnalytic(parentNeuron, 1, []float64{1.5, 2.0}, "test-analytic")

	assert.Equal(t, "test-analytic", syn.GetTag())
	syn.SetTag("new-tag")
	assert.Equal(t, "new-tag", syn.GetTag())

	assert.Equal(t, parentNeuron, syn.GetUp())
	assert.Equal(t, 2, syn.Len())

	// Weights
	syn.SetWeight(0, 3.0)
	assert.Equal(t, 3.0, syn.GetWeight(0))
	syn.SetWeights([]float64{1.0, 2.0})
	assert.Equal(t, []float64{1.0, 2.0}, syn.GetWeights())

	// Fire and FireT
	syn.Fire(2.0) // 1.0 + 2.0*2.0 = 5.0
	assert.Equal(t, 2.0, syn.GetIn())
	assert.Equal(t, 5.0, syn.GetOut())
	syn.FireT(3.0, tabulatedfunction.TrapolationLinear)
	assert.Equal(t, 7.0, syn.GetOut())

	// String methods
	assert.NotEmpty(t, syn.String())
	assert.NotEmpty(t, syn.WeightsString())
}

func Test_SynapseTabulated_Full(t *testing.T) {
	parentNeuron := NewNeuron()
	config := &Config{Trapolation: tabulatedfunction.TrapolationLinear, sum_of_weights: 1.0}
	syn := NewSynapseTabulated(config, parentNeuron, "test-tab")

	assert.Equal(t, "test-tab", syn.GetTag())
	syn.SetTag("tab-tag")
	assert.Equal(t, "tab-tag", syn.GetTag())
	assert.Equal(t, parentNeuron, syn.GetUp())

	// Negative Y support in AddPoint (unclamped)
	syn.AddPoint(0.5, -1.0, 0)
	assert.NotEmpty(t, syn.String())
	assert.Equal(t, "[tabulated]", syn.WeightsString())

	// Fire and FireT
	syn.Fire(0.5)
	syn.FireT(0.5, tabulatedfunction.TrapolationLinear)
	assert.NotPanics(t, func() {
		_ = syn.Trapolate(0.5, tabulatedfunction.TrapolationLinear)
		syn.Epoch(1)
		syn.Smooth()
	})
}

func Test_SynapseTabulated_NegativeY(t *testing.T) {
	parentNeuron := NewNeuron()
	config := &Config{Trapolation: tabulatedfunction.TrapolationLinear, sum_of_weights: 1.0}
	syn := NewSynapseTabulated(config, parentNeuron, "test-neg")
	syn.Clear()

	syn.AddPoint(0.2, -1.5, 0)
	syn.AddPoint(0.8, 0.5, 0)

	assert.Equal(t, 2, syn.Len())
	x, y := syn.GetPoint(0)
	assert.Equal(t, 0.2, x)
	assert.Equal(t, -1.5, y)

	syn.Fire(0.2)
	assert.Equal(t, -1.5, syn.GetOut())
}

func Test_SynapseTabulated_AddPoint_EdgeCases(t *testing.T) {
	parentNeuron := NewNeuron()
	config := &Config{Trapolation: tabulatedfunction.TrapolationLinear, sum_of_weights: 1.0}
	syn := NewSynapseTabulated(config, parentNeuron, "test-edge")
	syn.Clear()

	// NaN x should be ignored without inserting a point
	syn.AddPoint(math.NaN(), 1.0, 0)
	assert.Equal(t, 0, syn.Len())

	// Large same-sign values should average without overflowing to +Inf or -Inf
	syn.AddPoint(1.0, math.MaxFloat64, 0)
	syn.AddPoint(1.0, math.MaxFloat64*0.5, 0)
	_, y := syn.GetPoint(0)
	assert.False(t, math.IsInf(y, 0))
	assert.InEpsilon(t, math.MaxFloat64*0.75, y, 1e-15)

	syn.AddPoint(2.0, -math.MaxFloat64, 0)
	syn.AddPoint(2.0, -math.MaxFloat64*0.5, 0)
	_, yNeg := syn.GetPoint(1)
	assert.False(t, math.IsInf(yNeg, 0))
	assert.InEpsilon(t, -math.MaxFloat64*0.75, yNeg, 1e-15)

	// Opposite-sign extreme values should not overflow either
	syn.AddPoint(3.0, -math.MaxFloat64, 0)
	syn.AddPoint(3.0, math.MaxFloat64, 0)
	_, yZero := syn.GetPoint(2)
	assert.Equal(t, 0.0, yZero)
}

func Test_Neuron_NanTolerance(t *testing.T) {
	n := NewNeuron()
	// NaN and Inf should be sanitized after summation with a log warning
	n.setSum(math.NaN())
	assert.Equal(t, 0.0, n.Sum)
	n.setSum(math.Inf(1))
	assert.Equal(t, 0.0, n.Sum)
}

func Test_OnlineCorrelation(t *testing.T) {
	var c OnlineCorrelation
	// Default before 2 observations
	assert.Equal(t, 1.0, c.Value())
	assert.Equal(t, 1.0, c.Update(1.0, 2.0))

	// Non-finite samples are ignored
	assert.Equal(t, 1.0, c.Update(math.NaN(), 3.0))
	assert.Equal(t, 1.0, c.Update(2.0, math.Inf(1)))
	assert.Equal(t, int64(1), c.Count)

	// Zero variance defaults to 1.0
	assert.Equal(t, 1.0, c.Update(1.0, 5.0))

	// Compare exact online Welford correlation against offline Pearson calculation
	xs := []float64{1, 2, 3, 4, 5, 6}
	ys := []float64{2.5, 1.0, 4.0, 3.5, 6.0, 5.5}
	c.Reset()
	assert.Equal(t, int64(0), c.Count)
	for i := range xs {
		c.Update(xs[i], ys[i])
	}

	var sumX, sumY float64
	for i := range xs {
		sumX += xs[i]
		sumY += ys[i]
	}
	meanX := sumX / float64(len(xs))
	meanY := sumY / float64(len(ys))
	var cov, varX, varY float64
	for i := range xs {
		dx := xs[i] - meanX
		dy := ys[i] - meanY
		cov += dx * dy
		varX += dx * dx
		varY += dy * dy
	}
	want := cov / math.Sqrt(varX*varY)
	assert.InDelta(t, want, c.Value(), 1e-12)
	wantScale := math.Copysign(0.1+0.9*math.Abs(want), want)
	assert.InDelta(t, wantScale, c.Scale(), 1e-12)

	// Negative zero should return +0.1 rather than -0.1
	cNegZero := OnlineCorrelation{Count: 2, M2X: 1, M2Y: 1, Corr: math.Copysign(0, -1)}
	assert.Equal(t, 0.1, cNegZero.Scale())
}

func Test_Synapse_CorrelationScaling(t *testing.T) {
	// Analytic synapse: Refire/Fire do NOT update correlation; UpdateCorrelation does.
	sa := NewSynapseAnalytic(NewNeuron(), 1, []float64{10, -2}, "neg-analytic")
	assert.Equal(t, 1.0, sa.Correlation())
	sa.Fire(1.0) // raw = 8, scale = 1.0 -> Out = 8
	assert.Equal(t, 8.0, sa.GetOut())
	sa.Fire(2.0) // raw = 6, corr still unchanged (1.0) -> Out = 6
	assert.Equal(t, 1.0, sa.Correlation())
	assert.Equal(t, 6.0, sa.GetOut())

	// Update correlation with uncorrelated expected outputs (r = 0) -> scale = 0.1
	sa.UpdateCorrelation(1.0, 1.0)
	sa.UpdateCorrelation(2.0, 0.0)
	sa.UpdateCorrelation(3.0, 1.0)
	assert.InDelta(t, 0.0, sa.Correlation(), 1e-12)
	assert.InDelta(t, 0.1, sa.corr.Scale(), 1e-12)
	sa.Fire(2.0) // raw = 6.0
	assert.Equal(t, 6.0, sa.GetOut())

	// Tabulated synapse: same contract — correlation comes from expected outputs during training.
	st := NewSynapseTabulated(&Config{Trapolation: tabulatedfunction.TrapolationLinear, sum_of_weights: 1.0}, NewNeuron(), "neg-tab")
	st.Clear()
	st.AddPoint(0.2, 5.0, 0)
	st.AddPoint(0.8, 1.0, 0)
	st.Fire(0.2) // raw = 5.0, scale = 1.0 -> Out = 5.0
	assert.Equal(t, 5.0, st.GetOut())
	st.FireT(0.8, tabulatedfunction.TrapolationLinear) // raw = 1.0, corr unchanged -> Out = 1.0
	assert.Equal(t, 1.0, st.Correlation())
	assert.Equal(t, 1.0, st.GetOut())

	// Negative r = -1.0 -> scale = -(0.1 + 0.9*|-1.0|) = -1.0
	st.UpdateCorrelation(0.2, 5.0)
	st.UpdateCorrelation(0.8, 1.0)
	assert.InDelta(t, -1.0, st.Correlation(), 1e-12)
	assert.InDelta(t, -1.0, st.corr.Scale(), 1e-12)
	st.FireT(0.8, tabulatedfunction.TrapolationLinear) // raw = 1.0
	assert.InDelta(t, 1.0, st.GetOut(), 1e-12)

	// Uncorrelated r = 0.0 -> scale = 0.1
	st.corr.Reset()
	st.UpdateCorrelation(1.0, 1.0)
	st.UpdateCorrelation(2.0, 0.0)
	st.UpdateCorrelation(3.0, 1.0)
	assert.InDelta(t, 0.0, st.Correlation(), 1e-12)
	assert.InDelta(t, 0.1, st.corr.Scale(), 1e-12)
	st.Fire(0.2) // raw = 5.0
	assert.InDelta(t, 5.0, st.GetOut(), 1e-12)
}

func Test_Neural_ForwardCtx_AppliesCorrelationReadOnly(t *testing.T) {
	Rand.Seed(0)
	n := NewNeural(&Config{Inputs: 1, Outputs: 1})
	// Prime an uncorrelated state (r = 0 -> scale = 0.1) on the first analytic synapse
	s0 := n.Layers[0].Neurons[0].AnalyticIn[0]
	s0.corr.Update(1.0, 1.0)
	s0.corr.Update(2.0, 0.0)
	s0.corr.Update(3.0, 1.0) // r = 0.0 -> scale = 0.1
	countBefore := s0.corr.Count

	base := NewNeural(&Config{Inputs: 1, Outputs: 1})
	// Copy weights without correlation onto base for comparison
	for lIdx, l := range n.Layers {
		for nIdx, nr := range l.Neurons {
			for sIdx, s := range nr.AnalyticIn {
				copy(base.Layers[lIdx].Neurons[nIdx].AnalyticIn[sIdx].Weights, s.Weights)
			}
			for sIdx, s := range nr.TabulatedIn {
				base.Layers[lIdx].Neurons[nIdx].TabulatedIn[sIdx].FromDump(s.Dump())
			}
		}
	}

	outCorr := n.Predict([]float64{0.5})
	assert.Equal(t, countBefore, s0.corr.Count, "Predict/ForwardCtx must not mutate correlation state")
	assert.Equal(t, base.Predict([]float64{0.5}), outCorr)

	n.Reset()
	assert.Equal(t, int64(0), s0.corr.Count)
	assert.Equal(t, 1.0, s0.Correlation())
}
