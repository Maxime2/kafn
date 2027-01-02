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
