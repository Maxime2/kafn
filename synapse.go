package kafn

import (
	"fmt"
	"math"

	tabulatedfunction "github.com/Maxime2/tabulated-function"
)

type SynapseType int

const (
	// SynapseAnalytic is an analytical function
	SynapseTypeAnalytic SynapseType = 0
	// SynapseTabulated is a tabulated function
	SynapseTypeTabulated SynapseType = 1
)

func (st SynapseType) String() string {
	switch st {
	case SynapseTypeAnalytic:
		return "Analytic"
	case SynapseTypeTabulated:
		return "Tabulated"
	default:
		return fmt.Sprintf("SynapseType(%d)", st)
	}
}

type SynapseTabulated struct {
	direct  *tabulatedfunction.TabulatedFunction
	Up      *Neuron
	In, Out float64
	Tag     string
}

func initSynapseTabulated(syn *SynapseTabulated, c *Config, up *Neuron, tag string, initPoints bool) {
	direct := tabulatedfunction.New()
	direct.SetOrder(1)
	size := defaultSize
	if c != nil && c.Size > 0 {
		size = c.Size
	}
	direct.SetSize(size)
	var maxWeight float64
	if c != nil {
		direct.SetTrapolation(c.Trapolation)
		if c.LossPrecision > 0 {
			direct.SetPrecision(c.LossPrecision)
		}
		maxWeight = c.sum_of_weights
	} else {
		maxWeight = 1.0
	}
	syn.direct = direct
	syn.In = 0
	syn.Out = 0
	syn.Tag = tag
	syn.Up = up
	if initPoints {
		// Initialize with 100 random points.
		for i := 0; i < 100; i++ {
			x := Rand.Float64() * maxWeight
			y := 0.3 + Rand.Float64()*0.4
			syn.AddPoint(x, y, 0)
		}
	}
}

// NewSynapseTabulated returns a tabulated function synapse preset with specific tag
func NewSynapseTabulated(c *Config, up *Neuron, tag string) *SynapseTabulated {
	syn := &SynapseTabulated{}
	initSynapseTabulated(syn, c, up, tag, true)
	return syn
}

func (s *SynapseTabulated) String() string {
	return fmt.Sprintf("Tag: %v; In: %v; Out: %v; %v",
		s.Tag, s.In, s.Out, s.direct.String())
}

func (s *SynapseTabulated) WeightsString() string {
	return "[tabulated]"
}

func (s *SynapseTabulated) Refire() {
	s.Out = s.direct.F(s.In)
}

func (s *SynapseTabulated) RefireT(trapolation tabulatedfunction.Trapolation) {
	s.Out = s.direct.Trapolate(s.In, trapolation)
}

func (s *SynapseTabulated) Fire(value float64) {
	s.In = value
	s.Refire()
}

func (s *SynapseTabulated) FireT(value float64, trapolation tabulatedfunction.Trapolation) {
	s.In = value
	s.RefireT(trapolation)
}

func (s *SynapseTabulated) SetTag(tag string) {
	s.Tag = tag
}

func (s *SynapseTabulated) GetTag() string {
	return s.Tag
}

func (s *SynapseTabulated) Epoch(epoch uint32) {
	s.direct.Epoch(epoch)
}

func (s *SynapseTabulated) Clear() {
	s.direct.Clear()
}

func (s *SynapseTabulated) GetIn() float64 {
	return s.In
}

func (s *SynapseTabulated) GetOut() float64 {
	return s.Out
}

func (s *SynapseTabulated) Len() int {
	return s.direct.GetNdots()
}

func (s *SynapseTabulated) GetUp() *Neuron {
	return s.Up
}

func (s *SynapseTabulated) AddPoint(x, y float64, it uint32) {
	if math.IsNaN(x) {
		return
	}
	yOld := s.direct.AddPoint(x, y, it)
	if !math.IsNaN(y) && !math.IsNaN(yOld) && yOld != y {
		var avg float64
		if (yOld < 0) != (y < 0) {
			avg = (yOld + y) * 0.5
		} else {
			avg = yOld + (y-yOld)*0.5
		}
		s.direct.AddPoint(x, avg, it)
	}
}

func (s *SynapseTabulated) roundX(x float64) float64 {
	p := s.direct.Precision
	if p < 0 || p > 308 || math.IsNaN(x) || math.IsInf(x, 0) {
		return x
	}
	if p == 0 {
		r := math.Round(x)
		if r == 0 {
			return 0
		}
		return r
	}
	scale := math.Pow10(p)
	scaled := x * scale
	if math.IsInf(scaled, 0) {
		return x
	}
	r := math.Round(scaled) / scale
	if r == 0 {
		return 0
	}
	return r
}

func (s *SynapseTabulated) Trapolate(x float64, trapolation tabulatedfunction.Trapolation) float64 {
	return s.direct.Trapolate(x, trapolation)
}

// GetPoint() returns n-th point in Tabulated activation
func (s *SynapseTabulated) GetPoint(i int) (float64, float64) {
	return s.direct.X[i], s.direct.Y[i]
}

func (s *SynapseTabulated) DrawPS(path string) {
	s.direct.DrawPS(path)
}

func (s *SynapseTabulated) Smooth() {
	s.direct.Smooth()
}

func (s *SynapseTabulated) SetSize(size int) {
	s.direct.SetSize(size)
}

// Dump returns a serializable dump of the underlying tabulated function.
func (s *SynapseTabulated) Dump() *tabulatedfunction.Dump {
	return s.direct.Dump()
}

// FromDump restores the underlying tabulated function from a dump.
func (s *SynapseTabulated) FromDump(d *tabulatedfunction.Dump) {
	s.direct.FromDump(d)
}

func (s *SynapseTabulated) Polinate(m *SynapseTabulated) {
	sLen := s.Len()
	sPoints := make([]Point, sLen)
	for i := 0; i < sLen; i++ {
		sPoints[i].X, sPoints[i].Y = s.GetPoint(i)
	}

	mLen := m.Len()
	for i := 0; i < mLen; i++ {
		X, Y := m.GetPoint(i)
		s.AddPoint(X, Y, 0 /* epoch */)
	}
	for i := 0; i < sLen; i++ {
		m.AddPoint(sPoints[i].X, sPoints[i].Y, 0 /* epoch */)
	}
}

func (s *SynapseTabulated) Expand(n int) {
	s.direct.Expand(n)
}

type SynapseAnalytic struct {
	Weights []float64
	Up      *Neuron
	In, Out float64
	Tag     string
}

// NewSynapseAnalytic returns a synapse with the weigths preset with specified initializer
// and marked with specified tag
func NewSynapseAnalytic(up *Neuron, degree int, init_weights []float64, tag string) *SynapseAnalytic {
	var weights = make([]float64, degree+1)

	copy(weights, init_weights)

	return &SynapseAnalytic{
		Weights: weights,
		In:      0,
		Out:     0,
		Tag:     tag,
		Up:      up,
	}
}

func (s *SynapseAnalytic) String() string {
	return fmt.Sprintf("Tag: %v; In: %v; Out: %v; Weights: %v",
		s.Tag, s.In, s.Out, s.Weights)
}

func (s *SynapseAnalytic) WeightsString() string {
	return fmt.Sprintf("%v", s.Weights)
}

func (s *SynapseAnalytic) Refire() {
	n := len(s.Weights)
	if n == 2 {
		s.Out = s.Weights[0] + s.Weights[1]*s.In
		return
	}
	if n == 0 {
		s.Out = 0
		return
	}
	out := s.Weights[n-1]
	for k := n - 2; k >= 0; k-- {
		out = out*s.In + s.Weights[k]
	}
	s.Out = out
}

func (s *SynapseAnalytic) Fire(value float64) {
	s.In = value
	s.Refire()
}

func (s *SynapseAnalytic) FireT(value float64, trapolation tabulatedfunction.Trapolation) {
	s.In = value
	s.Refire()
}

func (s *SynapseAnalytic) SetTag(tag string) {
	s.Tag = tag
}
func (s *SynapseAnalytic) GetTag() string {
	return s.Tag
}

func (s *SynapseAnalytic) SetWeight(k int, weight float64) {
	s.Weights[k] = weight
}

func (s *SynapseAnalytic) GetWeight(k int) float64 {
	return s.Weights[k]
}

func (s *SynapseAnalytic) GetIn() float64 {
	return s.In
}

func (s *SynapseAnalytic) GetOut() float64 {
	return s.Out
}

func (s *SynapseAnalytic) Len() int {
	return len(s.Weights)
}

func (s *SynapseAnalytic) SetWeights(w []float64) {
	s.Weights = w
}

func (s *SynapseAnalytic) GetWeights() []float64 {
	return s.Weights
}

func (s *SynapseAnalytic) GetUp() *Neuron {
	return s.Up
}
