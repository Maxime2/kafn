package kafn

import (
	"fmt"
	"log"
	"math"
	"strings"
	"sync"

	tabulatedfunction "github.com/Maxime2/tabulated-function"
)

// DefaultSize is the default size for tabulated functions.
const DefaultSize = 1000

var defaultSize = DefaultSize

// SetDefaultSize sets the default size for tabulated functions.
func SetDefaultSize(size int) {
	defaultSize = size
}

// SetSize sets the default size for tabulated functions.
func SetSize(size int) {
	defaultSize = size
}

// Smallest number
const Eps = 1e-16

// Neural is a neural network
type Neural struct {
	Layers     []*Layer
	Config     *Config
	TotalError float64
	initOnce   sync.Once
	ctxPool    sync.Pool
}

// Config defines the network topology, activations, losses etc
type Config struct {
	// Number of inputs
	Inputs int
	// Number of outputs
	Outputs int
	// Loss functions: {LossCrossEntropy, LossBinaryCrossEntropy, LossMeanSquared}
	Loss LossType
	// Error/Loss precision
	LossPrecision int
	// Specifies basis size
	Degree int
	// Specify Synap Tags for the input layer
	InputTags []string
	// Number of training iterations
	Epoch uint32
	// If Smooth() need to be executed before each training iteration
	Smooth bool
	// TrapolationLinear by default
	Trapolation tabulatedfunction.Trapolation
	// Size specifies the size of tabulated functions (default: 1000)
	Size int
	// Sum of weights
	sum_of_weights float64
}

// Context holds transient execution state for forward passes and predictions.
// Using a Context decouples transient activations from Neural/Neuron/Synapse structs,
// enabling thread-safe concurrent evaluation and parallel training.
type Context struct {
	LayerSums   [][]float64 // [layer][neuron]
	TabulatedIn [][]float64 // [outputNeuron][inputNeuron] Out
}

// NewNeural returns a new neural network
func NewNeural(c *Config) *Neural {
	return newNeuralRaw(c, true)
}

// SetSize sets the size of tabulated functions for this configuration.
func (c *Config) SetSize(size int) {
	c.Size = size
}

func newNeuralRaw(c *Config, initPoints bool) *Neural {
	if c == nil {
		c = &Config{}
	}

	if c.InputTags == nil {
		c.InputTags = make([]string, c.Inputs)
		for i := range c.InputTags {
			c.InputTags[i] = fmt.Sprintf("In:%d", i)
		}
	}
	if c.Loss == LossNone {
		c.Loss = LossMeanSquared
	}
	if c.LossPrecision == 0 {
		c.LossPrecision = 4
	}

	if c.Degree == 0 {
		c.Degree = 1
	}

	if c.Degree != 1 {
		log.Fatal("Degree must be 1; or unspecified!")
	}

	if c.Size <= 0 {
		c.Size = defaultSize
	}

	layers := initializeLayersRaw(c, initPoints)

	n := &Neural{
		Layers: layers,
		Config: c,
	}
	n.initPool()
	return n
}

func (n *Neural) initPool() {
	n.initOnce.Do(func() {
		n.ctxPool = sync.Pool{
			New: func() any {
				return n.NewContext()
			},
		}
	})
}

func (n *Neural) getContext() *Context {
	n.initPool()
	return n.ctxPool.Get().(*Context)
}

func (n *Neural) contextMatches(ctx *Context) bool {
	if ctx == nil || len(ctx.LayerSums) != len(n.Layers) {
		return false
	}
	for i, l := range n.Layers {
		if len(ctx.LayerSums[i]) != len(l.Neurons) {
			return false
		}
	}
	if len(n.Layers) > 1 {
		l1 := n.Layers[1]
		l0Len := len(n.Layers[0].Neurons)
		if len(ctx.TabulatedIn) != len(l1.Neurons) {
			return false
		}
		for i := range l1.Neurons {
			if len(ctx.TabulatedIn[i]) != l0Len {
				return false
			}
		}
	}
	return true
}

func (n *Neural) validateForwardInput(input []float64, ctx *Context) error {
	if len(n.Layers) == 0 {
		return fmt.Errorf("network has no layers")
	}
	if len(input) != n.Config.Inputs {
		return fmt.Errorf("invalid input dimension - expected: %d got: %d", n.Config.Inputs, len(input))
	}
	if !n.contextMatches(ctx) {
		return fmt.Errorf("invalid context: nil or mismatched network topology")
	}
	return nil
}

// NewContext creates an isolated execution buffer sized for the network topology.
func (n *Neural) NewContext() *Context {
	ctx := &Context{
		LayerSums: make([][]float64, len(n.Layers)),
	}
	for i, l := range n.Layers {
		ctx.LayerSums[i] = make([]float64, len(l.Neurons))
	}
	if len(n.Layers) > 1 {
		l1 := n.Layers[1]
		ctx.TabulatedIn = make([][]float64, len(l1.Neurons))
		l0Len := len(n.Layers[0].Neurons)
		for i := range l1.Neurons {
			ctx.TabulatedIn[i] = make([]float64, l0Len)
		}
	}
	return ctx
}

func initializeLayersRaw(c *Config, initPoints bool) []*Layer {
	layers := []*Layer{
		NewLayer(0, 2*c.Inputs+1, SynapseTypeAnalytic),
		NewLayer(1, c.Outputs, SynapseTypeTabulated),
	}

	layers[0].CreateInputSynapses(c)
	layers[0].connectInternal(layers[1], c, initPoints)

	return layers
}

// ForwardCtx computes a forward pass using an explicit execution context without mutating node state.
func (n *Neural) ForwardCtx(input []float64, ctx *Context) error {
	if err := n.validateForwardInput(input, ctx); err != nil {
		return err
	}
	l0 := n.Layers[0]
	l0Sums := ctx.LayerSums[0]
	for neuronIdx, neuron := range l0.Neurons {
		var sum float64
		for i, val := range input {
			s := neuron.AnalyticIn[i]
			nw := len(s.Weights)
			var out float64
			if nw == 2 {
				out = s.Weights[0] + s.Weights[1]*val
			} else if nw > 0 {
				out = s.Weights[nw-1]
				for k := nw - 2; k >= 0; k-- {
					out = out*val + s.Weights[k]
				}
			}
			sum += out * s.corr.Value()
		}
		l0Sums[neuronIdx] = sum
	}

	if len(n.Layers) > 1 {
		l1 := n.Layers[1]
		l1Sums := ctx.LayerSums[1]
		for neuronIdx, neuron := range l1.Neurons {
			var sum float64
			tabOut := ctx.TabulatedIn[neuronIdx]
			for i, s := range neuron.TabulatedIn {
				out := s.direct.F(l0Sums[i]) * s.corr.Value()
				tabOut[i] = out
				sum += out
			}
			l1Sums[neuronIdx] = sum
		}
	}
	return nil
}

// ForwardTCtx computes a forward pass with trapolation using an explicit execution context.
func (n *Neural) ForwardTCtx(input []float64, trapolation tabulatedfunction.Trapolation, ctx *Context) error {
	if err := n.validateForwardInput(input, ctx); err != nil {
		return err
	}
	l0 := n.Layers[0]
	l0Sums := ctx.LayerSums[0]
	for neuronIdx, neuron := range l0.Neurons {
		var sum float64
		for i, val := range input {
			s := neuron.AnalyticIn[i]
			nw := len(s.Weights)
			var out float64
			if nw == 2 {
				out = s.Weights[0] + s.Weights[1]*val
			} else if nw > 0 {
				out = s.Weights[nw-1]
				for k := nw - 2; k >= 0; k-- {
					out = out*val + s.Weights[k]
				}
			}
			sum += out * s.corr.Value()
		}
		l0Sums[neuronIdx] = sum
	}

	if len(n.Layers) > 1 {
		l1 := n.Layers[1]
		l1Sums := ctx.LayerSums[1]
		for neuronIdx, neuron := range l1.Neurons {
			var sum float64
			tabOut := ctx.TabulatedIn[neuronIdx]
			for i, s := range neuron.TabulatedIn {
				out := s.direct.Trapolate(l0Sums[i], trapolation) * s.corr.Value()
				tabOut[i] = out
				sum += out
			}
			l1Sums[neuronIdx] = sum
		}
	}
	return nil
}

func (n *Neural) applyContext(ctx *Context) {
	for lIdx, l := range n.Layers {
		sums := ctx.LayerSums[lIdx]
		for nIdx, neuron := range l.Neurons {
			neuron.setSum(sums[nIdx])
		}
	}
	if len(n.Layers) > 1 {
		l0 := n.Layers[0]
		l1 := n.Layers[1]
		for nIdx, neuron := range l1.Neurons {
			tabOut := ctx.TabulatedIn[nIdx]
			for sIdx, s := range neuron.TabulatedIn {
				s.In = l0.Neurons[sIdx].Sum
				s.Out = tabOut[sIdx]
			}
		}
	}
}

// Forward computes a forward pass and synchronizes neuron state
func (n *Neural) Forward(input []float64) error {
	ctx := n.getContext()
	defer n.ctxPool.Put(ctx)
	if err := n.ForwardCtx(input, ctx); err != nil {
		return err
	}
	n.applyContext(ctx)
	return nil
}

// ForwardT computes a forward pass with trapolation and synchronizes neuron state
func (n *Neural) ForwardT(input []float64, trapolation tabulatedfunction.Trapolation) error {
	ctx := n.getContext()
	defer n.ctxPool.Put(ctx)
	if err := n.ForwardTCtx(input, trapolation, ctx); err != nil {
		return err
	}
	n.applyContext(ctx)
	return nil
}

// PredictIntoCtx computes a forward pass with ctx and copies the prediction into out.
func (n *Neural) PredictIntoCtx(input []float64, out []float64, ctx *Context) error {
	if err := n.ForwardCtx(input, ctx); err != nil {
		return err
	}
	outLayerIdx := len(n.Layers) - 1
	outLayerSums := ctx.LayerSums[outLayerIdx]
	if len(out) != len(outLayerSums) {
		return fmt.Errorf("invalid output slice dimension - expected: %d got: %d", len(outLayerSums), len(out))
	}
	copy(out, outLayerSums)
	return nil
}

// PredictInto computes a forward pass and copies the prediction into out.
// PredictInto is thread-safe and reentrant across concurrent goroutines.
func (n *Neural) PredictInto(input []float64, out []float64) error {
	ctx := n.getContext()
	defer n.ctxPool.Put(ctx)
	return n.PredictIntoCtx(input, out, ctx)
}

// Predict computes a forward pass and returns a prediction
// Predict is thread-safe and reentrant across concurrent goroutines.
func (n *Neural) Predict(input []float64) []float64 {
	outLayer := n.Layers[len(n.Layers)-1]
	out := make([]float64, len(outLayer.Neurons))
	if err := n.PredictInto(input, out); err != nil {
		panic(fmt.Sprintf("prediction failed: %v", err))
	}
	return out
}

// TrapolateIntoCtx computes a forward pass with trapolation using ctx and copies prediction into out.
func (n *Neural) TrapolateIntoCtx(input []float64, out []float64, trapolation tabulatedfunction.Trapolation, ctx *Context) error {
	if err := n.ForwardTCtx(input, trapolation, ctx); err != nil {
		return err
	}
	outLayerIdx := len(n.Layers) - 1
	outLayerSums := ctx.LayerSums[outLayerIdx]
	if len(out) != len(outLayerSums) {
		return fmt.Errorf("invalid output slice dimension - expected: %d got: %d", len(outLayerSums), len(out))
	}
	copy(out, outLayerSums)
	return nil
}

// TrapolateInto computes a forward pass with trapolation and copies the prediction into out.
// TrapolateInto is thread-safe and reentrant across concurrent goroutines.
func (n *Neural) TrapolateInto(input []float64, out []float64, trapolation tabulatedfunction.Trapolation) error {
	ctx := n.getContext()
	defer n.ctxPool.Put(ctx)
	return n.TrapolateIntoCtx(input, out, trapolation, ctx)
}

// Trapolate computes a forward pass with trapolation and returns a prediction
// Trapolate is thread-safe and reentrant across concurrent goroutines.
func (n *Neural) Trapolate(input []float64, trapolation tabulatedfunction.Trapolation) []float64 {
	outLayer := n.Layers[len(n.Layers)-1]
	out := make([]float64, len(outLayer.Neurons))
	if err := n.TrapolateInto(input, out, trapolation); err != nil {
		panic(fmt.Sprintf("prediction failed: %v", err))
	}
	return out
}

// NumWeights returns the number of weights in the network
func (n *Neural) NumWeights() (num int) {
	for _, l := range n.Layers {
		for _, neuron := range l.Neurons {
			for _, synapse := range neuron.AnalyticIn {
				num += synapse.Len()
			}
			for _, synapse := range neuron.TabulatedIn {
				num += synapse.Len()
			}
		}
	}
	return
}

func (n *Neural) String() string {
	var sb strings.Builder
	for i, l := range n.Layers {
		if i > 0 {
			sb.WriteByte('\n')
		}
		// Fprint will use the String() method of the Layer if it exists.
		fmt.Fprint(&sb, l)
	}
	return sb.String()
}

// Reset restores network weights and tabulated points without reallocating topology or slice buffers.
func (n *Neural) Reset() {
	c := n.Config
	if c == nil {
		return
	}
	wA := 0.0
	c.sum_of_weights = wA
	if len(n.Layers) > 0 {
		l0 := n.Layers[0]
		for _, neuron := range l0.Neurons {
			neuron.MinSum = math.MaxFloat64
			neuron.MaxSum = -math.MaxFloat64
			neuron.Sum = 0
			neuron.Ideal = 0
			for i, syn := range neuron.AnalyticIn {
				A := 0.5 * math.Log(3.0+math.Log(3.0+math.Log(3.0+float64(i+1)/float64(c.Inputs)))) / float64(2*c.Inputs+1)
				syn.Weights[0] = wA
				syn.Weights[1] = A
				syn.In = 0
				syn.Out = 0
				syn.corr.Reset()
				c.sum_of_weights += wA
				c.sum_of_weights += A
				wA += A + Eps
			}
		}
	}
	if len(n.Layers) > 1 {
		l1 := n.Layers[1]
		for _, neuron := range l1.Neurons {
			neuron.MinSum = math.MaxFloat64
			neuron.MaxSum = -math.MaxFloat64
			neuron.Sum = 0
			neuron.Ideal = 0
			for _, syn := range neuron.TabulatedIn {
				syn.Clear()
				syn.In = 0
				syn.Out = 0
				syn.corr.Reset()
				for i := 0; i < 100; i++ {
					x := Rand.Float64() * c.sum_of_weights
					y := 0.3 + Rand.Float64()*0.4
					syn.AddPoint(x, y, 0)
				}
				syn.AddPoint(0.5, 0.5, 0)
			}
		}
	}
	n.TotalError = 0
}

func TotalError(E []float64) float64 {
	var r float64
	for _, x := range E {
		r += x
	}
	return r
}

func (n *Neural) DrawPS(path_prefix string) {
	for _, l := range n.Layers {
		for y, neuron := range l.Neurons {
			for x, in := range neuron.TabulatedIn {
				path := fmt.Sprintf("%sL-%v-N-%v-In-%v.ps", path_prefix, l.Number, y, x)
				in.DrawPS(path)
			}
		}
	}
}

func (n *Neural) Smooth() {
	bottom := 1

	for a, l := range n.Layers {
		if a < bottom {
			continue
		}

		for _, neuron := range l.Neurons {
			for _, in := range neuron.TabulatedIn {
				in.Smooth()
			}
		}
	}
}

func (n *Neural) Polinate() {
	if len(n.Layers) < 2 {
		return
	}
	l := n.Layers[1] // Target the top layer explicitly
	for y, neuron := range l.Neurons {
		for x, in := range neuron.TabulatedIn {
			for t, p := range l.Neurons {
				if t <= y {
					continue
				}
				in.Polinate(p.TabulatedIn[x])
			}
		}
	}
}

func (n *Neural) Expand(steps int) {
	if len(n.Layers) < 2 {
		return
	}
	l := n.Layers[1] // Target the top layer explicitly
	for _, neuron := range l.Neurons {
		for _, s := range neuron.TabulatedIn {
			s.Expand(steps)
		}
	}
}

func (n *Neural) Check() string {
	if len(n.Layers) == 0 {
		return ""
	}

	var sb strings.Builder
	Layer := n.Layers[0]
	for y, neuron := range Layer.Neurons {
		for t, p := range Layer.Neurons {
			if t <= y {
				continue
			}
			if neuron.MinSum > p.MinSum && neuron.MinSum < p.MaxSum {
				fmt.Fprintf(&sb, "Check %d vs %d: [%v:%v] vs [%v:%v]\n",
					y, t, neuron.MinSum, neuron.MaxSum, p.MinSum, p.MaxSum)
			}
		}
	}

	return sb.String()
}
