// Times the same small training job on any Apple chip, so two chips can be compared.
//
// It builds a language model the shape of SmolLM2 360M or smaller with made-up
// weights, and times LoRA training steps on made-up text. What the model says does
// not matter: the arithmetic is the same as for a real one. It uses Apple's own
// MPSGraph, so nothing has to be downloaded. The times are only for comparing chips
// with each other. The app's own training uses MLX, which is a different program.
import Foundation
import Metal
import MetalPerformanceShadersGraph

struct Shape {
    var name: String
    var layers = 8, width = 960, heads = 15, inner = 2560
    var words = 8192, rank = 8
    var batch = 4, length = 256
}

struct Outcome: Codable {
    var chip: String, system: String, test: String
    var tokensPerStep: Int
    var secondsPerStep: Double     // the middle of the timed steps
    var fastest: Double, slowest: Double
    var tokensPerSecond: Double
    var steps: Int, firstLoss: Float, lastLoss: Float
    var heatBefore: String, heatAfter: String
}

func heat() -> String {
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: return "normal"
    case .fair: return "warm"
    case .serious: return "hot, slowed down"
    case .critical: return "too hot"
    @unknown default: return "unknown"
    }
}

final class TrainingTest {
    let device: MTLDevice, queue: MTLCommandQueue
    init?() {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else { return nil }
        self.device = device
        self.queue = queue
    }

    /// Runs `warm` untimed steps, then steps until `seconds` have passed.
    func run(_ shape: Shape, warm: Int = 5, seconds: Double = 20) -> Outcome {
        let graph = MPSGraph(), s = shape
        let n = [s.batch, s.length].map { NSNumber(value: $0) }
        let half = MPSDataType.float16

        func fixed(_ dims: [Int], _ scale: Double) -> MPSGraphTensor {
            // Made-up weights that training does not change, as LoRA leaves them.
            let shape = dims.map { NSNumber(value: $0) }
            let made = MPSGraphRandomOpDescriptor(distribution: .normal, dataType: .float32)!
            made.mean = 0
            made.standardDeviation = Float(scale)
            let maker = MPSGraph()
            let values = maker.randomTensor(withShape: shape, descriptor: made, seed: dims.reduce(7, +), name: nil)
            let small = maker.cast(values, to: half, name: "small")
            let result = maker.run(with: queue, feeds: [:], targetTensors: [small], targetOperations: nil)[small]!
            var bytes = Data(count: dims.reduce(2, *))
            bytes.withUnsafeMutableBytes { result.mpsndarray().readBytes($0.baseAddress!, strideBytes: nil) }
            return graph.variable(with: bytes, shape: shape, dataType: half, name: nil)
        }
        var trained: [MPSGraphTensor] = []
        func small(_ dims: [Int], _ scale: Float) -> MPSGraphTensor {
            var values = (0..<dims.reduce(1, *)).map { _ in Float.random(in: -scale...scale) }
            let bytes = Data(bytes: &values, count: values.count * 4)
            let tensor = graph.variable(with: bytes, shape: dims.map { NSNumber(value: $0) },
                                        dataType: .float32, name: nil)
            trained.append(tensor)
            return tensor
        }
        func times(_ a: MPSGraphTensor, _ b: MPSGraphTensor) -> MPSGraphTensor {
            graph.matrixMultiplication(primary: a, secondary: b, name: nil)
        }
        /// A fixed layer with a small trained one beside it.
        func layer(_ x: MPSGraphTensor, _ from: Int, _ to: Int, lora: Bool) -> MPSGraphTensor {
            let main = times(x, fixed([from, to], 1 / Double(from).squareRoot()))
            guard lora else { return main }
            let down = graph.cast(small([from, s.rank], 0.01), to: half, name: "down")
            let up = graph.cast(small([s.rank, to], 0.001), to: half, name: "up")
            return graph.addition(main, times(times(x, down), up), name: nil)
        }
        func level(_ x: MPSGraphTensor) -> MPSGraphTensor {
            let full = graph.cast(x, to: .float32, name: "full")
            let size = graph.mean(of: graph.square(with: full, name: nil), axes: [-1], name: nil)
            let scale = graph.reciprocalSquareRoot(
                graph.addition(size, graph.constant(1e-5, dataType: .float32), name: nil), name: nil)
            return graph.cast(graph.multiplication(full, scale, name: nil), to: half, name: "half")
        }
        func heads(_ x: MPSGraphTensor) -> MPSGraphTensor {
            let split = graph.reshape(x, shape: [n[0], n[1], NSNumber(value: s.heads),
                                                 NSNumber(value: s.width / s.heads)], name: nil)
            return graph.transposeTensor(split, dimension: 1, withDimension: 2, name: nil)
        }

        let input = graph.placeholder(shape: n, dataType: .int32, name: "input")
        let answer = graph.placeholder(shape: n, dataType: .int32, name: "answer")
        // Each word may only look at those before it.
        var hide = [Float](repeating: 0, count: s.length * s.length)
        for row in 0..<s.length { for column in (row + 1)..<max(row + 1, s.length) {
            hide[row * s.length + column] = -10_000 } }
        let mask = graph.cast(graph.constant(Data(bytes: &hide, count: hide.count * 4),
                                             shape: [n[1], n[1]], dataType: .float32), to: half, name: "mask")
        let table = fixed([s.words, s.width], 1)
        var x = graph.gather(withUpdatesTensor: table, indicesTensor: input, axis: 0,
                             batchDimensions: 0, name: nil)
        let share = graph.constant(1 / Double(s.width / s.heads).squareRoot(), dataType: half)
        for _ in 0..<s.layers {
            let a = level(x)
            let q = heads(layer(a, s.width, s.width, lora: true))
            let k = heads(layer(a, s.width, s.width, lora: true))
            let v = heads(layer(a, s.width, s.width, lora: true))
            let match = graph.multiplication(
                times(q, graph.transposeTensor(k, dimension: 2, withDimension: 3, name: nil)), share, name: nil)
            let weight = graph.softMax(with: graph.addition(match, mask, name: nil), axis: -1, name: nil)
            let seen = graph.reshape(
                graph.transposeTensor(times(weight, v), dimension: 1, withDimension: 2, name: nil),
                shape: [n[0], n[1], NSNumber(value: s.width)], name: nil)
            x = graph.addition(x, layer(seen, s.width, s.width, lora: true), name: nil)
            let b = level(x)
            let gate = graph.sigmoid(with: layer(b, s.width, s.inner, lora: true), name: nil)
            let wide = graph.multiplication(gate, layer(b, s.width, s.inner, lora: true), name: nil)
            x = graph.addition(x, layer(wide, s.inner, s.width, lora: true), name: nil)
        }
        let scores = graph.cast(times(level(x), graph.transposeTensor(table, dimension: 0, withDimension: 1, name: nil)),
                                to: .float32, name: "scores")
        let truth = graph.oneHot(withIndicesTensor: answer, depth: s.words, axis: 2, dataType: .float32,
                                 onValue: 1, offValue: 0, name: nil)
        let loss = graph.softMaxCrossEntropy(scores, labels: truth, axis: 2, reuctionType: .mean, name: nil)
        let slopes = graph.gradients(of: loss, with: trained, name: nil)
        let rate = graph.constant(0.01, dataType: .float32)
        let updates = trained.map { value in
            graph.assign(value, tensor: graph.subtraction(
                value, graph.multiplication(slopes[value]!, rate, name: nil), name: nil), name: nil) }

        func words(_ seed: Int) -> MPSGraphTensorData {
            var values = (0..<(s.batch * s.length)).map { Int32((($0 + seed) &* 7919) % s.words) }
            return MPSGraphTensorData(device: MPSGraphDevice(mtlDevice: device),
                                      data: Data(bytes: &values, count: values.count * 4),
                                      shape: n, dataType: .int32)
        }
        let feeds = [input: words(0), answer: words(1)]
        func step() -> Float {
            let got = graph.run(with: queue, feeds: feeds, targetTensors: [loss], targetOperations: updates)
            var value: Float = 0
            got[loss]!.mpsndarray().readBytes(&value, strideBytes: nil)
            return value
        }

        let before = heat()
        var first: Float = 0, last: Float = 0, taken: [Double] = []
        for at in 0..<warm { let now = autoreleasepool { step() }; if at == 0 { first = now } }
        let start = Date()
        while Date().timeIntervalSince(start) < seconds || taken.count < 5 {
            let began = DispatchTime.now().uptimeNanoseconds
            last = autoreleasepool { step() }
            taken.append(Double(DispatchTime.now().uptimeNanoseconds - began) / 1e9)
        }
        taken.sort()
        let middle = taken[taken.count / 2], tokens = s.batch * s.length
        let version = ProcessInfo.processInfo.operatingSystemVersionString
        return Outcome(chip: device.name, system: version, test: s.name, tokensPerStep: tokens,
                       secondsPerStep: middle, fastest: taken[0], slowest: taken[taken.count - 1],
                       tokensPerSecond: Double(tokens) / middle, steps: taken.count,
                       firstLoss: first, lastLoss: last, heatBefore: before, heatAfter: heat())
    }
}

let trainingTests = [
    Shape(name: "960 wide, 4 examples of 256"),
    Shape(name: "960 wide, 1 example of 256", batch: 1),
    Shape(name: "960 wide, 2 examples of 512", batch: 2, length: 512),
    Shape(name: "2,048 wide, 2 examples of 256", layers: 4, width: 2048, heads: 32, inner: 8192, batch: 2),
]
