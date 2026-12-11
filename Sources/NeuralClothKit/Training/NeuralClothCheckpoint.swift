import Foundation

// MARK: - .nclothcheckpoint file
// "NCCK" | UInt32 version | UInt32 header bytes | JSON header | float32 tensors (little-endian) in `header.tensors` order.
// The tensors are every graph variable of the trainer: the static MLP, the basis, the GRU and head, each one's Adam
// moments (`<name>.m`, `<name>.v`) and both phases' Adam beta powers (`s.beta1Power`, ...). Together with the phase,
// the completed step, the sampler state and the feature normalisation, that is the whole training state: a resumed run
// draws the same batches and applies the same updates as one that never stopped.

/// Saved training state. A checkpoint resumes on the same project (same garment, network shape and seed); step counts
/// may change between runs, anything else makes the resumed trajectory differ from an uninterrupted one.
public struct NeuralClothCheckpoint: Sendable, Equatable {
    public static let schema = "neural-cloth-checkpoint/1"
    public static let magic: [UInt8] = Array("NCCK".utf8)
    public static let version: UInt32 = 1
    public static let fileExtension = "nclothcheckpoint"

    public struct Tensor: Codable, Sendable, Equatable { public var name: String; public var shape: [Int] }
    public struct Header: Codable, Sendable, Equatable {
        public var schema = NeuralClothCheckpoint.schema
        public var projectName: String
        /// Garment identity (`ClothProvenance.topology`): a checkpoint never resumes on another garment.
        public var topologyIdentity: String
        /// Digest of the project as trained, for information (step changes alter it but still resume).
        public var trainingSHA256: String
        public var training: TrainingConfiguration
        /// Phase and steps completed in it. Phase `dynamic` with step 0 means the static phase finished.
        public var phase: TrainingPhase
        public var step: Int
        /// The batch sampler's SplitMix64 state before the next batch, hex (JSON numbers lose 64-bit integers).
        public var samplerState: String
        public var featureMean: [Float], featureScale: [Float]
        public var tensors: [Tensor]
        /// Every progress report so far, so a resumed run (and `train_status`) sees the whole curve.
        public var reports: [TrainingProgress]
        public var savedAt: String
        public var contactGeneration: Int? = nil
        /// Steps completed over both phases.
        public var completedSteps: Int { phase == .statics ? step : training.staticSteps + step }
        public var totalSteps: Int { training.staticSteps + training.dynamicSteps }
    }

    public var header: Header
    /// One flat array per `header.tensors` entry.
    public var tensors: [[Float]]

    public init(header: Header, tensors: [[Float]]) { self.header = header; self.tensors = tensors }

    public var sampler: UInt64? { UInt64(header.samplerState, radix: 16) }
    public func tensor(named name: String) -> [Float]? { header.tensors.firstIndex { $0.name == name }.map { tensors[$0] } }

    static func encoder() -> JSONEncoder {
        let e = JSONEncoder(); e.outputFormatting = [.sortedKeys]
        // A report can carry a non-finite validation energy; JSON has no NaN, so spell it.
        e.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        return e
    }
    static func decoder() -> JSONDecoder {
        let d = JSONDecoder()
        d.nonConformingFloatDecodingStrategy = .convertFromString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        return d
    }

    public func encoded() throws -> Data {
        guard header.tensors.count == tensors.count,
              zip(header.tensors, tensors).allSatisfy({ $0.shape.reduce(1, *) == $1.count }) else {
            throw ClothProjectError.io("checkpoint tensors disagree with their header")
        }
        let json = try Self.encoder().encode(header)
        var data = Data(capacity: 12 + json.count + 4 * tensors.reduce(0) { $0 + $1.count })   // one allocation
        data.append(contentsOf: Self.magic)
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        u32(Self.version); u32(UInt32(json.count)); data.append(json)
        for t in tensors { t.withUnsafeBytes { data.append(contentsOf: $0) } }
        return data
    }

    public init(data: Data) throws {
        var cursor = 0
        func take(_ n: Int) throws -> Data {
            guard n >= 0, cursor + n <= data.count else { throw ClothProjectError.io("checkpoint file truncated") }
            defer { cursor += n }; return data.subdata(in: cursor..<cursor + n)
        }
        func u32() throws -> UInt32 { try take(4).withUnsafeBytes { UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self)) } }
        guard Array(try take(4)) == Self.magic else { throw ClothProjectError.io("not a .nclothcheckpoint file") }
        guard try u32() == Self.version else { throw ClothProjectError.io("unsupported .nclothcheckpoint version") }
        let header = try Self.decoder().decode(Header.self, from: try take(Int(try u32())))
        guard header.schema == Self.schema, UInt64(header.samplerState, radix: 16) != nil, header.step >= 0,
              header.featureMean.count == header.featureScale.count,
              header.tensors.allSatisfy({ !$0.shape.isEmpty && $0.shape.allSatisfy { $0 > 0 } }) else {
            throw ClothProjectError.io("checkpoint header is inconsistent")
        }
        // Straight from the file's bytes into each array: one copy per tensor (memcpy handles any alignment).
        var tensors: [[Float]] = []
        tensors.reserveCapacity(header.tensors.count)
        for t in header.tensors {
            let count = t.shape.reduce(1, *), bytes = 4 * count
            guard bytes >= 0, cursor + bytes <= data.count else { throw ClothProjectError.io("checkpoint file truncated") }
            let start = cursor
            tensors.append(data.withUnsafeBytes { raw in
                [Float](unsafeUninitializedCapacity: count) { buffer, initialized in
                    if count > 0 { UnsafeMutableRawPointer(buffer.baseAddress!).copyMemory(from: raw.baseAddress! + start, byteCount: bytes) }
                    initialized = count
                }
            })
            cursor += bytes
        }
        guard cursor == data.count else { throw ClothProjectError.io("checkpoint file has trailing bytes") }
        self.init(header: header, tensors: tensors)
    }

    public init(contentsOf url: URL) throws { try self.init(data: try Data(contentsOf: url)) }
    /// Atomic, so an interrupted save never leaves a torn checkpoint behind.
    public func write(to url: URL) throws { try encoded().write(to: url, options: .atomic) }
}
