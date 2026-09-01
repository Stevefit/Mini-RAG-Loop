//
//  RAGViewModel.swift
//  C04_Steve
//
//  Created by Steve on 24/08/26.
//
import Foundation
import NaturalLanguage
import MLXLLM
import MLXLMCommon
import MLXHuggingFace
import HuggingFace
import Tokenizers
internal import Combine

// A source note. `id` must remain stable because it is also the vector key.
struct RAGDocument: Identifiable, Hashable {
    let id: String
    let title: String
    let text: String
}

// A note after retrieval, including a similarity score for display.
struct RetrievedDocument: Identifiable {
    let id = UUID()
    let document: RAGDocument
    let score: Double
}

@MainActor
final class RAGViewModel: ObservableObject {
    // MARK: - UI state

    @Published var query = "What did I learn while building Rebit?"
    @Published var answerWithRAG = ""
    @Published var answerWithoutRAG = ""
    @Published var statusMessage = "Preparing note retrieval."
    @Published var retrievedDocuments: [RetrievedDocument] = []
    @Published var isPreparing = false
    @Published var isLoadingModel = false
    @Published var isGenerating = false
    @Published var isReady = false

    // MARK: - The personal knowledge base

    // Keep the first demo small. Each item is one retrieval unit (a chunk).
    // In a production app, split long documents into many 150–300 word chunks.
    let documents: [RAGDocument] = [
        RAGDocument(
            id: "rebit-habit-loop",
            title: "Rebit — habit loop",
            text: "Rebit is a SwiftUI reading-habit app that helps users set a daily page goal, define rewards, check in with the number of pages they read, and track progress toward a larger milestone. I worked on turning that habit loop into a usable flow: goal setup, reward setting, daily check-ins, progress summaries, milestone feedback, and a congratulations sheet that celebrates streak-style progress while letting users adjust their daily target."
        ),
        RAGDocument(
            id: "rebit-state",
            title: "Rebit — SwiftUI state",
            text: "The most useful thing I learned from Rebit was how much state management matters in SwiftUI: storing reading logs, calculating remaining pages, updating today’s entry instead of duplicating it, and deciding when to show sheets affect the whole experience. I also learned to connect motivation with data using charts, gauges, and milestone messages."
        ),
        RAGDocument(
            id: "jejak-kecil-role",
            title: "Jejak Kecil — team role",
            text: "Jejak Kecil is an iOS app that helps parents record daily moments with their children, reflect on them, review history, complete weekly recaps, and earn badges. I worked as project manager by maintaining the team’s Linear board and reviewing most pull requests while also contributing profile and badge polish."
        ),
        RAGDocument(
            id: "jejak-kecil-swiftui",
            title: "Jejak Kecil — SwiftUI polish",
            text: "In Jejak Kecil, I limited the parent profile name to 44 characters with validation and warning text, centered multiline names, showed the correct Father or Mother avatar in the review toolbar, fixed circular avatar cropping and backgrounds for transparent images, and adjusted locked badge artwork to 50 percent opacity without changing card size. The main SwiftUI lesson was that modifier ordering often controls visual correctness."
        ),
        RAGDocument(
            id: "read-214-gameplay",
            title: "Read at 2:14 AM — gameplay",
            text: "Read at 2:14 AM is an interactive psychological thriller game for iOS built at Apple Developer Academy. The game runs inside a simulated chat interface where the player responds to Alex with Trust, Denial, or Avoidance, and those choices shift a Denial Score that changes the tone, media, and intensity of what happens next."
        ),
        RAGDocument(
            id: "read-214-ai",
            title: "Read at 2:14 AM — AI dialogue",
            text: "My main contribution to Read at 2:14 AM was AI dialogue. I used Apple’s on-device Foundation Models framework to generate dynamic dialogue, wrote the prompts driving Alex’s responses, and handled restarting the model’s context window when it filled up while keeping the core story consistent across the reset. The app used SwiftUI with SpriteKit for glitch and audio effects and GameplayKit for the state machine."
        )
    ]

    // MARK: - Runtime-only state

    private var embeddingModel: NLContextualEmbedding?
    private var documentVectors: [String: [Double]] = [:]
    private var modelContainer: ModelContainer?
    private var generationTask: Task<Void, Never>?
    private var generationWasStopped = false

    var isBusy: Bool {
        isPreparing || isLoadingModel || isGenerating
    }

    var askButtonDisabled: Bool {
        query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || isBusy || !isReady
    }

    // MARK: - Startup: embed the notes

    func prepareRetrieval() async {
        // Do this only once. The vectors stay in memory while the app runs.
        guard !isPreparing, documentVectors.isEmpty else { return }

        isPreparing = true
        statusMessage = "Loading Apple’s text embedding assets."
        defer { isPreparing = false }

        do {
            let model = try await loadEmbeddingModel()
            embeddingModel = model

            var vectors: [String: [Double]] = [:]
            for document in documents {
                vectors[document.id] = try embeddingVector(for: document.text, using: model)
            }

            documentVectors = vectors
            isReady = true
            statusMessage = "Ready: embedded \(vectors.count) note chunks. The Qwen model downloads when you first ask."
        } catch {
            isReady = false
            statusMessage = "Could not prepare embeddings: \(error.localizedDescription)"
        }
    }

    private func loadEmbeddingModel() async throws -> NLContextualEmbedding {
        guard let embedding = NLContextualEmbedding(language: .english) else {
            throw RAGError.embeddingUnavailable
        }

        // On a fresh Mac, NaturalLanguage might need its assets first.
        if !embedding.hasAvailableAssets {
            let result = try await embedding.requestAssets()
            guard result == .available else {
                throw RAGError.embeddingAssetsUnavailable
            }
        }

        try embedding.load()
        return embedding
    }

    // `NLContextualEmbedding` returns one vector per token. Mean pooling turns
    // them into one fixed-size vector representing the complete note or question.
    private func embeddingVector(
        for text: String,
        using model: NLContextualEmbedding
    ) throws -> [Double] {
        let result = try model.embeddingResult(for: text, language: .english)
        var pooled = Array(repeating: 0.0, count: model.dimension)
        var count = 0.0

        result.enumerateTokenVectors(in: text.startIndex..<text.endIndex) { tokenVector, _ in
            for index in pooled.indices {
                pooled[index] += tokenVector[index]
            }
            count += 1
            return true
        }

        guard count > 0 else {
            throw RAGError.emptyEmbedding
        }

        return pooled.map { $0 / count }
    }

    // MARK: - Question: retrieve then generate

    func answerQuestion(useRAG: Bool) async {
        guard !isBusy else { return }

        let cleanQuery = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanQuery.isEmpty else { return }

        do {
            if useRAG {
                answerWithRAG = ""
                retrievedDocuments = []
            } else {
                answerWithoutRAG = ""
            }

            var prompt = cleanQuery
            var systemPrompt = "You are a helpful assistant. Answer the question as best you can."

            if useRAG {
                if !isReady {
                    await prepareRetrieval()
                }

                guard let embeddingModel, isReady else { return }

                statusMessage = "Finding relevant notes."

                let queryVector = try embeddingVector(for: cleanQuery, using: embeddingModel)
                let matches = retrieveMatches(for: queryVector, limit: 2)
                retrievedDocuments = matches

                // A threshold prevents a completely unrelated question from receiving
                // an answer based on a merely ‘least bad’ match. Tune this value using
                // your own test questions; 0.30 is only a starting point.
                guard let bestMatch = matches.first, bestMatch.score >= 0.30 else {
                    answerWithRAG = "I could not find relevant information in the note library."
                    statusMessage = "No source passed the relevance threshold."
                    return
                }

                prompt = makeRAGPrompt(question: cleanQuery, matches: matches)
                systemPrompt = "You are a careful personal-notes assistant. Follow the user’s supplied source-only rules exactly."
            }

            try await ensureQwenIsLoaded()

            statusMessage = useRAG ? "Generating locally with Qwen (RAG)..." : "Generating locally with Qwen (No RAG)..."
            await streamAnswer(prompt: prompt, systemPrompt: systemPrompt, useRAG: useRAG)

            if !generationWasStopped {
                if useRAG {
                    if let bestMatch = retrievedDocuments.first {
                        statusMessage = "Done. Best source: \(bestMatch.document.title)."
                    } else {
                        statusMessage = "Done."
                    }
                } else {
                    statusMessage = "Done (no retrieval)."
                }
            }
        } catch {
            statusMessage = "Failed: \(error.localizedDescription)"
        }
    }

    func runDualComparison() async {
        guard !isBusy else { return }

        let cleanQuery = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanQuery.isEmpty else { return }

        answerWithRAG = ""
        answerWithoutRAG = ""
        retrievedDocuments = []

        statusMessage = "Comparing RAG vs. No-RAG..."

        // 1. Run with RAG
        await answerQuestion(useRAG: true)

        guard !generationWasStopped else { return }

        // 2. Run without RAG
        await answerQuestion(useRAG: false)

        if !generationWasStopped {
            statusMessage = "Comparison completed."
        }
    }

    private func retrieveMatches(
        for queryVector: [Double],
        limit: Int
    ) -> [RetrievedDocument] {
        documents.compactMap { document in
            guard let vector = documentVectors[document.id] else { return nil }
            return RetrievedDocument(
                document: document,
                score: cosineSimilarity(queryVector, vector)
            )
        }
        .sorted { $0.score > $1.score }
        .prefix(limit)
        .map { $0 }
    }

    private func makeRAGPrompt(
        question: String,
        matches: [RetrievedDocument]
    ) -> String {
        let sources = matches.enumerated().map { index, match in
            "[Source \(index + 1): \(match.document.title)]\n\(match.document.text)"
        }
        .joined(separator: "\n\n")

        return """
        Use only the sources below to answer the question.
        Do not use outside knowledge. Do not invent details.
        If the sources do not contain the answer, reply exactly: The notes do not contain that information.
        Answer in at most four sentences and name the source title when useful.

        Sources:
        \(sources)

        Question: \(question)
        """
    }

    // MARK: - MLX / Qwen loading and streaming

    private func ensureQwenIsLoaded() async throws {
        guard modelContainer == nil else { return }

        isLoadingModel = true
        statusMessage = "Downloading and loading Qwen 2.5 1.5B 4-bit. This happens only on the first run."
        defer { isLoadingModel = false }

        // This is the preconfigured MLX Swift entry for:
        // mlx-community/Qwen2.5-1.5B-Instruct-4bit
        // The macro downloads it from Hugging Face, caches it locally, loads its
        // tokenizer, and constructs a thread-safe ModelContainer.
        modelContainer = try await #huggingFaceLoadModelContainer(
            configuration: LLMRegistry.qwen2_5_1_5b
        )
    }

    private func streamAnswer(prompt: String, systemPrompt: String, useRAG: Bool) async {
        guard let modelContainer else {
            statusMessage = "The Qwen model is not loaded."
            return
        }

        isGenerating = true
        generationWasStopped = false
        defer { isGenerating = false }

        let input = UserInput(
            chat: [
                .system(systemPrompt),
                .user(prompt)
            ]
        )

        let parameters = GenerateParameters(
            maxTokens: 220,
            temperature: 0.1,
            topP: 0.9
        )

        generationTask?.cancel()
        generationTask = Task { [weak self] in
            guard let self else { return }

            do {
                let lmInput = try await modelContainer.prepare(input: input)
                let stream = try await modelContainer.generate(
                    input: lmInput,
                    parameters: parameters
                )

                for await event in stream {
                    guard !Task.isCancelled else { return }

                    if case .chunk(let text) = event, !text.isEmpty {
                        if useRAG {
                            self.answerWithRAG += text
                        } else {
                            self.answerWithoutRAG += text
                        }
                    }
                }
            } catch is CancellationError {
                // Stop button cancels intentionally
            } catch {
                self.statusMessage = "Generation failed: \(error.localizedDescription)"
            }
        }
        // Wait for the streaming task so UI state remains correctly disabled.
        await generationTask?.value
    }
        

    func stopGenerating() {
        generationWasStopped = true
        generationTask?.cancel()
        generationTask = nil
        statusMessage = "Generation stopped."
    }
}

// MARK: - Vector math

func cosineSimilarity(_ a: [Double], _ b: [Double]) -> Double {
    guard a.count == b.count, !a.isEmpty else { return 0 }

    let dotProduct = zip(a, b).map(*).reduce(0, +)
    let magnitudeA = sqrt(a.map { $0 * $0 }.reduce(0, +))
    let magnitudeB = sqrt(b.map { $0 * $0 }.reduce(0, +))

    guard magnitudeA > 0, magnitudeB > 0 else { return 0 }
    return dotProduct / (magnitudeA * magnitudeB)
}

enum RAGError: LocalizedError {
    case embeddingUnavailable
    case embeddingAssetsUnavailable
    case emptyEmbedding

    var errorDescription: String? {
        switch self {
        case .embeddingUnavailable:
            return "No English NaturalLanguage embedding model is available on this Mac."
        case .embeddingAssetsUnavailable:
            return "NaturalLanguage could not download its embedding assets."
        case .emptyEmbedding:
            return "The text did not produce any embedding vectors."
        }
    }
}
