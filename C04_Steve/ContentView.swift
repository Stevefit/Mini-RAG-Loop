import SwiftUI

struct ContentView: View {
    @StateObject private var viewModel = RAGViewModel()

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    querySection
                    statusSection
                    retrievedSourcesSection
                    answerSection
                    noteLibrarySection
                }
                .padding()
                .frame(maxWidth: 860, alignment: .leading)
            }
            .navigationTitle("Personal RAG — Local Qwen")
            .task {
                // Prepare note vectors in the background as the screen appears.
                await viewModel.prepareRetrieval()
            }
        }
    }

    private var querySection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Ask your notes")
                .font(.title2.bold())

            Text("Compares the local Qwen model's answer with and without retrieval.")
                .font(.callout)
                .foregroundStyle(.secondary)

            HStack(alignment: .bottom, spacing: 12) {
                TextField(
                    "Example: What did I learn while building Rebit?",
                    text: $viewModel.query,
                    axis: .vertical
                )
                .textFieldStyle(.roundedBorder)
                .lineLimit(1...4)
                .disabled(viewModel.isBusy)

                Button {
                    Task { await viewModel.runDualComparison() }
                } label: {
                    Label("Compare", systemImage: "arrow.left.arrow.right")
                }
                .buttonStyle(.borderedProminent)
                .disabled(viewModel.query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || viewModel.isBusy || !viewModel.isReady)
            }

            if viewModel.isGenerating {
                Button(role: .cancel) {
                    viewModel.stopGenerating()
                } label: {
                    Label("Stop generating", systemImage: "stop.fill")
                }
            }
        }
    }

    private var answerSection: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 8) {
                Text("Without retrieval")
                    .font(.headline)
                    .foregroundStyle(.orange)

                Text(viewModel.answerWithoutRAG.isEmpty ? "—" : viewModel.answerWithoutRAG)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
                    .padding(12)
                    .background(.orange.opacity(0.1), in: RoundedRectangle(cornerRadius: 10))
            }

            VStack(alignment: .leading, spacing: 8) {
                Text("With RAG")
                    .font(.headline)
                    .foregroundStyle(.green)

                Text(viewModel.answerWithRAG.isEmpty ? "—" : viewModel.answerWithRAG)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
                    .padding(12)
                    .background(.green.opacity(0.1), in: RoundedRectangle(cornerRadius: 10))
            }
        }
    }
    private var statusSection: some View {
        HStack(spacing: 10) {
            if viewModel.isBusy {
                ProgressView()
            } else {
                Image(systemName: viewModel.isReady ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                    .foregroundStyle(viewModel.isReady ? .green : .orange)
            }

            Text(viewModel.statusMessage)
                .font(.callout)
                .foregroundStyle(.secondary)
        }
        .padding(.vertical, 4)
    }

    private var retrievedSourcesSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Retrieved sources")
                .font(.headline)

            if viewModel.retrievedDocuments.isEmpty {
                Text("Ask a question to retrieve the most relevant notes.")
                    .foregroundStyle(.secondary)
            } else {
                ForEach(viewModel.retrievedDocuments) { match in
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text(match.document.title)
                                .font(.subheadline.bold())
                            Spacer()
                            Text("score: \(match.score.formatted(.number.precision(.fractionLength(3))))")
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }

                        Text(match.document.text)
                            .font(.callout)
                            .foregroundStyle(.secondary)
                            .lineLimit(6)
                    }
                    .padding(12)
                    .background(.quaternary, in: RoundedRectangle(cornerRadius: 10))
                }
            }
        }
    }
    private var noteLibrarySection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Note library")
                .font(.headline)

            ForEach(viewModel.documents) { document in
                VStack(alignment: .leading, spacing: 4) {
                    Text(document.title)
                        .font(.subheadline.bold())
                    Text(document.text)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(3)
                }
            }
        }
    }
}
