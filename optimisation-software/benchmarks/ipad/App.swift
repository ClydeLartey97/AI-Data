// The test for an iPad: one button, and the results as text to copy.
import SwiftUI
import UIKit

@main
struct PowerTestApp: App {
    var body: some Scene { WindowGroup { TestView() } }
}

@MainActor
final class Tester: ObservableObject {
    @Published var lines: [String] = []
    @Published var status = "Close other apps and keep this one open. It takes about two minutes."
    @Published var going = false

    func start() {
        going = true
        lines = []
        UIApplication.shared.isIdleTimerDisabled = true
        Task.detached(priority: .userInitiated) {
            let writer = JSONEncoder()
            writer.outputFormatting = [.sortedKeys]
            guard let test = TrainingTest() else {
                await MainActor.run { self.status = "This device cannot run the test."; self.going = false }
                return
            }
            for (at, shape) in trainingTests.enumerated() {
                await MainActor.run { self.status = "Test \(at + 1) of \(trainingTests.count): \(shape.name)" }
                let found = test.run(shape)
                let line = (try? writer.encode(found)).flatMap { String(data: $0, encoding: .utf8) } ?? ""
                print("RESULT " + line)
                await MainActor.run { self.lines.append(line) }
            }
            await MainActor.run {
                self.status = "Finished."
                self.going = false
                UIApplication.shared.isIdleTimerDisabled = false
            }
        }
    }
}

struct TestView: View {
    @StateObject private var tester = Tester()

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Training speed test").font(.title.bold())
            Text(tester.status)
            Button("Start the test") { tester.start() }
                .buttonStyle(.borderedProminent).disabled(tester.going)
            if tester.going { ProgressView() }
            ScrollView { Text(tester.lines.joined(separator: "\n\n"))
                .font(.footnote).textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading) }
            if !tester.lines.isEmpty && !tester.going {
                Button("Copy the results") { UIPasteboard.general.string = tester.lines.joined(separator: "\n") }
            }
        }
        .padding(24)
        .onAppear { if CommandLine.arguments.contains("--start") { tester.start() } }
    }
}
