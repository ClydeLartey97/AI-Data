// The test for an iPad: one button, and the results as text to copy.
import SwiftUI
import UIKit

@main
struct PowerTestApp: App {
    var body: some Scene { WindowGroup { TestView() } }
}

/// The tests to run. `--order 4,3` runs the fourth and then the third.
func chosenTests() -> [Shape] {
    let words = CommandLine.arguments
    guard let at = words.firstIndex(of: "--order"), at + 1 < words.count else { return trainingTests }
    let picked = words[at + 1].split(separator: ",").compactMap { Int($0) }
        .filter { trainingTests.indices.contains($0 - 1) }.map { trainingTests[$0 - 1] }
    return picked.isEmpty ? trainingTests : picked
}

/// A hot device slows itself down, which would make its chip look slower than it is.
/// Rests until the heat has read normal for two minutes, or for ten minutes at most.
func cool() async {
    var normal = 0
    for _ in 0..<120 {
        normal = heat() == "normal" ? normal + 5 : 0
        if normal > 120 { return }
        try? await Task.sleep(nanoseconds: 5_000_000_000)
    }
}

@MainActor
final class Tester: ObservableObject {
    @Published var lines: [String] = []
    @Published var status = "Close other apps and keep this one open. It takes about twelve minutes, mostly resting so the device stays cool."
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
            let tests = chosenTests()
            for (at, shape) in tests.enumerated() {
                await MainActor.run { self.status = "Letting the device cool before test \(at + 1) of \(tests.count)" }
                await cool()
                await MainActor.run { self.status = "Test \(at + 1) of \(tests.count): \(shape.name)" }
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
