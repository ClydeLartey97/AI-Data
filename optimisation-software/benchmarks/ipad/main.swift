// The test for a Mac: swiftc -O TrainingTest.swift main.swift -o training-test
import Foundation

guard let test = TrainingTest() else { fatalError("this Mac has no Metal device") }
let seconds = CommandLine.arguments.dropFirst().first.flatMap(Double.init) ?? 20
let writer = JSONEncoder()
writer.outputFormatting = [.sortedKeys]
for shape in trainingTests {
    print(String(data: try writer.encode(test.run(shape, seconds: seconds)), encoding: .utf8)!)
}
