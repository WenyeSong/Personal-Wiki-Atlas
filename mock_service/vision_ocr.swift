import AppKit
import Foundation
import PDFKit
import Vision

enum OCRInputError: Error {
    case invalidPDFPage
}

// 从命令行读取图片路径或 PDF 路径和页码，将识别出的文字写到标准输出。
let arguments = CommandLine.arguments
let url = URL(fileURLWithPath: arguments[1])
let handler: VNImageRequestHandler
if arguments.count == 3 {
    guard let number = Int(arguments[2]),
          let page = PDFDocument(url: url)?.page(at: number - 1) else {
        throw OCRInputError.invalidPDFPage
    }
    let thumbnail = page.thumbnail(of: NSSize(width: 2400, height: 3000), for: .mediaBox)
    guard let image = thumbnail.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        throw OCRInputError.invalidPDFPage
    }
    handler = VNImageRequestHandler(cgImage: image)
} else {
    handler = VNImageRequestHandler(url: url)
}

let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
let supportedLanguages = try request.supportedRecognitionLanguages()
request.recognitionLanguages = ["zh-Hans", "en-US"].filter { supportedLanguages.contains($0) }
try handler.perform([request])
let lines = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
print(lines.joined(separator: "\n"))
