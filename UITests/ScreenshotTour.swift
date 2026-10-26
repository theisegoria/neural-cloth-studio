import XCTest

/// Drives the app through its main screens and saves a window screenshot of each, for review
/// and for the README. Screenshots are XCTest attachments; with NCS_SCREENSHOT_DIR set (pass
/// TEST_RUNNER_NCS_SCREENSHOT_DIR to xcodebuild) they are also written there as PNG files.
/// NCS_APPEARANCE=dark|light picks the appearance. Scripts/screenshots.sh runs the tour.
final class ScreenshotTour: XCTestCase {
    override func setUp() { continueAfterFailure = false }

    private var appearance: String { ProcessInfo.processInfo.environment["NCS_APPEARANCE"] ?? "dark" }

    private func launch(_ arguments: [String]) -> XCUIApplication {
        let app = XCUIApplication()
        app.launchArguments = arguments + ["-NCSAppearance", appearance, "-NSQuitAlwaysKeepsWindows", "NO", "-AppleLanguages", "(en)"]
        app.launch()
        XCTAssertTrue(app.windows.firstMatch.waitForExistence(timeout: 15))
        return app
    }

    private func shoot(_ app: XCUIApplication, _ name: String, after seconds: TimeInterval = 3) {
        Thread.sleep(forTimeInterval: seconds)
        let shot = app.windows.firstMatch.screenshot()
        let attachment = XCTAttachment(screenshot: shot)
        attachment.name = "\(name)-\(appearance)"
        attachment.lifetime = .keepAlways
        add(attachment)
        if let dir = ProcessInfo.processInfo.environment["NCS_SCREENSHOT_DIR"] {
            try? shot.pngRepresentation.write(to: URL(fileURLWithPath: dir).appendingPathComponent("\(name)-\(appearance).png"))
        }
    }

    func test1Welcome() {
        let app = launch([])
        shoot(app, "01-welcome")
        app.terminate()
    }

    func test2DemoNeural() {
        let app = launch(["-NCSDemoOnLaunch", "YES", "-NCSFrame", "62"])
        shoot(app, "02-demo-neural", after: 6)
        app.terminate()
    }

    func test3ShirtContact() {
        let app = launch(["-NCSSampleShirtOnLaunch", "YES", "-NCSFrame", "48", "-NCSHeatMap", "penetration"])
        shoot(app, "03-shirt-contact", after: 5)
        app.terminate()
    }

    func test4ImportSheet() {
        let app = launch([])
        app.buttons["sample-card-Sample Shirt"].firstMatch.click()
        XCTAssertTrue(app.sheets.firstMatch.waitForExistence(timeout: 15))
        shoot(app, "04-import-sheet", after: 2)
        app.terminate()
    }

    func test5Training() {
        let app = launch(["-NCSDemoOnLaunch", "YES", "-NCSShortTraining", "YES", "-NCSTrainOnLaunch", "YES"])
        shoot(app, "05-training", after: 14)
        app.terminate()
    }
}
