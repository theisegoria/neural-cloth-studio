# Contributing

Notes for working on the code.

- **Build**: open `Neural Cloth Studio.xcodeproj` in Xcode 27 on Apple silicon with macOS 27, or run
  `Scripts/make-app.sh`. After adding files, run `xcodegen generate`; the checked-in project is generated from
  `project.yml`.
- **Test** with `swift test` to run both the NeuralClothKit and NeuralClothStudio test targets. The energy parity,
  training, and checkpoint tests need a Metal device. The Xcode scheme adds a UI screenshot tour in a GUI session.
- **Test environment** supports `NCS_BENCH_PROJECT` for input-preparation benchmarks, `NCS_RENDER_SCREENS` and
  `NCS_RENDER_MODE=image|layer` for offscreen renders, and `NCS_APPEARANCE` and `NCS_SCREENSHOT_DIR` for the UI tour.
  `swift test --filter PerformanceTests` prints timings without machine-dependent timing assertions.
- **Style** uses Swift 6 language mode and standard Apple frameworks. Match the surrounding code and explain why
  a decision was needed in comments. Use sentence-case commit subjects that name the affected area. Describe the
  implementation and verification in the commit body, wrapped at about 120 columns.
